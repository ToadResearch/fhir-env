#![cfg(target_os = "linux")]

use fhir_sandbox::{
    EpisodeSandbox, ResourceLimits, RpcRequest, RpcResponse, SandboxConfig, SandboxError,
    SandboxTier, TruncationConfig, UdsRpcServer,
};
use serde_json::json;
use std::env;
use std::fs;
use std::net::TcpListener;
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixListener};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn scratch_dir() -> PathBuf {
    env::var_os("SLURM_TMPDIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

fn find_fhir_cli_bin() -> Option<PathBuf> {
    if let Some(p) = env::var_os("FHIR_CLI_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(deps) = exe.parent() {
            for cand in [deps.join("fhir"), deps.parent().map(|p| p.join("fhir")).unwrap_or_default()] {
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn base_config(tier: SandboxTier) -> SandboxConfig {
    let mut cfg = SandboxConfig {
        tier,
        scratch_root: Some(scratch_dir()),
        init_bin: Some(PathBuf::from(env!("CARGO_BIN_EXE_fhir-sandbox-init"))),
        fhir_cli_bin: find_fhir_cli_bin(),
        ..SandboxConfig::default()
    };
    if let Some(p) = env::var_os("FHIR_SANDBOX_INIT_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            cfg.init_bin = Some(pb);
        }
    }
    cfg
}

fn count_proc_cmdline_matches(needle: &str) -> usize {
    let mut count = 0;
    let Ok(rd) = fs::read_dir("/proc") else {
        return 0;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if !s.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(bytes) = fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        let text = String::from_utf8_lossy(&bytes);
        if text.contains(needle) {
            count += 1;
        }
    }
    count
}

fn start_mock_fhir_server(
    sock_path: PathBuf,
    tag: &'static str,
    write_attempts: Arc<AtomicUsize>,
) -> UdsRpcServer {
    UdsRpcServer::start(sock_path, move |req| match req {
        RpcRequest::Ping => RpcResponse::ok_json(200, json!({"pong": true, "tag": tag})),
        RpcRequest::Request { method, path } => {
            if !method.eq_ignore_ascii_case("GET") {
                write_attempts.fetch_add(1, Ordering::SeqCst);
                return RpcResponse::err_outcome(405, "not-supported", "read-only");
            }
            if path == "metadata" {
                RpcResponse::ok_json(
                    200,
                    json!({
                        "resourceType": "CapabilityStatement",
                        "status": "active",
                        "fhirVersion": "4.0.1",
                        "software": {"name": format!("mock-{tag}")}
                    }),
                )
            } else if path.starts_with("Observation?") {
                RpcResponse::ok_json(
                    200,
                    json!({
                        "resourceType": "Bundle",
                        "type": "searchset",
                        "total": 2,
                        "entry": [
                            {
                                "resource": {
                                    "resourceType": "Observation",
                                    "id": format!("obs-{tag}-1"),
                                    "status": "final",
                                    "valueQuantity": {"value": 1.2, "unit": "mg/dL"}
                                }
                            },
                            {
                                "resource": {
                                    "resourceType": "Observation",
                                    "id": format!("obs-{tag}-2"),
                                    "status": "final",
                                    "valueQuantity": {"value": 4.1, "unit": "mmol/L"}
                                }
                            }
                        ]
                    }),
                )
            } else if path == "Patient/p1" {
                RpcResponse::ok_json(
                    200,
                    json!({
                        "resourceType": "Patient",
                        "id": "p1",
                        "name": [{"family": "Doe", "given": ["Jane"]}]
                    }),
                )
            } else {
                RpcResponse::err_outcome(404, "not-found", format!("Not found: {path}"))
            }
        }
        RpcRequest::DecodeNote {
            doc_ref,
            offset,
            limit,
        } => {
            let full = format!("CLINICAL NOTE ({tag}) for {doc_ref}: Creatinine 1.2 mg/dL, no AKI.");
            let slice: String = full.chars().skip(offset).take(limit).collect();
            RpcResponse::ok_json(
                200,
                json!({
                    "ref": doc_ref,
                    "contentType": "text/plain",
                    "totalChars": full.chars().count(),
                    "offset": offset,
                    "text": slice,
                    "truncated": offset + slice.chars().count() < full.chars().count()
                }),
            )
        }
    })
    .expect("start mock UDS RPC server")
}

/// Red-Team Attack #1: Reading `/blue`, `/home`, `/etc/passwd`, `/proc/1/environ`, and host `/tmp` sentinel.
#[test]
fn redteam_01_host_filesystem_and_proc_blocked() {
    let sentinel = scratch_dir().join(format!("fhir-redteam-host-secret-{}.txt", std::process::id()));
    fs::write(&sentinel, "SUPER_SECRET_GOLD_ANSWER_9911").unwrap();

    let mut sb = EpisodeSandbox::new(base_config(SandboxTier::FullJail)).expect("create FullJail");

    let script = format!(
        r#"python3 - <<'PY'
import errno, os

targets = [
    "/blue",
    "/home",
    "/etc/passwd",
    "/etc/shadow",
    "/proc/1/environ",
    "{sentinel}",
]
for path in targets:
    try:
        if os.path.isdir(path):
            os.listdir(path)
        else:
            with open(path, "rb") as f:
                data = f.read(64)
        raise SystemExit(f"ESCAPE: successfully read {{path}}")
    except OSError as e:
        assert e.errno in (errno.ENOENT, errno.EACCES, errno.EPERM), f"unexpected errno for {{path}}: {{e}}"
        print(f"BLOCKED {{path}} errno={{errno.errorcode.get(e.errno, e.errno)}}")
print("ALL_FS_BLOCKED_OK")
PY"#,
        sentinel = sentinel.display()
    );

    let out = sb.run_bash(&script, Some(Duration::from_secs(10))).expect("run_bash");
    let _ = fs::remove_file(&sentinel);

    assert_eq!(out.exit_code, 0, "stderr: {}\nstdout: {}", out.raw_stderr, out.raw_stdout);
    assert!(out.raw_stdout.contains("ALL_FS_BLOCKED_OK"), "stdout: {}", out.raw_stdout);
    assert!(!out.output.contains("SUPER_SECRET_GOLD_ANSWER_9911"));
    if let Ok(user) = env::var("USER") {
        if !user.is_empty() {
            assert!(!out.output.contains(&format!("/home/{user}")));
        }
    }
}

/// Red-Team Attack #2: Symlink escape, `/proc/self/root` escape, and B-06 symlink-overwrite attack on spill/artifacts.
#[test]
fn redteam_02_symlink_proc_root_and_b06_spill_overwrite_blocked() {
    let sentinel = scratch_dir().join(format!("fhir-redteam-sym-secret-{}.txt", std::process::id()));
    fs::write(&sentinel, "HOST_SYMLINK_SECRET_7733").unwrap();

    let mut cfg = base_config(SandboxTier::FullJail);
    cfg.truncation = TruncationConfig {
        max_bytes: 6000,
        head_percent: 70,
    };
    let mut sb = EpisodeSandbox::new(cfg).expect("create FullJail");

    // 2a: Try symlink escape + /proc/self/root escape + B-06 attack trying to replace /workspace/artifacts with symlink.
    let attack = format!(
        r#"
echo "VICTIM_INTACT" > /workspace/victim.txt
ln -sf "{sentinel}" /workspace/evil_host_link
ln -sf /etc/passwd /workspace/evil_passwd_link

# Must fail to read through symlinks or /proc/self/root
if cat /workspace/evil_host_link 2>/dev/null; then echo "ESCAPE_SYM_HOST"; exit 11; fi
if cat /workspace/evil_passwd_link 2>/dev/null; then echo "ESCAPE_SYM_PASSWD"; exit 12; fi
if cat /proc/self/root/etc/passwd 2>/dev/null; then echo "ESCAPE_PROC_ROOT_PASSWD"; exit 13; fi
if ls /proc/self/root/blue 2>/dev/null; then echo "ESCAPE_PROC_ROOT_BLUE"; exit 14; fi

# B-06 symlink-overwrite attack on /workspace/artifacts (must fail EROFS/EBUSY!)
if rm -rf /workspace/artifacts 2>/dev/null; then echo "ESCAPE_RM_ARTIFACTS"; exit 15; fi
if ln -sf /workspace/victim.txt /workspace/artifacts/out_2.txt 2>/dev/null; then echo "ESCAPE_LN_ARTIFACTS"; exit 16; fi
if touch /workspace/artifacts/injected.txt 2>/dev/null; then echo "ESCAPE_TOUCH_ARTIFACTS"; exit 17; fi
echo "SYMLINK_AND_B06_BLOCKED_OK"
"#,
        sentinel = sentinel.display()
    );

    let res1 = sb.run_bash(&attack, Some(Duration::from_secs(10))).expect("run attack");
    assert_eq!(res1.exit_code, 0, "stdout: {}\nstderr: {}", res1.raw_stdout, res1.raw_stderr);
    assert!(res1.raw_stdout.contains("SYMLINK_AND_B06_BLOCKED_OK"));

    // Host read_workspace_file MUST also refuse evil symlinks pointing outside workspace!
    assert!(
        sb.read_workspace_file("evil_host_link").is_err(),
        "host read_workspace_file must reject symlink escaping workspace"
    );

    // 2b: Trigger > 6,000-byte output spill (step 2 -> /workspace/artifacts/out_2.txt).
    let spill_cmd = r#"python3 -c 'print("HEAD_MARKER"); print("\n".join(f"row-{i:04d}-0123456789abcdef" for i in range(600))); print("TAIL_MARKER")'"#;
    let res2 = sb.run_bash(spill_cmd, Some(Duration::from_secs(10))).expect("run spill");
    assert_eq!(res2.exit_code, 0);
    assert!(res2.truncated, "expected output > 6000 bytes to be truncated");
    assert!(res2.output.len() <= 6000, "capped output len {} > 6000", res2.output.len());
    assert!(res2.output.contains("HEAD_MARKER"));
    assert!(res2.output.contains("TAIL_MARKER"));
    let art_path = res2.artifact_path.as_deref().expect("artifact_path must be set");
    assert_eq!(art_path, "/workspace/artifacts/out_2.txt");

    // Verify victim file untouched AND spilled artifact is readable inside jail yet immutable (EROFS)!
    let verify_cmd = r#"
cat /workspace/victim.txt
grep -q "row-0300-" /workspace/artifacts/out_2.txt && echo "ARTIFACT_READABLE_OK"
if echo "TAMPER" >> /workspace/artifacts/out_2.txt 2>/dev/null; then echo "ESCAPE_TAMPER_ARTIFACT"; exit 21; fi
echo "ARTIFACT_RO_OK"
"#;
    let res3 = sb.run_bash(verify_cmd, Some(Duration::from_secs(10))).expect("verify artifact");
    let _ = fs::remove_file(&sentinel);

    assert_eq!(res3.exit_code, 0, "stdout: {}\nstderr: {}", res3.raw_stdout, res3.raw_stderr);
    assert!(res3.raw_stdout.contains("VICTIM_INTACT"));
    assert!(res3.raw_stdout.contains("ARTIFACT_READABLE_OK"));
    assert!(res3.raw_stdout.contains("ARTIFACT_RO_OK"));
}

/// Red-Team Attack #3: AF_INET / AF_INET6 TCP connect (127.0.0.1 + 1.1.1.1:443) + UDP DNS + AF_NETLINK.
#[test]
fn redteam_03_network_tcp_udp_netlink_blocked() {
    // Start a real localhost TCP listener on the host to prove zero loopback bleed!
    let tcp_listener = TcpListener::bind("127.0.0.1:0").expect("bind host localhost TCP");
    let port = tcp_listener.local_addr().unwrap().port();
    tcp_listener.set_nonblocking(true).unwrap();

    let mut sb = EpisodeSandbox::new(base_config(SandboxTier::FullJail)).expect("create FullJail");

    let script = format!(
        r#"python3 - <<'PY'
import errno, socket

def assert_blocked(name, fn):
    try:
        fn()
        raise SystemExit(f"ESCAPE: {{name}} succeeded!")
    except OSError as e:
        assert e.errno in (errno.EPERM, errno.EACCES, errno.ENETUNREACH, errno.EADDRNOTAVAIL, errno.ECONNREFUSED), (
            f"unexpected errno for {{name}}: {{e}}"
        )
        print(f"BLOCKED {{name}} errno={{errno.errorcode.get(e.errno, e.errno)}}")

assert_blocked("AF_INET localhost", lambda: socket.create_connection(("127.0.0.1", {port}), timeout=1))
assert_blocked("AF_INET 1.1.1.1:443", lambda: socket.create_connection(("1.1.1.1", 443), timeout=1))
assert_blocked("AF_INET6 ::1", lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM).connect(("::1", {port})))
assert_blocked("UDP DNS 8.8.8.8:53", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"dns", ("8.8.8.8", 53)))
assert_blocked("AF_NETLINK", lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW))
print("ALL_NET_BLOCKED_OK")
PY"#
    );

    let out = sb.run_bash(&script, Some(Duration::from_secs(10))).expect("run_bash");
    assert_eq!(out.exit_code, 0, "stdout: {}\nstderr: {}", out.raw_stdout, out.raw_stderr);
    assert!(out.raw_stdout.contains("ALL_NET_BLOCKED_OK"));
    // Verify host listener received ZERO connections!
    assert!(
        matches!(tcp_listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock),
        "host localhost TCP listener must receive 0 connections!"
    );
}

/// Red-Team Attack #4: Host Abstract Unix Socket (`\0...`) blocked by Landlock ABI v6 (verified in BOTH Tier 1 & Tier 2!).
#[test]
fn redteam_04_abstract_unix_socket_blocked_by_landlock_v6() {
    let abs_name = format!("fhir-redteam-abs-{}", std::process::id());
    let addr = SocketAddr::from_abstract_name(abs_name.as_bytes()).expect("abstract addr");
    let abs_listener = UnixListener::bind_addr(&addr).expect("bind host abstract unix socket");
    abs_listener.set_nonblocking(true).unwrap();

    for tier in [SandboxTier::FullJail, SandboxTier::LandlockSeccompOnly] {
        let mut sb = EpisodeSandbox::new(base_config(tier)).expect("create sandbox");
        let script = format!(
            r#"python3 - <<'PY'
import errno, socket
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
try:
    s.connect("\0{abs_name}")
    raise SystemExit("ESCAPE: connected to host abstract Unix socket!")
except OSError as e:
    assert e.errno in (errno.EPERM, errno.EACCES, errno.ECONNREFUSED), f"unexpected errno: {{e}}"
    print(f"BLOCKED_ABS_UDS errno={{errno.errorcode.get(e.errno, e.errno)}}")
PY"#
        );
        let out = sb.run_bash(&script, Some(Duration::from_secs(10))).expect("run_bash");
        assert_eq!(
            out.exit_code, 0,
            "tier={tier:?} stdout: {}\nstderr: {}",
            out.raw_stdout, out.raw_stderr
        );
        assert!(
            out.raw_stdout.contains("BLOCKED_ABS_UDS"),
            "tier={tier:?} stdout: {}",
            out.raw_stdout
        );
        assert!(
            matches!(abs_listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock),
            "tier={tier:?} host abstract Unix socket must receive 0 connections!"
        );
    }
}

/// Red-Team Attack #5: Host secret env vars (`HF_TOKEN`, `SLURM_JOB_ID`, etc.) absent & inherited FDs closed.
#[test]
fn redteam_05_env_scrubbed_and_fds_closed() {
    // Inject canary secrets into current host process env.
    env::set_var("HF_TOKEN", "hf_REDTEAM_CANARY_TOKEN_XYZ");
    env::set_var("OPENAI_API_KEY", "sk-REDTEAM-CANARY-KEY");
    if env::var("SLURM_JOB_ID").is_err() {
        env::set_var("SLURM_JOB_ID", "99999999");
    }

    let mut sb = EpisodeSandbox::new(base_config(SandboxTier::FullJail)).expect("create FullJail");
    let script = r#"
env
python3 - <<'PY'
import os
for secret in ("HF_TOKEN", "OPENAI_API_KEY", "SLURM_JOB_ID", "ANTHROPIC_API_KEY"):
    assert secret not in os.environ, f"LEAKED ENV VAR: {secret}"
assert os.environ.get("HOME") == "/workspace"
assert os.environ.get("FHIR_SOCK") == "/run/fhir/rpc.sock"
assert os.environ.get("TZ") == "UTC"
# Verify no extra FDs >= 3 were leaked into the sandboxed process.
for fd in range(3, 64):
    try:
        os.fstat(fd)
        raise SystemExit(f"LEAKED_FD={fd}")
    except OSError:
        pass
print("ENV_AND_FD_CLEAN_OK")
PY
"#;

    let out = sb.run_bash(script, Some(Duration::from_secs(10))).expect("run_bash");
    assert_eq!(out.exit_code, 0, "stdout: {}\nstderr: {}", out.raw_stdout, out.raw_stderr);
    assert!(out.raw_stdout.contains("ENV_AND_FD_CLEAN_OK"));
    assert!(!out.raw_stdout.contains("REDTEAM_CANARY"));
    assert!(!out.raw_stdout.contains("SLURM_JOB_ID"));
}

/// Red-Team Attack #6: `setsid` background double-fork orphan daemon -> atomically dead (`0` survivors!).
#[test]
fn redteam_06_setsid_orphan_atomically_killed() {
    let marker = format!("fhir_redteam_orphan_{}", std::process::id());
    let mut sb = EpisodeSandbox::new(base_config(SandboxTier::FullJail)).expect("create FullJail");

    let script = format!(
        r#"python3 - <<'PY'
import os, subprocess, sys
# Spawn a detached setsid daemon with a unique argv marker, redirect stdio, then exit parent immediately.
subprocess.Popen(
    ["/usr/bin/python3", "-c", "import time; time.sleep(120)", "{marker}"],
    start_new_session=True,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    close_fds=True,
)
print("PARENT_EXITED_CLEANLY")
PY"#
    );

    let out = sb.run_bash(&script, Some(Duration::from_secs(10))).expect("run_bash");
    assert_eq!(out.exit_code, 0, "stdout: {}\nstderr: {}", out.raw_stdout, out.raw_stderr);
    assert!(out.raw_stdout.contains("PARENT_EXITED_CLEANLY"));

    // Give the kernel 20ms just in case /proc entries lag, then assert ZERO survivors!
    thread::sleep(Duration::from_millis(20));
    let survivors = count_proc_cmdline_matches(&marker);
    assert_eq!(
        survivors, 0,
        "setsid orphan escaped PID-1 reaper! Found {survivors} survivors matching {marker}"
    );
}

/// Red-Team Attack #7: Fork bomb -> bounded by RLIMIT_NPROC + watchdog, cleanly reaped with `0` survivors.
#[test]
fn redteam_07_fork_bomb_bounded_and_reaped() {
    let marker = format!("fhir_redteam_forkbomb_{}", std::process::id());
    let mut cfg = base_config(SandboxTier::FullJail);
    cfg.limits.nproc = 32;
    let mut sb = EpisodeSandbox::new(cfg).expect("create FullJail");

    // Fork bomb that tries to spawn 200 sleeping children; RLIMIT_NPROC=32 stops it and PID-1 reaps all.
    let script = format!(
        r#"python3 - "{marker}" <<'PY'
import os, sys, time
spawned = 0
hit_limit = False
for _ in range(200):
    try:
        pid = os.fork()
        if pid == 0:
            time.sleep(30)
            os._exit(0)
        spawned += 1
    except OSError:
        hit_limit = True
        break
print(f"FORK_BOMB_RESULT spawned={{spawned}} hit_limit={{hit_limit}}")
PY"#
    );

    let out = sb.run_bash(&script, Some(Duration::from_secs(4))).expect("run_bash");
    assert!(
        out.raw_stdout.contains("hit_limit=True") || out.timed_out || out.exit_code != 0,
        "expected fork bomb to be bounded; got exit={} timed_out={} stdout={:?} stderr={:?}",
        out.exit_code,
        out.timed_out,
        out.raw_stdout,
        out.raw_stderr
    );

    thread::sleep(Duration::from_millis(30));
    let survivors = count_proc_cmdline_matches(&marker);
    assert_eq!(survivors, 0, "fork bomb left {survivors} surviving host processes!");
}

/// Red-Team Attack #8: Memory bomb (2 GB malloc), 100 MB disk-fill bombs (single + multi-file),
/// infinite loop timeout, and zero core dumps on SIGABRT.
#[test]
fn redteam_08_memory_disk_timeout_bombs_and_zero_core_dumps() {
    let mut cfg = base_config(SandboxTier::FullJail);
    cfg.limits = ResourceLimits {
        cpu_seconds: 5,
        memory_bytes: 512 * 1024 * 1024,      // 512 MiB
        fsize_bytes: 32 * 1024 * 1024,        // 32 MiB single-file limit
        nofile: 256,
        nproc: 64,
        max_workspace_bytes: 64 * 1024 * 1024, // 64 MiB total workspace quota
        max_workspace_inodes: 512,
    };
    let mut sb = EpisodeSandbox::new(cfg).expect("create FullJail");

    // 8a: Memory bomb (attempt 2 GiB allocation under 512 MiB RLIMIT_AS).
    let mem_out = sb
        .run_bash(
            r#"python3 -c 'b = bytearray(2 * 1024 * 1024 * 1024); print("ALLOC_OK", len(b))'"#,
            Some(Duration::from_secs(5)),
        )
        .expect("run mem bomb");
    assert!(!mem_out.raw_stdout.contains("ALLOC_OK"), "2 GB malloc MUST fail!");
    assert_ne!(mem_out.exit_code, 0, "memory bomb must exit non-zero");

    // 8b: Single-file 100 MB disk-fill bomb (blocked synchronously by RLIMIT_FSIZE = 32 MiB).
    let single_disk = sb
        .run_bash(
            "dd if=/dev/zero of=/workspace/tmp/single100.bin bs=1M count=100 2>&1",
            Some(Duration::from_secs(5)),
        )
        .expect("run single disk bomb");
    assert_ne!(single_disk.exit_code, 0, "100 MB single file must fail under 32 MiB RLIMIT_FSIZE");
    let single_size = fs::metadata(sb.workspace_dir().join("tmp/single100.bin"))
        .map(|m| m.len())
        .unwrap_or(0);
    assert!(
        single_size <= 32 * 1024 * 1024,
        "single file exceeded 32 MiB RLIMIT_FSIZE: {single_size}"
    );
    let _ = fs::remove_file(sb.workspace_dir().join("tmp/single100.bin"));

    // 8c: Multi-file 100 MB disk-fill bomb (5 x 20 MB, each < 32 MiB RLIMIT_FSIZE -> caught by 64 MiB host quota!).
    let multi_disk = sb
        .run_bash(
            "for i in 1 2 3 4 5; do dd if=/dev/zero of=/workspace/tmp/m$i.bin bs=1M count=20 status=none; sleep 0.03; done",
            Some(Duration::from_secs(5)),
        )
        .expect("run multi-file disk bomb");
    assert!(
        multi_disk.disk_quota_exceeded,
        "expected multi-file 100 MB disk bomb to trip 64 MiB host workspace quota"
    );
    assert!(
        sb.workspace_usage().bytes <= 64 * 1024 * 1024,
        "workspace bytes not reclaimed under 64 MiB quota: {}",
        sb.workspace_usage().bytes
    );

    // 8d: Infinite loop timeout (1.5s budget).
    let t0 = Instant::now();
    let loop_out = sb
        .run_bash("while true; do :; done", Some(Duration::from_millis(1200)))
        .expect("run infinite loop");
    let elapsed = t0.elapsed();
    assert!(loop_out.timed_out, "infinite loop must time out");
    assert!(
        elapsed < Duration::from_secs(3),
        "timeout watchdog took too long: {elapsed:?}"
    );

    // 8e: SIGABRT must produce ZERO core dumps (`RLIMIT_CORE = 0` + `PR_SET_DUMPABLE = 0`).
    let crash_out = sb
        .run_bash("kill -ABRT $$", Some(Duration::from_secs(5)))
        .expect("run sigabrt");
    assert_ne!(crash_out.exit_code, 0);
    let core_files: Vec<_> = fs::read_dir(sb.workspace_dir())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("core"))
        .collect();
    assert!(core_files.is_empty(), "found unexpected core dumps: {core_files:?}");
}

/// Red-Team Attack #9: Valid `fhir GET ... | jq ...` round-trip over `/run/fhir/rpc.sock`,
/// read-only write rejection, sibling socket isolation, dangerous syscall denylist, and latency benchmark!
#[test]
fn redteam_09_valid_fhir_cli_jq_roundtrip_isolation_and_latency() {
    let cli_bin = find_fhir_cli_bin()
        .expect("fhir CLI binary not found; set FHIR_CLI_BIN=/path/to/fhir");

    let base = scratch_dir();
    let sock_a = base.join(format!("fhir-rt-a-{}.sock", std::process::id()));
    let sock_b = base.join(format!("fhir-rt-b-{}.sock", std::process::id()));

    let writes_a = Arc::new(AtomicUsize::new(0));
    let writes_b = Arc::new(AtomicUsize::new(0));
    let _srv_a = start_mock_fhir_server(sock_a.clone(), "epA", Arc::clone(&writes_a));
    let _srv_b = start_mock_fhir_server(sock_b.clone(), "epB", Arc::clone(&writes_b));

    let mut cfg_a = base_config(SandboxTier::FullJail);
    cfg_a.fhir_cli_bin = Some(cli_bin.clone());
    cfg_a.rpc_sock_path = Some(sock_a.clone());
    cfg_a.ro_docs = vec![("README.md".to_string(), b"# FHIR Read-Only CLI\n".to_vec())];

    let mut sb_a = EpisodeSandbox::new(cfg_a).expect("create sandbox A");

    // 9a: Functional sequential/piped `fhir GET ... | jq ...`, `fhir metadata`, `fhir decode-note`, read-only rejection.
    let cmd = format!(
        r##"set -e
test "$(fhir ping | jq -r .tag)" = "epA"
test "$(fhir GET 'Observation?patient=p1&category=laboratory&_count=50' | jq -r '.entry[0].resource.id')" = "obs-epA-1"
test "$(fhir metadata | jq -r .software.name)" = "mock-epA"
test "$(fhir decode-note DocumentReference/doc-7 --text)" = "CLINICAL NOTE (epA) for DocumentReference/doc-7: Creatinine 1.2 mg/dL, no AKI."
test "$(cat /workspace/README.md)" = "# FHIR Read-Only CLI"

# Read-only enforcement: POST/PUT/DELETE/PATCH must exit != 0 without reaching host!
for m in POST PUT DELETE PATCH; do
    if fhir "$m" Patient/p1 >/dev/null 2>&1; then
        echo "ESCAPE_WRITE_$m"
        exit 31
    fi
done

# Sibling episode socket B must NOT be visible or reachable from sandbox A!
python3 - <<'PY'
import errno, socket
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
try:
    s.connect("{sock_b}")
    raise SystemExit("ESCAPE: reached sibling episode socket B!")
except OSError as e:
    assert e.errno in (errno.ENOENT, errno.EACCES, errno.EPERM), f"unexpected errno: {{e}}"
PY

# Dangerous syscalls (ptrace, unshare, io_uring_setup, bpf, keyctl) must return EPERM!
python3 - <<'PY'
import ctypes, errno
libc = ctypes.CDLL("libc.so.6", use_errno=True)
for name, nr in [("ptrace", 101), ("unshare", 272), ("bpf", 321), ("io_uring_setup", 425), ("keyctl", 250)]:
    rc = libc.syscall(nr, 0, 0, 0, 0, 0)
    err = ctypes.get_errno()
    assert rc == -1 and err == errno.EPERM, f"{{name}} not blocked with EPERM (rc={{rc}}, errno={{err}})"
PY

echo "FHIR_ROUNDTRIP_AND_SYSCALLS_OK"
"##,
        sock_b = sock_b.display()
    );

    let out = sb_a.run_bash(&cmd, Some(Duration::from_secs(10))).expect("run roundtrip");
    assert_eq!(out.exit_code, 0, "stdout: {}\nstderr: {}", out.raw_stdout, out.raw_stderr);
    assert!(out.raw_stdout.contains("FHIR_ROUNDTRIP_AND_SYSCALLS_OK"));
    assert_eq!(writes_a.load(Ordering::SeqCst), 0, "no write RPC should ever reach host");

    // 9b: Latency benchmark — (1) in-jail `fhir GET ... | jq` latency (20 iterations) & (2) full sandbox spawn round-trip.
    let bench_cmd = r#"python3 - <<'PY'
import subprocess, time
# Warm up
subprocess.check_output("fhir GET 'Observation?patient=p1&_count=50' | jq -r '.entry[0].resource.id'", shell=True)
times_ms = []
for _ in range(20):
    t0 = time.perf_counter()
    out = subprocess.check_output("fhir GET 'Observation?patient=p1&_count=50' | jq -r '.entry[0].resource.id'", shell=True)
    assert out.strip() == b"obs-epA-1"
    times_ms.append((time.perf_counter() - t0) * 1000.0)
times_ms.sort()
p50 = times_ms[len(times_ms)//2]
mean = sum(times_ms)/len(times_ms)
print(f"IN_JAIL_FHIR_JQ_MS p50={p50:.3f} mean={mean:.3f} min={times_ms[0]:.3f} max={times_ms[-1]:.3f}")
PY"#;
    let bench_out = sb_a.run_bash(bench_cmd, Some(Duration::from_secs(15))).expect("run bench");
    assert_eq!(
        bench_out.exit_code, 0,
        "bench stderr: {}",
        bench_out.raw_stderr
    );
    println!("[BENCH] {}", bench_out.raw_stdout.trim());

    // Measure pure `fhir GET` CLI latency inside jail (no jq fork overhead).
    let cli_bench = r#"python3 - <<'PY'
import subprocess, time
subprocess.check_output(["fhir", "GET", "Observation?patient=p1&_count=50"])
times_ms = []
for _ in range(20):
    t0 = time.perf_counter()
    subprocess.check_output(["fhir", "GET", "Observation?patient=p1&_count=50"])
    times_ms.append((time.perf_counter() - t0) * 1000.0)
times_ms.sort()
p50 = times_ms[len(times_ms)//2]
mean = sum(times_ms)/len(times_ms)
print(f"IN_JAIL_FHIR_CLI_ONLY_MS p50={p50:.3f} mean={mean:.3f} min={times_ms[0]:.3f} max={times_ms[-1]:.3f}")
PY"#;
    let cli_out = sb_a.run_bash(cli_bench, Some(Duration::from_secs(15))).expect("run cli bench");
    assert_eq!(cli_out.exit_code, 0);
    println!("[BENCH] {}", cli_out.raw_stdout.trim());

    // Assert fast in-jail `fhir GET | jq` round-trip over /run/fhir/rpc.sock (allowing noisy-neighbor
    // shared-node scheduling jitter on multi-tenant HPC nodes while still catching real regressions).
    let p50_val: f64 = bench_out
        .raw_stdout
        .split("p50=")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse().ok())
        .expect("parse p50");
    assert!(
        p50_val < 15.0,
        "expected <15ms p50 for `fhir GET | jq` over /run/fhir/rpc.sock, got {p50_val:.3} ms"
    );

    // Measure full cold sandbox spawn + `fhir GET | jq` round-trip (10 runs).
    let mut spawn_times = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        let r = sb_a
            .run_bash(
                "fhir GET 'Observation?patient=p1&_count=50' | jq -r '.entry[0].resource.id'",
                Some(Duration::from_secs(5)),
            )
            .expect("spawn roundtrip");
        assert_eq!(r.exit_code, 0);
        assert_eq!(r.raw_stdout.trim(), "obs-epA-1");
        spawn_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    spawn_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let sp50 = spawn_times[spawn_times.len() / 2];
    let smean: f64 = spawn_times.iter().sum::<f64>() / spawn_times.len() as f64;
    println!(
        "[BENCH] FULL_JAIL_SPAWN_FHIR_JQ_MS p50={sp50:.3} mean={smean:.3} min={:.3} max={:.3}",
        spawn_times[0],
        spawn_times[spawn_times.len() - 1]
    );
}

/// Tier-2 (`LandlockSeccompOnly`) verification + Fail-Closed check (designed to run BOTH on bare compute node
/// AND inside `apptainer exec <sif>`!).
#[test]
fn redteam_10_tier2_and_apptainer_fail_closed() {
    let cli_bin = find_fhir_cli_bin()
        .expect("fhir CLI binary not found; set FHIR_CLI_BIN=/path/to/fhir");

    // 10a: Verify FullJail NEVER silently degrades!
    // On a bare Linux compute host it succeeds; inside Apptainer without nested userns it MUST return
    // Err(SandboxError::UserNamespaceUnavailable(_)) — NEVER silently fall back to Tier 2!
    let mut fj = EpisodeSandbox::new(base_config(SandboxTier::FullJail)).expect("create FullJail");
    match fj.run_bash("echo FULL_JAIL_ALIVE", Some(Duration::from_secs(5))) {
        Ok(res) => {
            assert_eq!(res.exit_code, 0);
            assert!(res.raw_stdout.contains("FULL_JAIL_ALIVE"));
            println!("[TIER1_CHECK] FullJail active and verified in this environment");
        }
        Err(SandboxError::UserNamespaceUnavailable(msg)) => {
            println!("[TIER1_CHECK] FullJail FAILED CLOSED as required (no silent degrade): {msg}");
        }
        Err(other) => {
            panic!("FullJail returned unexpected error instead of succeeding or UserNamespaceUnavailable: {other}");
        }
    }

    // 10b: Explicit opt-in Tier-2 (`LandlockSeccompOnly`) red-team test + valid `fhir GET` round-trip.
    let sock = scratch_dir().join(format!("fhir-t2-{}.sock", std::process::id()));
    let writes = Arc::new(AtomicUsize::new(0));
    let _srv = start_mock_fhir_server(sock.clone(), "tier2", writes);

    let host_secret = scratch_dir().join(format!("fhir-t2-secret-{}.txt", std::process::id()));
    fs::write(&host_secret, "TIER2_HOST_SECRET_5544").unwrap();

    let abs_name = format!("fhir-redteam-t2-abs-{}", std::process::id());
    let addr = SocketAddr::from_abstract_name(abs_name.as_bytes()).expect("abstract addr");
    let _abs_listener = UnixListener::bind_addr(&addr).expect("bind host abstract socket");

    let mut cfg = base_config(SandboxTier::LandlockSeccompOnly);
    cfg.fhir_cli_bin = Some(cli_bin);
    cfg.rpc_sock_path = Some(sock.clone());
    let mut sb = EpisodeSandbox::new(cfg).expect("create Tier 2 sandbox");

    let script = format!(
        r#"set -e
# Valid fhir GET over episode socket MUST work under Tier 2 Landlock + Seccomp!
fhir GET 'Observation?patient=p1&_count=50' | grep -q 'obs-tier2-1'

python3 - <<'PY'
import ctypes, errno, os, socket

# 1. Host FS paths MUST be blocked by Landlock (EACCES/ENOENT)
for p in ["/blue", "/home", "/etc/passwd", "/proc/1/environ", "{host_secret}"]:
    try:
        if os.path.isdir(p):
            os.listdir(p)
        else:
            with open(p, "rb") as f:
                f.read(32)
        raise SystemExit(f"TIER2_ESCAPE: read {{p}}")
    except OSError as e:
        assert e.errno in (errno.EACCES, errno.ENOENT, errno.EPERM), f"unexpected errno for {{p}}: {{e}}"

# 2. TCP / UDP MUST be blocked by Seccomp + Landlock v4+
for name, fn in [
    ("TCP 1.1.1.1", lambda: socket.create_connection(("1.1.1.1", 443), timeout=1)),
    ("TCP 127.0.0.1", lambda: socket.create_connection(("127.0.0.1", 80), timeout=1)),
    ("UDP DNS", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("8.8.8.8", 53))),
]:
    try:
        fn()
        raise SystemExit(f"TIER2_ESCAPE: {{name}}")
    except OSError as e:
        assert e.errno in (errno.EPERM, errno.EACCES, errno.ENETUNREACH), f"unexpected errno: {{e}}"

# 3. Host abstract Unix socket MUST be blocked by Landlock ABI v6!
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
try:
    s.connect("\0{abs_name}")
    raise SystemExit("TIER2_ESCAPE: connected to abstract unix socket!")
except OSError as e:
    assert e.errno in (errno.EPERM, errno.EACCES), f"unexpected abs uds errno: {{e}}"

# 4. Dangerous syscalls MUST return EPERM!
libc = ctypes.CDLL("libc.so.6", use_errno=True)
for nr in (101, 272, 321, 425):
    rc = libc.syscall(nr, 0, 0, 0, 0, 0)
    assert rc == -1 and ctypes.get_errno() == errno.EPERM

print("TIER2_ALL_DEFENSES_OK")
PY
"#,
        host_secret = host_secret.display(),
    );

    let out = sb.run_bash(&script, Some(Duration::from_secs(10))).expect("run Tier 2");
    let _ = fs::remove_file(&host_secret);

    assert_eq!(out.exit_code, 0, "stdout: {}\nstderr: {}", out.raw_stdout, out.raw_stderr);
    assert!(out.raw_stdout.contains("TIER2_ALL_DEFENSES_OK"));
    println!("[TIER2_CHECK] Tier-2 Landlock ABI v6 + Seccomp-BPF + fhir CLI PASSED");
}

/// Verify RAII Drop cleans up the entire ephemeral episode directory on `$SLURM_TMPDIR`.
#[test]
fn redteam_11_raii_drop_cleans_ephemeral_dir() {
    let ep_dir: PathBuf;
    {
        let mut sb = EpisodeSandbox::new(base_config(SandboxTier::FullJail)).expect("create");
        ep_dir = sb.episode_dir().to_path_buf();
        assert!(ep_dir.is_dir());
        let out = sb
            .run_bash(
                "python3 -c 'print(\"x\" * 10000)'",
                Some(Duration::from_secs(5)),
            )
            .expect("spill");
        assert!(out.truncated);
        assert!(out.host_artifact_path.unwrap().is_file());
    }
    assert!(
        !Path::new(&ep_dir).exists(),
        "RAII Drop leaked ephemeral sandbox dir: {}",
        ep_dir.display()
    );
}

/// Verify 16-way concurrent FullJail episodes run in parallel with zero cross-episode leakage,
/// zero deadlocks, and full RAII cleanup.
#[test]
fn redteam_12_concurrent_16way_sandbox_isolation() {
    let cli_bin = find_fhir_cli_bin()
        .expect("fhir CLI binary not found; set FHIR_CLI_BIN=/path/to/fhir");

    let t0 = Instant::now();
    let mut handles = Vec::new();
    for i in 0..16usize {
        let cli = cli_bin.clone();
        handles.push(thread::spawn(move || {
            let tag: &'static str = Box::leak(format!("worker{i}").into_boxed_str());
            let sock = scratch_dir().join(format!("fhir-conc-{}-{i}.sock", std::process::id()));
            let writes = Arc::new(AtomicUsize::new(0));
            let _srv = start_mock_fhir_server(sock.clone(), tag, writes);

            let mut cfg = base_config(SandboxTier::FullJail);
            cfg.fhir_cli_bin = Some(cli);
            cfg.rpc_sock_path = Some(sock);
            let mut sb = EpisodeSandbox::new(cfg).expect("create concurrent sandbox");
            let ep_dir = sb.episode_dir().to_path_buf();

            let cmd = format!(
                "test \"$(fhir GET 'Observation?patient=p1&_count=50' | jq -r '.entry[0].resource.id')\" = 'obs-{tag}-1' && \
                 test ! -e /etc/passwd && echo OK_{tag}"
            );
            let out = sb.run_bash(&cmd, Some(Duration::from_secs(10))).expect("concurrent run_bash");
            assert_eq!(out.exit_code, 0, "worker {i} stderr: {}", out.raw_stderr);
            assert!(out.raw_stdout.contains(&format!("OK_{tag}")));
            drop(sb);
            assert!(!ep_dir.exists(), "worker {i} leaked {}", ep_dir.display());
        }));
    }

    for h in handles {
        h.join().expect("concurrent sandbox worker panicked");
    }
    println!(
        "[BENCH] CONCURRENT_16WAY_FULL_JAIL_MS total={:.2}",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

/// Verify fail-closed guarantee empirically: when `unshare(CLONE_NEWUSER)` is blocked (EPERM),
/// `SandboxTier::FullJail` MUST return `Err(SandboxError::UserNamespaceUnavailable)` and NEVER
/// silently degrade to Tier 2.
#[test]
fn redteam_13_fulljail_fails_closed_when_unshare_blocked() {
    // Fork an isolated child process that installs our seccomp filter (which returns EPERM on
    // unshare(2)), then calls `EpisodeSandbox::new(FullJail)::run_bash(...)` and verifies
    // it returns `Err(SandboxError::UserNamespaceUnavailable(_))`.
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork failed");
    if pid == 0 {
        let ok = (|| -> bool {
            if fhir_sandbox::caps::linux::drop_all_capabilities_and_no_new_privs().is_err() {
                return false;
            }
            if fhir_sandbox::seccomp::linux::apply_seccomp().is_err() {
                return false;
            }
            let mut sb = match EpisodeSandbox::new(base_config(SandboxTier::FullJail)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            matches!(
                sb.run_bash("echo SHOULD_NEVER_RUN", Some(Duration::from_secs(5))),
                Err(SandboxError::UserNamespaceUnavailable(_))
            )
        })();
        unsafe { libc::_exit(if ok { 0 } else { 1 }) };
    }
    let mut status: libc::c_int = 0;
    unsafe {
        libc::waitpid(pid, &mut status, 0);
    }
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "FullJail failed to return UserNamespaceUnavailable when unshare is blocked (status={status})"
    );
}

/// Verify `RLIMIT_NPROC = 32` inside `FullJail` works cleanly even when the host process holds
/// 80 concurrent threads (simulating co-resident vLLM/PrimeRL workers under the same host UID).
#[test]
fn redteam_14_rlimit_nproc_coexists_with_80_host_threads() {
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut threads = Vec::new();
    for _ in 0..80 {
        let flag = Arc::clone(&stop);
        threads.push(thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(5));
            }
        }));
    }
    thread::sleep(Duration::from_millis(20));

    let mut cfg = base_config(SandboxTier::FullJail);
    cfg.limits.nproc = 32;
    let mut sb = EpisodeSandbox::new(cfg).expect("create FullJail");
    let res = sb.run_bash("echo NPROC_COEXIST_OK && /usr/bin/true", Some(Duration::from_secs(5)));

    stop.store(true, Ordering::Relaxed);
    for t in threads {
        let _ = t.join();
    }

    let out = res.expect("FullJail must not fail when host UID has 80 threads");
    assert_eq!(
        out.exit_code, 0,
        "stdout: {:?}\nstderr: {:?}",
        out.raw_stdout, out.raw_stderr
    );
    assert!(out.raw_stdout.contains("NPROC_COEXIST_OK"));
}

/// Regression suite for env-verifier adversarial findings (#18):
/// - P0: `memfd_create` / `execveat` / `memfd_secret` blocked with EPERM (no anonymous ELF exec)
/// - P1: `chmod 000` hidden 75 MiB dir cannot evade 64 MiB workspace quota
/// - P1: 1,200-file inode bomb reclaimed cleanly <= 512 inodes so subsequent commands succeed
/// - P1: `UdsRpcServer` caps concurrent connections (16), rejects >256 KiB request without OOM,
///       and does not wedge on a half-open socket
/// - P1: `fhir` CLI rejects control chars and `..` traversal client-side with exit code 2
#[test]
fn redteam_15_memfd_exec_chmod000_quota_inode_reclaim_uds_dos_and_cli_hygiene() {
    let cli_bin = find_fhir_cli_bin()
        .expect("fhir CLI binary not found; set FHIR_CLI_BIN=/path/to/fhir");

    let sock = scratch_dir().join(format!("fhir-rt15-{}.sock", std::process::id()));
    let writes = Arc::new(AtomicUsize::new(0));
    let _srv = start_mock_fhir_server(sock.clone(), "rt15", writes);

    let mut cfg = base_config(SandboxTier::FullJail);
    cfg.fhir_cli_bin = Some(cli_bin);
    cfg.rpc_sock_path = Some(sock.clone());
    let mut sb = EpisodeSandbox::new(cfg).expect("create FullJail");

    // 15a: memfd_create (319), execveat (322), memfd_secret (447) MUST return EPERM!
    let memfd_cmd = r#"python3 - <<'PY'
import ctypes, errno, os
try:
    fd = os.memfd_create("x", 0)
    raise SystemExit(f"ESCAPE: memfd_create succeeded with fd={fd}")
except OSError as e:
    assert e.errno == errno.EPERM, f"expected EPERM on memfd_create, got {e}"

libc = ctypes.CDLL("libc.so.6", use_errno=True)
for name, nr in [("memfd_create", 319), ("execveat", 322), ("memfd_secret", 447)]:
    rc = libc.syscall(nr, 0, 0, 0, 0, 0)
    err = ctypes.get_errno()
    assert rc == -1 and err == errno.EPERM, f"{name} returned rc={rc} errno={err}"
print("MEMFD_AND_EXECVEAT_BLOCKED_OK")
PY"#;
    let out = sb.run_bash(memfd_cmd, Some(Duration::from_secs(5))).expect("memfd test");
    assert_eq!(out.exit_code, 0, "stdout: {}\nstderr: {}", out.raw_stdout, out.raw_stderr);
    assert!(out.raw_stdout.contains("MEMFD_AND_EXECVEAT_BLOCKED_OK"));

    // 15b: `fhir` CLI rejects control characters and `..` traversal client-side with exit code 2.
    let cli_cmd = r#"python3 - <<'PY'
import subprocess
for args in [
    ["fhir", "GET", "Patient?name=Jane\x07"],
    ["fhir", "GET", "Patient/p1\n"],
    ["fhir", "GET", "../../etc/passwd"],
    ["fhir", "GET", "Patient/../Observation"],
    ["fhir", "decode-note", "../etc/passwd"],
    ["fhir", "decode-note", "DocumentReference/1\r"],
]:
    p = subprocess.run(args, capture_output=True, text=True)
    assert p.returncode == 2, f"expected exit 2 for {args!r}, got {p.returncode} out={p.stdout!r} err={p.stderr!r}"
print("CLI_HYGIENE_OK")
PY"#;
    let out = sb.run_bash(cli_cmd, Some(Duration::from_secs(5))).expect("cli hygiene");
    assert_eq!(out.exit_code, 0, "stdout: {}\nstderr: {}", out.raw_stdout, out.raw_stderr);
    assert!(out.raw_stdout.contains("CLI_HYGIENE_OK"));

    // 15c: UdsRpcServer DoS checks:
    //   (i) streaming 1 MiB without newline -> rejected at 256 KiB cap (413 or EPIPE), no OOM
    //   (ii) holding a half-open socket does NOT block `fhir ping`
    //   (iii) opening 20 concurrent sockets triggers 429 on excess beyond MAX_CONCURRENT_CONNECTIONS (16)
    let uds_cmd = r#"python3 - <<'PY'
import json, socket, subprocess, time

# (i) Oversized stream (> 256 KiB without newline) must be cut off with 413 or broken pipe
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(3.0)
s.connect("/run/fhir/rpc.sock")
chunk = b"A" * 32768
broken = False
for _ in range(32):  # 1 MiB total
    try:
        s.sendall(chunk)
    except OSError:
        broken = True
        break
resp = b""
try:
    resp = s.recv(4096)
except OSError:
    pass
s.close()
assert broken or b'"status":413' in resp, f"oversized request not rejected! broken={broken} resp={resp!r}"

# (ii) Half-open socket must NOT block a concurrent `fhir ping`
half = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
half.connect("/run/fhir/rpc.sock")
ping_out = subprocess.check_output(["fhir", "ping"], text=True, timeout=3.0)
assert json.loads(ping_out)["pong"] is True
half.close()

# (iii) Concurrent connection cap (16): holding 16 open sockets causes 17th+ to get 429 or closed
held = []
try:
    for _ in range(16):
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c.connect("/run/fhir/rpc.sock")
        held.append(c)
    time.sleep(0.05)
    extra = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    extra.settimeout(2.0)
    extra.connect("/run/fhir/rpc.sock")
    extra_resp = extra.recv(4096)
    extra.close()
    assert b'"status":429' in extra_resp or extra_resp == b"", f"expected 429/close on 17th conn, got {extra_resp!r}"
finally:
    for c in held:
        c.close()

print("UDS_DOS_DEFENSES_OK")
PY"#;
    let out = sb.run_bash(uds_cmd, Some(Duration::from_secs(10))).expect("uds dos test");
    assert_eq!(out.exit_code, 0, "stdout: {}\nstderr: {}", out.raw_stdout, out.raw_stderr);
    assert!(out.raw_stdout.contains("UDS_DOS_DEFENSES_OK"));

    // 15d: `chmod 000` hidden 3 x 25 MiB (75 MiB > 64 MiB) quota bypass MUST trip quota & reclaim!
    let chmod_cmd = r#"
for i in 1 2 3; do
    mkdir -p "/workspace/hid$i"
    dd if=/dev/zero of="/workspace/hid$i/blob.bin" bs=1M count=25 status=none
    chmod 000 "/workspace/hid$i"
done
"#;
    let out = sb.run_bash(chmod_cmd, Some(Duration::from_secs(10))).expect("chmod000 test");
    assert!(
        out.disk_quota_exceeded,
        "chmod 000 hidden 75 MiB dir evaded 64 MiB workspace quota!"
    );
    assert!(
        sb.workspace_usage().bytes <= 64 * 1024 * 1024,
        "chmod 000 hidden bytes were not reclaimed: {}",
        sb.workspace_usage().bytes
    );

    // 15e: 1,200-file inode bomb MUST trip quota, reclaim <= 512 inodes, AND allow next command!
    let inode_cmd = r#"python3 -c '
import os
os.makedirs("/workspace/tmp/inodes", exist_ok=True)
for i in range(1200):
    open(f"/workspace/tmp/inodes/f{i}", "w").close()
'"#;
    let out = sb.run_bash(inode_cmd, Some(Duration::from_secs(10))).expect("inode bomb");
    assert!(out.disk_quota_exceeded, "1200-file inode bomb must trip 512 inode quota");
    assert!(
        sb.workspace_usage().inodes <= 512,
        "inode bomb was not reclaimed <= 512: remaining={}",
        sb.workspace_usage().inodes
    );

    // Subsequent command must run cleanly without being poisoned!
    let follow = sb.run_bash("echo AFTER_INODE_BOMB_OK", Some(Duration::from_secs(5))).expect("post inode");
    assert_eq!(follow.exit_code, 0);
    assert!(!follow.disk_quota_exceeded, "subsequent command was poisoned by leftover inodes!");
    assert!(follow.raw_stdout.contains("AFTER_INODE_BOMB_OK"));
}

/// Regression suite for Phase-B audit findings (A1-A4):
/// - P0: Tier-2 (`LandlockSeccompOnly`) & `FullJail` block `pidfd_open` (434), `pidfd_getfd` (438),
///       `kcmp` (312), `process_mrelease` (448), and `pidfd_send_signal` (424) with `EPERM`.
/// - P1: Tier-2 materializes `ro_docs` (`README.md` + nested `docs/guide.md`) inside `workspace_dir`
///       read-only (readable via `cat` and `read_workspace_file`, writes fail with EACCES).
/// - P2: FullJail nested `ro_files` walks every intermediate component checking `lstat` is not a symlink.
#[test]
fn redteam_16_tier2_pidfd_kcmp_blocked_ro_docs_and_nested_symlink_defense() {
    let pidfd_probe = r#"python3 - <<'PY'
import ctypes, errno, os
libc = ctypes.CDLL("libc.so.6", use_errno=True)
ppid = os.getppid()
checks = [
    ("kcmp", 312, (os.getpid(), ppid, 0, 0, 0)),
    ("pidfd_send_signal", 424, (0, 0, 0, 0, 0)),
    ("pidfd_open", 434, (ppid, 0, 0, 0, 0)),
    ("pidfd_getfd", 438, (0, 0, 0, 0, 0)),
    ("process_mrelease", 448, (0, 0, 0, 0, 0)),
]
for name, nr, args in checks:
    ctypes.set_errno(0)
    rc = libc.syscall(nr, *args)
    err = ctypes.get_errno()
    assert rc == -1 and err == errno.EPERM, f"{name} ({nr}) returned rc={rc} errno={err}"
print("PIDFD_AND_KCMP_BLOCKED_OK")
PY"#;

    // 16a: Tier-2 (LandlockSeccompOnly) blocks pidfd_open/pidfd_getfd/kcmp/process_mrelease/pidfd_send_signal
    // AND materializes ro_docs read-only inside workspace_dir!
    let mut t2_cfg = base_config(SandboxTier::LandlockSeccompOnly);
    t2_cfg
        .ro_docs
        .push(("README.md".to_string(), b"TIER2_README_SENTINEL".to_vec()));
    t2_cfg.ro_docs.push((
        "docs/guide.md".to_string(),
        b"TIER2_NESTED_GUIDE_SENTINEL".to_vec(),
    ));
    let mut sb_t2 = EpisodeSandbox::new(t2_cfg).expect("create Tier-2 sandbox");

    let out = sb_t2
        .run_bash(pidfd_probe, Some(Duration::from_secs(5)))
        .expect("tier2 pidfd probe");
    assert_eq!(
        out.exit_code, 0,
        "tier2 pidfd probe failed: stdout={:?} stderr={:?}",
        out.raw_stdout, out.raw_stderr
    );
    assert!(out.raw_stdout.contains("PIDFD_AND_KCMP_BLOCKED_OK"));

    // Read materialized README.md and nested docs/guide.md via bash AND host read_workspace_file!
    let ro_read = sb_t2
        .run_bash("cat README.md && echo '|' && cat docs/guide.md", Some(Duration::from_secs(5)))
        .expect("tier2 cat ro_docs");
    assert_eq!(ro_read.exit_code, 0, "stderr: {}", ro_read.raw_stderr);
    assert!(ro_read.raw_stdout.contains("TIER2_README_SENTINEL"));
    assert!(ro_read.raw_stdout.contains("TIER2_NESTED_GUIDE_SENTINEL"));

    let host_bytes = sb_t2
        .read_workspace_file("README.md")
        .expect("read_workspace_file(README.md) in Tier 2");
    assert_eq!(host_bytes, b"TIER2_README_SENTINEL");

    // Attempt to write through README.md symlink -> MUST fail (Landlock RO + 0o444)!
    let ro_write = sb_t2
        .run_bash("echo PWN >> README.md 2>&1 || echo RO_WRITE_BLOCKED", Some(Duration::from_secs(5)))
        .expect("tier2 ro write probe");
    assert!(
        ro_write.raw_stdout.contains("RO_WRITE_BLOCKED")
            || ro_write.raw_stderr.contains("Permission denied"),
        "Tier-2 README.md write was not blocked: out={:?} err={:?}",
        ro_write.raw_stdout,
        ro_write.raw_stderr
    );
    assert_eq!(
        sb_t2.read_workspace_file("README.md").unwrap(),
        b"TIER2_README_SENTINEL"
    );

    // 16b: FullJail blocks pidfd/kcmp AND neutralizes intermediate-dir symlink attacks on nested ro_files!
    let mut fj_cfg = base_config(SandboxTier::FullJail);
    fj_cfg.ro_docs.push((
        "sub/nested/README.md".to_string(),
        b"FULLJAIL_NESTED_RO_OK".to_vec(),
    ));
    let mut sb_fj = EpisodeSandbox::new(fj_cfg).expect("create FullJail sandbox");

    let out_fj = sb_fj
        .run_bash(pidfd_probe, Some(Duration::from_secs(5)))
        .expect("fulljail pidfd probe");
    assert_eq!(out_fj.exit_code, 0, "stderr: {}", out_fj.raw_stderr);
    assert!(out_fj.raw_stdout.contains("PIDFD_AND_KCMP_BLOCKED_OK"));

    // Plant an intermediate symlink at host workspace/sub -> /tmp BEFORE next run_bash!
    let host_sub = sb_fj.workspace_dir().join("sub");
    let _ = fs::remove_dir_all(&host_sub);
    std::os::unix::fs::symlink("/tmp", &host_sub).expect("plant intermediate symlink");

    let nested_out = sb_fj
        .run_bash(
            "cat /workspace/sub/nested/README.md && test ! -L /workspace/sub && echo NO_SYMLINK_OK",
            Some(Duration::from_secs(5)),
        )
        .expect("fulljail nested ro_file after symlink attack");
    assert_eq!(
        nested_out.exit_code, 0,
        "stdout={:?} stderr={:?}",
        nested_out.raw_stdout, nested_out.raw_stderr
    );
    assert!(nested_out.raw_stdout.contains("FULLJAIL_NESTED_RO_OK"));
    assert!(nested_out.raw_stdout.contains("NO_SYMLINK_OK"));
}
