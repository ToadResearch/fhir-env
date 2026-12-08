#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("fhir-sandbox-init is only supported on Linux");
    std::process::exit(1);
}

#[cfg(target_os = "linux")]
fn main() {
    linux_init::run();
}

#[cfg(target_os = "linux")]
mod linux_init {
    use fhir_sandbox::caps::linux::{drop_all_capabilities_and_no_new_privs, set_non_dumpable};
    use fhir_sandbox::error::{SetupFailure, SetupFailureKind};
    use fhir_sandbox::landlock::linux::{apply_landlock, LandlockPolicy};
    use fhir_sandbox::rlimits::linux::{apply_rlimits, close_inherited_fds_except};
    use fhir_sandbox::seccomp::linux::apply_seccomp;
    use fhir_sandbox::spec::{InitSpec, SandboxTier};
    use std::ffi::CString;
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, Read, Write};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::os::unix::io::FromRawFd;
    use std::path::{Component, Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

    const SYS_PIVOT_ROOT: libc::c_long = 155;
    const PR_SET_PDEATHSIG: libc::c_int = 1;

    static PID1_CHILD: AtomicI32 = AtomicI32::new(0);
    static SIGTERM_RECEIVED: AtomicBool = AtomicBool::new(false);

    extern "C" fn forward_kill_to_pid1(_sig: libc::c_int) {
        SIGTERM_RECEIVED.store(true, Ordering::SeqCst);
        let p = PID1_CHILD.load(Ordering::SeqCst);
        if p > 0 {
            unsafe {
                libc::kill(p, libc::SIGKILL);
            }
        }
    }

    fn pipe_peer_closed(read_fd: i32) -> bool {
        let mut pfd = libc::pollfd {
            fd: read_fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd as *mut libc::pollfd, 1, 0) };
        if rc > 0 {
            (pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
        } else {
            false
        }
    }

    fn fail_closed(err_fd: i32, kind: SetupFailureKind, message: impl Into<String>) -> ! {
        let failure = SetupFailure {
            kind,
            message: message.into(),
        };
        if let Ok(json) = serde_json::to_vec(&failure) {
            let _ = unsafe {
                libc::write(
                    err_fd,
                    json.as_ptr() as *const libc::c_void,
                    json.len(),
                )
            };
        }
        unsafe {
            libc::close(err_fd);
            libc::_exit(125);
        }
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        if args.len() != 3 {
            eprintln!("usage: fhir-sandbox-init <spec_fd> <err_fd>");
            unsafe { libc::_exit(125) };
        }

        let spec_fd: i32 = args[1].parse().unwrap_or_else(|_| unsafe { libc::_exit(125) });
        let err_fd: i32 = args[2].parse().unwrap_or_else(|_| unsafe { libc::_exit(125) });

        // Ensure err_fd closes atomically on execve so host sees EOF on success.
        let flags = unsafe { libc::fcntl(err_fd, libc::F_GETFD) };
        if flags >= 0 {
            unsafe { libc::fcntl(err_fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
        }

        // Read InitSpec JSON from spec_fd and immediately close spec_fd.
        let spec: InitSpec = {
            let mut file = unsafe { File::from_raw_fd(spec_fd) };
            let mut raw = String::new();
            if let Err(e) = file.read_to_string(&mut raw) {
                fail_closed(err_fd, SetupFailureKind::Other, format!("read spec_fd: {e}"));
            }
            drop(file);
            match serde_json::from_str(&raw) {
                Ok(s) => s,
                Err(e) => fail_closed(
                    err_fd,
                    SetupFailureKind::Other,
                    format!("parse InitSpec JSON: {e}"),
                ),
            }
        };

        // Die if the host supervisor dies unexpectedly.
        unsafe {
            libc::prctl(PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0);
        }

        match spec.tier {
            SandboxTier::FullJail => run_full_jail(&spec, err_fd),
            SandboxTier::LandlockSeccompOnly => run_tier2(&spec, err_fd),
        }
    }

    fn run_full_jail(spec: &InitSpec, err_fd: i32) -> ! {
        let host_uid = unsafe { libc::geteuid() };
        let host_gid = unsafe { libc::getegid() };

        // Layer 1a: Create isolated User + Net + PID + Mount + IPC + UTS namespaces.
        // FAIL-CLOSED: NEVER degrade silently if unshare fails!
        let ns_flags = libc::CLONE_NEWUSER
            | libc::CLONE_NEWNET
            | libc::CLONE_NEWPID
            | libc::CLONE_NEWNS
            | libc::CLONE_NEWIPC
            | libc::CLONE_NEWUTS;

        if unsafe { libc::unshare(ns_flags) } != 0 {
            let err = io::Error::last_os_error();
            fail_closed(
                err_fd,
                SetupFailureKind::UserNamespaceUnavailable,
                format!("unshare(USER|NET|PID|NS|IPC|UTS) failed: {err}"),
            );
        }

        // Layer 1b: Map uid/gid 0 -> host uid/gid inside userns.
        if let Err(e) = write_proc_file("/proc/self/setgroups", "deny") {
            fail_closed(
                err_fd,
                SetupFailureKind::UserNamespaceUnavailable,
                format!("write /proc/self/setgroups: {e}"),
            );
        }
        if let Err(e) = write_proc_file("/proc/self/uid_map", &format!("0 {host_uid} 1\n")) {
            fail_closed(
                err_fd,
                SetupFailureKind::UserNamespaceUnavailable,
                format!("write /proc/self/uid_map: {e}"),
            );
        }
        if let Err(e) = write_proc_file("/proc/self/gid_map", &format!("0 {host_gid} 1\n")) {
            fail_closed(
                err_fd,
                SetupFailureKind::UserNamespaceUnavailable,
                format!("write /proc/self/gid_map: {e}"),
            );
        }

        // Layer 1c: Fork PID 1 (reaper) inside the new PID namespace BEFORE setting up mounts
        // and pivot_root, so PID 1 can mount a fresh private `/proc` scoped to the new PID
        // namespace while host `/proc` is still visible (required by kernel fs_fully_visible()).
        //
        // Close the SIGTERM/PR_SET_PDEATHSIG fork race completely:
        // 1. Install the SIGTERM handler BEFORE fork() (checking PID1_CHILD > 0 safely and
        //    latching SIGTERM_RECEIVED so signals arriving during fork() are never missed).
        // 2. Create an O_CLOEXEC parent-alive pipe BEFORE fork(): inside CLONE_NEWPID, PID 1's
        //    getppid() is always 0 (parent is outside the PID ns), so checking POLLHUP on this
        //    pipe immediately after PR_SET_PDEATHSIG(SIGKILL) detects pre-prctl parent death!
        let mut alive_fds = [0 as libc::c_int; 2];
        if unsafe { libc::pipe2(alive_fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            fail_closed(
                err_fd,
                SetupFailureKind::Other,
                format!("pipe2(parent_alive) failed: {}", io::Error::last_os_error()),
            );
        }
        let (alive_r, alive_w) = (alive_fds[0], alive_fds[1]);

        SIGTERM_RECEIVED.store(false, Ordering::SeqCst);
        PID1_CHILD.store(0, Ordering::SeqCst);
        unsafe {
            libc::signal(
                libc::SIGTERM,
                forward_kill_to_pid1 as *const () as libc::sighandler_t,
            );
        }
        if SIGTERM_RECEIVED.load(Ordering::SeqCst) {
            unsafe {
                libc::close(alive_r);
                libc::close(alive_w);
                libc::_exit(143);
            }
        }

        let outer_parent_pid = unsafe { libc::getpid() };
        let pid1 = unsafe { libc::fork() };
        if pid1 < 0 {
            unsafe {
                libc::close(alive_r);
                libc::close(alive_w);
            }
            fail_closed(
                err_fd,
                SetupFailureKind::Other,
                format!("fork PID-1 reaper failed: {}", io::Error::last_os_error()),
            );
        }

        if pid1 > 0 {
            // Outer supervisor (outside PID-ns): keep alive_w open until exit, store PID1_CHILD,
            // and immediately SIGKILL pid1 if SIGTERM arrived during the fork window.
            unsafe {
                libc::close(alive_r);
            }
            PID1_CHILD.store(pid1, Ordering::SeqCst);
            if SIGTERM_RECEIVED.load(Ordering::SeqCst) {
                unsafe {
                    libc::kill(pid1, libc::SIGKILL);
                }
            }
            unsafe {
                libc::close(err_fd);
                libc::close(0);
                libc::close(1);
                libc::close(2);
            }
            let code = wait_for_pid(pid1);
            unsafe {
                libc::close(alive_w);
                libc::_exit(code);
            }
        }

        // === INSIDE PID 1 (Reaper inside CLONE_NEWPID) ===
        unsafe {
            libc::signal(libc::SIGTERM, libc::SIG_DFL);
            libc::close(alive_w);
            libc::prctl(PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0);
            // If parent died before prctl(PR_SET_PDEATHSIG), alive_w closed -> POLLHUP.
            // Also check getppid() in case of same-ns fallback (in CLONE_NEWPID, getppid()==0).
            let ppid = libc::getppid();
            if (ppid != 0 && ppid != outer_parent_pid) || pipe_peer_closed(alive_r) {
                libc::_exit(1);
            }
            libc::close(alive_r);
        }

        // Isolated UTS hostname.
        let host = b"fhir-sandbox";
        unsafe {
            libc::sethostname(host.as_ptr() as *const libc::c_char, host.len());
        }

        // Make all existing mount propagation private so nothing leaks to host.
        if let Err(e) = mount_raw(None, Path::new("/"), None, libc::MS_REC | libc::MS_PRIVATE, None)
        {
            fail_closed(
                err_fd,
                SetupFailureKind::MountFailed,
                format!("make / private: {e}"),
            );
        }

        // Build ephemeral rootfs on a fresh tmpfs mounted at spec.root_mount_dir.
        let root = &spec.root_mount_dir;
        if let Err(e) = setup_rootfs(spec, root) {
            fail_closed(err_fd, SetupFailureKind::MountFailed, e);
        }

        // Mount fresh private /proc onto `{root}/proc` BEFORE pivot_root (scoped to this PID ns!).
        if let Err(e) = mount_raw(
            Some("proc"),
            &root.join("proc"),
            Some("proc"),
            libc::MS_NOSUID | libc::MS_NODEV | libc::MS_NOEXEC,
            None,
        ) {
            fail_closed(
                err_fd,
                SetupFailureKind::MountFailed,
                format!("mount private /proc failed: {e}"),
            );
        }

        // pivot_root into ephemeral rootfs and detach old_root (including host /proc) completely.
        if let Err(e) = do_pivot_root(root) {
            fail_closed(err_fd, SetupFailureKind::PivotRootFailed, e);
        }

        // Remount root tmpfs `/` READ-ONLY (submounts `/workspace` and `/tmp` remain writable).
        if let Err(e) = mount_raw(
            None,
            Path::new("/"),
            None,
            libc::MS_REMOUNT | libc::MS_RDONLY | libc::MS_NOSUID | libc::MS_NODEV,
            None,
        ) {
            fail_closed(
                err_fd,
                SetupFailureKind::MountFailed,
                format!("remount / read-only failed: {e}"),
            );
        }

        // Make PID 1 non-dumpable so `/proc/1/environ` and `/proc/1/mem` return EACCES!
        if let Err(e) = set_non_dumpable() {
            fail_closed(err_fd, SetupFailureKind::CapabilityDropFailed, e);
        }

        // Fork PID 2 (the actual untrusted command).
        // Capture PID 1's PID (1 inside the PID namespace) BEFORE fork() to close the
        // PR_SET_PDEATHSIG fork race in PID 2.
        let pid1_self = unsafe { libc::getpid() };
        let pid2 = unsafe { libc::fork() };
        if pid2 < 0 {
            fail_closed(
                err_fd,
                SetupFailureKind::Other,
                format!("fork PID-2 workload failed: {}", io::Error::last_os_error()),
            );
        }

        if pid2 > 0 {
            // PID 1 Reaper loop: close err_fd and stdio, wait until PID 2 exits,
            // then atomically SIGKILL every remaining process in the PID namespace.
            unsafe {
                libc::close(err_fd);
                libc::close(0);
                libc::close(1);
                libc::close(2);
            }
            let exit_code = reap_until_target_exits(pid2);
            unsafe {
                // Belt-and-suspenders: kill all remaining processes in this PID namespace,
                // then exit PID 1 (kernel zap_pid_ns_processes guarantees 0 survivors!).
                libc::kill(-1, libc::SIGKILL);
                libc::_exit(exit_code);
            }
        }

        // === INSIDE PID 2 (Untrusted Workload — Apply Layers 2, 3, 4 & execve) ===
        unsafe {
            libc::prctl(PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0);
            if libc::getppid() != pid1_self {
                libc::_exit(1);
            }
        }
        if let Err(e) = set_non_dumpable() {
            fail_closed(err_fd, SetupFailureKind::CapabilityDropFailed, e);
        }

        if let Err(e) = std::env::set_current_dir("/workspace") {
            fail_closed(
                err_fd,
                SetupFailureKind::Other,
                format!("chdir(/workspace) failed: {e}"),
            );
        }

        // Close all inherited FDs >= 3 except CLOEXEC err_fd.
        if let Err(e) = close_inherited_fds_except(Some(err_fd)) {
            fail_closed(err_fd, SetupFailureKind::Other, e);
        }

        // Layer 4: Kernel resource limits (RLIMIT_CORE=0, CPU, AS, FSIZE, NOFILE, NPROC).
        if let Err(e) = apply_rlimits(&spec.limits, true) {
            fail_closed(err_fd, SetupFailureKind::RlimitFailed, e);
        }

        // Layer 3a: Drop all capabilities & set PR_SET_NO_NEW_PRIVS = 1.
        if let Err(e) = drop_all_capabilities_and_no_new_privs() {
            fail_closed(err_fd, SetupFailureKind::CapabilityDropFailed, e);
        }

        // Layer 2: Landlock ABI v6 (FS allowlist + empty TCP ruleset + abstract UDS & signal scope).
        let mut ro_exec_paths = vec![
            PathBuf::from("/usr"),
            PathBuf::from("/bin"),
            PathBuf::from("/lib"),
            PathBuf::from("/lib64"),
            PathBuf::from("/usr/local/bin"),
        ];
        if spec.fhir_cli_bin.is_some() {
            ro_exec_paths.push(PathBuf::from("/usr/local/bin/fhir"));
        }
        let mut socket_paths = Vec::new();
        if spec.rpc_sock_path.is_some() {
            socket_paths.push(PathBuf::from("/run/fhir/rpc.sock"));
        }
        // NOTE: In FullJail, `/workspace/artifacts` and every `/workspace/<ro_file>` are mounted
        // with `MS_BIND | MS_REMOUNT | MS_RDONLY | MS_NOEXEC` at the VFS layer (returning EROFS
        // on any write/create/unlink independently of Landlock's additive ancestor-path union).
        let ro_paths = vec![
            PathBuf::from("/etc"),
            PathBuf::from("/etc/ld.so.cache"),
            PathBuf::from("/etc/alternatives"),
        ];
        let ll_policy = LandlockPolicy {
            ro_exec_paths,
            ro_paths,
            rw_noexec_paths: vec![PathBuf::from("/workspace"), PathBuf::from("/tmp")],
            device_paths: vec![
                PathBuf::from("/dev/null"),
                PathBuf::from("/dev/zero"),
                PathBuf::from("/dev/urandom"),
                PathBuf::from("/dev/full"),
            ],
            socket_paths,
        };
        if let Err(e) = apply_landlock(&ll_policy) {
            if spec.require_landlock {
                fail_closed(err_fd, SetupFailureKind::LandlockUnavailable, e);
            }
        }

        // Layer 3b: Seccomp-BPF (installed last right before execve).
        if let Err(e) = apply_seccomp() {
            if spec.require_seccomp {
                fail_closed(err_fd, SetupFailureKind::SeccompFailed, e);
            }
        }

        // Strictly minimal scrubbed environment.
        let env_pairs = vec![
            "PATH=/usr/local/bin:/usr/bin:/bin".to_string(),
            "HOME=/workspace".to_string(),
            "TMPDIR=/workspace/tmp".to_string(),
            "FHIR_SOCK=/run/fhir/rpc.sock".to_string(),
            "FHIR_ARTIFACTS_DIR=/workspace/artifacts".to_string(),
            "TZ=UTC".to_string(),
            "LANG=C.UTF-8".to_string(),
            "LC_ALL=C.UTF-8".to_string(),
            "PYTHONDONTWRITEBYTECODE=1".to_string(),
            "PYTHONNOUSERSITE=1".to_string(),
        ];

        exec_bash(&spec.command, &env_pairs, err_fd);
    }

    fn run_tier2(spec: &InitSpec, err_fd: i32) -> ! {
        // Explicit opt-in Tier-2 container-compatible mode (NO unshare/pivot_root).
        // Put child in its own process group so host watchdog can signal the group cleanly.
        unsafe {
            libc::setpgid(0, 0);
            libc::prctl(PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0);
        }

        if let Err(e) = set_non_dumpable() {
            fail_closed(err_fd, SetupFailureKind::CapabilityDropFailed, e);
        }

        if let Err(e) = std::env::set_current_dir(&spec.workspace_dir) {
            fail_closed(
                err_fd,
                SetupFailureKind::Other,
                format!("chdir({}) failed: {e}", spec.workspace_dir.display()),
            );
        }

        // Close all inherited FDs >= 3 except CLOEXEC err_fd.
        if let Err(e) = close_inherited_fds_except(Some(err_fd)) {
            fail_closed(err_fd, SetupFailureKind::Other, e);
        }

        // Layer 4: Kernel resource limits (in_userns = false).
        if let Err(e) = apply_rlimits(&spec.limits, false) {
            fail_closed(err_fd, SetupFailureKind::RlimitFailed, e);
        }

        // Layer 3a: Capability drop + PR_SET_NO_NEW_PRIVS = 1.
        if let Err(e) = drop_all_capabilities_and_no_new_privs() {
            fail_closed(err_fd, SetupFailureKind::CapabilityDropFailed, e);
        }

        // Layer 2: Landlock ABI v6 restricting FS strictly to runtime libs, workspace, RO artifacts, and episode socket.
        let mut ro_exec_paths = vec![
            PathBuf::from("/usr"),
            PathBuf::from("/bin"),
            PathBuf::from("/lib"),
            PathBuf::from("/lib64"),
        ];
        if let Some(cli) = &spec.fhir_cli_bin {
            ro_exec_paths.push(cli.clone());
        }
        ro_exec_paths.extend(spec.extra_ro_exec_dirs.iter().cloned());

        let mut ro_paths = vec![
            PathBuf::from("/etc/ld.so.cache"),
            PathBuf::from("/etc/alternatives"),
            spec.artifacts_dir.clone(),
        ];
        for (host_file, _) in &spec.ro_files {
            ro_paths.push(host_file.clone());
        }

        let mut socket_paths = Vec::new();
        if let Some(sock) = &spec.rpc_sock_path {
            socket_paths.push(sock.clone());
        }

        let ll_policy = LandlockPolicy {
            ro_exec_paths,
            ro_paths,
            rw_noexec_paths: vec![spec.workspace_dir.clone()],
            device_paths: vec![
                PathBuf::from("/dev/null"),
                PathBuf::from("/dev/zero"),
                PathBuf::from("/dev/urandom"),
                PathBuf::from("/dev/full"),
            ],
            socket_paths,
        };
        if let Err(e) = apply_landlock(&ll_policy) {
            if spec.require_landlock {
                fail_closed(err_fd, SetupFailureKind::LandlockUnavailable, e);
            }
        }

        // Layer 3b: Seccomp-BPF.
        if let Err(e) = apply_seccomp() {
            if spec.require_seccomp {
                fail_closed(err_fd, SetupFailureKind::SeccompFailed, e);
            }
        }

        let mut path_parts: Vec<String> = Vec::new();
        for dir in &spec.extra_ro_exec_dirs {
            path_parts.push(dir.to_string_lossy().into_owned());
        }
        if let Some(cli) = &spec.fhir_cli_bin {
            if let Some(parent) = cli.parent() {
                let p = parent.to_string_lossy().into_owned();
                if !path_parts.contains(&p) {
                    path_parts.push(p);
                }
            }
        }
        path_parts.push("/usr/local/bin".to_string());
        path_parts.push("/usr/bin".to_string());
        path_parts.push("/bin".to_string());

        let tmp_dir = spec.workspace_dir.join("tmp");
        let sock_env = spec
            .rpc_sock_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "/run/fhir/rpc.sock".to_string());

        let env_pairs = vec![
            format!("PATH={}", path_parts.join(":")),
            format!("HOME={}", spec.workspace_dir.display()),
            format!("TMPDIR={}", tmp_dir.display()),
            format!("FHIR_SOCK={sock_env}"),
            format!("FHIR_ARTIFACTS_DIR={}", spec.artifacts_dir.display()),
            "TZ=UTC".to_string(),
            "LANG=C.UTF-8".to_string(),
            "LC_ALL=C.UTF-8".to_string(),
            "PYTHONDONTWRITEBYTECODE=1".to_string(),
            "PYTHONNOUSERSITE=1".to_string(),
        ];

        exec_bash(&spec.command, &env_pairs, err_fd);
    }

    fn exec_bash(command: &str, env_pairs: &[String], err_fd: i32) -> ! {
        let bash_path = CString::new("/bin/bash").unwrap();
        let arg0 = CString::new("bash").unwrap();
        let arg1 = CString::new("-c").unwrap();
        let arg2 = match CString::new(command) {
            Ok(c) => c,
            Err(_) => fail_closed(
                err_fd,
                SetupFailureKind::ExecFailed,
                "command contains NUL byte",
            ),
        };
        let argv = [
            arg0.as_ptr(),
            arg1.as_ptr(),
            arg2.as_ptr(),
            std::ptr::null(),
        ];

        let c_envs: Vec<CString> = env_pairs
            .iter()
            .filter_map(|s| CString::new(s.as_str()).ok())
            .collect();
        let mut envp: Vec<*const libc::c_char> = c_envs.iter().map(|c| c.as_ptr()).collect();
        envp.push(std::ptr::null());

        unsafe {
            libc::execve(bash_path.as_ptr(), argv.as_ptr(), envp.as_ptr());
        }
        let err = io::Error::last_os_error();
        fail_closed(
            err_fd,
            SetupFailureKind::ExecFailed,
            format!("execve(/bin/bash) failed: {err}"),
        );
    }

    fn setup_rootfs(spec: &InitSpec, root: &Path) -> Result<(), String> {
        fs::create_dir_all(root).map_err(|e| format!("mkdir {}: {e}", root.display()))?;

        // Mount fresh tmpfs onto `root` (guarantees pivot_root has a distinct mountpoint).
        mount_raw(
            Some("tmpfs"),
            root,
            Some("tmpfs"),
            libc::MS_NOSUID | libc::MS_NODEV,
            Some("size=16m,nr_inodes=256,mode=0755"),
        )?;

        for dir in [
            "old_root",
            "usr",
            "etc",
            "proc",
            "dev",
            "run",
            "run/fhir",
            "workspace",
            "tmp",
        ] {
            let p = root.join(dir);
            fs::create_dir_all(&p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
        }

        // Mirror usrmerge symlinks (/bin -> usr/bin, /lib64 -> usr/lib64, etc.) or bind-mount real dirs RO.
        for name in ["bin", "sbin", "lib", "lib64"] {
            let host_path = Path::new("/").join(name);
            let dst_path = root.join(name);
            match fs::symlink_metadata(&host_path) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    let target = fs::read_link(&host_path)
                        .map_err(|e| format!("read_link {}: {e}", host_path.display()))?;
                    symlink(&target, &dst_path)
                        .map_err(|e| format!("symlink {}: {e}", dst_path.display()))?;
                }
                Ok(meta) if meta.is_dir() => {
                    fs::create_dir_all(&dst_path)
                        .map_err(|e| format!("mkdir {}: {e}", dst_path.display()))?;
                    bind_mount_ro(&host_path, &dst_path, true, false)?;
                }
                _ => {}
            }
        }

        // Bind-mount /usr READ-ONLY (preserving exec for bash/jq/python3).
        bind_mount_ro(Path::new("/usr"), &root.join("usr"), true, false)?;

        // Expose static-friendly `fhir` CLI binary read-only at `/usr/local/bin/fhir`.
        if let Some(cli_bin) = &spec.fhir_cli_bin {
            let local_bin = root.join("usr/local/bin");
            if local_bin.is_dir() {
                mount_raw(
                    Some("tmpfs"),
                    &local_bin,
                    Some("tmpfs"),
                    libc::MS_NOSUID | libc::MS_NODEV,
                    Some("size=1m,nr_inodes=16,mode=0755"),
                )?;
                let dst_cli = local_bin.join("fhir");
                touch_file(&dst_cli, 0o555)?;
                bind_mount_ro(cli_bin, &dst_cli, false, false)?;
                mount_raw(
                    None,
                    &local_bin,
                    None,
                    libc::MS_REMOUNT | libc::MS_RDONLY | libc::MS_NOSUID | libc::MS_NODEV,
                    None,
                )?;
            } else {
                return Err("/usr/local/bin directory missing in host /usr".to_string());
            }
        }

        // Minimal /etc: ONLY /etc/ld.so.cache and /etc/alternatives (NO passwd/shadow/hosts!).
        if Path::new("/etc/ld.so.cache").is_file() {
            let dst = root.join("etc/ld.so.cache");
            touch_file(&dst, 0o444)?;
            bind_mount_ro(Path::new("/etc/ld.so.cache"), &dst, false, true)?;
        }
        if Path::new("/etc/alternatives").is_dir() {
            let dst = root.join("etc/alternatives");
            fs::create_dir_all(&dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
            bind_mount_ro(Path::new("/etc/alternatives"), &dst, true, false)?;
        }

        // Minimal /dev: tmpfs + bind-mounted /dev/{null,zero,urandom,full} + stdio symlinks.
        let dev_dir = root.join("dev");
        mount_raw(
            Some("tmpfs"),
            &dev_dir,
            Some("tmpfs"),
            libc::MS_NOSUID | libc::MS_NOEXEC,
            Some("size=1m,nr_inodes=64,mode=0755"),
        )?;
        for dev_name in ["null", "zero", "urandom", "full"] {
            let host_dev = Path::new("/dev").join(dev_name);
            let dst_dev = dev_dir.join(dev_name);
            touch_file(&dst_dev, 0o666)?;
            mount_raw(Some_path(&host_dev), &dst_dev, None, libc::MS_BIND, None)?;
        }
        symlink("/proc/self/fd", dev_dir.join("fd")).map_err(|e| format!("symlink /dev/fd: {e}"))?;
        symlink("/proc/self/fd/0", dev_dir.join("stdin"))
            .map_err(|e| format!("symlink /dev/stdin: {e}"))?;
        symlink("/proc/self/fd/1", dev_dir.join("stdout"))
            .map_err(|e| format!("symlink /dev/stdout: {e}"))?;
        symlink("/proc/self/fd/2", dev_dir.join("stderr"))
            .map_err(|e| format!("symlink /dev/stderr: {e}"))?;

        // Ephemeral bounded /tmp inside the jail.
        mount_raw(
            Some("tmpfs"),
            &root.join("tmp"),
            Some("tmpfs"),
            libc::MS_NOSUID | libc::MS_NODEV | libc::MS_NOEXEC,
            Some("size=16m,nr_inodes=256,mode=1777"),
        )?;

        // Writable /workspace (noexec, nosuid, nodev).
        let ws_dst = root.join("workspace");
        mount_raw(
            Some_path(&spec.workspace_dir),
            &ws_dst,
            None,
            libc::MS_BIND,
            None,
        )?;
        let ws_flags = existing_mount_flags(&ws_dst)?
            | libc::MS_BIND
            | libc::MS_REMOUNT
            | libc::MS_NOSUID
            | libc::MS_NODEV
            | libc::MS_NOEXEC;
        mount_raw(None, &ws_dst, None, ws_flags, None)?;

        // Host-owned RO artifacts directory mounted READ-ONLY at /workspace/artifacts!
        // Closes B-06 symlink-overwrite completely (child gets EROFS/EBUSY trying to modify/remove).
        let art_dst = ensure_real_subdir_no_symlink(&ws_dst, Path::new("artifacts"))?;
        bind_mount_ro(&spec.artifacts_dir, &art_dst, false, true)?;

        // Optional read-only docs/skills files mounted RO inside /workspace.
        // Walk EVERY intermediate directory component checking lstat is not a symlink!
        for (host_src, rel_dst) in &spec.ro_files {
            let rel_path = Path::new(rel_dst);
            if rel_dst.is_empty()
                || rel_dst.starts_with('/')
                || rel_path
                    .components()
                    .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
            {
                return Err(format!("invalid ro_file relative path: {rel_dst}"));
            }
            if let Some(rel_parent) = rel_path.parent() {
                if !rel_parent.as_os_str().is_empty() {
                    ensure_real_subdir_no_symlink(&ws_dst, rel_parent)?;
                }
            }
            let dst = ws_dst.join(rel_path);
            if let Ok(meta) = fs::symlink_metadata(&dst) {
                if meta.file_type().is_symlink() || meta.is_dir() {
                    if meta.is_dir() {
                        fs::remove_dir_all(&dst)
                            .map_err(|e| format!("remove dir at ro_file dst {}: {e}", dst.display()))?;
                    } else {
                        fs::remove_file(&dst)
                            .map_err(|e| format!("remove symlink at ro_file dst {}: {e}", dst.display()))?;
                    }
                }
            }
            touch_file(&dst, 0o444)?;
            bind_mount_ro(host_src, &dst, false, true)?;
        }

        // Bind-mount single episode Unix socket at /run/fhir/rpc.sock.
        if let Some(sock_src) = &spec.rpc_sock_path {
            let sock_dst = root.join("run/fhir/rpc.sock");
            touch_file(&sock_dst, 0o600)?;
            mount_raw(Some_path(sock_src), &sock_dst, None, libc::MS_BIND, None)?;
        }

        Ok(())
    }

    fn ensure_real_subdir_no_symlink(root: &Path, rel_dir: &Path) -> Result<PathBuf, String> {
        let mut cur = root.to_path_buf();
        for comp in rel_dir.components() {
            match comp {
                Component::CurDir => continue,
                Component::Normal(seg) => {
                    cur.push(seg);
                    match fs::symlink_metadata(&cur) {
                        Ok(meta) if meta.file_type().is_symlink() => {
                            fs::remove_file(&cur)
                                .map_err(|e| format!("remove symlink {}: {e}", cur.display()))?;
                            fs::create_dir(&cur)
                                .map_err(|e| format!("mkdir {}: {e}", cur.display()))?;
                        }
                        Ok(meta) if meta.is_dir() => {}
                        Ok(_) => {
                            fs::remove_file(&cur)
                                .map_err(|e| format!("remove non-dir {}: {e}", cur.display()))?;
                            fs::create_dir(&cur)
                                .map_err(|e| format!("mkdir {}: {e}", cur.display()))?;
                        }
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {
                            fs::create_dir(&cur)
                                .map_err(|e| format!("mkdir {}: {e}", cur.display()))?;
                        }
                        Err(e) => return Err(format!("lstat {}: {e}", cur.display())),
                    }
                }
                _ => {
                    return Err(format!(
                        "invalid relative directory component in {}",
                        rel_dir.display()
                    ));
                }
            }
        }
        Ok(cur)
    }

    fn do_pivot_root(root: &Path) -> Result<(), String> {
        std::env::set_current_dir(root)
            .map_err(|e| format!("chdir({}): {e}", root.display()))?;

        let dot = CString::new(".").unwrap();
        let old = CString::new("old_root").unwrap();
        if unsafe { libc::syscall(SYS_PIVOT_ROOT, dot.as_ptr(), old.as_ptr()) } != 0 {
            return Err(format!("pivot_root failed: {}", io::Error::last_os_error()));
        }

        std::env::set_current_dir("/").map_err(|e| format!("chdir(/): {e}"))?;

        let old_abs = CString::new("/old_root").unwrap();
        if unsafe { libc::umount2(old_abs.as_ptr(), libc::MNT_DETACH) } != 0 {
            return Err(format!(
                "umount2(/old_root, MNT_DETACH) failed: {}",
                io::Error::last_os_error()
            ));
        }

        if let Err(e) = fs::remove_dir("/old_root") {
            return Err(format!("rmdir(/old_root) failed: {e}"));
        }

        Ok(())
    }

    #[allow(non_snake_case)]
    fn Some_path(p: &Path) -> Option<&str> {
        p.to_str()
    }

    fn bind_mount_ro(src: &Path, dst: &Path, recursive: bool, noexec: bool) -> Result<(), String> {
        let mut bind_flags = libc::MS_BIND;
        if recursive {
            bind_flags |= libc::MS_REC;
        }
        mount_raw_path(Some(src), dst, None, bind_flags, None)?;

        // In unprivileged user namespaces, remount MUST preserve all locked mount flags (statvfs).
        let mut remount_flags = existing_mount_flags(dst)?
            | libc::MS_BIND
            | libc::MS_REMOUNT
            | libc::MS_RDONLY
            | libc::MS_NOSUID
            | libc::MS_NODEV;
        if noexec {
            remount_flags |= libc::MS_NOEXEC;
        }
        mount_raw_path(None, dst, None, remount_flags, None)
    }

    fn existing_mount_flags(path: &Path) -> Result<libc::c_ulong, String> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("NUL in path: {}", path.display()))?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c_path.as_ptr(), &mut st) } != 0 {
            return Err(format!(
                "statvfs({}) failed: {}",
                path.display(),
                io::Error::last_os_error()
            ));
        }
        // Exact Linux <sys/statvfs.h> bit values for mount flags (avoids libc version differences).
        const ST_NOATIME_BIT: libc::c_ulong = 1024;
        const ST_NODIRATIME_BIT: libc::c_ulong = 2048;
        const ST_RELATIME_BIT: libc::c_ulong = 4096;

        let mut flags: libc::c_ulong = 0;
        let f = st.f_flag;
        if (f & libc::ST_RDONLY) != 0 {
            flags |= libc::MS_RDONLY;
        }
        if (f & libc::ST_NOSUID) != 0 {
            flags |= libc::MS_NOSUID;
        }
        if (f & libc::ST_NODEV) != 0 {
            flags |= libc::MS_NODEV;
        }
        if (f & libc::ST_NOEXEC) != 0 {
            flags |= libc::MS_NOEXEC;
        }
        if (f & libc::ST_SYNCHRONOUS) != 0 {
            flags |= libc::MS_SYNCHRONOUS;
        }
        if (f & ST_NOATIME_BIT) != 0 {
            flags |= libc::MS_NOATIME;
        }
        if (f & ST_NODIRATIME_BIT) != 0 {
            flags |= libc::MS_NODIRATIME;
        }
        if (f & ST_RELATIME_BIT) != 0 {
            flags |= libc::MS_RELATIME;
        }
        Ok(flags)
    }

    fn mount_raw(
        source: Option<&str>,
        target: &Path,
        fstype: Option<&str>,
        flags: libc::c_ulong,
        data: Option<&str>,
    ) -> Result<(), String> {
        let src_path = source.map(Path::new);
        mount_raw_path(src_path, target, fstype, flags, data)
    }

    fn mount_raw_path(
        source: Option<&Path>,
        target: &Path,
        fstype: Option<&str>,
        flags: libc::c_ulong,
        data: Option<&str>,
    ) -> Result<(), String> {
        let c_src = match source {
            Some(p) => Some(
                CString::new(p.as_os_str().as_bytes())
                    .map_err(|_| format!("NUL in mount source: {}", p.display()))?,
            ),
            None => None,
        };
        let c_dst = CString::new(target.as_os_str().as_bytes())
            .map_err(|_| format!("NUL in mount target: {}", target.display()))?;
        let c_fs = match fstype {
            Some(s) => Some(CString::new(s).map_err(|_| format!("NUL in fstype: {s}"))?),
            None => None,
        };
        let c_data = match data {
            Some(s) => Some(CString::new(s).map_err(|_| format!("NUL in mount data: {s}"))?),
            None => None,
        };

        let rc = unsafe {
            libc::mount(
                c_src.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                c_dst.as_ptr(),
                c_fs.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                flags,
                c_data
                    .as_ref()
                    .map_or(std::ptr::null(), |c| c.as_ptr() as *const libc::c_void),
            )
        };
        if rc != 0 {
            return Err(format!(
                "mount({:?} -> {}, fstype={:?}, flags=0x{:x}) failed: {}",
                source.map(|p| p.display().to_string()),
                target.display(),
                fstype,
                flags,
                io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    fn touch_file(path: &Path, mode: u32) -> Result<(), String> {
        OpenOptions::new()
            .create(true)
            .write(true)
            .open(path)
            .map_err(|e| format!("touch {}: {e}", path.display()))?;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
        Ok(())
    }

    fn write_proc_file(path: &str, content: &str) -> io::Result<()> {
        let mut f = OpenOptions::new().write(true).open(path)?;
        f.write_all(content.as_bytes())?;
        Ok(())
    }

    fn status_to_exit_code(status: libc::c_int) -> i32 {
        if libc::WIFEXITED(status) {
            libc::WEXITSTATUS(status)
        } else if libc::WIFSIGNALED(status) {
            128 + libc::WTERMSIG(status)
        } else {
            1
        }
    }

    fn wait_for_pid(pid: libc::pid_t) -> i32 {
        let mut status: libc::c_int = 0;
        loop {
            let rc = unsafe { libc::waitpid(pid, &mut status, 0) };
            if rc < 0 {
                if io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return 1;
            }
            return status_to_exit_code(status);
        }
    }

    fn reap_until_target_exits(target_pid: libc::pid_t) -> i32 {
        let mut status: libc::c_int = 0;
        loop {
            let pid = unsafe { libc::waitpid(-1, &mut status, 0) };
            if pid < 0 {
                let err = io::Error::last_os_error().raw_os_error();
                if err == Some(libc::EINTR) {
                    continue;
                }
                return 1;
            }
            if pid == target_pid {
                return status_to_exit_code(status);
            }
        }
    }
}
