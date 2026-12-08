use crate::error::{SandboxError, SetupFailure};
use crate::spec::{InitSpec, ResourceLimits, SandboxTier};
use crate::truncate::{truncate_head_tail, write_artifact_ro, TruncationConfig};
use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::os::unix::io::FromRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static EPISODE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Default host-side cap on captured stdout/stderr bytes per command (prevents host OOM).
pub const DEFAULT_MAX_CAPTURE_BYTES: usize = 2 * 1024 * 1024; // 2 MiB

#[derive(Debug, Clone)]
pub struct SandboxConfig {
    /// Isolation tier (`FullJail` default, fail-closed; `LandlockSeccompOnly` explicit opt-in).
    pub tier: SandboxTier,
    /// Base scratch directory (defaults to `$SLURM_TMPDIR`, falling back to `/tmp`).
    pub scratch_root: Option<PathBuf>,
    /// Explicit path to `fhir-sandbox-init` helper binary (auto-discovered if `None`).
    pub init_bin: Option<PathBuf>,
    /// Optional path to the static-friendly `fhir` CLI binary to mount RO at `/usr/local/bin/fhir`.
    pub fhir_cli_bin: Option<PathBuf>,
    /// Optional host Unix domain socket path bind-mounted into `/run/fhir/rpc.sock`.
    pub rpc_sock_path: Option<PathBuf>,
    /// Kernel and host-enforced resource limits.
    pub limits: ResourceLimits,
    /// Default per-command wall-clock timeout.
    pub default_timeout: Duration,
    /// Layer-5 deterministic output truncation (default: 6,000 bytes, 70% head / 30% tail).
    pub truncation: TruncationConfig,
    /// Maximum bytes captured into host RAM from stdout/stderr per command.
    pub max_capture_bytes: usize,
    /// Fail closed if kernel Landlock is unavailable (default: `true`).
    pub require_landlock: bool,
    /// Fail closed if Seccomp-BPF fails to install (default: `true`).
    pub require_seccomp: bool,
    /// Optional read-only documents `(relative_path_under_workspace, contents)` (e.g., `README.md`).
    pub ro_docs: Vec<(String, Vec<u8>)>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            tier: SandboxTier::FullJail,
            scratch_root: None,
            init_bin: None,
            fhir_cli_bin: None,
            rpc_sock_path: None,
            limits: ResourceLimits::default(),
            default_timeout: Duration::from_secs(15),
            truncation: TruncationConfig::default(),
            max_capture_bytes: DEFAULT_MAX_CAPTURE_BYTES,
            require_landlock: true,
            require_seccomp: true,
            ro_docs: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CommandOutput {
    pub exit_code: i32,
    pub timed_out: bool,
    pub disk_quota_exceeded: bool,
    pub truncated: bool,
    /// Final Layer-5 capped output (<= `truncation.max_bytes`) ready for model context.
    pub output: String,
    pub raw_stdout: String,
    pub raw_stderr: String,
    pub total_output_bytes: usize,
    /// Path visible inside the jail (e.g., `/workspace/artifacts/out_1.txt`) if spilled.
    pub artifact_path: Option<String>,
    /// Host path to the read-only spilled artifact file.
    pub host_artifact_path: Option<PathBuf>,
    pub elapsed: Duration,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WorkspaceUsage {
    pub bytes: u64,
    pub inodes: u64,
}

/// Ephemeral per-episode 5-layer sandbox supervisor with RAII `Drop` cleanup.
pub struct EpisodeSandbox {
    config: SandboxConfig,
    init_bin: PathBuf,
    ep_dir: PathBuf,
    root_dir: PathBuf,
    workspace_dir: PathBuf,
    artifacts_dir: PathBuf,
    ro_files: Vec<(PathBuf, String)>,
    tier2_bin_dir: Option<PathBuf>,
    tier2_cli_bin: Option<PathBuf>,
    step_counter: u64,
}

impl EpisodeSandbox {
    pub fn new(config: SandboxConfig) -> Result<Self, SandboxError> {
        let init_bin = resolve_init_bin(config.init_bin.as_deref())?;

        let scratch_base = config
            .scratch_root
            .clone()
            .or_else(|| env::var_os("SLURM_TMPDIR").filter(|s| !s.is_empty()).map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("/tmp"));

        let seq = EPISODE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let ep_name = format!("fhir-ep-{}-{seq}-{nanos:x}", std::process::id());
        let ep_dir = scratch_base.join(ep_name);

        let root_dir = ep_dir.join("root");
        let workspace_dir = ep_dir.join("workspace");
        let workspace_tmp = workspace_dir.join("tmp");
        let artifacts_dir = ep_dir.join("artifacts");
        let ro_docs_dir = ep_dir.join("ro_docs");

        fs::create_dir_all(&root_dir)?;
        fs::create_dir_all(&workspace_tmp)?;
        fs::create_dir_all(&artifacts_dir)?;
        fs::create_dir_all(&ro_docs_dir)?;

        fs::set_permissions(&ep_dir, fs::Permissions::from_mode(0o700))?;
        fs::set_permissions(&workspace_dir, fs::Permissions::from_mode(0o700))?;
        fs::set_permissions(&artifacts_dir, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&ro_docs_dir, fs::Permissions::from_mode(0o755))?;

        // Prepare host-owned read-only docs (outside workspace; mounted RO inside jail).
        let mut ro_files = Vec::new();
        for (idx, (rel_dst, bytes)) in config.ro_docs.iter().enumerate() {
            if rel_dst.is_empty() || rel_dst.starts_with('/') || rel_dst.contains("..") {
                return Err(SandboxError::InvalidConfig(format!(
                    "invalid ro_doc relative path: {rel_dst}"
                )));
            }
            let host_file = ro_docs_dir.join(format!("doc_{idx}"));
            fs::write(&host_file, bytes)?;
            fs::set_permissions(&host_file, fs::Permissions::from_mode(0o444))?;
            ro_files.push((host_file, rel_dst.clone()));
        }

        // For Tier 2 (no bind mounts), stage an isolated copy of `fhir` CLI in host-owned
        // `<ep_dir>/bin` so Landlock only exposes `fhir` (never hard-linked to the shared host
        // binary, and never exposing the entire build directory).
        let (tier2_bin_dir, tier2_cli_bin) =
            if config.tier == SandboxTier::LandlockSeccompOnly {
                if let Some(cli) = &config.fhir_cli_bin {
                    let bin_dir = ep_dir.join("bin");
                    fs::create_dir_all(&bin_dir)?;
                    let dst = bin_dir.join("fhir");
                    fs::copy(cli, &dst)?;
                    fs::set_permissions(&dst, fs::Permissions::from_mode(0o555))?;
                    fs::set_permissions(&bin_dir, fs::Permissions::from_mode(0o555))?;
                    (Some(bin_dir), Some(dst))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

        // In Tier 1, ensure mountpoint directory `<workspace>/artifacts` exists.
        if config.tier == SandboxTier::FullJail {
            fs::create_dir_all(workspace_dir.join("artifacts"))?;
        } else {
            // In Tier 2 (no bind mounts), materialize symlinks `<workspace>/<rel_dst> -> <host_file>`
            // pointing to the host-owned `0o444` files under `<ep_dir>/ro_docs` (which Landlock
            // grants read-only access to), so `cat README.md` works identically under Tier 2!
            materialize_tier2_ro_files(&workspace_dir, &ro_files)?;
        }

        Ok(Self {
            config,
            init_bin,
            ep_dir,
            root_dir,
            workspace_dir,
            artifacts_dir,
            ro_files,
            tier2_bin_dir,
            tier2_cli_bin,
            step_counter: 0,
        })
    }

    pub fn episode_dir(&self) -> &Path {
        &self.ep_dir
    }

    pub fn workspace_dir(&self) -> &Path {
        &self.workspace_dir
    }

    pub fn artifacts_dir(&self) -> &Path {
        &self.artifacts_dir
    }

    pub fn tier(&self) -> SandboxTier {
        self.config.tier
    }

    pub fn workspace_usage(&self) -> WorkspaceUsage {
        measure_dir_no_follow(&self.workspace_dir)
    }

    /// Execute a bash command inside the 5-layer sandbox with wall-clock timeout,
    /// workspace disk/inode quota enforcement, and Layer-5 6,000-byte 70/30 truncation.
    pub fn run_bash(
        &mut self,
        command: &str,
        timeout: Option<Duration>,
    ) -> Result<CommandOutput, SandboxError> {
        if command.contains('\0') {
            return Err(SandboxError::InvalidConfig(
                "command must not contain NUL bytes".to_string(),
            ));
        }

        let timeout = timeout.unwrap_or(self.config.default_timeout);
        let started = Instant::now();

        // Ensure `<workspace>/tmp` exists without following symlinks.
        ensure_safe_subdir(&self.workspace_dir, "tmp")?;
        if self.config.tier == SandboxTier::FullJail {
            ensure_safe_subdir(&self.workspace_dir, "artifacts")?;
        } else {
            materialize_tier2_ro_files(&self.workspace_dir, &self.ro_files)?;
        }

        let mut extra_ro_exec_dirs = Vec::new();
        if let Some(d) = &self.tier2_bin_dir {
            extra_ro_exec_dirs.push(d.clone());
        }
        let fhir_cli_bin = if self.config.tier == SandboxTier::LandlockSeccompOnly {
            self.tier2_cli_bin.clone()
        } else {
            self.config.fhir_cli_bin.clone()
        };

        let spec = InitSpec {
            tier: self.config.tier,
            root_mount_dir: self.root_dir.clone(),
            workspace_dir: self.workspace_dir.clone(),
            artifacts_dir: self.artifacts_dir.clone(),
            ro_files: self.ro_files.clone(),
            fhir_cli_bin,
            rpc_sock_path: self.config.rpc_sock_path.clone(),
            command: command.to_string(),
            limits: self.config.limits.clone(),
            require_landlock: self.config.require_landlock,
            require_seccomp: self.config.require_seccomp,
            extra_ro_exec_dirs,
        };
        let spec_bytes =
            serde_json::to_vec(&spec).map_err(|e| SandboxError::Serialization(e.to_string()))?;

        // Create O_CLOEXEC pipes for spec transfer and setup-failure reporting.
        let (spec_r, spec_w) = create_cloexec_pipe()?;
        let (err_r, err_w) = create_cloexec_pipe()?;

        let mut cmd = Command::new(&self.init_bin);
        cmd.arg(spec_r.to_string())
            .arg(err_w.to_string())
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        unsafe {
            cmd.pre_exec(move || {
                clear_cloexec(spec_r)?;
                clear_cloexec(err_w)?;
                Ok(())
            });
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                unsafe {
                    libc::close(spec_r);
                    libc::close(spec_w);
                    libc::close(err_r);
                    libc::close(err_w);
                }
                return Err(SandboxError::Io(e));
            }
        };

        // Close child-side pipe ends in parent immediately.
        unsafe {
            libc::close(spec_r);
            libc::close(err_w);
        }

        // Write InitSpec JSON to spec_w (on a helper thread if large to avoid pipe deadlock).
        let spec_writer = thread::spawn(move || {
            let mut f = unsafe { File::from_raw_fd(spec_w) };
            let _ = f.write_all(&spec_bytes);
            let _ = f.flush();
        });

        // Drain stdout, stderr, and err_r concurrently with strict host RAM capture bounds.
        let cap = self.config.max_capture_bytes;
        let stdout_pipe = child.stdout.take().expect("stdout piped");
        let stderr_pipe = child.stderr.take().expect("stderr piped");

        let stdout_handle = thread::spawn(move || read_bounded(stdout_pipe, cap));
        let stderr_handle = thread::spawn(move || read_bounded(stderr_pipe, cap));
        let err_handle = thread::spawn(move || {
            let f = unsafe { File::from_raw_fd(err_r) };
            let mut buf = Vec::new();
            let _ = f.take(65_536).read_to_end(&mut buf);
            buf
        });

        // Watchdog loop: enforce wall-clock timeout and workspace disk/inode quota.
        let mut timed_out = false;
        let mut disk_quota_exceeded = false;
        let mut last_quota_check = Instant::now();
        let final_status;

        loop {
            match child.try_wait() {
                Ok(Some(st)) => {
                    final_status = Some(st);
                    break;
                }
                Ok(None) => {}
                Err(e) => {
                    terminate_child(&mut child, self.config.tier);
                    let _ = spec_writer.join();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    let _ = err_handle.join();
                    return Err(SandboxError::Io(e));
                }
            }

            let elapsed = started.elapsed();
            if elapsed >= timeout {
                timed_out = true;
                terminate_child(&mut child, self.config.tier);
                final_status = child.wait().ok();
                break;
            }

            if last_quota_check.elapsed() >= Duration::from_millis(12) {
                last_quota_check = Instant::now();
                let usage = self.workspace_usage();
                if usage.bytes > self.config.limits.max_workspace_bytes
                    || usage.inodes > self.config.limits.max_workspace_inodes
                {
                    disk_quota_exceeded = true;
                    terminate_child(&mut child, self.config.tier);
                    final_status = child.wait().ok();
                    break;
                }
            }

            // Adaptive poll sleep: ultra-low latency for fast commands (<20ms), low CPU for slow ones.
            if elapsed < Duration::from_millis(20) {
                thread::sleep(Duration::from_micros(250));
            } else if elapsed < Duration::from_millis(150) {
                thread::sleep(Duration::from_millis(2));
            } else {
                thread::sleep(Duration::from_millis(8));
            }
        }

        let _ = spec_writer.join();
        let (stdout_bytes, stdout_total) = stdout_handle.join().unwrap_or_default();
        let (stderr_bytes, stderr_total) = stderr_handle.join().unwrap_or_default();
        let err_bytes = err_handle.join().unwrap_or_default();

        // Check fail-closed setup error pipe BEFORE interpreting command output!
        if !err_bytes.is_empty() {
            if let Ok(failure) = serde_json::from_slice::<SetupFailure>(&err_bytes) {
                return Err(SandboxError::from_setup_failure(failure));
            }
            let raw = String::from_utf8_lossy(&err_bytes).into_owned();
            return Err(SandboxError::SetupOther(raw));
        }

        // Post-exit workspace quota enforcement (catches burst writes faster than 12ms poll).
        let post_usage = self.workspace_usage();
        if post_usage.bytes > self.config.limits.max_workspace_bytes
            || post_usage.inodes > self.config.limits.max_workspace_inodes
        {
            disk_quota_exceeded = true;
        }
        if disk_quota_exceeded {
            // Reclaim excess bytes AND inodes in workspace without following symlinks.
            reclaim_workspace_to_quota(
                &self.workspace_dir,
                self.config.limits.max_workspace_bytes,
                self.config.limits.max_workspace_inodes,
            );
        }

        let exit_code = match final_status {
            Some(st) => {
                if let Some(c) = st.code() {
                    c
                } else {
                    use std::os::unix::process::ExitStatusExt;
                    128 + st.signal().unwrap_or(9)
                }
            }
            None => 137,
        };

        let raw_stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
        let raw_stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();

        let mut combined = raw_stdout.clone();
        if !raw_stderr.is_empty() {
            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push_str(&raw_stderr);
        }
        if disk_quota_exceeded {
            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push_str(&format!(
                "[sandbox: workspace disk/inode quota exceeded (limit {} bytes / {} inodes); process killed]",
                self.config.limits.max_workspace_bytes, self.config.limits.max_workspace_inodes
            ));
        }
        if timed_out {
            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push_str(&format!(
                "[sandbox: command timed out after {:.2}s; process tree killed]",
                timeout.as_secs_f64()
            ));
        }

        let total_output_bytes = stdout_total.saturating_add(stderr_total);

        // Layer 5: Deterministic 6,000-byte 70% head / 30% tail truncation + RO artifact spill.
        self.step_counter += 1;
        let step = self.step_counter;
        let needs_spill = combined.len() > self.config.truncation.max_bytes;

        let (artifact_path, host_artifact_path) = if needs_spill {
            let filename = format!("out_{step}.txt");
            match write_artifact_ro(&self.artifacts_dir, &filename, combined.as_bytes()) {
                Ok(host_path) => {
                    let visible = match self.config.tier {
                        SandboxTier::FullJail => format!("/workspace/artifacts/{filename}"),
                        SandboxTier::LandlockSeccompOnly => {
                            host_path.to_string_lossy().into_owned()
                        }
                    };
                    (Some(visible), Some(host_path))
                }
                Err(_) => (None, None),
            }
        } else {
            (None, None)
        };

        let trunc = truncate_head_tail(
            &combined,
            self.config.truncation,
            artifact_path.as_deref(),
        );

        Ok(CommandOutput {
            exit_code,
            timed_out,
            disk_quota_exceeded,
            truncated: trunc.truncated,
            output: trunc.text,
            raw_stdout,
            raw_stderr,
            total_output_bytes,
            artifact_path,
            host_artifact_path,
            elapsed: started.elapsed(),
        })
    }

    /// Host-side safe file reader confined strictly to `/workspace` and `/workspace/artifacts`.
    /// Rejects `..`, symlinks escaping episode roots, directories, and special files.
    pub fn read_workspace_file(&self, rel_path: &str) -> Result<Vec<u8>, SandboxError> {
        if rel_path.is_empty() || rel_path.contains('\0') {
            return Err(SandboxError::InvalidConfig("empty or NUL path".to_string()));
        }
        let cleaned = rel_path
            .strip_prefix("/workspace/")
            .or_else(|| rel_path.strip_prefix("./"))
            .unwrap_or(rel_path);
        if cleaned.starts_with('/') {
            return Err(SandboxError::InvalidConfig(format!(
                "path outside /workspace: {rel_path}"
            )));
        }

        let rel = Path::new(cleaned);
        for comp in rel.components() {
            if matches!(comp, Component::ParentDir | Component::RootDir | Component::Prefix(_)) {
                return Err(SandboxError::InvalidConfig(format!(
                    "path traversal rejected: {rel_path}"
                )));
            }
        }

        // Route `artifacts/<name>` directly to host-owned `self.artifacts_dir`, and check
        // host-owned `self.ro_files` so Tier-2 symlinks to `ro_docs/doc_N` are readable too.
        if let Some((host_ro, _)) = self.ro_files.iter().find(|(_, r)| Path::new(r) == rel) {
            let meta = fs::metadata(host_ro)?;
            if !meta.is_file() {
                return Err(SandboxError::InvalidConfig(format!(
                    "not a regular file: {rel_path}"
                )));
            }
            return Ok(fs::read(host_ro)?);
        }

        let (base_root, candidate) = if let Ok(art_rel) = rel.strip_prefix("artifacts") {
            (&self.artifacts_dir, self.artifacts_dir.join(art_rel))
        } else {
            (&self.workspace_dir, self.workspace_dir.join(rel))
        };

        let canon_root = fs::canonicalize(base_root)?;
        let canon_target = fs::canonicalize(&candidate)?;
        if !canon_target.starts_with(&canon_root) {
            return Err(SandboxError::InvalidConfig(format!(
                "symlink escape blocked for path: {rel_path}"
            )));
        }
        let meta = fs::metadata(&canon_target)?;
        if !meta.is_file() {
            return Err(SandboxError::InvalidConfig(format!(
                "not a regular file: {rel_path}"
            )));
        }
        Ok(fs::read(&canon_target)?)
    }
}

impl Drop for EpisodeSandbox {
    fn drop(&mut self) {
        // Restore write bit on host-owned RO directories/files so remove_dir_all succeeds cleanly.
        make_tree_writable(&self.ep_dir);
        let _ = fs::remove_dir_all(&self.ep_dir);
    }
}

fn make_tree_writable(root: &Path) {
    if let Ok(meta) = fs::symlink_metadata(root) {
        if meta.file_type().is_symlink() {
            return;
        }
        if meta.is_dir() {
            // Only directories need owner write/exec bits for `remove_dir_all`;
            // never mutate regular file permissions (avoids touching any shared inodes).
            let _ = fs::set_permissions(root, fs::Permissions::from_mode(0o700));
            if let Ok(rd) = fs::read_dir(root) {
                for entry in rd.flatten() {
                    make_tree_writable(&entry.path());
                }
            }
        }
    }
}

fn terminate_child(child: &mut Child, tier: SandboxTier) {
    let pid = child.id() as libc::pid_t;
    if pid <= 0 {
        return;
    }
    match tier {
        SandboxTier::FullJail => {
            // Send SIGTERM first so outer fhir-sandbox-init SIGKILLs PID 1 and waits for
            // kernel zap_pid_ns_processes() to reap every descendant synchronously.
            unsafe {
                libc::kill(pid, libc::SIGTERM);
            }
            let deadline = Instant::now() + Duration::from_millis(150);
            while Instant::now() < deadline {
                if let Ok(Some(_)) = child.try_wait() {
                    return;
                }
                thread::sleep(Duration::from_millis(2));
            }
            // Escalate to SIGKILL (triggers PR_SET_PDEATHSIG(SIGKILL) on PID 1).
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
        }
        SandboxTier::LandlockSeccompOnly => {
            // Child called setpgid(0, 0), so signal the entire process group.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
                libc::kill(pid, libc::SIGKILL);
            }
        }
    }
}

fn ensure_safe_subdir(parent: &Path, name: &str) -> Result<(), SandboxError> {
    let p = parent.join(name);
    match fs::symlink_metadata(&p) {
        Ok(meta) if meta.file_type().is_symlink() => {
            fs::remove_file(&p)?;
            fs::create_dir(&p)?;
        }
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => {
            fs::remove_file(&p)?;
            fs::create_dir(&p)?;
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::create_dir(&p)?;
        }
        Err(e) => return Err(SandboxError::Io(e)),
    }
    Ok(())
}

fn materialize_tier2_ro_files(
    workspace_dir: &Path,
    ro_files: &[(PathBuf, String)],
) -> Result<(), SandboxError> {
    for (host_file, rel_dst) in ro_files {
        let rel = Path::new(rel_dst);
        let mut cur = workspace_dir.to_path_buf();
        if let Some(rel_parent) = rel.parent() {
            for comp in rel_parent.components() {
                match comp {
                    Component::CurDir => continue,
                    Component::Normal(seg) => {
                        let seg_str = seg.to_string_lossy();
                        ensure_safe_subdir(&cur, &seg_str)?;
                        cur.push(seg);
                    }
                    _ => {
                        return Err(SandboxError::InvalidConfig(format!(
                            "invalid ro_doc relative path: {rel_dst}"
                        )));
                    }
                }
            }
        }
        let dst = workspace_dir.join(rel);
        let needs_link = match fs::symlink_metadata(&dst) {
            Ok(meta) if meta.file_type().is_symlink() => {
                fs::read_link(&dst).ok().as_deref() != Some(host_file.as_path())
            }
            Ok(meta) if meta.is_dir() => {
                fs::remove_dir_all(&dst)?;
                true
            }
            Ok(_) => {
                fs::remove_file(&dst)?;
                true
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => true,
            Err(e) => return Err(SandboxError::Io(e)),
        };
        if needs_link {
            let _ = fs::remove_file(&dst);
            symlink(host_file, &dst)?;
        }
    }
    Ok(())
}

fn open_dir_restoring_perms(dir: &Path) -> Option<fs::ReadDir> {
    match fs::read_dir(dir) {
        Ok(rd) => Some(rd),
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            // Defeat `chmod 000` quota-evasion: verify `dir` is a real directory (not a symlink),
            // restore owner rwx (`0o700`), and retry.
            let meta = fs::symlink_metadata(dir).ok()?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return None;
            }
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
            fs::read_dir(dir).ok()
        }
        Err(_) => None,
    }
}

fn measure_dir_no_follow(dir: &Path) -> WorkspaceUsage {
    let mut usage = WorkspaceUsage::default();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Some(rd) = open_dir_restoring_perms(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            usage.inodes = usage.inodes.saturating_add(1);
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                usage.bytes = usage.bytes.saturating_add(meta.len());
            }
        }
    }
    usage
}

fn reclaim_workspace_to_quota(workspace_dir: &Path, max_bytes: u64, max_inodes: u64) {
    // Walk entire workspace restoring owner rwx on chmod-000 subdirs (never following symlinks!).
    let mut files: Vec<(u64, PathBuf)> = Vec::new();
    let mut symlinks: Vec<PathBuf> = Vec::new();
    let mut subdirs: Vec<(usize, PathBuf)> = Vec::new();
    let mut stack: Vec<(usize, PathBuf)> = vec![(0, workspace_dir.to_path_buf())];
    let mut total_bytes: u64 = 0;
    let mut total_inodes: u64 = 0;

    let reserved_tmp = workspace_dir.join("tmp");
    let reserved_artifacts = workspace_dir.join("artifacts");

    while let Some((depth, cur)) = stack.pop() {
        let Some(rd) = open_dir_restoring_perms(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            total_inodes = total_inodes.saturating_add(1);
            if meta.file_type().is_symlink() {
                symlinks.push(path);
            } else if meta.is_dir() {
                if path != reserved_tmp && path != reserved_artifacts {
                    subdirs.push((depth + 1, path.clone()));
                }
                stack.push((depth + 1, path));
            } else if meta.is_file() {
                let len = meta.len();
                total_bytes = total_bytes.saturating_add(len);
                files.push((len, path));
            } else {
                // FIFO or other special node created inside workspace.
                symlinks.push(path);
            }
        }
    }

    if total_bytes <= max_bytes && total_inodes <= max_inodes {
        return;
    }

    // 1. Delete regular files largest-first until BOTH byte and inode budgets are satisfied.
    files.sort_by(|a, b| b.0.cmp(&a.0));
    for (len, path) in files {
        if total_bytes <= max_bytes && total_inodes <= max_inodes {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
            total_inodes = total_inodes.saturating_sub(1);
        }
    }

    // 2. If still over inode cap, remove symlinks / special entries.
    if total_inodes > max_inodes {
        for path in symlinks {
            if total_inodes <= max_inodes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total_inodes = total_inodes.saturating_sub(1);
            }
        }
    }

    // 3. If still over inode cap, prune deepest non-reserved directories bottom-up.
    if total_inodes > max_inodes {
        subdirs.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, dir_path) in subdirs {
            if total_inodes <= max_inodes {
                break;
            }
            let _ = fs::set_permissions(&dir_path, fs::Permissions::from_mode(0o700));
            if fs::remove_dir(&dir_path).is_ok() {
                total_inodes = total_inodes.saturating_sub(1);
            }
        }
    }
}

fn read_bounded<R: Read>(mut reader: R, cap: usize) -> (Vec<u8>, usize) {
    let mut captured = Vec::new();
    let mut total: usize = 0;
    let mut chunk = [0u8; 8192];

    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n);
                if captured.len() < cap {
                    let take = (cap - captured.len()).min(n);
                    captured.extend_from_slice(&chunk[..take]);
                }
                // Stop reading if child floods > 32 MiB of stdout/stderr (prevents infinite drain).
                if total >= 32 * 1024 * 1024 {
                    break;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    (captured, total)
}

fn create_cloexec_pipe() -> Result<(i32, i32), SandboxError> {
    let mut fds = [0 as libc::c_int; 2];
    #[cfg(target_os = "linux")]
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    #[cfg(not(target_os = "linux"))]
    let rc = unsafe {
        let r = libc::pipe(fds.as_mut_ptr());
        if r == 0 {
            libc::fcntl(fds[0], libc::F_SETFD, libc::FD_CLOEXEC);
            libc::fcntl(fds[1], libc::F_SETFD, libc::FD_CLOEXEC);
        }
        r
    };
    if rc != 0 {
        return Err(SandboxError::Io(io::Error::last_os_error()));
    }
    Ok((fds[0], fds[1]))
}

fn clear_cloexec(fd: i32) -> io::Result<()> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn resolve_init_bin(explicit: Option<&Path>) -> Result<PathBuf, SandboxError> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(SandboxError::HelperNotFound(format!(
            "configured init_bin does not exist: {}",
            p.display()
        )));
    }

    if let Some(p) = env::var_os("FHIR_SANDBOX_INIT_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
    }

    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let direct = dir.join("fhir-sandbox-init");
            if direct.is_file() {
                return Ok(direct);
            }
            if let Some(parent) = dir.parent() {
                let up = parent.join("fhir-sandbox-init");
                if up.is_file() {
                    return Ok(up);
                }
            }
        }
    }

    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join("fhir-sandbox-init");
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }

    Err(SandboxError::HelperNotFound(
        "could not locate 'fhir-sandbox-init' (set SandboxConfig::init_bin or FHIR_SANDBOX_INIT_BIN)"
            .to_string(),
    ))
}
