use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Explicit sandbox tier. NEVER silently degrades!
///
/// - `FullJail` (default): All 5 layers (CLONE_NEWUSER|NET|PID|NS|IPC|UTS + pivot_root +
///   PID-1 reaper + Landlock ABI v6 + Seccomp-BPF + cap drop + rlimits + RO artifacts).
///   Fails closed if unprivileged user namespaces or Landlock are unavailable.
/// - `LandlockSeccompOnly`: Explicit opt-in Tier-2 fallback for running inside an outer
///   Apptainer/container that blocks nested `CLONE_NEWUSER`. Still enforces Landlock ABI v6
///   (FS allowlist + TCP block + abstract Unix socket & signal scoping) + Seccomp-BPF +
///   capability drop + `PR_SET_NO_NEW_PRIVS` + rlimits + FD close + scrubbed env + RO artifacts.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SandboxTier {
    #[default]
    FullJail,
    LandlockSeccompOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceLimits {
    /// CPU time limit in seconds (`RLIMIT_CPU`). Default: 15s.
    pub cpu_seconds: u64,
    /// Virtual address space limit in bytes (`RLIMIT_AS`). Default: 1 GiB.
    pub memory_bytes: u64,
    /// Single-file size limit in bytes (`RLIMIT_FSIZE`). Default: 32 MiB.
    pub fsize_bytes: u64,
    /// Max open file descriptors (`RLIMIT_NOFILE`). Default: 256.
    pub nofile: u64,
    /// Max processes/threads (`RLIMIT_NPROC`). Default: 64.
    /// Applied as a process limit inside the user namespace (adjusted safely if needed).
    pub nproc: u64,
    /// Host-enforced total bytes cap across `/workspace`. Default: 64 MiB.
    pub max_workspace_bytes: u64,
    /// Host-enforced total inode/file count cap across `/workspace`. Default: 512.
    pub max_workspace_inodes: u64,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            cpu_seconds: 15,
            memory_bytes: 1024 * 1024 * 1024, // 1 GiB
            fsize_bytes: 32 * 1024 * 1024,    // 32 MiB
            nofile: 256,
            nproc: 64,
            max_workspace_bytes: 64 * 1024 * 1024, // 64 MiB
            max_workspace_inodes: 512,
        }
    }
}

/// Internal specification serialized from `EpisodeSandbox` to `fhir-sandbox-init` over pipe FD.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitSpec {
    pub tier: SandboxTier,
    pub root_mount_dir: PathBuf,
    pub workspace_dir: PathBuf,
    pub artifacts_dir: PathBuf,
    pub ro_files: Vec<(PathBuf, String)>,
    pub fhir_cli_bin: Option<PathBuf>,
    pub rpc_sock_path: Option<PathBuf>,
    pub command: String,
    pub limits: ResourceLimits,
    pub require_landlock: bool,
    pub require_seccomp: bool,
    /// Optional extra RO+exec directories for Tier-2 (e.g., if `fhir` binary is in a custom build dir).
    pub extra_ro_exec_dirs: Vec<PathBuf>,
}
