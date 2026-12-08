use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SetupFailureKind {
    UserNamespaceUnavailable,
    LandlockUnavailable,
    MountFailed,
    PivotRootFailed,
    CapabilityDropFailed,
    SeccompFailed,
    RlimitFailed,
    ExecFailed,
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupFailure {
    pub kind: SetupFailureKind,
    pub message: String,
}

#[derive(Debug)]
pub enum SandboxError {
    UserNamespaceUnavailable(String),
    LandlockUnavailable(String),
    MountFailed(String),
    PivotRootFailed(String),
    CapabilityDropFailed(String),
    SeccompFailed(String),
    RlimitFailed(String),
    ExecFailed(String),
    HelperNotFound(String),
    InvalidConfig(String),
    Io(std::io::Error),
    Serialization(String),
    SetupOther(String),
}

impl SandboxError {
    pub fn from_setup_failure(f: SetupFailure) -> Self {
        match f.kind {
            SetupFailureKind::UserNamespaceUnavailable => Self::UserNamespaceUnavailable(f.message),
            SetupFailureKind::LandlockUnavailable => Self::LandlockUnavailable(f.message),
            SetupFailureKind::MountFailed => Self::MountFailed(f.message),
            SetupFailureKind::PivotRootFailed => Self::PivotRootFailed(f.message),
            SetupFailureKind::CapabilityDropFailed => Self::CapabilityDropFailed(f.message),
            SetupFailureKind::SeccompFailed => Self::SeccompFailed(f.message),
            SetupFailureKind::RlimitFailed => Self::RlimitFailed(f.message),
            SetupFailureKind::ExecFailed => Self::ExecFailed(f.message),
            SetupFailureKind::Other => Self::SetupOther(f.message),
        }
    }
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UserNamespaceUnavailable(m) => {
                write!(f, "user namespace unavailable (fail-closed): {m}")
            }
            Self::LandlockUnavailable(m) => write!(f, "Landlock unavailable (fail-closed): {m}"),
            Self::MountFailed(m) => write!(f, "sandbox mount setup failed: {m}"),
            Self::PivotRootFailed(m) => write!(f, "sandbox pivot_root failed: {m}"),
            Self::CapabilityDropFailed(m) => write!(f, "capability drop failed: {m}"),
            Self::SeccompFailed(m) => write!(f, "seccomp-bpf install failed: {m}"),
            Self::RlimitFailed(m) => write!(f, "setrlimit failed: {m}"),
            Self::ExecFailed(m) => write!(f, "sandbox execve failed: {m}"),
            Self::HelperNotFound(m) => write!(f, "fhir-sandbox-init helper not found: {m}"),
            Self::InvalidConfig(m) => write!(f, "invalid sandbox config: {m}"),
            Self::Io(e) => write!(f, "sandbox I/O error: {e}"),
            Self::Serialization(m) => write!(f, "sandbox serialization error: {m}"),
            Self::SetupOther(m) => write!(f, "sandbox setup failed: {m}"),
        }
    }
}

impl std::error::Error for SandboxError {}

impl From<std::io::Error> for SandboxError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
