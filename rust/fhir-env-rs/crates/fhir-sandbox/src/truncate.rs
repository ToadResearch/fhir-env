use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Default Layer-5 output cap: 6,000 bytes, 70% head / 30% tail.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 6_000;
pub const DEFAULT_HEAD_PERCENT: usize = 70;

#[derive(Debug, Clone, Copy)]
pub struct TruncationConfig {
    pub max_bytes: usize,
    pub head_percent: usize,
}

impl Default for TruncationConfig {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            head_percent: DEFAULT_HEAD_PERCENT,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TruncatedOutput {
    pub text: String,
    pub truncated: bool,
    pub total_bytes: usize,
    pub omitted_bytes: usize,
}

/// Floor byte index to the nearest UTF-8 character boundary <= `idx`.
fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Ceil byte index to the nearest UTF-8 character boundary >= `idx`.
fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Deterministic UTF-8-safe 70% head / 30% tail truncation strictly capped at `cfg.max_bytes`.
pub fn truncate_head_tail(
    raw: &str,
    cfg: TruncationConfig,
    artifact_visible_path: Option<&str>,
) -> TruncatedOutput {
    let total_bytes = raw.len();
    if total_bytes <= cfg.max_bytes {
        return TruncatedOutput {
            text: raw.to_string(),
            truncated: false,
            total_bytes,
            omitted_bytes: 0,
        };
    }

    let pct = cfg.head_percent.clamp(10, 90);
    // Estimate marker first using an upper-bound omitted count so final text <= cfg.max_bytes.
    let marker = build_marker(total_bytes, total_bytes, artifact_visible_path);
    if cfg.max_bytes <= marker.len() + 8 {
        let cut = floor_char_boundary(raw, cfg.max_bytes);
        return TruncatedOutput {
            text: raw[..cut].to_string(),
            truncated: true,
            total_bytes,
            omitted_bytes: total_bytes - cut,
        };
    }

    let content_budget = cfg.max_bytes - marker.len();
    let head_budget = (content_budget * pct) / 100;
    let tail_budget = content_budget - head_budget;

    let head_end = floor_char_boundary(raw, head_budget);
    let tail_start = ceil_char_boundary(raw, total_bytes.saturating_sub(tail_budget));
    let tail_start = tail_start.max(head_end);

    let omitted_bytes = tail_start.saturating_sub(head_end);
    let actual_marker = build_marker(omitted_bytes, total_bytes, artifact_visible_path);

    let mut out = String::with_capacity(head_end + actual_marker.len() + (total_bytes - tail_start));
    out.push_str(&raw[..head_end]);
    out.push_str(&actual_marker);
    out.push_str(&raw[tail_start..]);

    TruncatedOutput {
        text: out,
        truncated: true,
        total_bytes,
        omitted_bytes,
    }
}

fn build_marker(omitted: usize, total: usize, artifact_path: Option<&str>) -> String {
    match artifact_path {
        Some(path) => format!(
            "\n\n... [truncated {omitted} of {total} bytes; full output saved read-only at {path} — narrow with jq/grep/head/tail or FHIR filters] ...\n\n"
        ),
        None => format!(
            "\n\n... [truncated {omitted} of {total} bytes — narrow with jq/grep/head/tail or FHIR filters] ...\n\n"
        ),
    }
}

/// Write a spilled artifact file into the host-owned artifacts directory with `O_NOFOLLOW | O_EXCL`
/// and read-only permissions (`0o444`). Closes B-06 symlink-overwrite completely.
pub fn write_artifact_ro(
    artifacts_dir: &Path,
    filename: &str,
    content: &[u8],
) -> io::Result<PathBuf> {
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\0')
        || filename == "."
        || filename == ".."
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid artifact filename: {filename:?}"),
        ));
    }

    // Verify artifacts_dir itself is a real directory, never a symlink.
    let dir_meta = fs::symlink_metadata(artifacts_dir)?;
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "artifacts_dir must be a real directory, not a symlink",
        ));
    }

    let path = artifacts_dir.join(filename);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o444)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&path)?;

    file.write_all(content)?;
    file.flush()?;
    // Enforce 0o444 explicitly regardless of process umask.
    let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o444));

    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_truncation_under_budget() {
        let s = "hello world";
        let res = truncate_head_tail(s, TruncationConfig::default(), None);
        assert!(!res.truncated);
        assert_eq!(res.text, s);
        assert_eq!(res.omitted_bytes, 0);
    }

    #[test]
    fn exact_70_30_head_tail_cap_utf8_safe() {
        let mut s = String::new();
        for i in 0..500 {
            s.push_str(&format!("line-{i:04}-µg/dL-payload-0123456789\n"));
        }
        let res = truncate_head_tail(
            &s,
            TruncationConfig {
                max_bytes: 6000,
                head_percent: 70,
            },
            Some("/workspace/artifacts/out_1.txt"),
        );
        assert!(res.truncated);
        assert!(
            res.text.len() <= 6000,
            "truncated len {} exceeded 6000",
            res.text.len()
        );
        assert!(res.text.starts_with("line-0000-"));
        assert!(res.text.ends_with("line-0499-µg/dL-payload-0123456789\n"));
        assert!(res.text.contains("/workspace/artifacts/out_1.txt"));
        assert!(res.omitted_bytes > 0);
    }

    #[test]
    fn artifact_writer_refuses_symlink_overwrite() {
        let base = std::env::var("SLURM_TMPDIR").unwrap_or_else(|_| "/tmp".to_string());
        let dir = PathBuf::from(format!("{base}/fhir-art-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let victim = dir.join("victim.txt");
        fs::write(&victim, b"untouched").unwrap();
        let link = dir.join("out_1.txt");
        std::os::unix::fs::symlink(&victim, &link).unwrap();

        let err = write_artifact_ro(&dir, "out_1.txt", b"OVERWRITTEN").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&victim).unwrap(), b"untouched");

        let _ = fs::remove_dir_all(&dir);
    }
}
