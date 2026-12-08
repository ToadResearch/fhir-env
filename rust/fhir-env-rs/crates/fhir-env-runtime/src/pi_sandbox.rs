//! Tier-2 Pi-style sandboxed bash harness (`PiBashSession` & `PiSandboxRuntime`) integrating
//! `Episode`, `/run/fhir/rpc.sock`, and `fhir-sandbox`'s 5-layer fail-closed jail.

use crate::episode::{
    clamp_char_boundary, truncate_head_tail_70_30, Episode, EpisodeAction, EpisodeConfig,
    HarnessConfig, SandboxTierConfig, StepOutput,
};
use fhir_core::ChartIndex;
use fhir_grader::{GradeReport, TaskSpec};
use fhir_sandbox::{
    EpisodeSandbox, ResourceLimits, RpcRequest, RpcResponse, SandboxConfig, SandboxTier,
    TruncationConfig, UdsRpcServer,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

static RPC_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

const PI_README: &str = "\
# fhir CLI (Read-Only FHIR R4 Search Client)

Your ONLY access to the patient chart is the `fhir` command-line client (already on PATH):
- `fhir metadata` — inspect server CapabilityStatement (profiles vary across EHR vendors)
- `fhir GET 'Observation?patient=<id>&category=laboratory&_count=50'` — search/read FHIR R4
- `fhir decode-note DocumentReference/<id> --text` — decode a clinical note attachment
- Pipe output into `jq`, `grep`, `awk`, or `python3` for filtering and aggregation.

Rules:
- Read-only: POST/PUT/DELETE/PATCH are rejected.
- Exposure parity: a record counts as read ONLY for fields whose values appear in printed output you saw (output sent to /dev/null or truncated away is not exposed until printed/read).
- Spilled large outputs are saved read-only under `/workspace/artifacts/out_<step>.txt`.
";

#[derive(Clone, Debug)]
pub struct PiBashConfig {
    pub episode: EpisodeConfig,
    pub tier: SandboxTier,
    pub init_bin: Option<PathBuf>,
    pub fhir_cli_bin: Option<PathBuf>,
    pub scratch_root: Option<PathBuf>,
    pub limits: ResourceLimits,
    pub default_cmd_timeout_secs: f64,
}

impl Default for PiBashConfig {
    fn default() -> Self {
        Self {
            episode: EpisodeConfig::default(),
            tier: SandboxTier::FullJail,
            init_bin: None,
            fhir_cli_bin: None,
            scratch_root: None,
            limits: ResourceLimits::default(),
            default_cmd_timeout_secs: 15.0,
        }
    }
}

pub fn sandbox_tier_from_config(tier: SandboxTierConfig) -> SandboxTier {
    match tier {
        SandboxTierConfig::FullJail => SandboxTier::FullJail,
        SandboxTierConfig::LandlockSeccomp => SandboxTier::LandlockSeccompOnly,
    }
}

fn find_bin_in_dir(dir: &Path, name: &str) -> Option<PathBuf> {
    let cand = dir.join(name);
    if cand.is_file() {
        return Some(cand);
    }
    if let Some(parent) = dir.parent() {
        let up = parent.join(name);
        if up.is_file() {
            return Some(up);
        }
    }
    None
}

fn resolve_named_bin(
    explicit: Option<&Path>,
    env_keys: &[&str],
    sibling_hint: Option<&Path>,
    bin_name: &str,
) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!(
            "configured {bin_name} binary does not exist: {}",
            p.display()
        ));
    }
    for key in env_keys {
        if let Some(val) = std::env::var_os(key).filter(|s| !s.is_empty()) {
            let pb = PathBuf::from(val);
            if pb.is_file() {
                return Ok(pb);
            }
        }
    }
    if let Some(hint) = sibling_hint {
        if let Some(dir) = hint.parent() {
            if let Some(found) = find_bin_in_dir(dir, bin_name) {
                return Ok(found);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if let Some(found) = find_bin_in_dir(dir, bin_name) {
                return Ok(found);
            }
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(bin_name);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    Err(format!(
        "could not locate '{bin_name}' binary (pass explicit path or set {})",
        env_keys.join(" / ")
    ))
}

/// Host-side runtime backing one live Pi-Style bash-cli v2 episode:
/// per-episode UDS RPC server (`/run/fhir/rpc.sock`) + 5-layer `EpisodeSandbox`
/// with automatic RAII `Drop` cleanup of both `$SLURM_TMPDIR/fhir-ep-*` and `fhir-rpc-*`.
pub struct PiSandboxRuntime {
    rpc: Option<UdsRpcServer>,
    sandbox: EpisodeSandbox,
    sock_dir: PathBuf,
}

impl PiSandboxRuntime {
    pub fn start_from_harness(
        episode_id: &str,
        episode: Arc<Mutex<Episode>>,
        harness: &HarnessConfig,
        output_byte_cap: usize,
    ) -> Result<Self, String> {
        let init_explicit = harness.sandbox_init_bin.as_deref().map(Path::new);
        let fhir_explicit = harness.fhir_bin.as_deref().map(Path::new);

        let init_bin = resolve_named_bin(
            init_explicit,
            &["FHIR_SANDBOX_INIT_BIN"],
            fhir_explicit,
            "fhir-sandbox-init",
        )?;
        let fhir_cli_bin = resolve_named_bin(
            fhir_explicit,
            &["FHIR_CLI_BIN", "FHIR_BIN"],
            Some(init_bin.as_path()),
            "fhir",
        )?;

        Self::start_inner(
            episode_id,
            episode,
            sandbox_tier_from_config(harness.sandbox_tier),
            Some(init_bin),
            Some(fhir_cli_bin),
            harness.scratch_root.as_deref().map(PathBuf::from),
            ResourceLimits::default(),
            15.0,
            output_byte_cap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_inner(
        episode_id: &str,
        ep_arc: Arc<Mutex<Episode>>,
        tier: SandboxTier,
        init_bin: Option<PathBuf>,
        fhir_cli_bin: Option<PathBuf>,
        scratch_root: Option<PathBuf>,
        limits: ResourceLimits,
        default_cmd_timeout_secs: f64,
        output_byte_cap: usize,
    ) -> Result<Self, String> {
        let scratch_base = scratch_root
            .clone()
            .or_else(|| {
                std::env::var_os("SLURM_TMPDIR")
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            })
            .unwrap_or_else(|| PathBuf::from("/tmp"));
        let seq = RPC_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let sock_dir = compute_rpc_sock_dir(&scratch_base, episode_id, std::process::id(), seq);
        let sock_path = sock_dir.join("rpc.sock");

        let ep_handler = Arc::clone(&ep_arc);
        let rpc = UdsRpcServer::start(sock_path.clone(), move |req| match req {
            RpcRequest::Ping => RpcResponse::ok_json(200, json!({"pong": true})),
            RpcRequest::Request { method, path } => match ep_handler.lock() {
                Ok(mut ep) => {
                    let fr = ep.raw_rpc_fhir(&method, &path);
                    RpcResponse {
                        ok: fr.status < 300,
                        status: fr.status,
                        headers: fr.headers,
                        body: fr.body,
                    }
                }
                Err(_) => RpcResponse::err_outcome(500, "exception", "Episode lock poisoned"),
            },
            RpcRequest::DecodeNote {
                doc_ref,
                offset,
                limit,
            } => match ep_handler.lock() {
                Ok(mut ep) => {
                    let fr = ep.raw_rpc_decode_note(&doc_ref, offset, limit);
                    RpcResponse {
                        ok: fr.status < 300,
                        status: fr.status,
                        headers: fr.headers,
                        body: fr.body,
                    }
                }
                Err(_) => RpcResponse::err_outcome(500, "exception", "Episode lock poisoned"),
            },
        })
        .map_err(|e| format!("Failed starting UDS RPC server {}: {e}", sock_path.display()))?;

        let mut sb_cfg = SandboxConfig {
            tier,
            scratch_root,
            init_bin,
            fhir_cli_bin,
            rpc_sock_path: Some(sock_path),
            limits,
            default_timeout: Duration::from_secs_f64(default_cmd_timeout_secs.max(1.0)),
            truncation: TruncationConfig {
                max_bytes: output_byte_cap,
                head_percent: 70,
            },
            ..SandboxConfig::default()
        };
        sb_cfg
            .ro_docs
            .push(("README.md".to_string(), PI_README.as_bytes().to_vec()));

        let sandbox =
            EpisodeSandbox::new(sb_cfg).map_err(|e| format!("Sandbox init failed: {e}"))?;

        Ok(Self {
            rpc: Some(rpc),
            sandbox,
            sock_dir,
        })
    }

    /// Execute one bash command inside the 5-layer fail-closed jail with strict post-truncation
    /// Exposure Parity, soft turn warning, and turn-cap sentinel enforcement.
    pub fn run_bash(
        &mut self,
        ep_arc: &Arc<Mutex<Episode>>,
        command: &str,
        timeout_secs: Option<f64>,
    ) -> Result<StepOutput, String> {
        let (turn, max_turns, max_calls) = {
            let mut ep = ep_arc.lock().map_err(|_| "Episode lock poisoned")?;
            if ep.done {
                return Ok(already_done_output(&ep));
            }
            ep.turn += 1;
            ep.session.current_round = ep.turn;
            if let Some(budget) = ep.config.context_token_budget {
                if ep.total_context_tokens() > budget {
                    ep.done = true;
                    ep.turn_cap_sentinel = true;
                    return Ok(ep.sentinel_output(
                        "Context token budget exceeded; episode ended with sentinel 0.0.",
                    ));
                }
            }
            if ep.turn > ep.config.max_turns {
                ep.done = true;
                ep.turn_cap_sentinel = true;
                return Ok(ep.sentinel_output(
                    "Hard turn cap reached without final submission; episode ended with sentinel 0.0.",
                ));
            }
            (ep.turn, ep.config.max_turns, ep.config.max_calls)
        };

        let timeout = timeout_secs.map(|s| Duration::from_secs_f64(s.clamp(0.5, 60.0)));
        let cmd_out = self
            .sandbox
            .run_bash(command, timeout)
            .map_err(|e| format!("Sandbox execution error: {e}"))?;

        let soft_warning = compute_soft_warning(turn, max_turns);

        let mut ep = ep_arc.lock().map_err(|_| "Episode lock poisoned")?;
        if is_agent_bash_failure(cmd_out.exit_code, &cmd_out.raw_stderr, cmd_out.timed_out) {
            ep.failed_tool_calls += 1;
        }
        // Strict Exposure Parity: expose ONLY what survived Layer-5 6KB truncation into model context!
        let exposed_delta =
            ep.expose_harness_text_with_filter(&cmd_out.output, Some(command), "bash");
        let calls_used = ep.session.call_count;
        let mut tool_output = cmd_out.output;
        if cmd_out.exit_code != 0 {
            tool_output.push_str(&format!("\n[exit_code={}]", cmd_out.exit_code));
        }
        tool_output.push_str(&ep.budget_footer(soft_warning.as_deref()));

        Ok(StepOutput {
            tool_output,
            status: if cmd_out.exit_code == 0 { 200 } else { 400 },
            done: false,
            turn,
            calls_used,
            calls_remaining: max_calls.saturating_sub(calls_used),
            soft_warning,
            turn_cap_sentinel: false,
            artifact_id: cmd_out.artifact_path,
            truncated: cmd_out.truncated,
            exposed_delta,
            submitted_final: None,
        })
    }

    /// Safely read bounded bytes from `/workspace` or `/workspace/artifacts` (blocks symlink
    /// escapes and paths outside `/workspace`), applying Exposure Parity, soft warning, and
    /// turn-cap sentinel enforcement.
    pub fn read_bytes(
        &mut self,
        ep_arc: &Arc<Mutex<Episode>>,
        rel_path: &str,
        offset: usize,
        limit: usize,
    ) -> Result<StepOutput, String> {
        let mut ep = ep_arc.lock().map_err(|_| "Episode lock poisoned")?;
        if ep.done {
            return Ok(already_done_output(&ep));
        }
        ep.turn += 1;
        ep.session.current_round = ep.turn;
        if let Some(budget) = ep.config.context_token_budget {
            if ep.total_context_tokens() > budget {
                ep.done = true;
                ep.turn_cap_sentinel = true;
                return Ok(ep.sentinel_output(
                    "Context token budget exceeded; episode ended with sentinel 0.0.",
                ));
            }
        }
        if ep.turn > ep.config.max_turns {
            ep.done = true;
            ep.turn_cap_sentinel = true;
            return Ok(ep.sentinel_output(
                "Hard turn cap reached without final submission; episode ended with sentinel 0.0.",
            ));
        }
        let turn = ep.turn;
        let max_turns = ep.config.max_turns;
        let max_calls = ep.config.max_calls;
        let soft_warning = compute_soft_warning(turn, max_turns);

        let cleaned = rel_path.trim();
        let bytes = if cleaned == "README.md"
            || cleaned == "./README.md"
            || cleaned == "/workspace/README.md"
        {
            PI_README.as_bytes().to_vec()
        } else {
            match self.sandbox.read_workspace_file(cleaned) {
                Ok(b) => b,
                Err(e) => {
                    ep.failed_tool_calls += 1;
                    let mut out = format!("read error: {e}");
                    out.push_str(&ep.budget_footer(soft_warning.as_deref()));
                    let calls_used = ep.session.call_count;
                    return Ok(StepOutput {
                        tool_output: out,
                        status: 400,
                        done: false,
                        turn,
                        calls_used,
                        calls_remaining: max_calls.saturating_sub(calls_used),
                        soft_warning,
                        turn_cap_sentinel: false,
                        artifact_id: None,
                        truncated: false,
                        exposed_delta: BTreeMap::new(),
                        submitted_final: None,
                    });
                }
            }
        };

        let text = String::from_utf8_lossy(&bytes);
        let cap = limit.clamp(1, ep.config.output_byte_cap.max(1));
        let start = clamp_char_boundary(&text, offset.min(text.len()));
        let mut end = clamp_char_boundary(&text, start.saturating_add(cap).min(text.len()));
        if end == start && start < text.len() {
            end = text[start..]
                .chars()
                .next()
                .map(|ch| start + ch.len_utf8())
                .unwrap_or(text.len());
        }
        let page = &text[start..end];

        let (mut preview, truncated) = if end >= text.len() {
            (page.to_string(), false)
        } else {
            (
                format!(
                    "{page}\n[TRUNCATED: showing bytes {start}..{end} of {} bytes; call read(path={cleaned:?}, offset={end}, limit={cap}) for more.]",
                    text.len(),
                ),
                true,
            )
        };

        let exposed_delta = ep.expose_harness_text(&preview, "read");
        preview.push_str(&ep.budget_footer(soft_warning.as_deref()));
        let calls_used = ep.session.call_count;

        Ok(StepOutput {
            tool_output: preview,
            status: 200,
            done: false,
            turn,
            calls_used,
            calls_remaining: max_calls.saturating_sub(calls_used),
            soft_warning,
            turn_cap_sentinel: false,
            artifact_id: None,
            truncated,
            exposed_delta,
            submitted_final: None,
        })
    }
}

impl Drop for PiSandboxRuntime {
    fn drop(&mut self) {
        // Stop UDS listener thread cleanly BEFORE removing socket directory.
        drop(self.rpc.take());
        let _ = std::fs::remove_dir_all(&self.sock_dir);
    }
}

fn compute_soft_warning(turn: usize, max_turns: usize) -> Option<String> {
    if turn + 2 >= max_turns {
        let left = max_turns.saturating_sub(turn);
        Some(format!(
            "SOFT WARNING: {left} tool turn(s) remaining. Submit your structured JSON answer now."
        ))
    } else {
        None
    }
}

fn already_done_output(ep: &Episode) -> StepOutput {
    StepOutput {
        tool_output: "Episode is already finished.".into(),
        status: 400,
        done: true,
        turn: ep.turn,
        calls_used: ep.session.call_count,
        calls_remaining: ep.config.max_calls.saturating_sub(ep.session.call_count),
        soft_warning: None,
        turn_cap_sentinel: ep.turn_cap_sentinel,
        artifact_id: None,
        truncated: false,
        exposed_delta: BTreeMap::new(),
        submitted_final: ep.submitted_final.clone(),
    }
}

/// Live Tier-2 Pi-style sandboxed bash episode backed by one shared `Arc<ChartIndex>`,
/// a host-side Unix socket RPC server (`/run/fhir/rpc.sock`), and a 5-layer fail-closed jail.
pub struct PiBashSession {
    episode: Arc<Mutex<Episode>>,
    runtime: PiSandboxRuntime,
}

impl PiBashSession {
    pub fn new(
        episode_id: String,
        task: TaskSpec,
        chart: Arc<ChartIndex>,
        cfg: PiBashConfig,
    ) -> Result<Self, String> {
        let output_byte_cap = cfg.episode.output_byte_cap;
        let ep = Episode::new(episode_id.clone(), task, chart, cfg.episode.clone(), vec![]);
        let ep_arc = Arc::new(Mutex::new(ep));
        let runtime = PiSandboxRuntime::start_inner(
            &episode_id,
            Arc::clone(&ep_arc),
            cfg.tier,
            cfg.init_bin,
            cfg.fhir_cli_bin,
            cfg.scratch_root,
            cfg.limits,
            cfg.default_cmd_timeout_secs,
            output_byte_cap,
        )?;
        Ok(Self {
            episode: ep_arc,
            runtime,
        })
    }

    /// Execute one bash command inside the 5-layer fail-closed jail and apply strict
    /// post-truncation Exposure Parity tracking!
    pub fn run_bash(
        &mut self,
        command: &str,
        timeout_secs: Option<f64>,
    ) -> Result<StepOutput, String> {
        self.runtime.run_bash(&self.episode, command, timeout_secs)
    }

    /// Byte-addressed read for `read(path, offset=0, limit=6000)` with Exposure Parity.
    pub fn read_bytes(
        &mut self,
        rel_path: &str,
        offset: usize,
        limit: usize,
    ) -> Result<StepOutput, String> {
        self.runtime
            .read_bytes(&self.episode, rel_path, offset, limit)
    }

    /// Safely read line-addressed content inside `/workspace` or `/workspace/artifacts`
    /// (blocks symlink escapes!) and update ExposureLedger for the returned lines.
    pub fn read_file(
        &mut self,
        rel_path: &str,
        offset_line: usize,
        limit_lines: usize,
    ) -> Result<StepOutput, String> {
        let bytes = self
            .runtime
            .sandbox
            .read_workspace_file(rel_path)
            .map_err(|e| format!("read error: {e}"))?;
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let start = offset_line.saturating_sub(1).min(lines.len());
        let lim = limit_lines.clamp(1, 2000);
        let end = (start + lim).min(lines.len());
        let joined = lines[start..end].join("\n");

        let mut ep = self.episode.lock().map_err(|_| "Episode lock poisoned")?;
        ep.turn += 1;
        let cap = ep.config.output_byte_cap;
        let (preview, truncated) = truncate_head_tail_70_30(&joined, cap);
        let exposed_delta = ep.expose_harness_text(&preview, "read");
        Ok(StepOutput {
            tool_output: preview,
            status: 200,
            done: false,
            turn: ep.turn,
            calls_used: ep.session.call_count,
            calls_remaining: ep.config.max_calls.saturating_sub(ep.session.call_count),
            soft_warning: None,
            turn_cap_sentinel: false,
            artifact_id: None,
            truncated: truncated || end < lines.len(),
            exposed_delta,
            submitted_final: None,
        })
    }

    pub fn submit_answer(&mut self, answer: Value, evidence: Vec<String>) -> Result<StepOutput, String> {
        let mut ep = self.episode.lock().map_err(|_| "Episode lock poisoned")?;
        Ok(ep.step(EpisodeAction::SubmitAnswer { answer, evidence }))
    }

    pub fn submit_answer_json(&mut self, answer_json: String) -> Result<StepOutput, String> {
        let mut ep = self.episode.lock().map_err(|_| "Episode lock poisoned")?;
        Ok(ep.step(EpisodeAction::SubmitAnswerJson { answer_json }))
    }

    pub fn grade(&self, final_text_override: Option<&str>) -> Result<GradeReport, String> {
        let ep = self.episode.lock().map_err(|_| "Episode lock poisoned")?;
        Ok(ep.grade(final_text_override))
    }
}

/// Classify whether a sandboxed `bash` execution represents an agent-caused tool failure.
/// Clean non-match exit code `1` with empty stderr (e.g., `grep`, `[ -f ... ]`) is NOT penalized.
pub(crate) fn is_agent_bash_failure(exit_code: i32, raw_stderr: &str, timed_out: bool) -> bool {
    timed_out || exit_code >= 2 || exit_code < 0 || (exit_code != 0 && !raw_stderr.trim().is_empty())
}

/// Compute a per-episode UDS socket directory guaranteeing `rpc.sock` stays strictly < 100 bytes
/// (well under Linux `UNIX_PATH_MAX = 108`), falling back to `/tmp/fr-...` on long `$SLURM_TMPDIR`.
pub fn compute_rpc_sock_dir(scratch_base: &Path, episode_id: &str, pid: u32, seq: u64) -> PathBuf {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in episode_id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let tag8 = (h ^ (h >> 32)) as u32;
    let candidate = scratch_base.join(format!("fhir-rpc-{pid}-{seq}-{tag8:08x}"));
    let sock_len = candidate.join("rpc.sock").as_os_str().len();
    if scratch_base.as_os_str().len() <= 60 && sock_len < 100 {
        candidate
    } else {
        PathBuf::from("/tmp").join(format!("fr-{pid}-{seq}-{tag8:08x}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpc_sock_path_stays_strictly_under_unix_path_max() {
        let long_base = PathBuf::from(
            "/var/scratch/researcher/fhir-env/tmp-very-long-scratch-tmpdir-1234567890",
        );
        let long_ep = "episode_with_a_very_long_uuid_0123456789abcdef_0123456789abcdef";
        let dir = compute_rpc_sock_dir(&long_base, long_ep, 4_194_304, 999_999);
        let sock = dir.join("rpc.sock");
        assert!(
            sock.as_os_str().len() < 100,
            "UDS socket path exceeded 100 bytes ({}): {}",
            sock.as_os_str().len(),
            sock.display()
        );
        assert!(
            dir.to_string_lossy().starts_with("/tmp/fr-"),
            "expected /tmp/fr-* fallback, got {}",
            dir.display()
        );

        let short_base = PathBuf::from("/tmp/sl");
        let dir_short = compute_rpc_sock_dir(&short_base, "ep_0001", 1234, 1);
        assert!(dir_short.starts_with(&short_base));
        assert!(dir_short.join("rpc.sock").as_os_str().len() < 100);
    }

    #[test]
    fn agent_bash_failure_classifier_ignores_clean_grep_exit_1() {
        assert!(!is_agent_bash_failure(0, "", false));
        assert!(!is_agent_bash_failure(0, "harmless stderr warning", false));
        assert!(!is_agent_bash_failure(1, "", false));
        assert!(!is_agent_bash_failure(1, "   \n\t  ", false));
        assert!(is_agent_bash_failure(1, "jq: parse error", false));
        assert!(is_agent_bash_failure(2, "", false));
        assert!(is_agent_bash_failure(127, "", false));
        assert!(is_agent_bash_failure(0, "", true));
        assert!(is_agent_bash_failure(124, "", true));
    }
}
