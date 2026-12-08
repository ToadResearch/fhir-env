use crate::episode::{
    Episode, EpisodeAction, EpisodeConfig, EpisodeSnapshot, HarnessConfig, HarnessMode,
    ResetOutput, StepOutput, ToolProvider,
};
#[cfg(target_os = "linux")]
use crate::pi_sandbox::PiSandboxRuntime;
use crate::pool::ChartPool;
use ahash::AHashMap;
use base64::Engine;
use fhir_core::{load_from_values, LoadOptions};
use fhir_grader::{GradeReport, TaskSpec};
use fhir_server::ServerProfileKind;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::Duration;

const MAX_UDS_RPC_REQ_BYTES: u64 = 16 * 1024 * 1024;
const MAX_HTTP_LINE_BYTES: u64 = 16 * 1024;
const MAX_HTTP_HEADERS: usize = 128;
const MAX_CONCURRENT_SERVER_CONNS: usize = 64;
const SERVER_IO_TIMEOUT: Duration = Duration::from_secs(30);

fn read_bounded_line<R: BufRead>(reader: &mut R, limit: u64, out: &mut Vec<u8>) -> Result<Option<bool>, std::io::Error> {
    out.clear();
    let n = reader.take(limit + 1).read_until(b'\n', out)?;
    if n == 0 {
        return Ok(None);
    }
    Ok(Some((n as u64) > limit))
}

/// Request payload for `SessionManager::reset`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResetRequest {
    pub task: TaskSpec,
    /// Optional explicit shard path override; otherwise resolved via `data_dir / task.shard`.
    #[serde(default)]
    pub chart_path: Option<String>,
    /// Optional inline chart resources (for unit tests or synthetic episodes without disk I/O).
    #[serde(default)]
    pub inline_resources: Option<Vec<Value>>,
    #[serde(default)]
    pub config: EpisodeConfig,
    /// Optional harness & sandbox configuration (`budget_fold_v3` vs `pi_bash_v2`).
    #[serde(default)]
    pub harness: HarnessConfig,
}

/// Parse an optional flat `config` JSON string containing both `EpisodeConfig` fields and optional
/// `HarnessConfig` fields (`harness_mode`, `sandbox_tier`, `fhir_bin`, `sandbox_init_bin`, `scratch_root`).
pub fn parse_reset_config_json(
    config_json: Option<&str>,
) -> Result<(EpisodeConfig, HarnessConfig), String> {
    match config_json {
        Some(s) if !s.trim().is_empty() => {
            let val: Value = serde_json::from_str(s)
                .map_err(|e| format!("Invalid config_json: {e}"))?;
            let config: EpisodeConfig = serde_json::from_value(val.clone())
                .map_err(|e| format!("Invalid EpisodeConfig in config_json: {e}"))?;
            let harness: HarnessConfig = serde_json::from_value(val)
                .map_err(|e| format!("Invalid HarnessConfig in config_json: {e}"))?;
            Ok((config, harness))
        }
        _ => Ok((EpisodeConfig::default(), HarnessConfig::default())),
    }
}

fn parse_reset_request_value(params: Value) -> Result<ResetRequest, String> {
    let config_val = params.get("config").cloned();
    let has_explicit_harness = params
        .get("harness")
        .is_some_and(|v| !v.is_null() && v.as_object().is_some_and(|m| !m.is_empty()));
    let mut req: ResetRequest =
        serde_json::from_value(params).map_err(|e| format!("Invalid reset params: {e}"))?;
    if !has_explicit_harness {
        if let Some(cv) = config_val {
            if let Ok(h) = serde_json::from_value::<HarnessConfig>(cv) {
                req.harness = h;
            }
        }
    }
    Ok(req)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepRequest {
    pub episode_id: String,
    pub action: EpisodeAction,
    #[serde(default)]
    pub prompt_tokens: Option<usize>,
    #[serde(default)]
    pub completion_tokens: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GradeRequest {
    pub episode_id: String,
    #[serde(default)]
    pub final_text: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeIdRequest {
    pub episode_id: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RestoreRequest {
    pub task: TaskSpec,
    #[serde(default)]
    pub chart_path: Option<String>,
    pub snapshot: EpisodeSnapshot,
}

struct ManagedSession {
    episode: Arc<Mutex<Episode>>,
    harness: HarnessConfig,
    #[cfg(target_os = "linux")]
    pi_runtime: Option<PiSandboxRuntime>,
}

/// Thread-safe, framework-agnostic `SessionManager` shared by PyO3, UDS JSON-RPC,
/// OpenEnv HTTP+WebSocket, and `/mcp` JSON-RPC 2.0!
pub struct SessionManager {
    pub pool: Arc<ChartPool>,
    pub data_dir: Option<PathBuf>,
    sessions: RwLock<AHashMap<String, Arc<Mutex<ManagedSession>>>>,
    extra_tools: RwLock<Vec<Arc<dyn ToolProvider>>>,
    next_id: AtomicU64,
}

impl SessionManager {
    pub fn new(cache_capacity: usize, data_dir: Option<PathBuf>) -> Self {
        Self {
            pool: Arc::new(ChartPool::new(cache_capacity)),
            data_dir,
            sessions: RwLock::new(AHashMap::new()),
            extra_tools: RwLock::new(Vec::new()),
            next_id: AtomicU64::new(1),
        }
    }

    pub fn register_tool(&self, provider: Arc<dyn ToolProvider>) {
        if let Ok(mut guard) = self.extra_tools.write() {
            guard.push(provider);
        }
    }

    pub fn active_sessions(&self) -> usize {
        self.sessions.read().map(|g| g.len()).unwrap_or(0)
    }

    fn resolve_chart(
        &self,
        task: &TaskSpec,
        chart_path: Option<&str>,
        inline_resources: Option<Vec<Value>>,
        profile: ServerProfileKind,
    ) -> Result<Arc<fhir_core::ChartIndex>, String> {
        let legacy = matches!(profile, ServerProfileKind::LegacyV06Compat);
        let opts = if legacy {
            LoadOptions::legacy_compat()
        } else {
            LoadOptions::default()
        };
        if let Some(inline) = inline_resources {
            return Ok(Arc::new(load_from_values(inline, &opts)));
        }
        let path: PathBuf = if let Some(cp) = chart_path {
            PathBuf::from(cp)
        } else if let Some(ref shard) = task.shard {
            let sp = Path::new(shard);
            if sp.is_absolute() {
                sp.to_path_buf()
            } else if let Some(ref base) = self.data_dir {
                base.join(sp)
            } else {
                sp.to_path_buf()
            }
        } else {
            return Err("Neither chart_path, inline_resources, nor task.shard provided".into());
        };
        self.pool.get_or_load(&path, &opts, legacy)
    }

    pub fn reset(&self, req: ResetRequest) -> Result<ResetOutput, String> {
        let chart = self.resolve_chart(
            &req.task,
            req.chart_path.as_deref(),
            req.inline_resources,
            req.config.profile,
        )?;
        let id_num = self.next_id.fetch_add(1, Ordering::Relaxed);
        let ep_id = format!("ep_{id_num:08x}");
        let tools = self
            .extra_tools
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let harness = req.harness;
        let ep = Episode::new(ep_id.clone(), req.task, chart, req.config, tools);
        let reset_out = ep.reset_output_for_harness(harness.harness_mode);
        let managed = ManagedSession {
            episode: Arc::new(Mutex::new(ep)),
            harness,
            #[cfg(target_os = "linux")]
            pi_runtime: None,
        };
        let mut map = self
            .sessions
            .write()
            .map_err(|_| "Session map lock poisoned")?;
        map.insert(ep_id, Arc::new(Mutex::new(managed)));
        Ok(reset_out)
    }

    pub fn step(&self, req: StepRequest) -> Result<StepOutput, String> {
        let sess_arc = self.get_session(&req.episode_id)?;
        #[allow(unused_mut)]
        let mut sess = sess_arc.lock().map_err(|_| "Session lock poisoned")?;
        if req.prompt_tokens.is_some() || req.completion_tokens.is_some() {
            let mut ep = sess
                .episode
                .lock()
                .map_err(|_| "Episode lock poisoned")?;
            ep.record_token_usage(
                req.prompt_tokens.unwrap_or(0),
                req.completion_tokens.unwrap_or(0),
            );
        }

        match sess.harness.harness_mode {
            HarnessMode::BudgetFoldV3 => {
                let mut ep = sess
                    .episode
                    .lock()
                    .map_err(|_| "Episode lock poisoned")?;
                Ok(ep.step(req.action))
            }
            HarnessMode::PiBashV2 => match req.action {
                EpisodeAction::SubmitAnswer { .. } | EpisodeAction::SubmitAnswerJson { .. } => {
                    let out = {
                        let mut ep = sess
                            .episode
                            .lock()
                            .map_err(|_| "Episode lock poisoned")?;
                        ep.step(req.action)
                    };
                    #[cfg(target_os = "linux")]
                    {
                        // Reap sandbox & UDS RPC dirs immediately once submitted!
                        sess.pi_runtime = None;
                    }
                    Ok(out)
                }
                EpisodeAction::Custom { .. } => {
                    let mut ep = sess
                        .episode
                        .lock()
                        .map_err(|_| "Episode lock poisoned")?;
                    Ok(ep.step(req.action))
                }
                EpisodeAction::Bash {
                    command,
                    timeout_secs,
                } => {
                    #[cfg(target_os = "linux")]
                    {
                        let ep_arc = Arc::clone(&sess.episode);
                        if sess.pi_runtime.is_none() {
                            let (ep_id, cap) = {
                                let ep = ep_arc.lock().map_err(|_| "Episode lock poisoned")?;
                                (ep.episode_id.clone(), ep.config.output_byte_cap)
                            };
                            let rt = PiSandboxRuntime::start_from_harness(
                                &ep_id,
                                Arc::clone(&ep_arc),
                                &sess.harness,
                                cap,
                            )?;
                            sess.pi_runtime = Some(rt);
                        }
                        let rt = sess.pi_runtime.as_mut().expect("pi_runtime initialized");
                        let out = rt.run_bash(&ep_arc, &command, timeout_secs)?;
                        if out.done {
                            sess.pi_runtime = None;
                        }
                        Ok(out)
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        let _ = (command, timeout_secs);
                        Err("pi_bash_v2 5-layer sandbox requires Linux".into())
                    }
                }
                EpisodeAction::Read {
                    path,
                    offset,
                    limit,
                } => {
                    #[cfg(target_os = "linux")]
                    {
                        let ep_arc = Arc::clone(&sess.episode);
                        if sess.pi_runtime.is_none() {
                            let (ep_id, cap) = {
                                let ep = ep_arc.lock().map_err(|_| "Episode lock poisoned")?;
                                (ep.episode_id.clone(), ep.config.output_byte_cap)
                            };
                            let rt = PiSandboxRuntime::start_from_harness(
                                &ep_id,
                                Arc::clone(&ep_arc),
                                &sess.harness,
                                cap,
                            )?;
                            sess.pi_runtime = Some(rt);
                        }
                        let rt = sess.pi_runtime.as_mut().expect("pi_runtime initialized");
                        let out = rt.read_bytes(&ep_arc, &path, offset, limit)?;
                        if out.done {
                            sess.pi_runtime = None;
                        }
                        Ok(out)
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        let _ = (path, offset, limit);
                        Err("pi_bash_v2 5-layer sandbox requires Linux".into())
                    }
                }
                EpisodeAction::FhirGet { .. }
                | EpisodeAction::FhirRequest { .. }
                | EpisodeAction::FhirPost { .. }
                | EpisodeAction::FhirPut { .. }
                | EpisodeAction::ReadDocument { .. }
                | EpisodeAction::ReadArtifact { .. } => {
                    let ep = sess
                        .episode
                        .lock()
                        .map_err(|_| "Episode lock poisoned")?;
                    Ok(StepOutput {
                        tool_output: "Tool is disabled in pi_bash_v2 mode; use 'bash' (with the `fhir` CLI), 'read', or 'submit_answer'.".into(),
                        status: 400,
                        done: ep.done,
                        turn: ep.turn,
                        calls_used: ep.session.call_count,
                        calls_remaining: ep.config.max_calls.saturating_sub(ep.session.call_count),
                        soft_warning: None,
                        turn_cap_sentinel: ep.turn_cap_sentinel,
                        artifact_id: None,
                        truncated: false,
                        exposed_delta: BTreeMap::new(),
                        submitted_final: ep.submitted_final.clone(),
                    })
                }
            },
        }
    }

    pub fn grade(&self, req: GradeRequest) -> Result<GradeReport, String> {
        let sess_arc = self.get_session(&req.episode_id)?;
        let sess = sess_arc.lock().map_err(|_| "Session lock poisoned")?;
        let ep = sess
            .episode
            .lock()
            .map_err(|_| "Episode lock poisoned")?;
        Ok(ep.grade(req.final_text.as_deref()))
    }

    pub fn snapshot(&self, episode_id: &str) -> Result<EpisodeSnapshot, String> {
        let sess_arc = self.get_session(episode_id)?;
        let sess = sess_arc.lock().map_err(|_| "Session lock poisoned")?;
        let ep = sess
            .episode
            .lock()
            .map_err(|_| "Episode lock poisoned")?;
        Ok(ep.snapshot_with_harness(sess.harness.clone()))
    }

    pub fn restore(&self, req: RestoreRequest) -> Result<String, String> {
        let chart = self.resolve_chart(
            &req.task,
            req.chart_path.as_deref(),
            None,
            req.snapshot.config.profile,
        )?;
        let ep_id = req.snapshot.episode_id.clone();
        let harness = req.snapshot.harness.clone();
        let tools = self
            .extra_tools
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let ep = Episode::restore(req.task, chart, req.snapshot, tools);
        let managed = ManagedSession {
            episode: Arc::new(Mutex::new(ep)),
            harness,
            #[cfg(target_os = "linux")]
            pi_runtime: None,
        };
        let mut map = self
            .sessions
            .write()
            .map_err(|_| "Session map lock poisoned")?;
        map.insert(ep_id.clone(), Arc::new(Mutex::new(managed)));
        Ok(ep_id)
    }

    pub fn close(&self, episode_id: &str) -> Result<bool, String> {
        let mut map = self
            .sessions
            .write()
            .map_err(|_| "Session map lock poisoned")?;
        Ok(map.remove(episode_id).is_some())
    }

    pub fn close_all(&self) -> Result<usize, String> {
        let mut map = self
            .sessions
            .write()
            .map_err(|_| "Session map lock poisoned")?;
        let n = map.len();
        map.clear();
        Ok(n)
    }

    pub fn state_json(&self, episode_id: &str) -> Result<Value, String> {
        let snap = self.snapshot(episode_id)?;
        serde_json::to_value(snap).map_err(|e| format!("Serialize error: {e}"))
    }

    fn get_session(&self, episode_id: &str) -> Result<Arc<Mutex<ManagedSession>>, String> {
        let map = self
            .sessions
            .read()
            .map_err(|_| "Session map lock poisoned")?;
        map.get(episode_id)
            .cloned()
            .ok_or_else(|| format!("Unknown episode_id: {episode_id}"))
    }

    fn session_harness_mode(&self, episode_id: &str) -> Option<HarnessMode> {
        let sess_arc = self.get_session(episode_id).ok()?;
        let sess = sess_arc.lock().ok()?;
        Some(sess.harness.harness_mode)
    }

    /// Unified JSON-RPC method dispatcher shared across UDS, WebSocket, and HTTP.
    pub fn dispatch_rpc(&self, method: &str, params: Value) -> Result<Value, String> {
        match method {
            "health" => Ok(json!({
                "ok": true,
                "cached_charts": self.pool.cached_count(),
                "active_sessions": self.active_sessions(),
            })),
            "schema" => Ok(openenv_schema()),
            "reset" => {
                let req = parse_reset_request_value(params)?;
                let out = self.reset(req)?;
                serde_json::to_value(out).map_err(|e| e.to_string())
            }
            "step" => {
                let req: StepRequest =
                    serde_json::from_value(params).map_err(|e| format!("Invalid step params: {e}"))?;
                let out = self.step(req)?;
                serde_json::to_value(out).map_err(|e| e.to_string())
            }
            "grade" => {
                let req: GradeRequest =
                    serde_json::from_value(params).map_err(|e| format!("Invalid grade params: {e}"))?;
                let out = self.grade(req)?;
                serde_json::to_value(out).map_err(|e| e.to_string())
            }
            "state" | "snapshot" => {
                let req: EpisodeIdRequest =
                    serde_json::from_value(params).map_err(|e| format!("Invalid episode_id: {e}"))?;
                self.state_json(&req.episode_id)
            }
            "restore" => {
                let req: RestoreRequest = serde_json::from_value(params)
                    .map_err(|e| format!("Invalid restore params: {e}"))?;
                let id = self.restore(req)?;
                Ok(json!({"episode_id": id}))
            }
            "close" => {
                let req: EpisodeIdRequest =
                    serde_json::from_value(params).map_err(|e| format!("Invalid episode_id: {e}"))?;
                let removed = self.close(&req.episode_id)?;
                Ok(json!({"closed": removed}))
            }
            "close_all" => {
                let n = self.close_all()?;
                Ok(json!({"closed_count": n}))
            }
            other => Err(format!("Unknown RPC method: {other}")),
        }
    }

    /// MCP JSON-RPC 2.0 handler (`POST /mcp`) for Epic MCP / clinical ecosystem interop.
    pub fn handle_mcp(&self, body: &Value) -> Value {
        let id = body.get("id").cloned().unwrap_or(Value::Null);
        let method = body.get("method").and_then(Value::as_str).unwrap_or("");
        let params = body.get("params").cloned().unwrap_or_else(|| json!({}));

        match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {"name": "fhir-env-rs", "version": "0.1.0"}
                }
            }),
            "notifications/initialized" => json!({"jsonrpc": "2.0", "id": id, "result": {}}),
            "tools/list" => {
                let is_pi_bash = params
                    .get("harness_mode")
                    .and_then(Value::as_str)
                    .is_some_and(|m| m == "pi_bash_v2")
                    || params
                        .get("episode_id")
                        .and_then(Value::as_str)
                        .and_then(|eid| self.session_harness_mode(eid))
                        .is_some_and(|m| matches!(m, HarnessMode::PiBashV2));

                let tools = if is_pi_bash {
                    json!([
                        {
                            "name": "bash",
                            "description": "Execute a read-only bash command inside the 5-layer sandboxed workspace where the `fhir` CLI is on PATH",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "episode_id": {"type": "string"},
                                    "command": {"type": "string"},
                                    "timeout_secs": {"type": "number"}
                                },
                                "required": ["episode_id", "command"]
                            }
                        },
                        {
                            "name": "read",
                            "description": "Read bounded bytes from `/workspace` or `/workspace/artifacts`",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "episode_id": {"type": "string"},
                                    "path": {"type": "string"},
                                    "offset": {"type": "integer"},
                                    "limit": {"type": "integer"}
                                },
                                "required": ["episode_id", "path"]
                            }
                        },
                        {
                            "name": "submit_answer",
                            "description": "Submit the final structured JSON string `{\"answer\": ..., \"evidence\": [\"Type/id\", ...]}`",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "episode_id": {"type": "string"},
                                    "answer_json": {"type": "string"}
                                },
                                "required": ["episode_id", "answer_json"]
                            }
                        }
                    ])
                } else {
                    json!([
                        {
                            "name": "fhir_get",
                            "description": "Execute a read-only relative FHIR R4 GET request within an episode",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "episode_id": {"type": "string"},
                                    "path": {"type": "string"}
                                },
                                "required": ["episode_id", "path"]
                            }
                        },
                        {
                            "name": "read_document",
                            "description": "Read decoded plain-text/HTML content of a DocumentReference or Binary",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "episode_id": {"type": "string"},
                                    "reference": {"type": "string"},
                                    "offset": {"type": "integer"},
                                    "limit": {"type": "integer"}
                                },
                                "required": ["episode_id", "reference"]
                            }
                        },
                        {
                            "name": "read_artifact",
                            "description": "Filter and inspect a spilled FHIR JSON artifact via bounded in-process jq",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "episode_id": {"type": "string"},
                                    "artifact_id": {"type": "string"},
                                    "jq_filter": {"type": "string"},
                                    "offset": {"type": "integer"},
                                    "limit": {"type": "integer"}
                                },
                                "required": ["episode_id", "artifact_id"]
                            }
                        },
                        {
                            "name": "submit_answer",
                            "description": "Submit the final structured JSON answer and evidence citations",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "episode_id": {"type": "string"},
                                    "answer": {},
                                    "evidence": {"type": "array", "items": {"type": "string"}}
                                },
                                "required": ["episode_id", "answer", "evidence"]
                            }
                        }
                    ])
                };
                json!({"jsonrpc": "2.0", "id": id, "result": {"tools": tools}})
            }
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let Some(ep_id) = args.get("episode_id").and_then(Value::as_str) else {
                    return json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {"code": -32602, "message": "Missing episode_id in MCP tool arguments"}
                    });
                };
                let action = match name {
                    "bash" => EpisodeAction::Bash {
                        command: args
                            .get("command")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        timeout_secs: args.get("timeout_secs").and_then(Value::as_f64),
                    },
                    "read" => EpisodeAction::Read {
                        path: args
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        offset: args.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize,
                        limit: args.get("limit").and_then(Value::as_u64).unwrap_or(6000) as usize,
                    },
                    "fhir_get" => EpisodeAction::FhirGet {
                        path: args
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    },
                    "fhir_post" => EpisodeAction::FhirPost {
                        path: args
                            .get("resource_type")
                            .or_else(|| args.get("path"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        body: args.get("body").cloned().unwrap_or_else(|| json!({})),
                    },
                    "fhir_put" => EpisodeAction::FhirPut {
                        path: args
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        body: args.get("body").cloned().unwrap_or_else(|| json!({})),
                    },
                    "read_document" => EpisodeAction::ReadDocument {
                        reference: args
                            .get("reference")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        offset: args.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize,
                        limit: args.get("limit").and_then(Value::as_u64).unwrap_or(4000) as usize,
                    },
                    "read_artifact" => EpisodeAction::ReadArtifact {
                        artifact_id: args
                            .get("artifact_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        jq_filter: args
                            .get("jq_filter")
                            .and_then(Value::as_str)
                            .unwrap_or(".")
                            .to_string(),
                        offset: args.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize,
                        limit: args.get("limit").and_then(Value::as_u64).unwrap_or(6000) as usize,
                    },
                    "submit_answer" => {
                        if let Some(ans_json) = args.get("answer_json").and_then(Value::as_str) {
                            EpisodeAction::SubmitAnswerJson {
                                answer_json: ans_json.to_string(),
                            }
                        } else {
                            EpisodeAction::SubmitAnswer {
                                answer: args.get("answer").cloned().unwrap_or(Value::Null),
                                evidence: args
                                    .get("evidence")
                                    .and_then(Value::as_array)
                                    .map(|a| {
                                        a.iter()
                                            .filter_map(Value::as_str)
                                            .map(str::to_string)
                                            .collect()
                                    })
                                    .unwrap_or_default(),
                            }
                        }
                    }
                    other => EpisodeAction::Custom {
                        name: other.to_string(),
                        arguments: args.clone(),
                    },
                };
                match self.step(StepRequest {
                    episode_id: ep_id.to_string(),
                    action,
                    prompt_tokens: None,
                    completion_tokens: None,
                }) {
                    Ok(out) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{"type": "text", "text": out.tool_output}],
                            "structuredContent": out,
                            "isError": out.status >= 400
                        }
                    }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {"code": -32000, "message": e}
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {"code": -32601, "message": format!("Method not found: {method}")}
            }),
        }
    }
}

pub fn openenv_schema() -> Value {
    json!({
        "name": "fhir-env-v1",
        "version": "0.1.0",
        "protocol": "openenv-v1",
        "endpoints": ["/health", "/schema", "/reset", "/step", "/state", "/grade", "/snapshot", "/restore", "/close", "/close_all", "/ws", "/mcp"],
        "profiles": ["hapi-stock", "epic-like", "oracle-like", "legacy-v06-compat"],
        "harness_modes": ["budget_fold_v3", "pi_bash_v2"],
        "tools": ["fhir_get", "read_document", "read_artifact", "submit_answer"],
        "pi_bash_tools": ["bash", "read", "submit_answer"]
    })
}

/// Run the zero-TCP-port Unix Domain Socket JSON-RPC server (`mode 0600`) for `prime-rl` / `verifiers.v1`.
pub fn serve_uds(manager: Arc<SessionManager>, socket_path: &Path) -> Result<(), String> {
    let _ = std::fs::remove_file(socket_path);
    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating socket dir {}: {e}", parent.display()))?;
    }
    let listener = UnixListener::bind(socket_path)
        .map_err(|e| format!("Failed binding UDS {}: {e}", socket_path.display()))?;
    let _ = std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o600));
    eprintln!("fhir-env-server UDS listening on {}", socket_path.display());

    let active = Arc::new(AtomicUsize::new(0));
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let _ = stream.set_read_timeout(Some(SERVER_IO_TIMEOUT));
        let _ = stream.set_write_timeout(Some(SERVER_IO_TIMEOUT));
        if active.fetch_add(1, Ordering::AcqRel) >= MAX_CONCURRENT_SERVER_CONNS {
            active.fetch_sub(1, Ordering::AcqRel);
            continue;
        }
        let mgr = Arc::clone(&manager);
        let act = Arc::clone(&active);
        thread::spawn(move || {
            handle_uds_rpc_client(stream, mgr);
            act.fetch_sub(1, Ordering::AcqRel);
        });
    }
    Ok(())
}

fn handle_uds_rpc_client(stream: UnixStream, mgr: Arc<SessionManager>) {
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let mut raw = Vec::new();
    loop {
        let Ok(Some(too_long)) = read_bounded_line(&mut reader, MAX_UDS_RPC_REQ_BYTES, &mut raw) else {
            break;
        };
        if too_long {
            let reply = json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32600, "message": "Request line exceeded 16 MiB cap"}});
            let mut out = serde_json::to_vec(&reply).unwrap_or_else(|_| b"{}".to_vec());
            out.push(b'\n');
            let _ = writer.write_all(&out);
            let _ = writer.flush();
            break;
        }
        let Ok(line) = std::str::from_utf8(&raw) else {
            let reply = json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "Invalid UTF-8"}});
            let mut out = serde_json::to_vec(&reply).unwrap_or_else(|_| b"{}".to_vec());
            out.push(b'\n');
            let _ = writer.write_all(&out);
            let _ = writer.flush();
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => {
                let id = req.get("id").cloned().unwrap_or(Value::Null);
                let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
                match mgr.dispatch_rpc(method, params) {
                    Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
                    Err(msg) => {
                        json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32000, "message": msg}})
                    }
                }
            }
            Err(e) => {
                json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("Parse error: {e}")}})
            }
        };
        let mut out = serde_json::to_vec(&reply).unwrap_or_else(|_| b"{}".to_vec());
        out.push(b'\n');
        if writer.write_all(&out).is_err() || writer.flush().is_err() {
            break;
        }
    }
}

/// Run the OpenEnv HTTP + RFC 6455 WebSocket + `/mcp` server (zero async/tokio bloat!).
pub fn serve_http(manager: Arc<SessionManager>, bind_addr: &str) -> Result<(), String> {
    let listener =
        TcpListener::bind(bind_addr).map_err(|e| format!("Failed binding {bind_addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr error: {e}"))?;
    eprintln!("fhir-env-server OpenEnv HTTP/WS/MCP listening on http://{local}");

    let active = Arc::new(AtomicUsize::new(0));
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let _ = stream.set_read_timeout(Some(SERVER_IO_TIMEOUT));
        let _ = stream.set_write_timeout(Some(SERVER_IO_TIMEOUT));
        if active.fetch_add(1, Ordering::AcqRel) >= MAX_CONCURRENT_SERVER_CONNS {
            active.fetch_sub(1, Ordering::AcqRel);
            continue;
        }
        let mgr = Arc::clone(&manager);
        let act = Arc::clone(&active);
        thread::spawn(move || {
            handle_http_conn(stream, mgr);
            act.fetch_sub(1, Ordering::AcqRel);
        });
    }
    Ok(())
}

fn handle_http_conn(mut stream: TcpStream, mgr: Arc<SessionManager>) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut raw_line = Vec::new();
    match read_bounded_line(&mut reader, MAX_HTTP_LINE_BYTES, &mut raw_line) {
        Ok(Some(false)) => {}
        _ => return,
    }
    let Ok(req_line) = std::str::from_utf8(&raw_line) else {
        return;
    };
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0].to_string();
    let target = parts[1].to_string();

    let mut content_length: usize = 0;
    let mut ws_key: Option<String> = None;
    let mut is_upgrade_ws = false;
    let mut hdr_count = 0usize;
    loop {
        hdr_count += 1;
        if hdr_count > MAX_HTTP_HEADERS {
            return;
        }
        match read_bounded_line(&mut reader, MAX_HTTP_LINE_BYTES, &mut raw_line) {
            Ok(Some(false)) => {}
            _ => return,
        }
        let Ok(hdr) = std::str::from_utf8(&raw_line) else {
            return;
        };
        let h = hdr.trim();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim();
            if kl == "content-length" {
                content_length = vt.parse().unwrap_or(0);
            } else if kl == "upgrade" && vt.eq_ignore_ascii_case("websocket") {
                is_upgrade_ws = true;
            } else if kl == "sec-websocket-key" {
                ws_key = Some(vt.to_string());
            }
        }
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target.as_str(), ""),
    };

    // RFC 6455 WebSocket upgrade on `/ws`
    if method == "GET" && path == "/ws" && is_upgrade_ws {
        if let Some(key) = ws_key {
            handle_websocket(&mut reader, &mut stream, &key, &mgr);
            return;
        }
    }

    let mut body_bytes = vec![0u8; content_length.min(32 * 1024 * 1024)];
    if !body_bytes.is_empty() && reader.read_exact(&mut body_bytes).is_err() {
        return;
    }
    let method = method.as_str();

    let (status, resp_json) = match (method, path) {
        ("GET", "/health") => (200, mgr.dispatch_rpc("health", json!({})).unwrap_or(json!({"ok": false}))),
        ("GET", "/schema") => (200, openenv_schema()),
        ("GET", "/state") => {
            let ep_id = query
                .split('&')
                .find_map(|p| p.strip_prefix("episode_id="))
                .unwrap_or("");
            match mgr.state_json(ep_id) {
                Ok(v) => (200, v),
                Err(e) => (404, json!({"error": e})),
            }
        }
        ("POST", "/reset") => dispatch_http_post(&mgr, "reset", &body_bytes),
        ("POST", "/step") => dispatch_http_post(&mgr, "step", &body_bytes),
        ("POST", "/grade") => dispatch_http_post(&mgr, "grade", &body_bytes),
        ("POST", "/snapshot") => dispatch_http_post(&mgr, "snapshot", &body_bytes),
        ("POST", "/restore") => dispatch_http_post(&mgr, "restore", &body_bytes),
        ("POST", "/close") => dispatch_http_post(&mgr, "close", &body_bytes),
        ("POST", "/close_all") => dispatch_http_post(&mgr, "close_all", &body_bytes),
        ("POST", "/mcp") => match serde_json::from_slice::<Value>(&body_bytes) {
            Ok(v) => (200, mgr.handle_mcp(&v)),
            Err(e) => (400, json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("{e}")}})),
        },
        _ => (404, json!({"error": format!("Not found: {method} {path}")})),
    };

    let payload = serde_json::to_vec(&resp_json).unwrap_or_else(|_| b"{}".to_vec());
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&payload);
    let _ = stream.flush();
}

fn dispatch_http_post(mgr: &SessionManager, method: &str, body: &[u8]) -> (u16, Value) {
    let params = match serde_json::from_slice::<Value>(body) {
        Ok(v) => v,
        Err(e) => return (400, json!({"error": format!("Invalid JSON body: {e}")})),
    };
    match mgr.dispatch_rpc(method, params) {
        Ok(v) => (200, v),
        Err(e) => (400, json!({"error": e})),
    }
}

/// Minimal RFC 6455 text-frame WebSocket loop for OpenEnv `/ws`.
fn handle_websocket(
    reader: &mut BufReader<TcpStream>,
    writer: &mut TcpStream,
    sec_key: &str,
    mgr: &SessionManager,
) {
    let accept_input = format!("{sec_key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    let digest = sha1_bytes(accept_input.as_bytes());
    let accept = base64::engine::general_purpose::STANDARD.encode(digest);
    let handshake = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    if writer.write_all(handshake.as_bytes()).is_err() || writer.flush().is_err() {
        return;
    }

    while let Some((opcode, payload)) = read_ws_frame(reader) {
        match opcode {
            0x8 => {
                // Close frame
                let _ = write_ws_frame(writer, 0x8, &[]);
                break;
            }
            0x9 => {
                // Ping -> Pong
                let _ = write_ws_frame(writer, 0xA, &payload);
            }
            0x1 => {
                // Text JSON-RPC frame
                let reply = match serde_json::from_slice::<Value>(&payload) {
                    Ok(req) => {
                        let id = req.get("id").cloned().unwrap_or(Value::Null);
                        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
                        match mgr.dispatch_rpc(method, params) {
                            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
                            Err(msg) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32000, "message": msg}}),
                        }
                    }
                    Err(e) => json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("{e}")}}),
                };
                let bytes = serde_json::to_vec(&reply).unwrap_or_else(|_| b"{}".to_vec());
                if write_ws_frame(writer, 0x1, &bytes).is_err() {
                    break;
                }
            }
            _ => {}
        }
    }
}

fn read_ws_frame(reader: &mut BufReader<TcpStream>) -> Option<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 2];
    reader.read_exact(&mut hdr).ok()?;
    let opcode = hdr[0] & 0x0f;
    let masked = (hdr[1] & 0x80) != 0;
    let mut len = (hdr[1] & 0x7f) as u64;
    if len == 126 {
        let mut ext = [0u8; 2];
        reader.read_exact(&mut ext).ok()?;
        len = u16::from_be_bytes(ext) as u64;
    } else if len == 127 {
        let mut ext = [0u8; 8];
        reader.read_exact(&mut ext).ok()?;
        len = u64::from_be_bytes(ext);
    }
    if len > 16 * 1024 * 1024 {
        return None;
    }
    let mut mask = [0u8; 4];
    if masked {
        reader.read_exact(&mut mask).ok()?;
    }
    let mut payload = vec![0u8; len as usize];
    reader.read_exact(&mut payload).ok()?;
    if masked {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mask[i % 4];
        }
    }
    Some((opcode, payload))
}

fn write_ws_frame(writer: &mut TcpStream, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
    let mut frame = Vec::with_capacity(payload.len() + 10);
    frame.push(0x80 | (opcode & 0x0f));
    let len = payload.len();
    if len < 126 {
        frame.push(len as u8);
    } else if len <= 65535 {
        frame.push(126);
        frame.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        frame.push(127);
        frame.extend_from_slice(&(len as u64).to_be_bytes());
    }
    frame.extend_from_slice(payload);
    writer.write_all(&frame)?;
    writer.flush()
}

/// Compact pure-Rust RFC 3174 SHA-1 solely for RFC 6455 WebSocket `Sec-WebSocket-Accept` handshake.
fn sha1_bytes(input: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x67452301;
    let mut h1: u32 = 0xEFCDAB89;
    let mut h2: u32 = 0x98BADCFE;
    let mut h3: u32 = 0x10325476;
    let mut h4: u32 = 0xC3D2E1F0;

    let bit_len = (input.len() as u64) * 8;
    let mut msg = input.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDCu32),
                _ => (b ^ c ^ d, 0xCA62C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}
