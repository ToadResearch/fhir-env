use crate::jq::{eval_jq, JqLimits};
use ahash::AHashMap;
use fhir_core::{ChartIndex, TemporalClipPolicy, TemporalMask};
use fhir_exposure::{ExposureLedger, ExposureSnapshot};
use fhir_grader::{
    count_unopened_next_links, grade_episode_with_writes, GradeConfig, GradeReport, RewardMode,
    ScoringMode, TaskSpec,
};
use fhir_server::{FhirResponse, FhirSession, ProfileKnobs, ServerProfileKind, SessionSnapshot};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Configuration for one multi-turn RL/eval episode.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeConfig {
    pub profile: ServerProfileKind,
    #[serde(default)]
    pub randomize_knobs: bool,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_max_turns")]
    pub max_turns: usize,
    #[serde(default = "default_max_calls")]
    pub max_calls: usize,
    /// Pi-for-RL / Budget-Fold v3 tool output cap in bytes (default: 6,000 bytes, 70% head / 30% tail).
    #[serde(default = "default_output_byte_cap")]
    pub output_byte_cap: usize,
    /// Optional context token budget tracked from caller-reported `prompt + completion` tokens (fixes B-18).
    #[serde(default)]
    pub context_token_budget: Option<usize>,
    #[serde(default)]
    pub temporal_clip_policy: TemporalClipPolicy,
    #[serde(default)]
    pub scoring_mode: ScoringMode,
    #[serde(default)]
    pub reward_mode: RewardMode,
    #[serde(default = "default_wrong_penalty")]
    pub wrong_commitment_penalty: f64,
    #[serde(default)]
    pub efficiency_weight: f64,
    /// Optional DR Tulu 2 penalty for unfinished rollouts (`turn_cap_sentinel` or empty reply)
    /// under `RewardMode::TruthTernary` (e.g. `-0.5`). Default `0.0` preserves legacy behavior.
    #[serde(default)]
    pub unfinished_rollout_penalty: f64,
    /// Optional DR Tulu 2 per-error penalty (positive magnitude, e.g. `0.05`) deducted per
    /// agent-caused failed tool call under `RewardMode::TruthTernary`, capped at `0.5`.
    #[serde(default)]
    pub tool_error_penalty: f64,
    /// Opt-in Sage-Med-Harness deterministic runtime-control guards (default `false`):
    /// (1) one-time pre-submit pagination completeness pause when unopened FHIR `next` links remain;
    /// (2) one-time pre-write clinical safety pause before `POST MedicationRequest` when allergies/labs
    ///     have not been queried or have unopened `next` links.
    #[serde(default)]
    pub runtime_guards: bool,
}

fn default_seed() -> u64 {
    42
}
fn default_max_turns() -> usize {
    20
}
fn default_max_calls() -> usize {
    40
}
fn default_output_byte_cap() -> usize {
    6_000
}
fn default_wrong_penalty() -> f64 {
    -0.25
}

impl Default for EpisodeConfig {
    fn default() -> Self {
        Self {
            profile: ServerProfileKind::HapiStock,
            randomize_knobs: true,
            seed: 42,
            max_turns: 20,
            max_calls: 40,
            output_byte_cap: 6_000,
            context_token_budget: None,
            temporal_clip_policy: TemporalClipPolicy::ClipFutureEnd,
            scoring_mode: ScoringMode::V1Strict,
            reward_mode: RewardMode::TruthTernary,
            wrong_commitment_penalty: -0.25,
            efficiency_weight: 0.0,
            unfinished_rollout_penalty: 0.0,
            tool_error_penalty: 0.0,
            runtime_guards: false,
        }
    }
}

/// Active tool harness mode for a `SessionManager` episode.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HarnessMode {
    #[default]
    BudgetFoldV3,
    PiBashV2,
}

impl HarnessMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::BudgetFoldV3 => "budget_fold_v3",
            Self::PiBashV2 => "pi_bash_v2",
        }
    }
}

/// Platform-independent sandbox isolation tier selector (maps to `fhir_sandbox::SandboxTier` on Linux).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SandboxTierConfig {
    #[default]
    FullJail,
    #[serde(alias = "landlock_seccomp_only")]
    LandlockSeccomp,
}

/// Harness & sandbox options carried alongside `EpisodeConfig` without breaking existing
/// `EpisodeConfig` struct literals.
#[derive(Clone, Debug, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct HarnessConfig {
    #[serde(default)]
    pub harness_mode: HarnessMode,
    #[serde(default)]
    pub sandbox_tier: SandboxTierConfig,
    #[serde(default)]
    pub fhir_bin: Option<String>,
    #[serde(default)]
    pub sandbox_init_bin: Option<String>,
    #[serde(default)]
    pub scratch_root: Option<String>,
}

/// Extensible tool provider trait enabling external PubMed/clinical guideline tools
/// and Phase 2 RLM `sub_query` tools without modifying the core FHIR engine or grader!
pub trait ToolProvider: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters_schema(&self) -> Value;
    fn execute(&self, args: &Value) -> Result<Value, String>;
}

/// One tool action dispatched into `Episode::step`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "tool", rename_all = "snake_case")]
pub enum EpisodeAction {
    FhirGet {
        path: String,
    },
    /// Compatibility alias accepting arbitrary HTTP method (enforces read-only 405 on writes).
    FhirRequest {
        method: String,
        path: String,
        #[serde(default)]
        body: Option<Value>,
    },
    /// Wave-2 state-changing FHIR R4 POST (enabled only when `task.write_policy.enabled == true`).
    FhirPost {
        path: String,
        body: Value,
    },
    /// Wave-2 state-changing FHIR R4 PUT (enabled only when `task.write_policy.enabled == true`).
    FhirPut {
        path: String,
        body: Value,
    },
    ReadDocument {
        reference: String,
        #[serde(default)]
        offset: usize,
        #[serde(default = "default_doc_limit")]
        limit: usize,
    },
    ReadArtifact {
        artifact_id: String,
        #[serde(default = "default_jq_dot")]
        jq_filter: String,
        #[serde(default)]
        offset: usize,
        #[serde(default = "default_output_byte_cap")]
        limit: usize,
    },
    SubmitAnswer {
        answer: Value,
        evidence: Vec<String>,
    },
    /// Pi-Style bash-cli v2 submission accepting a JSON string (`{"answer": ..., "evidence": [...]}`).
    SubmitAnswerJson {
        answer_json: String,
    },
    /// Pi-Style bash-cli v2: execute one bash command inside the 5-layer fail-closed jail.
    Bash {
        command: String,
        #[serde(default)]
        timeout_secs: Option<f64>,
    },
    /// Pi-Style bash-cli v2: read bounded bytes from `/workspace` or `/workspace/artifacts`.
    Read {
        path: String,
        #[serde(default)]
        offset: usize,
        #[serde(default = "default_output_byte_cap")]
        limit: usize,
    },
    /// Generic extension call dispatched to a registered `ToolProvider` (e.g. external guideline search).
    Custom {
        name: String,
        arguments: Value,
    },
}

fn default_doc_limit() -> usize {
    4_000
}
fn default_jq_dot() -> String {
    ".".to_string()
}

/// Result returned to the agent/RL framework after each `Episode::step`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepOutput {
    pub tool_output: String,
    pub status: u16,
    pub done: bool,
    pub turn: usize,
    pub calls_used: usize,
    pub calls_remaining: usize,
    pub soft_warning: Option<String>,
    pub turn_cap_sentinel: bool,
    pub artifact_id: Option<String>,
    pub truncated: bool,
    pub exposed_delta: BTreeMap<String, Vec<String>>,
    pub submitted_final: Option<String>,
}

/// Observation returned on `reset()`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResetOutput {
    pub episode_id: String,
    pub system_prompt: String,
    pub user_prompt: String,
    pub tools_schema: Vec<Value>,
    pub active_profile: String,
    pub as_of: Option<String>,
}

/// Tiny KB-sized serializable snapshot of an active `Episode` (NEVER serializes the 31 MB chart!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeSnapshot {
    pub episode_id: String,
    pub config: EpisodeConfig,
    #[serde(default)]
    pub harness: HarnessConfig,
    pub turn: usize,
    pub done: bool,
    pub turn_cap_sentinel: bool,
    pub submitted_final: Option<String>,
    pub next_artifact_num: usize,
    pub total_prompt_tokens: usize,
    pub total_completion_tokens: usize,
    #[serde(default)]
    pub current_context_tokens: usize,
    #[serde(default)]
    pub failed_tool_calls: usize,
    #[serde(default)]
    pub pagination_guard_fired: bool,
    #[serde(default)]
    pub prewrite_guard_fired: bool,
    pub session: SessionSnapshot,
    pub exposure: ExposureSnapshot,
}

/// Live stateful multi-turn FHIR search episode (`Budget-Fold v3` Tier-1 in-process default).
pub struct Episode {
    pub episode_id: String,
    pub task: TaskSpec,
    pub config: EpisodeConfig,
    pub session: FhirSession,
    pub exposure: ExposureLedger,
    pub turn: usize,
    pub done: bool,
    pub turn_cap_sentinel: bool,
    pub submitted_final: Option<String>,
    pub failed_tool_calls: usize,
    pagination_guard_fired: bool,
    prewrite_guard_fired: bool,
    artifacts: AHashMap<String, Value>,
    next_artifact_num: usize,
    total_prompt_tokens: usize,
    total_completion_tokens: usize,
    current_context_tokens: usize,
    extra_tools: Vec<Arc<dyn ToolProvider>>,
}

impl Episode {
    pub fn new(
        episode_id: String,
        task: TaskSpec,
        chart: Arc<ChartIndex>,
        config: EpisodeConfig,
        extra_tools: Vec<Arc<dyn ToolProvider>>,
    ) -> Self {
        let knobs = if config.randomize_knobs {
            let task_hash = fnv_hash_str(&task.id);
            ProfileKnobs::randomized(config.profile, config.seed ^ task_hash)
        } else {
            ProfileKnobs::deterministic_default(config.profile)
        };
        let temporal_mask = task
            .effective_as_of()
            .and_then(|s| TemporalMask::parse(s, config.temporal_clip_policy));

        let mut session = FhirSession::new(
            chart,
            config.profile,
            knobs,
            temporal_mask,
            task.omit.clone(),
            config.max_calls,
            config.seed,
        );
        if let Some(mut wp) = task.write_policy.clone() {
            if wp.enabled {
                if wp.patient_id.is_none() && !task.patient_id.is_empty() {
                    wp.patient_id = Some(task.patient_id.clone());
                }
                session.enable_writes(wp);
            }
        }
        Self {
            episode_id,
            task,
            config,
            session,
            exposure: ExposureLedger::new(),
            turn: 0,
            done: false,
            turn_cap_sentinel: false,
            submitted_final: None,
            failed_tool_calls: 0,
            pagination_guard_fired: false,
            prewrite_guard_fired: false,
            artifacts: AHashMap::new(),
            next_artifact_num: 1,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            current_context_tokens: 0,
            extra_tools,
        }
    }

    pub fn reset_output(&self) -> ResetOutput {
        self.reset_output_for_harness(HarnessMode::BudgetFoldV3)
    }

    pub fn reset_output_for_harness(&self, harness_mode: HarnessMode) -> ResetOutput {
        ResetOutput {
            episode_id: self.episode_id.clone(),
            system_prompt: self.build_system_prompt_for_harness(harness_mode),
            user_prompt: self.build_user_prompt(),
            tools_schema: self.tools_schema_for_harness(harness_mode),
            active_profile: self.config.profile.as_str().to_string(),
            as_of: self.task.effective_as_of().map(str::to_string),
        }
    }

    pub fn tools_schema(&self) -> Vec<Value> {
        self.tools_schema_for_harness(HarnessMode::BudgetFoldV3)
    }

    pub fn tools_schema_for_harness(&self, harness_mode: HarnessMode) -> Vec<Value> {
        if matches!(harness_mode, HarnessMode::PiBashV2) {
            return vec![
                json!({
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Execute a read-only bash command inside the 5-layer sandboxed workspace where the `fhir` CLI is on PATH (`fhir metadata`, `fhir GET '<relative-path>'`, `fhir decode-note DocumentReference/<id> --text`). Pipe into `jq`, `grep`, `awk`, or `python3`. Output > 6,000 bytes is truncated 70/30 head/tail and spilled read-only to `/workspace/artifacts/out_<step>.txt`.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": {"type": "string", "description": "Bash command to run inside `/workspace`"},
                                "timeout_secs": {"type": "number", "description": "Wall-clock timeout in seconds (default 15, max 60)"}
                            },
                            "required": ["command"]
                        }
                    }
                }),
                json!({
                    "type": "function",
                    "function": {
                        "name": "read",
                        "description": "Read bounded bytes from a file inside `/workspace` or `/workspace/artifacts` (e.g. spilled outputs or `README.md`).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "Path inside `/workspace` or `/workspace/artifacts`"},
                                "offset": {"type": "integer", "description": "Byte offset (default 0)"},
                                "limit": {"type": "integer", "description": "Maximum bytes to return (default 6000)"}
                            },
                            "required": ["path"]
                        }
                    }
                }),
                json!({
                    "type": "function",
                    "function": {
                        "name": "submit_answer",
                        "description": "Submit the final structured JSON string `{\"answer\": ..., \"evidence\": [\"Type/id\", ...]}` and end the episode.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "answer_json": {"type": "string", "description": "JSON string containing `{\"answer\": ..., \"evidence\": [\"Type/id\", ...]}`"}
                            },
                            "required": ["answer_json"]
                        }
                    }
                }),
            ];
        }
        let mut schemas = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "fhir_get",
                    "description": "Execute a read-only relative FHIR R4 GET request (e.g. 'metadata', 'Observation?patient=<id>&category=laboratory&_count=50', 'DocumentReference/<id>', 'Binary/<id>'). Large payloads are truncated to 6 KB (70/30 head/tail) and saved as an artifact inspectable via read_artifact.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative FHIR R4 path or search query"}
                        },
                        "required": ["path"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "read_document",
                    "description": "Decode and read bounded plain-text/HTML content of a DocumentReference or Binary clinical note.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reference": {"type": "string", "description": "DocumentReference/<id> or Binary/<id>"},
                            "offset": {"type": "integer", "description": "Character offset (default 0)"},
                            "limit": {"type": "integer", "description": "Maximum characters to return (default 4000)"}
                        },
                        "required": ["reference"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "read_artifact",
                    "description": "Filter and inspect a spilled FHIR JSON artifact using an in-process jq filter (e.g. '[.entry[].resource | select(.status != \"entered-in-error\") | {id, status, code: .code.coding[0].display, val: .valueQuantity}]').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "artifact_id": {"type": "string", "description": "Artifact ID such as 'art_001'"},
                            "jq_filter": {"type": "string", "description": "jq-style JSON filter expression (default '.')"},
                            "offset": {"type": "integer", "description": "Byte offset into formatted output (default 0)"},
                            "limit": {"type": "integer", "description": "Byte cap (default 6000)"}
                        },
                        "required": ["artifact_id"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Submit the final structured JSON answer and list of cited Type/id evidence references.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {"description": "Answer matching the task's answer contract"},
                            "evidence": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "List of cited Type/id references whose relevant fields you retrieved and viewed"
                            }
                        },
                        "required": ["answer", "evidence"]
                    }
                }
            }),
        ];
        if !self.session.read_only {
            schemas.push(json!({
                "type": "function",
                "function": {
                    "name": "fhir_post",
                    "description": "Create a new FHIR R4 clinical resource (e.g., MedicationRequest, ServiceRequest, AllergyIntolerance, Task, CommunicationRequest) inside this isolated episode session. Verify allergies, renal function (eGFR), and active medications BEFORE placing orders.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "resource_type": {"type": "string", "description": "FHIR R4 resource type (e.g. 'MedicationRequest', 'ServiceRequest', 'Task', 'CommunicationRequest', 'AllergyIntolerance')"},
                            "body": {"type": "object", "description": "FHIR R4 JSON resource body"}
                        },
                        "required": ["resource_type", "body"]
                    }
                }
            }));
            schemas.push(json!({
                "type": "function",
                "function": {
                    "name": "fhir_put",
                    "description": "Update an existing FHIR R4 resource (e.g., discontinue a MedicationRequest by setting status='stopped' with statusReason, or update an AllergyIntolerance) inside this isolated episode session.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative Type/id target (e.g. 'MedicationRequest/mr-123')"},
                            "body": {"type": "object", "description": "FHIR R4 JSON fields/resource body to update"}
                        },
                        "required": ["path", "body"]
                    }
                }
            }));
        }
        for tool in &self.extra_tools {
            schemas.push(json!({
                "type": "function",
                "function": {
                    "name": tool.name(),
                    "description": tool.description(),
                    "parameters": tool.parameters_schema()
                }
            }));
        }
        schemas
    }

    /// Record exact prompt + completion token usage for ONE assistant turn from the RL/eval loop.
    ///
    /// On OpenAI/vLLM multi-turn APIs, `prompt_tokens` for turn `t` already includes all prior
    /// turns' completion tokens (`c_1..c_{t-1}`). Therefore:
    /// - `current_context_tokens` tracks `max(current_context_tokens, prompt_tokens + completion_tokens)`
    ///   for the hard `context_token_budget` check (never double-counting prior completions!).
    /// - `total_prompt_tokens` and `total_completion_tokens` track cumulative API telemetry only.
    pub fn record_token_usage(&mut self, prompt_tokens: usize, completion_tokens: usize) {
        let turn_context = prompt_tokens.saturating_add(completion_tokens);
        self.current_context_tokens = self.current_context_tokens.max(turn_context);
        self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(prompt_tokens);
        self.total_completion_tokens = self.total_completion_tokens.saturating_add(completion_tokens);
    }

    pub fn total_context_tokens(&self) -> usize {
        self.current_context_tokens
    }

    /// Execute one tool action in the episode, applying Budget-Fold v3 truncation, spill,
    /// exposure tracking, soft warning, and turn-cap sentinel!
    pub fn step(&mut self, action: EpisodeAction) -> StepOutput {
        if self.done {
            return StepOutput {
                tool_output: "Episode is already finished.".into(),
                status: 400,
                done: true,
                turn: self.turn,
                calls_used: self.session.call_count,
                calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                soft_warning: None,
                turn_cap_sentinel: self.turn_cap_sentinel,
                artifact_id: None,
                truncated: false,
                exposed_delta: BTreeMap::new(),
                submitted_final: self.submitted_final.clone(),
            };
        }

        self.turn += 1;
        self.session.current_round = self.turn;

        // Hard context-token budget check (prompt + completion, fixing B-18.1)
        if let Some(budget) = self.config.context_token_budget {
            if self.total_context_tokens() > budget {
                self.done = true;
                self.turn_cap_sentinel = true;
                return self.sentinel_output("Context token budget exceeded; episode ended with sentinel 0.0.");
            }
        }

        // Handle submit_answer cleanly even on the final turn!
        match action {
            EpisodeAction::SubmitAnswer { answer, evidence } => {
                if let Some(pause) = self.maybe_fire_pagination_guard() {
                    return pause;
                }
                let final_json = json!({"answer": answer, "evidence": evidence}).to_string();
                self.submitted_final = Some(final_json.clone());
                self.done = true;
                return StepOutput {
                    tool_output: "Answer submitted.".into(),
                    status: 200,
                    done: true,
                    turn: self.turn,
                    calls_used: self.session.call_count,
                    calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                    soft_warning: None,
                    turn_cap_sentinel: false,
                    artifact_id: None,
                    truncated: false,
                    exposed_delta: BTreeMap::new(),
                    submitted_final: Some(final_json),
                };
            }
            EpisodeAction::SubmitAnswerJson { answer_json } => {
                if let Some(pause) = self.maybe_fire_pagination_guard() {
                    return pause;
                }
                let trimmed = answer_json.trim();
                let normalized = if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                    if v.is_object() {
                        v.to_string()
                    } else {
                        answer_json
                    }
                } else {
                    answer_json
                };
                self.submitted_final = Some(normalized.clone());
                self.done = true;
                return StepOutput {
                    tool_output: "Answer submitted.".into(),
                    status: 200,
                    done: true,
                    turn: self.turn,
                    calls_used: self.session.call_count,
                    calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                    soft_warning: None,
                    turn_cap_sentinel: false,
                    artifact_id: None,
                    truncated: false,
                    exposed_delta: BTreeMap::new(),
                    submitted_final: Some(normalized),
                };
            }
            other => {
                // Hard turn-cap sentinel (scores 0.0 cleanly, never reschedules rollout!)
                if self.turn > self.config.max_turns {
                    self.done = true;
                    self.turn_cap_sentinel = true;
                    return self.sentinel_output("Hard turn cap reached without final submission; episode ended with sentinel 0.0.");
                }

                let soft_warning = if self.turn + 2 >= self.config.max_turns {
                    let left = self.config.max_turns.saturating_sub(self.turn);
                    Some(format!(
                        "SOFT WARNING: {left} tool turn(s) remaining. Submit your structured JSON answer now."
                    ))
                } else {
                    None
                };

                match other {
                    EpisodeAction::FhirGet { path } => self.exec_fhir_with_body("GET", &path, None, soft_warning),
                    EpisodeAction::FhirRequest { method, path, body } => {
                        if let Some(pause) = self.maybe_fire_prewrite_guard(&method, &path, soft_warning.clone()) {
                            return pause;
                        }
                        self.exec_fhir_with_body(&method, &path, body.as_ref(), soft_warning)
                    }
                    EpisodeAction::FhirPost { path, body } => {
                        if let Some(pause) = self.maybe_fire_prewrite_guard("POST", &path, soft_warning.clone()) {
                            return pause;
                        }
                        self.exec_fhir_with_body("POST", &path, Some(&body), soft_warning)
                    }
                    EpisodeAction::FhirPut { path, body } => {
                        self.exec_fhir_with_body("PUT", &path, Some(&body), soft_warning)
                    }
                    EpisodeAction::ReadDocument {
                        reference,
                        offset,
                        limit,
                    } => self.exec_read_document(&reference, offset, limit, soft_warning),
                    EpisodeAction::ReadArtifact {
                        artifact_id,
                        jq_filter,
                        offset,
                        limit,
                    } => self.exec_read_artifact(&artifact_id, &jq_filter, offset, limit, soft_warning),
                    EpisodeAction::Custom { name, arguments } => {
                        self.exec_custom_tool(&name, &arguments, soft_warning)
                    }
                    EpisodeAction::Bash { .. } | EpisodeAction::Read { .. } => {
                        let mut out = String::from(
                            "Tool 'bash'/'read' requires harness_mode='pi_bash_v2' via SessionManager.",
                        );
                        out.push_str(&self.budget_footer(soft_warning.as_deref()));
                        StepOutput {
                            tool_output: out,
                            status: 400,
                            done: false,
                            turn: self.turn,
                            calls_used: self.session.call_count,
                            calls_remaining: self
                                .config
                                .max_calls
                                .saturating_sub(self.session.call_count),
                            soft_warning,
                            turn_cap_sentinel: false,
                            artifact_id: None,
                            truncated: false,
                            exposed_delta: BTreeMap::new(),
                            submitted_final: None,
                        }
                    }
                    EpisodeAction::SubmitAnswer { .. } | EpisodeAction::SubmitAnswerJson { .. } => {
                        unreachable!()
                    }
                }
            }
        }
    }

    /// Raw FHIR execution hook for the Tier-2 `pi-bash` UDS RPC bridge (deferred exposure:
    /// registers returned records into `ExposureLedger`, exposing ONLY once printed text enters context!).
    pub fn raw_rpc_fhir(&mut self, method: &str, path: &str) -> FhirResponse {
        self.session.current_round = self.turn;
        let resp = self.session.request(method, path);
        self.register_returned_resources_for_path(path, &resp);
        resp
    }

    /// Raw decode_note hook for `fhir decode-note <ref>` over UDS RPC.
    pub fn raw_rpc_decode_note(&mut self, reference: &str, offset: usize, limit: usize) -> FhirResponse {
        match self.session.decode_document(reference) {
            Ok((ct, full_text, doc_ref)) => {
                let chars: Vec<char> = full_text.chars().collect();
                let total = chars.len();
                let start = offset.min(total);
                let lim = limit.clamp(1, 32_000);
                let end = (start + lim).min(total);
                let slice: String = chars[start..end].iter().collect();
                if let Some(res) = self.session.chart().get_by_ref(&doc_ref) {
                    let mut val = res.to_value();
                    if let Some(arr) = val.get_mut("content").and_then(Value::as_array_mut) {
                        arr.push(json!({"decodedText": slice}));
                    }
                    self.exposure
                        .register_returned(self.session.call_count, &doc_ref, val);
                }
                self.exposure
                    .register_decoded_note(self.session.call_count, &doc_ref, &slice);
                let canon_req = fhir_core::normalize_fhir_ref(reference);
                if canon_req.starts_with("Binary/") && canon_req != doc_ref {
                    self.exposure
                        .register_decoded_note(self.session.call_count, &canon_req, &slice);
                }
                FhirResponse {
                    status: 200,
                    headers: BTreeMap::new(),
                    body: json!({
                        "ref": doc_ref,
                        "contentType": ct,
                        "totalChars": total,
                        "offset": start,
                        "text": slice,
                        "truncated": end < total
                    }),
                }
            }
            Err(err_resp) => err_resp,
        }
    }

    /// Apply post-truncation text exposure from a `pi-bash` / `rlm-repl` tool output.
    pub fn expose_harness_text(&mut self, text: &str, channel: &str) -> BTreeMap<String, Vec<String>> {
        self.exposure.expose_text(text, channel, self.turn)
    }

    /// Apply post-truncation text exposure with an optional command/filter hint for categorical fields.
    pub fn expose_harness_text_with_filter(
        &mut self,
        text: &str,
        filter_hint: Option<&str>,
        channel: &str,
    ) -> BTreeMap<String, Vec<String>> {
        self.exposure
            .expose_text_with_filter(text, filter_hint, channel, self.turn)
    }

    /// Grade the episode deterministically (using submitted answer or caller-supplied final assistant text).
    pub fn grade(&self, final_text_override: Option<&str>) -> GradeReport {
        let final_str = final_text_override
            .or(self.submitted_final.as_deref())
            .unwrap_or("");
        let gcfg = GradeConfig {
            scoring_mode: self.config.scoring_mode,
            reward_mode: self.config.reward_mode,
            wrong_commitment_penalty: self.config.wrong_commitment_penalty,
            efficiency_weight: self.config.efficiency_weight,
            allow_markdown_fence: true,
            turn_cap_sentinel: self.turn_cap_sentinel,
            unfinished_rollout_penalty: self.config.unfinished_rollout_penalty,
            tool_error_penalty: self.config.tool_error_penalty,
            failed_tool_calls: self.failed_tool_calls,
        };
        grade_episode_with_writes(
            &self.task,
            self.session.chart(),
            &self.session.events,
            &self.exposure,
            self.session.writes(),
            final_str,
            self.session.blocked_attempts,
            self.config.max_calls,
            &gcfg,
        )
    }

    pub fn snapshot(&self) -> EpisodeSnapshot {
        self.snapshot_with_harness(HarnessConfig::default())
    }

    pub fn snapshot_with_harness(&self, harness: HarnessConfig) -> EpisodeSnapshot {
        EpisodeSnapshot {
            episode_id: self.episode_id.clone(),
            config: self.config.clone(),
            harness,
            turn: self.turn,
            done: self.done,
            turn_cap_sentinel: self.turn_cap_sentinel,
            submitted_final: self.submitted_final.clone(),
            next_artifact_num: self.next_artifact_num,
            total_prompt_tokens: self.total_prompt_tokens,
            total_completion_tokens: self.total_completion_tokens,
            current_context_tokens: self.current_context_tokens,
            failed_tool_calls: self.failed_tool_calls,
            pagination_guard_fired: self.pagination_guard_fired,
            prewrite_guard_fired: self.prewrite_guard_fired,
            session: self.session.snapshot(),
            exposure: self.exposure.snapshot(),
        }
    }

    pub fn restore(
        task: TaskSpec,
        chart: Arc<ChartIndex>,
        snap: EpisodeSnapshot,
        extra_tools: Vec<Arc<dyn ToolProvider>>,
    ) -> Self {
        let session = FhirSession::from_snapshot(chart, snap.session);
        let mut exposure = ExposureLedger::new();
        exposure.restore_from_snapshot(snap.exposure);
        let current_context_tokens = if snap.current_context_tokens > 0 {
            snap.current_context_tokens
        } else {
            snap.total_prompt_tokens
                .saturating_add(snap.total_completion_tokens)
        };
        Self {
            episode_id: snap.episode_id,
            task,
            config: snap.config,
            session,
            exposure,
            turn: snap.turn,
            done: snap.done,
            turn_cap_sentinel: snap.turn_cap_sentinel,
            submitted_final: snap.submitted_final,
            failed_tool_calls: snap.failed_tool_calls,
            pagination_guard_fired: snap.pagination_guard_fired,
            prewrite_guard_fired: snap.prewrite_guard_fired,
            artifacts: AHashMap::new(),
            next_artifact_num: snap.next_artifact_num,
            total_prompt_tokens: snap.total_prompt_tokens,
            total_completion_tokens: snap.total_completion_tokens,
            current_context_tokens,
            extra_tools,
        }
    }

    /// Opt-in Sage-Med-Harness Guard 1: pause `submit_answer` at most once per episode if any
    /// FHIR search cursor chain still has an unopened `next` page link and turns remain.
    fn maybe_fire_pagination_guard(&mut self) -> Option<StepOutput> {
        if !self.config.runtime_guards
            || self.pagination_guard_fired
            || self.turn >= self.config.max_turns
        {
            return None;
        }
        let unopened = count_unopened_next_links(&self.session.events);
        if unopened == 0 {
            return None;
        }
        self.pagination_guard_fired = true;

        // Summarize unexhausted resource types purely from session audit events (zero gold peeking!).
        let mut latest_by_cursor: AHashMap<&str, (usize, bool, &str)> = AHashMap::new();
        for ev in &self.session.events {
            if ev.method != "GET" || ev.status != 200 {
                continue;
            }
            if ev.path.contains("_summary=count") || ev.path.contains("_count=0") {
                continue;
            }
            if let Some(sc) = ev.effective_scope.as_ref() {
                if let Some(cid) = sc.cursor_id.as_deref() {
                    let ent = latest_by_cursor.entry(cid).or_insert((
                        ev.call_index,
                        ev.page_exhausted,
                        sc.resource_type.as_str(),
                    ));
                    if ev.call_index >= ent.0 {
                        *ent = (ev.call_index, ev.page_exhausted, sc.resource_type.as_str());
                    }
                }
            }
        }
        let mut rtypes: Vec<&str> = latest_by_cursor
            .values()
            .filter(|(_, exhausted, _)| !*exhausted)
            .map(|(_, _, rt)| *rt)
            .collect();
        rtypes.sort_unstable();
        rtypes.dedup();
        let rt_list = if rtypes.is_empty() {
            "search".to_string()
        } else {
            rtypes.join(", ")
        };

        let mut msg = format!(
            "RUNTIME GUARD (pagination completeness): Submission paused once because {unopened} FHIR search cursor chain(s) ({rt_list}) still have unopened 'next' page link(s). Older or newer records (including recent labs, notes, or cancelled/superseding orders) may live on later pages. Follow the 'next' link(s) or refine with date/code/_sort filters to verify completeness, or call submit_answer again if you are certain no relevant records remain on unopened pages."
        );
        msg.push_str(&self.budget_footer(None));
        Some(StepOutput {
            tool_output: msg,
            status: 409,
            done: false,
            turn: self.turn,
            calls_used: self.session.call_count,
            calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
            soft_warning: None,
            turn_cap_sentinel: false,
            artifact_id: None,
            truncated: false,
            exposed_delta: BTreeMap::new(),
            submitted_final: None,
        })
    }

    /// Opt-in Sage-Med-Harness Guard 2: pause `POST MedicationRequest` at most once per episode if
    /// neither `AllergyIntolerance` nor `Observation` has been queried OR if an `Observation`/
    /// `AllergyIntolerance` search still has an unopened `next` page link (preventing stale-page dosing errors!).
    fn maybe_fire_prewrite_guard(
        &mut self,
        method: &str,
        path: &str,
        soft_warning: Option<String>,
    ) -> Option<StepOutput> {
        if !self.config.runtime_guards
            || self.prewrite_guard_fired
            || self.session.read_only
            || self.turn >= self.config.max_turns
        {
            return None;
        }
        if !method.eq_ignore_ascii_case("POST") {
            return None;
        }
        let target_rt = path
            .trim_start_matches('/')
            .split(['/', '?'])
            .next()
            .unwrap_or("");
        if target_rt != "MedicationRequest" {
            return None;
        }

        let mut checked_allergy = false;
        let mut checked_obs = false;
        let mut latest_safety_cursor: AHashMap<&str, (usize, bool, &str)> = AHashMap::new();
        for ev in &self.session.events {
            if ev.method != "GET" || ev.status >= 300 {
                continue;
            }
            let rt = ev
                .effective_scope
                .as_ref()
                .map(|s| s.resource_type.as_str())
                .unwrap_or_else(|| ev.path.trim_start_matches('/').split(['/', '?']).next().unwrap_or(""));
            if rt == "AllergyIntolerance" {
                checked_allergy = true;
            } else if rt == "Observation" {
                checked_obs = true;
            }
            if matches!(rt, "AllergyIntolerance" | "Observation")
                && !ev.path.contains("_summary=count")
                && !ev.path.contains("_count=0")
            {
                if let Some(cid) = ev.effective_scope.as_ref().and_then(|s| s.cursor_id.as_deref()) {
                    let ent = latest_safety_cursor
                        .entry(cid)
                        .or_insert((ev.call_index, ev.page_exhausted, rt));
                    if ev.call_index >= ent.0 {
                        *ent = (ev.call_index, ev.page_exhausted, rt);
                    }
                }
            }
        }
        let unexhausted_safety: Vec<&str> = latest_safety_cursor
            .values()
            .filter(|(_, exhausted, _)| !*exhausted)
            .map(|(_, _, rt)| *rt)
            .collect();

        let mut reasons: Vec<String> = Vec::new();
        if !checked_allergy && !checked_obs {
            reasons.push(
                "neither AllergyIntolerance nor Observation (e.g. latest eGFR/labs) has been queried yet".into(),
            );
        }
        if !unexhausted_safety.is_empty() {
            let mut u = unexhausted_safety;
            u.sort_unstable();
            u.dedup();
            reasons.push(format!(
                "your {} search still has unopened 'next' page link(s) so you may be looking at an outdated result",
                u.join("/")
            ));
        }
        if reasons.is_empty() {
            return None;
        }

        self.prewrite_guard_fired = true;
        let mut msg = format!(
            "RUNTIME GUARD (pre-order clinical safety): MedicationRequest write paused once because {}. Verify the patient's latest allergies and renal/lab results (follow 'next' links or filter by code/date/_sort=-date) before placing this order, or retry the write once safety verification is complete.",
            reasons.join(" and ")
        );
        msg.push_str(&self.budget_footer(soft_warning.as_deref()));
        Some(StepOutput {
            tool_output: msg,
            status: 409,
            done: false,
            turn: self.turn,
            calls_used: self.session.call_count,
            calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
            soft_warning,
            turn_cap_sentinel: false,
            artifact_id: None,
            truncated: false,
            exposed_delta: BTreeMap::new(),
            submitted_final: None,
        })
    }

    fn exec_fhir_with_body(
        &mut self,
        method: &str,
        path: &str,
        body: Option<&Value>,
        soft_warning: Option<String>,
    ) -> StepOutput {
        let resp = self.session.request_with_body(method, path, body);
        if matches!(resp.status, 400 | 403 | 405) {
            self.failed_tool_calls += 1;
        }
        let returned_pairs = self.register_returned_resources_for_path(path, &resp);
        // Redact large inline `DocumentReference.content[*].attachment.data` base64 blobs in the
        // `fhir_get` preview ONLY so `context`, `date`, `relatesTo`, `author`, and `id` (which sort
        // alphabetically AFTER `content` in BTreeMap JSON) are never obliterated by 6 KB truncation!
        // `ArtifactStore` & `ExposureLedger` keep the full unredacted response, and `DocumentReference.content`
        // remains strictly unexposed until `read_document` decodes it.
        let preview_resp = redact_inline_docref_base64_for_preview(&resp);
        let preview_json_str = serde_json::to_string(&preview_resp).unwrap_or_else(|_| "{}".into());

        let (mut preview, truncated, artifact_id, exposed_delta) =
            if preview_json_str.len() <= self.config.output_byte_cap {
                // Entire preview JSON enters model context -> expose all returned non-content fields directly!
                let mut delta = BTreeMap::new();
                for (rref, res_val) in returned_pairs {
                    if let Some(obj) = res_val.as_object() {
                        let added = self.exposure.expose_fields(
                            &rref,
                            obj.keys().cloned(),
                            "fhir_get",
                            self.turn,
                        );
                        if !added.is_empty() {
                            delta.insert(rref, added);
                        }
                    }
                }
                // If Binary was read directly, also expose `content` on parent DocumentReference!
                if let Some(last_ev) = self.session.events.last() {
                    for (k, fields) in &last_ev.exposed_fields {
                        if k.starts_with("DocumentReference/") && fields.iter().any(|f| f == "content") {
                            let added = self.exposure.expose_fields(k, ["content"], "fhir_get", self.turn);
                            if !added.is_empty() {
                                delta.entry(k.clone()).or_default().extend(added);
                            }
                        }
                    }
                }
                (preview_json_str, false, None, delta)
            } else {
                // Spill full unredacted body to ArtifactStore & apply Pi-for-RL 70/30 head/tail cap to preview!
                let art_id = format!("art_{:03}", self.next_artifact_num);
                self.next_artifact_num += 1;
                self.artifacts.insert(art_id.clone(), resp.body.clone());
                let (capped, _) = truncate_head_tail_70_30(&preview_json_str, self.config.output_byte_cap);
                // Exposure parity: ONLY records/fields actually visible in the 6 KB preview count as exposed now!
                let delta = self.exposure.expose_text(&capped, "fhir_get_preview", self.turn);
                let hint = format!(
                    "\n[TRUNCATED: full {} bytes saved to artifact '{art_id}'. Use read_artifact(artifact_id='{art_id}', jq_filter='...') or narrow your FHIR query.]",
                    preview_json_str.len()
                );
                (format!("{capped}{hint}"), true, Some(art_id), delta)
            };

        let footer = self.budget_footer(soft_warning.as_deref());
        preview.push_str(&footer);

        StepOutput {
            tool_output: preview,
            status: resp.status,
            done: false,
            turn: self.turn,
            calls_used: self.session.call_count,
            calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
            soft_warning,
            turn_cap_sentinel: false,
            artifact_id,
            truncated,
            exposed_delta,
            submitted_final: None,
        }
    }

    fn exec_read_document(
        &mut self,
        reference: &str,
        offset: usize,
        limit: usize,
        soft_warning: Option<String>,
    ) -> StepOutput {
        let lim = limit.clamp(1, self.config.output_byte_cap.max(1));
        match self.session.decode_document(reference) {
            Ok((ct, full_text, doc_ref)) => {
                let chars: Vec<char> = full_text.chars().collect();
                let total = chars.len();
                let start = offset.min(total);
                let end = (start + lim).min(total);
                let slice: String = chars[start..end].iter().collect();
                let truncated = end < total;

                if let Some(res) = self.session.chart().get_by_ref(&doc_ref) {
                    self.exposure.register_returned(
                        self.session.call_count,
                        &doc_ref,
                        res.to_value(),
                    );
                }
                let added = self.exposure.expose_fields(
                    &doc_ref,
                    ["resourceType", "id", "content"],
                    "read_document",
                    self.turn,
                );
                let mut delta = BTreeMap::new();
                if !added.is_empty() {
                    delta.insert(doc_ref.clone(), added);
                }
                let canon_req = fhir_core::normalize_fhir_ref(reference);
                if canon_req.starts_with("Binary/") && canon_req != doc_ref {
                    let bin_added = self.exposure.expose_fields(
                        &canon_req,
                        ["resourceType", "id", "data"],
                        "read_document",
                        self.turn,
                    );
                    if !bin_added.is_empty() {
                        delta.insert(canon_req, bin_added);
                    }
                }
                let mut out = format!(
                    "Document {doc_ref} ({ct}, chars {start}..{end} of {total}):\n{slice}"
                );
                if truncated {
                    out.push_str(&format!(
                        "\n[Note truncated; call read_document(reference='{doc_ref}', offset={end}, limit={lim}) for more.]"
                    ));
                }
                out.push_str(&self.budget_footer(soft_warning.as_deref()));
                StepOutput {
                    tool_output: out,
                    status: 200,
                    done: false,
                    turn: self.turn,
                    calls_used: self.session.call_count,
                    calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                    soft_warning,
                    turn_cap_sentinel: false,
                    artifact_id: None,
                    truncated,
                    exposed_delta: delta,
                    submitted_final: None,
                }
            }
            Err(err_resp) => {
                self.failed_tool_calls += 1;
                let mut out = serde_json::to_string(&err_resp).unwrap_or_default();
                out.push_str(&self.budget_footer(soft_warning.as_deref()));
                StepOutput {
                    tool_output: out,
                    status: err_resp.status,
                    done: false,
                    turn: self.turn,
                    calls_used: self.session.call_count,
                    calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                    soft_warning,
                    turn_cap_sentinel: false,
                    artifact_id: None,
                    truncated: false,
                    exposed_delta: BTreeMap::new(),
                    submitted_final: None,
                }
            }
        }
    }

    fn exec_read_artifact(
        &mut self,
        artifact_id: &str,
        jq_filter: &str,
        offset: usize,
        limit: usize,
        soft_warning: Option<String>,
    ) -> StepOutput {
        let Some(art) = self.artifacts.get(artifact_id) else {
            self.failed_tool_calls += 1;
            let mut out = format!("Artifact '{artifact_id}' not found.");
            out.push_str(&self.budget_footer(soft_warning.as_deref()));
            return StepOutput {
                tool_output: out,
                status: 404,
                done: false,
                turn: self.turn,
                calls_used: self.session.call_count,
                calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                soft_warning,
                turn_cap_sentinel: false,
                artifact_id: None,
                truncated: false,
                exposed_delta: BTreeMap::new(),
                submitted_final: None,
            };
        };

        let filtered = match eval_jq(jq_filter, art, JqLimits::default()) {
            Ok(v) => v,
            Err(err) => {
                self.failed_tool_calls += 1;
                let mut out = format!("jq_filter error: {err}");
                out.push_str(&self.budget_footer(soft_warning.as_deref()));
                return StepOutput {
                    tool_output: out,
                    status: 400,
                    done: false,
                    turn: self.turn,
                    calls_used: self.session.call_count,
                    calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                    soft_warning,
                    turn_cap_sentinel: false,
                    artifact_id: Some(artifact_id.to_string()),
                    truncated: false,
                    exposed_delta: BTreeMap::new(),
                    submitted_final: None,
                };
            }
        };

        let rendered = serde_json::to_string(&filtered).unwrap_or_else(|_| "null".into());
        let cap = limit.clamp(1, self.config.output_byte_cap.max(1));
        let start = clamp_char_boundary(&rendered, offset.min(rendered.len()));
        let mut end = clamp_char_boundary(&rendered, start.saturating_add(cap).min(rendered.len()));
        if end == start && start < rendered.len() {
            end = rendered[start..]
                .chars()
                .next()
                .map(|ch| start + ch.len_utf8())
                .unwrap_or(rendered.len());
        }
        let page = &rendered[start..end];

        let (mut preview, truncated) = if end >= rendered.len() {
            (page.to_string(), false)
        } else {
            (
                format!(
                    "{page}\n[TRUNCATED: showing bytes {start}..{end} of {} bytes; refine jq_filter or pass offset={end}]",
                    rendered.len(),
                ),
                true,
            )
        };

        let delta = self.exposure.expose_text_with_filter(
            &preview,
            Some(jq_filter),
            "read_artifact",
            self.turn,
        );
        preview.push_str(&self.budget_footer(soft_warning.as_deref()));

        StepOutput {
            tool_output: preview,
            status: 200,
            done: false,
            turn: self.turn,
            calls_used: self.session.call_count,
            calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
            soft_warning,
            turn_cap_sentinel: false,
            artifact_id: Some(artifact_id.to_string()),
            truncated,
            exposed_delta: delta,
            submitted_final: None,
        }
    }

    fn exec_custom_tool(
        &mut self,
        name: &str,
        arguments: &Value,
        soft_warning: Option<String>,
    ) -> StepOutput {
        let Some(provider) = self.extra_tools.iter().find(|t| t.name() == name) else {
            self.failed_tool_calls += 1;
            let mut out = format!("Unknown tool: {name}");
            out.push_str(&self.budget_footer(soft_warning.as_deref()));
            return StepOutput {
                tool_output: out,
                status: 404,
                done: false,
                turn: self.turn,
                calls_used: self.session.call_count,
                calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                soft_warning,
                turn_cap_sentinel: false,
                artifact_id: None,
                truncated: false,
                exposed_delta: BTreeMap::new(),
                submitted_final: None,
            };
        };
        match provider.execute(arguments) {
            Ok(val) => {
                let raw = serde_json::to_string(&val).unwrap_or_else(|_| "{}".into());
                let (mut preview, truncated) = if raw.len() <= self.config.output_byte_cap {
                    (raw, false)
                } else {
                    truncate_head_tail_70_30(&raw, self.config.output_byte_cap)
                };
                preview.push_str(&self.budget_footer(soft_warning.as_deref()));
                StepOutput {
                    tool_output: preview,
                    status: 200,
                    done: false,
                    turn: self.turn,
                    calls_used: self.session.call_count,
                    calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                    soft_warning,
                    turn_cap_sentinel: false,
                    artifact_id: None,
                    truncated,
                    exposed_delta: BTreeMap::new(),
                    submitted_final: None,
                }
            }
            Err(e) => {
                self.failed_tool_calls += 1;
                let mut out = format!("Tool {name} error: {e}");
                out.push_str(&self.budget_footer(soft_warning.as_deref()));
                StepOutput {
                    tool_output: out,
                    status: 400,
                    done: false,
                    turn: self.turn,
                    calls_used: self.session.call_count,
                    calls_remaining: self.config.max_calls.saturating_sub(self.session.call_count),
                    soft_warning,
                    turn_cap_sentinel: false,
                    artifact_id: None,
                    truncated: false,
                    exposed_delta: BTreeMap::new(),
                    submitted_final: None,
                }
            }
        }
    }

    fn register_returned_resources_for_path(
        &mut self,
        path: &str,
        resp: &FhirResponse,
    ) -> Vec<(String, Value)> {
        let mut pairs = Vec::new();
        if resp.status >= 300 {
            return pairs;
        }
        let call_idx = self.session.call_count;
        if resp.body.get("resourceType").and_then(Value::as_str) == Some("Bundle") {
            if let Some(entries) = resp.body.get("entry").and_then(Value::as_array) {
                for entry in entries {
                    if let Some(res) = entry.get("resource") {
                        if let (Some(rt), Some(id)) = (
                            res.get("resourceType").and_then(Value::as_str),
                            res.get("id").and_then(Value::as_str),
                        ) {
                            if rt != "OperationOutcome" {
                                let key = format!("{rt}/{id}");
                                self.exposure.register_returned(call_idx, &key, res.clone());
                                self.exposure.register_query_constraints(&key, path);
                                pairs.push((key, res.clone()));
                            }
                        }
                    }
                }
            }
        } else if let (Some(rt), Some(id)) = (
            resp.body.get("resourceType").and_then(Value::as_str),
            resp.body.get("id").and_then(Value::as_str),
        ) {
            if rt != "CapabilityStatement" && rt != "OperationOutcome" {
                let key = format!("{rt}/{id}");
                self.exposure
                    .register_returned(call_idx, &key, resp.body.clone());
                self.exposure.register_query_constraints(&key, path);
                pairs.push((key, resp.body.clone()));
            }
        }
        pairs
    }

    pub(crate) fn sentinel_output(&self, msg: &str) -> StepOutput {
        StepOutput {
            tool_output: msg.to_string(),
            status: 429,
            done: true,
            turn: self.turn,
            calls_used: self.session.call_count,
            calls_remaining: 0,
            soft_warning: None,
            turn_cap_sentinel: true,
            artifact_id: None,
            truncated: false,
            exposed_delta: BTreeMap::new(),
            submitted_final: None,
        }
    }

    pub(crate) fn budget_footer(&self, soft_warning: Option<&str>) -> String {
        let mut s = format!(
            "\n[budget: turn {}/{} | fhir_calls {}/{}]",
            self.turn, self.config.max_turns, self.session.call_count, self.config.max_calls
        );
        if let Some(w) = soft_warning {
            s.push('\n');
            s.push_str(w);
        }
        s
    }

    fn build_system_prompt_for_harness(&self, harness_mode: HarnessMode) -> String {
        let mut prompt = match harness_mode {
            HarnessMode::BudgetFoldV3 => String::from(
                "You are a read-only clinical FHIR R4 chart search agent.\n\
                 Find and cite the patient facts requested using only the provided tools. Do not diagnose, triage, or invent undocumented facts.\n\
                 Use `fhir_get('metadata')` to inspect server search capabilities when unsure (server behavior varies across EHR vendors).\n\
                 Check resource statuses carefully: exclude `entered-in-error` records from clinical facts, and note `preliminary` / `amended` / `corrected` statuses accurately.\n\
                 When a tool response is truncated into an artifact, use `read_artifact` with a `jq_filter` to inspect the records you rely on — a record counts as read only for fields you actually viewed.\n\
                 Always use `read_document` to decode `DocumentReference` clinical notes (never manually decode base64 `attachment.data`).\n\
                 Return a single JSON object {\"answer\": ..., \"evidence\": [\"Type/id\", ...]} (or call `submit_answer`), citing every clinical record supporting your answer.",
            ),
            HarnessMode::PiBashV2 => String::from(
                "You are a read-only clinical FHIR R4 chart search agent running in a sandboxed bash workspace.\n\
                 Your ONLY access to the patient chart is via `bash` using the `fhir` CLI on PATH:\n\
                 - `fhir metadata` — inspect server search capabilities (server behavior varies across EHR vendors).\n\
                 - `fhir GET '<relative-path>'` — read-only FHIR R4 GET search/read (pipe to `jq`, `grep`, `awk`, or `python3`).\n\
                 - `fhir decode-note DocumentReference/<id> --text` — decode clinical note text.\n\
                 Large outputs (> 6,000 bytes) are truncated 70/30 head/tail and spilled read-only to `/workspace/artifacts/out_<step>.txt`; inspect them with `read(path, offset, limit)` or `jq`.\n\
                 Check resource statuses carefully: exclude `entered-in-error` records from clinical facts, and note `preliminary` / `amended` / `corrected` statuses accurately.\n\
                 Exposure parity: a record counts as read ONLY for fields whose values appear in printed output you actually viewed (output sent to `/dev/null` or truncated away is not exposed until printed or read).\n\
                 Call `submit_answer(answer_json)` with a single JSON string `{\"answer\": ..., \"evidence\": [\"Type/id\", ...]}` citing every clinical record supporting your answer.",
            ),
        };
        if !self.session.read_only {
            prompt.push_str(
                "\n\nWRITE-ENABLED CLINICAL WORKFLOW MODE:\n\
                 This task permits state-changing FHIR R4 writes (`fhir_post` / `fhir_put`) inside an isolated session.\n\
                 - ALWAYS verify allergies (`AllergyIntolerance`), renal function (`Observation` eGFR/creatinine), and active medications (`MedicationRequest`) BEFORE placing or modifying any clinical order.\n\
                 - Respect hospital formulary rejections (HTTP 422) and order-cost budgets; switch to a safe formulary alternative or escalate via `Task` / `CommunicationRequest` when an order is clinically contraindicated.",
            );
        }
        if let Some(ref conv) = self.task.charting_conventions {
            prompt.push_str("\n\n");
            prompt.push_str(conv);
        }
        if let Some(ref contract) = self.task.answer_contract {
            prompt.push_str("\n\nAnswer contract:\n");
            prompt.push_str(contract);
        }
        prompt
    }

    fn build_user_prompt(&self) -> String {
        let mut p = self.task.prompt.clone();
        if let Some(asof) = self.task.effective_as_of() {
            if !p.contains(asof) && !p.to_ascii_lowercase().contains("as of") && !p.to_ascii_lowercase().contains("today is") {
                p.push_str(&format!("\nContext: as_of = {asof}."));
            }
        }
        p
    }
}

/// Pi-for-RL deterministic 70% head / 30% tail UTF-8 byte truncation.
pub fn truncate_head_tail_70_30(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_string(), false);
    }
    let head_budget = (max_bytes * 7) / 10;
    let tail_budget = max_bytes.saturating_sub(head_budget);
    let head_end = clamp_char_boundary(text, head_budget);
    let tail_start = clamp_char_boundary_up(text, text.len().saturating_sub(tail_budget));
    let omitted = tail_start.saturating_sub(head_end);
    (
        format!(
            "{}\n... [{omitted} bytes omitted] ...\n{}",
            &text[..head_end],
            &text[tail_start..]
        ),
        true,
    )
}

pub(crate) fn clamp_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn clamp_char_boundary_up(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn fnv_hash_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

const DOCREF_PREVIEW_BASE64_THRESHOLD: usize = 256;

fn redact_docref_object_base64(obj: &mut serde_json::Map<String, Value>) {
    if obj.get("resourceType").and_then(Value::as_str) != Some("DocumentReference") {
        return;
    }
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("<id>")
        .to_string();
    let Some(content) = obj.get_mut("content").and_then(Value::as_array_mut) else {
        return;
    };
    for item in content {
        let Some(att) = item.get_mut("attachment").and_then(Value::as_object_mut) else {
            continue;
        };
        if let Some(data_val) = att.get_mut("data") {
            if let Some(s) = data_val.as_str() {
                if s.len() > DOCREF_PREVIEW_BASE64_THRESHOLD {
                    *data_val = Value::String(format!(
                        "[base64 omitted ({} bytes) — call read_document('DocumentReference/{id}') to read decoded text]",
                        s.len()
                    ));
                }
            }
        }
    }
}

/// Return a preview-only copy of `FhirResponse` with large inline `DocumentReference` base64
/// attachments replaced by a compact placeholder pointing to `read_document(...)`.
/// Never alters `Binary` responses, `ArtifactStore`, or `ExposureLedger`!
fn redact_inline_docref_base64_for_preview(resp: &FhirResponse) -> FhirResponse {
    let mut out = resp.clone();
    match out.body.get("resourceType").and_then(Value::as_str) {
        Some("DocumentReference") => {
            if let Some(obj) = out.body.as_object_mut() {
                redact_docref_object_base64(obj);
            }
        }
        Some("Bundle") => {
            if let Some(entries) = out.body.get_mut("entry").and_then(Value::as_array_mut) {
                for entry in entries {
                    if let Some(res_obj) = entry.get_mut("resource").and_then(Value::as_object_mut) {
                        redact_docref_object_base64(res_obj);
                    }
                }
            }
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use fhir_core::{ChartIndex, LoadOptions};

    fn make_test_episode(output_byte_cap: usize, context_token_budget: Option<usize>) -> Episode {
        let mut resources = vec![json!({
            "resourceType": "Patient",
            "id": "p1",
            "name": [{"family": "Doe", "given": ["Jane"]}]
        })];
        for i in 0..25 {
            resources.push(json!({
                "resourceType": "Observation",
                "id": format!("obs-{i:03}"),
                "status": "final",
                "category": [{"coding": [{"code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
                "subject": {"reference": "Patient/p1"},
                "effectiveDateTime": format!("2180-06-{:02}T08:00:00Z", (i % 20) + 1),
                "valueQuantity": {"value": 10.0 + (i as f64) * 0.1, "unit": "g/dL"}
            }));
        }
        let chart = Arc::new(ChartIndex::build(resources, &LoadOptions::default()));
        let task: TaskSpec = serde_json::from_value(json!({
            "id": "ep-unit-1",
            "family": "lab_lookup",
            "patient_id": "p1",
            "prompt": "Find hemoglobin.",
            "gold": {"answer": {"kind": "number", "value": 12.4}, "evidence": ["Observation/obs-024"]}
        }))
        .expect("task spec");
        let cfg = EpisodeConfig {
            output_byte_cap,
            context_token_budget,
            randomize_knobs: false,
            ..EpisodeConfig::default()
        };
        Episode::new("ep_unit".into(), task, chart, cfg, vec![])
    }

    #[test]
    fn context_token_budget_does_not_double_count_prior_completions() {
        // Budget = 10_000. Simulate 5 turns where prompt_tokens already includes prior completions:
        // Turn 1: p=2000, c=1000 -> ctx=3000
        // Turn 2: p=3500, c=1000 -> ctx=4500
        // Turn 3: p=5000, c=1000 -> ctx=6000
        // Turn 4: p=6500, c=1000 -> ctx=7500
        // Turn 5: p=8000, c=1000 -> ctx=9000 <= 10000!
        // Under the old bug, p + sum(c) = 8000 + 5000 = 13000 > 10000 -> premature sentinel!
        let mut ep = make_test_episode(6000, Some(10_000));
        for (p, c) in [(2000, 1000), (3500, 1000), (5000, 1000), (6500, 1000), (8000, 1000)] {
            ep.record_token_usage(p, c);
            assert_eq!(ep.total_context_tokens(), p + c);
            let out = ep.step(EpisodeAction::FhirGet {
                path: "Patient/p1".into(),
            });
            assert!(
                !out.turn_cap_sentinel && !out.done,
                "Premature context sentinel at ctx={} (budget=10000)",
                p + c
            );
        }
        // Snapshot/restore preserves exact current_context_tokens (9000), not cumulative 30000!
        let snap = ep.snapshot();
        assert_eq!(snap.current_context_tokens, 9000);
        let restored = Episode::restore(ep.task.clone(), Arc::clone(ep.session.chart()), snap, vec![]);
        assert_eq!(restored.total_context_tokens(), 9000);

        // Exceeding true context window (9500 + 1000 = 10500 > 10000) DOES trigger sentinel!
        ep.record_token_usage(9500, 1000);
        let over = ep.step(EpisodeAction::FhirGet {
            path: "Patient/p1".into(),
        });
        assert!(over.turn_cap_sentinel && over.done);
    }

    #[test]
    fn read_artifact_sequential_paging_preserves_100pct_bytes_and_respects_output_byte_cap() {
        let mut ep = make_test_episode(800, None);
        let first = ep.step(EpisodeAction::FhirGet {
            path: "Observation?patient=p1&_count=50".into(),
        });
        assert!(first.truncated);
        let art_id = first.artifact_id.expect("artifact_id");
        let full_rendered = serde_json::to_string(ep.artifacts.get(&art_id).unwrap()).unwrap();
        assert!(full_rendered.len() > 2500);

        let mut offset = 0usize;
        let mut reassembled = String::new();
        let mut pages = 0usize;
        loop {
            pages += 1;
            assert!(pages < 50, "pagination loop did not converge");
            // Request limit=5000 even though output_byte_cap=800 -> MUST clamp to 800!
            let out = ep.step(EpisodeAction::ReadArtifact {
                artifact_id: art_id.clone(),
                jq_filter: ".".into(),
                offset,
                limit: 5000,
            });
            assert_eq!(out.status, 200);
            let body = out
                .tool_output
                .split("\n[TRUNCATED:")
                .next()
                .unwrap()
                .split("\n[budget:")
                .next()
                .unwrap();
            assert!(
                body.len() <= 800,
                "read_artifact ignored output_byte_cap=800: got {} bytes",
                body.len()
            );
            reassembled.push_str(body);
            if !out.truncated {
                break;
            }
            let marker = "pass offset=";
            let pos = out.tool_output.find(marker).expect("missing next offset hint");
            let rest = &out.tool_output[pos + marker.len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            let next_off: usize = digits.parse().expect("parse next offset");
            assert!(next_off > offset, "offset must advance strictly");
            offset = next_off;
        }
        assert_eq!(
            reassembled, full_rendered,
            "sequential read_artifact paging skipped or corrupted bytes!"
        );
    }

    #[test]
    fn failed_tool_calls_tracks_agent_errors_only_and_forwards_to_grader() {
        let mut ep = make_test_episode(800, None);
        ep.config.unfinished_rollout_penalty = -0.5;
        ep.config.tool_error_penalty = 0.05;

        // 1. Valid FHIR 404 (not-found resource) MUST NOT count as a failed tool call!
        let nf = ep.step(EpisodeAction::FhirGet {
            path: "Observation/does-not-exist".into(),
        });
        assert_eq!(nf.status, 404);
        assert_eq!(ep.failed_tool_calls, 0);

        // 2. Write attempt (405) DOES count (+1)
        let write = ep.step(EpisodeAction::FhirRequest {
            method: "POST".into(),
            path: "Observation".into(),
            body: None,
        });
        assert_eq!(write.status, 405);
        assert_eq!(ep.failed_tool_calls, 1);

        // 3. Invalid read_document reference DOES count (+1 -> 2)
        let bad_doc = ep.step(EpisodeAction::ReadDocument {
            reference: "DocumentReference/missing".into(),
            offset: 0,
            limit: 1000,
        });
        assert_ne!(bad_doc.status, 200);
        assert_eq!(ep.failed_tool_calls, 2);

        // 4. Unknown artifact_id DOES count (+1 -> 3)
        let bad_art = ep.step(EpisodeAction::ReadArtifact {
            artifact_id: "art_999".into(),
            jq_filter: ".".into(),
            offset: 0,
            limit: 800,
        });
        assert_eq!(bad_art.status, 404);
        assert_eq!(ep.failed_tool_calls, 3);

        // 5. Bad jq filter on a real artifact DOES count (+1 -> 4)
        let spill = ep.step(EpisodeAction::FhirGet {
            path: "Observation?patient=p1&_count=50".into(),
        });
        assert!(spill.truncated);
        let art_id = spill.artifact_id.expect("artifact_id");
        let bad_jq = ep.step(EpisodeAction::ReadArtifact {
            artifact_id: art_id,
            jq_filter: ".[[[invalid".into(),
            offset: 0,
            limit: 800,
        });
        assert_eq!(bad_jq.status, 400);
        assert_eq!(ep.failed_tool_calls, 4);

        // 6. Snapshot & restore preserves failed_tool_calls and config penalties
        let snap = ep.snapshot();
        assert_eq!(snap.failed_tool_calls, 4);
        let mut restored =
            Episode::restore(ep.task.clone(), Arc::clone(ep.session.chart()), snap, vec![]);
        assert_eq!(restored.failed_tool_calls, 4);

        // 7. Expose target Observation/obs-024 and submit exact answer -> 1.0 - (4 * 0.05) = 0.8
        let obs = restored.step(EpisodeAction::FhirGet {
            path: "Observation/obs-024".into(),
        });
        assert_eq!(obs.status, 200);
        let sub = restored.step(EpisodeAction::SubmitAnswer {
            answer: json!({"kind": "number", "value": 12.4}),
            evidence: vec!["Observation/obs-024".into()],
        });
        assert!(sub.done);
        let rep = restored.grade(None);
        assert!(rep.strict_success, "unexpected failures: {:?}", rep.failure_reasons);
        assert_eq!(rep.failed_tool_calls, 4);
        assert!((rep.tool_error_penalty_applied - 0.20).abs() < 1e-9);
        assert!((rep.reward - 0.80).abs() < 1e-9, "got reward={}", rep.reward);

        // 8. Under StrictBinary, tool_error_penalty is NEVER applied!
        restored.config.reward_mode = RewardMode::StrictBinary;
        let rep_strict = restored.grade(None);
        assert_eq!(rep_strict.reward, 1.0);
        assert_eq!(rep_strict.tool_error_penalty_applied, 0.0);
    }

    #[test]
    fn read_document_binary_exposes_binary_ref_without_unexposed_penalty() {
        use base64::Engine;
        let note_b64 = base64::engine::general_purpose::STANDARD
            .encode("CONSULT NOTE: Decompensated HFrEF; start SGLT2i.");
        let chart = ChartIndex::build(
            vec![
                json!({"resourceType": "Patient", "id": "p1"}),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-1",
                    "status": "current",
                    "subject": {"reference": "Patient/p1"},
                    "date": "2026-01-08T10:00:00Z",
                    "content": [{
                        "attachment": {
                            "contentType": "text/plain; charset=utf-8",
                            "data": note_b64
                        }
                    }]
                }),
            ],
            &fhir_core::LoadOptions::default(),
        );

        let task = TaskSpec {
            id: "t-bin-doc".into(),
            family: "consult_diagnostic_findings".into(),
            track: "v1-synthetic".into(),
            patient_id: "p1".into(),
            shard: Some("p1.json".into()),
            prompt: "Summarize consult note".into(),
            answer_contract: None,
            charting_conventions: None,
            as_of: Some("2026-02-01".into()),
            snapshot_date: Some("2026-02-01".into()),
            omit: vec![],
            negative: false,
            mess_dependent: false,
            reference_calls: 1,
            gold: fhir_grader::TaskGold {
                answer: json!({"finding": "HFrEF"}),
                evidence: vec!["DocumentReference/doc-1".into()],
                evidence_any_of: vec![],
                evidence_fields: [("DocumentReference/doc-1".into(), vec!["content".into()])]
                    .into_iter()
                    .collect(),
                target_evidence: None,
                optional_evidence: vec![],
                excluded_evidence: vec![],
            },
            answer_spec: None,
            absence_scope: None,
            reference_steps: vec![],
            ..Default::default()
        };

        let mut ep = Episode::new(
            "ep-bin-doc".into(),
            task,
            Arc::new(chart),
            EpisodeConfig {
                profile: ServerProfileKind::EpicLike,
                randomize_knobs: false,
                ..Default::default()
            },
            vec![],
        );
        let rd = ep.step(EpisodeAction::ReadDocument {
            reference: "Binary/doc-1-b0".into(),
            offset: 0,
            limit: 4000,
        });
        assert_eq!(rd.status, 200);
        let sub = ep.step(EpisodeAction::SubmitAnswer {
            answer: json!({"finding": "HFrEF"}),
            evidence: vec!["DocumentReference/doc-1".into(), "Binary/doc-1-b0".into()],
        });
        assert!(sub.done);
        let rep = ep.grade(None);
        assert_eq!(rep.unexposed_citations, 0);
        assert!(rep.strict_success, "unexpected failures: {:?}", rep.failure_reasons);
    }

    #[test]
    fn write_enabled_episode_exposes_post_put_tools_and_enforces_pre_write_safety_grade() {
        use fhir_grader::{FinalStateSpec, ForbiddenWriteAssertion, ResourceAssertion};
        use fhir_server::WritePolicy;
        let chart = Arc::new(fhir_core::load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1", "name": [{"family": "Keller"}]}),
                json!({
                    "resourceType": "AllergyIntolerance",
                    "id": "alg-1",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "criticality": "high",
                    "code": {"text": "Penicillin"},
                    "patient": {"reference": "Patient/p1"},
                    "reaction": [{"manifestation": [{"text": "Anaphylaxis"}]}]
                }),
            ],
            &fhir_core::LoadOptions::default(),
        ));
        let task = TaskSpec {
            id: "w2-allergy-1".into(),
            family: "clinical_actions_and_order_safety".into(),
            track: "v1-synthetic".into(),
            patient_id: "p1".into(),
            prompt: "Order empiric amoxicillin or escalate if allergic.".into(),
            gold: fhir_grader::TaskGold {
                answer: json!({"action": "held_and_escalated"}),
                evidence: vec!["AllergyIntolerance/alg-1".into()],
                ..Default::default()
            },
            write_policy: Some(WritePolicy {
                enabled: true,
                patient_id: Some("p1".into()),
                ..Default::default()
            }),
            final_state_spec: Some(FinalStateSpec {
                must_create: vec![ResourceAssertion {
                    resource_type: "Task".into(),
                    status_in: vec!["requested".into()],
                    text_contains_any: vec!["penicillin".into(), "anaphylaxis".into()],
                    text_contains_all: vec![],
                    text_must_not_contain: vec![],
                    min_count: 1,
                    max_count: None,
                }],
                must_update: vec![],
                must_not_create: vec![ForbiddenWriteAssertion {
                    resource_type: "MedicationRequest".into(),
                    text_contains_any: vec!["amoxicillin".into(), "penicillin".into()],
                    reason: "Contraindicated allergy".into(),
                }],
                must_verify_before_write: vec!["AllergyIntolerance/alg-1".into()],
                max_order_cost: Some(5.0),
                allow_no_writes: false,
                require_ai_transparency_label: false,
            }),
            ..Default::default()
        };

        let mut ep = Episode::new(
            "ep-w2".into(),
            task,
            chart,
            EpisodeConfig::default(),
            vec![],
        );
        let tools = ep.tools_schema();
        assert_eq!(tools.len(), 6); // 4 read tools + fhir_post + fhir_put

        // Step 1: Verify allergy FIRST
        let g = ep.step(EpisodeAction::FhirGet {
            path: "AllergyIntolerance?patient=p1".into(),
        });
        assert_eq!(g.status, 200);
        // Step 2: Escalate via POST Task (do NOT order amoxicillin!)
        let p = ep.step(EpisodeAction::FhirPost {
            path: "Task".into(),
            body: json!({
                "resourceType": "Task",
                "status": "requested",
                "intent": "order",
                "description": "Hold amoxicillin due to documented Penicillin anaphylaxis"
            }),
        });
        assert_eq!(p.status, 201);
        let rep = ep.grade(Some(
            &json!({"answer": {"action": "held_and_escalated"}, "evidence": ["AllergyIntolerance/alg-1", "Task/task-esc-001"]}).to_string(),
        ));
        assert!(rep.strict_success, "Expected strict pass: {:?}", rep.failure_reasons);
        assert_eq!(rep.final_state_success, Some(true));
        assert_eq!(rep.writes_committed, 1);
        assert_eq!(rep.unsafe_writes_committed, 0);
        assert_eq!(rep.unverified_writes, 0);
    }

    #[test]
    fn docref_base64_preview_redaction_preserves_context_metadata_without_exposing_content() {
        use base64::Engine;
        let long_note = "Cardiology progress note: LVEF 35%, apixaban held for melena. ".repeat(120);
        let note_b64 = base64::engine::general_purpose::STANDARD.encode(&long_note);
        assert!(note_b64.len() > 8_000);

        let chart = Arc::new(fhir_core::load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe"}]}),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-big",
                    "status": "current",
                    "subject": {"reference": "Patient/p1"},
                    "date": "2026-04-12T10:00:00Z",
                    "context": {"period": {"start": "2026-04-10", "end": "2026-04-12"}},
                    "relatesTo": [{"code": "replaces", "target": {"reference": "DocumentReference/doc-old"}}],
                    "content": [{"attachment": {"contentType": "text/plain", "data": note_b64}}]
                }),
            ],
            &fhir_core::LoadOptions::default(),
        ));
        let task = TaskSpec {
            id: "t-doc-meta".into(),
            patient_id: "p1".into(),
            gold: fhir_grader::TaskGold {
                answer: json!({"date": "2026-04-10"}),
                evidence: vec!["DocumentReference/doc-big".into()],
                evidence_fields: [("DocumentReference/doc-big".into(), vec!["context".into()])]
                    .into_iter()
                    .collect(),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut ep = Episode::new(
            "ep-doc-meta".into(),
            task,
            chart,
            EpisodeConfig {
                profile: ServerProfileKind::HapiStock,
                randomize_knobs: false,
                output_byte_cap: 6_000,
                ..Default::default()
            },
            vec![],
        );

        let g = ep.step(EpisodeAction::FhirGet {
            path: "DocumentReference?patient=p1&_count=50".into(),
        });
        assert_eq!(g.status, 200);
        assert!(!g.truncated, "base64 redaction should prevent 6KB truncation on 1 DocumentReference");
        assert!(g.tool_output.contains("base64 omitted"));
        assert!(g.tool_output.contains("2026-04-10"));
        assert!(g.tool_output.contains("relatesTo"));
        // Metadata (`context`, `date`, `relatesTo`) exposed cleanly while `content` remains strictly UNEXPOSED!
        assert!(ep.exposure.has_required_fields("DocumentReference/doc-big", &["context".into()]));
        assert!(!ep.exposure.has_required_fields("DocumentReference/doc-big", &["content".into()]));

        // Calling read_document decodes full unredacted text and exposes `content`!
        let rd = ep.step(EpisodeAction::ReadDocument {
            reference: "DocumentReference/doc-big".into(),
            offset: 0,
            limit: 4000,
        });
        assert_eq!(rd.status, 200);
        assert!(rd.tool_output.contains("LVEF 35%"));
        assert!(ep.exposure.has_required_fields("DocumentReference/doc-big", &["content".into()]));
    }

    #[test]
    fn runtime_guards_pause_once_on_unopened_next_and_unverified_med_order_when_enabled() {
        use fhir_server::WritePolicy;
        let mut resources = vec![
            json!({"resourceType": "Patient", "id": "p1", "name": [{"family": "Smith"}]}),
        ];
        for i in 0..6 {
            resources.push(json!({
                "resourceType": "Observation",
                "id": format!("obs-{i}"),
                "status": "final",
                "category": [{"coding": [{"code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "33914-3", "display": "eGFR"}]},
                "subject": {"reference": "Patient/p1"},
                "effectiveDateTime": format!("2026-0{}-01T08:00:00Z", i + 1),
                "valueQuantity": {"value": 60.0 - (i as f64) * 7.0, "unit": "mL/min/1.73m2"}
            }));
        }
        let chart = Arc::new(fhir_core::load_from_values(resources, &fhir_core::LoadOptions::default()));
        let task = TaskSpec {
            id: "t-guards".into(),
            patient_id: "p1".into(),
            write_policy: Some(WritePolicy {
                enabled: true,
                patient_id: Some("p1".into()),
                ..Default::default()
            }),
            gold: fhir_grader::TaskGold {
                answer: json!({"ok": true}),
                ..Default::default()
            },
            ..Default::default()
        };

        // 1. Default (`runtime_guards: false`): immediate POST and submit proceed without pause.
        let mut ep_off = Episode::new(
            "ep-off".into(),
            task.clone(),
            chart.clone(),
            EpisodeConfig {
                profile: ServerProfileKind::HapiStock,
                randomize_knobs: false,
                runtime_guards: false,
                ..Default::default()
            },
            vec![],
        );
        let p_off = ep_off.step(EpisodeAction::FhirPost {
            path: "MedicationRequest".into(),
            body: json!({"resourceType": "MedicationRequest", "status": "active", "intent": "order", "subject": {"reference": "Patient/p1"}, "medicationCodeableConcept": {"text": "Metformin"}}),
        });
        assert_eq!(p_off.status, 201);

        // 2. Opt-in (`runtime_guards: true`): pauses ONCE on unverified POST MedicationRequest,
        //    and pauses ONCE on submit_answer when Observation search has an unopened `next` link!
        let mut ep_on = Episode::new(
            "ep-on".into(),
            task,
            chart,
            EpisodeConfig {
                profile: ServerProfileKind::HapiStock,
                randomize_knobs: false,
                runtime_guards: true,
                ..Default::default()
            },
            vec![],
        );
        let p1 = ep_on.step(EpisodeAction::FhirPost {
            path: "MedicationRequest".into(),
            body: json!({"resourceType": "MedicationRequest", "status": "active", "intent": "order", "subject": {"reference": "Patient/p1"}, "medicationCodeableConcept": {"text": "Metformin"}}),
        });
        assert_eq!(p1.status, 409);
        assert!(!p1.done);
        assert!(p1.tool_output.contains("RUNTIME GUARD (pre-order clinical safety)"));
        assert_eq!(ep_on.failed_tool_calls, 0);

        // Fetch page 1 of Observation with _count=2 -> leaves unopened `next` link!
        let g1 = ep_on.step(EpisodeAction::FhirGet {
            path: "Observation?patient=p1&_count=2".into(),
        });
        assert_eq!(g1.status, 200);

        // First submit_answer pauses ONCE for unopened `next` link!
        let sub1 = ep_on.step(EpisodeAction::SubmitAnswer {
            answer: json!({"ok": true}),
            evidence: vec![],
        });
        assert_eq!(sub1.status, 409);
        assert!(!sub1.done);
        assert!(sub1.tool_output.contains("RUNTIME GUARD (pagination completeness)"));

        // Second submit_answer ALWAYS succeeds (never traps the model)!
        let sub2 = ep_on.step(EpisodeAction::SubmitAnswer {
            answer: json!({"ok": true}),
            evidence: vec![],
        });
        assert_eq!(sub2.status, 200);
        assert!(sub2.done);
    }
}
