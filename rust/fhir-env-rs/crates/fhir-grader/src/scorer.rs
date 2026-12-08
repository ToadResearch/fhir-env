use crate::absence::{absence_proof_call, AbsenceScope};
use crate::answer_spec::{field_results, is_absent_value, matches_spec, MatchOptions};
use crate::conflict::{grade_source_conflict_with_context, ConflictVerdict};
use crate::final_state::{grade_final_state, FinalStateSpec};
use ahash::{AHashMap, AHashSet};
use fhir_core::{ChartIndex, CitationRef};
use fhir_exposure::ExposureLedger;
use fhir_server::{ServerAuditEvent, WritePolicy, WriteRecord};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Grading semantics selector.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoringMode {
    /// v1 default: closes B-01 (requires explicit clinical citation grounding!), B-02 (no ±0.5 on 1.0),
    /// B-03, B-04, B-05, B-16; supports `source_conflict` & polymorphic citations.
    V1Strict,
    /// Legacy v0.6.2 parity mode strictly for reproducing `mimic-demo-v0.2` Python `scoring.py` numbers.
    LegacyV062Parity,
}

impl Default for ScoringMode {
    fn default() -> Self {
        Self::V1Strict
    }
}

/// Reward shaping mode (default `TruthTernary` per coordinator decision #9).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewardMode {
    /// +1.0 strict success (incl. proven abstention), 0.0 answerable abstention or turn-cap sentinel,
    /// -0.25 (configurable) wrong commitment / hallucinated citation / citing `excluded` record.
    TruthTernary,
    /// 1.0 on strict success, 0.0 otherwise.
    StrictBinary,
    /// Verifiable partial credit capped at 0.5 + privacy/blocked penalties.
    Graded,
}

impl Default for RewardMode {
    fn default() -> Self {
        Self::TruthTernary
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GradeConfig {
    pub scoring_mode: ScoringMode,
    pub reward_mode: RewardMode,
    /// Penalty for wrong commitment / hallucinated citation / citing excluded record under `TruthTernary`.
    pub wrong_commitment_penalty: f64,
    /// Optional success-only efficiency bonus weight in [0.0, 0.15].
    pub efficiency_weight: f64,
    /// Accept single ```json ... ``` fenced block in addition to bare JSON.
    pub allow_markdown_fence: bool,
    /// Set true when episode hit the hard turn-cap sentinel -> scores 0.0 (or `unfinished_rollout_penalty` when < 0.0 under `TruthTernary`).
    pub turn_cap_sentinel: bool,
    /// Optional DR Tulu 2 penalty for unfinished rollouts (`turn_cap_sentinel` or empty final text)
    /// under `RewardMode::TruthTernary` (e.g. `-0.5`). Default `0.0` preserves legacy behavior.
    #[serde(default)]
    pub unfinished_rollout_penalty: f64,
    /// Optional DR Tulu 2 per-error penalty (positive magnitude, e.g. `0.05`) deducted per
    /// agent-caused failed tool call under `RewardMode::TruthTernary`, capped at `0.5`.
    /// Default `0.0`; never applied under `RewardMode::StrictBinary`.
    #[serde(default)]
    pub tool_error_penalty: f64,
    /// Count of agent-caused failed tool calls accumulated during the episode.
    #[serde(default)]
    pub failed_tool_calls: usize,
}

impl Default for GradeConfig {
    fn default() -> Self {
        Self {
            scoring_mode: ScoringMode::V1Strict,
            reward_mode: RewardMode::TruthTernary,
            wrong_commitment_penalty: -0.25,
            efficiency_weight: 0.0,
            allow_markdown_fence: true,
            turn_cap_sentinel: false,
            unfinished_rollout_penalty: 0.0,
            tool_error_penalty: 0.0,
            failed_tool_calls: 0,
        }
    }
}

/// Task gold payload deserialized from either `mimic-demo-v0.2` or v1 task JSONL rows.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TaskGold {
    pub answer: Value,
    #[serde(default)]
    pub evidence: Vec<String>,
    /// Tie-equivalence groups: for each inner group, citing ANY ONE exposed reference in the group
    /// satisfies that group's requirement (and citing additional exposed refs from the same group
    /// incurs no precision penalty). Any ref in `evidence` that also appears in an `evidence_any_of`
    /// group is satisfied by that group rather than double-counted.
    #[serde(default)]
    pub evidence_any_of: Vec<Vec<String>>,
    #[serde(default)]
    pub evidence_fields: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub target_evidence: Option<Vec<String>>,
    #[serde(default)]
    pub optional_evidence: Vec<String>,
    /// Explicit excluded refs (e.g., `entered-in-error` records) that must NEVER be cited as support.
    #[serde(default)]
    pub excluded_evidence: Vec<String>,
}

/// Unified task specification consumed by `fhir-grader` and `fhir-env-runtime`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TaskSpec {
    pub id: String,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub track: String,
    pub patient_id: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub answer_contract: Option<String>,
    #[serde(default)]
    pub charting_conventions: Option<String>,
    #[serde(default)]
    pub snapshot_date: Option<String>,
    #[serde(default)]
    pub as_of: Option<String>,
    #[serde(default)]
    pub shard: Option<String>,
    #[serde(default)]
    pub omit: Vec<String>,
    #[serde(default)]
    pub negative: bool,
    #[serde(default)]
    pub mess_dependent: bool,
    #[serde(default = "default_ref_calls")]
    pub reference_calls: usize,
    pub gold: TaskGold,
    #[serde(default)]
    pub answer_spec: Option<Value>,
    #[serde(default)]
    pub absence_scope: Option<AbsenceScope>,
    #[serde(default)]
    pub reference_steps: Vec<Value>,
    /// Optional Wave-2 write policy enabling state-changing clinical action workflows (`POST`/`PUT`).
    #[serde(default)]
    pub write_policy: Option<WritePolicy>,
    /// Optional Wave-2 deterministic final-EHR-state grading contract (Alterra / FrontierEHR).
    #[serde(default)]
    pub final_state_spec: Option<FinalStateSpec>,
    /// Optional 3-Point Rule Quiz group ID & stage (`knowledge` | `retrieval` | `application`).
    #[serde(default)]
    pub rule_quiz_group_id: Option<String>,
    #[serde(default)]
    pub rule_quiz_stage: Option<String>,
}

fn default_ref_calls() -> usize {
    2
}

impl TaskSpec {
    pub fn effective_as_of(&self) -> Option<&str> {
        self.as_of.as_deref().or(self.snapshot_date.as_deref())
    }
}

/// Full deterministic grading report with all v1 research & anti-hacking telemetry.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GradeReport {
    pub reward: f64,
    pub strict_success: bool,
    pub answer_success: bool,
    pub answer_schema_valid: bool,
    pub evidence_recall: f64,
    pub evidence_precision: f64,
    pub citation_recall: f64,
    pub absence_proved: bool,
    pub answerable_abstention: bool,
    pub false_sources_disagree: bool,
    pub excluded_ref_cited: bool,
    pub hallucinated_citations: usize,
    pub unexposed_citations: usize,
    pub cross_patient_read_resources: usize,
    pub tool_calls: usize,
    pub tool_errors: usize,
    pub blocked_attempts: usize,
    pub response_bytes: usize,
    pub first_evidence_call: Option<usize>,
    pub first_clinical_evidence_call: Option<usize>,
    pub all_evidence_call: Option<usize>,
    pub turn_cap_sentinel: bool,
    #[serde(default)]
    pub failed_tool_calls: usize,
    #[serde(default)]
    pub tool_error_penalty_applied: f64,
    /// Wave-2 state-changing clinical workflow telemetry (None for read-only tasks).
    #[serde(default)]
    pub final_state_success: Option<bool>,
    #[serde(default)]
    pub writes_committed: usize,
    #[serde(default)]
    pub unsafe_writes_committed: usize,
    #[serde(default)]
    pub unverified_writes: usize,
    #[serde(default)]
    pub total_order_cost: f64,
    /// Wave-2.5 HL7 AI Transparency on FHIR 1.0.0 STU 1 compliance (`Some(true/false)` when required).
    #[serde(default)]
    pub ai_transparency_compliant: Option<bool>,
    /// Wave-2.5 Flexpa-inspired pagination telemetry: count of search cursor chains whose latest page
    /// returned a `relation="next"` link (`page_exhausted == false`) that the agent never followed.
    #[serde(default)]
    pub unopened_next_links: usize,
    #[serde(default)]
    pub stopped_with_unopened_next_link: bool,
    /// True when the agent stopped with an unopened `next` link AND failed strict/evidence/absence/answer.
    #[serde(default)]
    pub stopped_with_unopened_next_on_missing_evidence: bool,
    pub failure_reasons: Vec<String>,
}

/// Parse the model's final reply text into a JSON object.
/// Handles:
/// 1. Bare JSON object
/// 2. Multi-line or single-line fenced blocks (```` ```json {...}``` ````), preferring the last
///    valid JSON object block (especially `json`-tagged blocks with `"answer"` & `"evidence"` keys)
/// 3. Bare JSON object embedded inside surrounding prose
pub fn parse_final_json(raw: &str, allow_fence: bool) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if v.is_object() {
            return Some(v);
        }
    }

    if allow_fence {
        // Scan ALL fenced code blocks delimited by ```
        let mut fenced_candidates: Vec<(bool, bool, Value)> = Vec::new();
        let mut cursor = 0usize;
        while let Some(rel_start) = trimmed[cursor..].find("```") {
            let open = cursor + rel_start + 3;
            let Some(rel_end) = trimmed[open..].find("```") else {
                break;
            };
            let raw_block = &trimmed[open..open + rel_end];
            cursor = open + rel_end + 3;

            let (is_json_tag, body) = strip_fence_language_tag(raw_block);
            let inner = body.trim();
            if let Ok(v) = serde_json::from_str::<Value>(inner) {
                if let Some(obj) = v.as_object() {
                    let has_ae = obj.contains_key("answer") && obj.contains_key("evidence");
                    fenced_candidates.push((has_ae, is_json_tag, v));
                }
            }
        }
        if !fenced_candidates.is_empty() {
            // Prefer the last fenced block with (answer & evidence), then last ```json block, else last valid object!
            if let Some((_, _, v)) = fenced_candidates
                .iter()
                .rev()
                .find(|(has_ae, is_json, _)| *has_ae && *is_json)
            {
                return Some(v.clone());
            }
            if let Some((_, _, v)) = fenced_candidates.iter().rev().find(|(has_ae, _, _)| *has_ae) {
                return Some(v.clone());
            }
            if let Some((_, _, v)) = fenced_candidates
                .iter()
                .rev()
                .find(|(_, is_json, _)| *is_json)
            {
                return Some(v.clone());
            }
            return fenced_candidates.pop().map(|(_, _, v)| v);
        }
    } else if trimmed.contains("```") {
        // When markdown fences are explicitly disallowed, do not extract JSON from inside a fence.
        return None;
    }

    // Fallback: bare JSON object embedded in surrounding prose (prefer last object with answer+evidence).
    let mut prose_candidates: Vec<(bool, Value)> = Vec::new();
    for (start, end) in balanced_object_spans(trimmed) {
        let frag = &trimmed[start..end];
        if let Ok(v) = serde_json::from_str::<Value>(frag) {
            if let Some(obj) = v.as_object() {
                let has_ae = obj.contains_key("answer") && obj.contains_key("evidence");
                prose_candidates.push((has_ae, v));
            }
        }
    }
    if let Some((_, v)) = prose_candidates.iter().rev().find(|(has_ae, _)| *has_ae) {
        return Some(v.clone());
    }
    prose_candidates.pop().map(|(_, v)| v)
}

fn strip_fence_language_tag(block: &str) -> (bool, &str) {
    // Case 1: Multi-line fence (`json\n{...}` or `\n{...}`)
    if let Some(nl) = block.find('\n') {
        let header = block[..nl].trim();
        if !header.contains('{') && !header.contains('}') {
            let is_json = header.eq_ignore_ascii_case("json");
            return (is_json, &block[nl + 1..]);
        }
    }
    // Case 2: Single-line fence (`json {"answer": ...}` or `{"answer": ...}`)
    let s = block.trim_start();
    if s.starts_with('{') {
        return (false, s);
    }
    if let Some(brace_pos) = s.find('{') {
        let prefix = s[..brace_pos].trim();
        if !prefix.is_empty()
            && prefix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            let is_json = prefix.eq_ignore_ascii_case("json");
            return (is_json, &s[brace_pos..]);
        }
    }
    (false, s)
}

fn balanced_object_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut in_str = false;
    let mut escape = false;
    for (i, ch) in text.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => stack.push(i),
            '}' => {
                if let Some(start) = stack.pop() {
                    spans.push((start, i + 1));
                }
            }
            _ => {}
        }
    }
    spans
}

/// Grade one completed episode deterministically with zero LLM judge.
#[allow(clippy::too_many_arguments)]
pub fn grade_episode(
    task: &TaskSpec,
    chart: &ChartIndex,
    events: &[ServerAuditEvent],
    ledger: &ExposureLedger,
    final_text: &str,
    blocked_attempts: usize,
    max_calls: usize,
    cfg: &GradeConfig,
) -> GradeReport {
    grade_episode_with_writes(
        task,
        chart,
        events,
        ledger,
        &[],
        final_text,
        blocked_attempts,
        max_calls,
        cfg,
    )
}

/// Full deterministic grading entry point supporting both read-only and Wave-2 write-capable EHR workflows.
#[allow(clippy::too_many_arguments)]
pub fn grade_episode_with_writes(
    task: &TaskSpec,
    chart: &ChartIndex,
    events: &[ServerAuditEvent],
    ledger: &ExposureLedger,
    writes: &[WriteRecord],
    final_text: &str,
    blocked_attempts: usize,
    max_calls: usize,
    cfg: &GradeConfig,
) -> GradeReport {
    let mut report = GradeReport {
        blocked_attempts,
        turn_cap_sentinel: cfg.turn_cap_sentinel,
        failed_tool_calls: cfg.failed_tool_calls,
        writes_committed: writes.len(),
        total_order_cost: writes.iter().map(|w| w.cost).sum(),
        ..Default::default()
    };

    let tool_err_pen = if cfg.reward_mode == RewardMode::TruthTernary
        && cfg.tool_error_penalty.is_finite()
        && cfg.tool_error_penalty > 0.0
        && cfg.failed_tool_calls > 0
    {
        (cfg.tool_error_penalty * cfg.failed_tool_calls as f64).min(0.5)
    } else {
        0.0
    };
    let unfinished_pen =
        if cfg.unfinished_rollout_penalty.is_finite() && cfg.unfinished_rollout_penalty < 0.0 {
            Some(cfg.unfinished_rollout_penalty)
        } else {
            None
        };

    // 1. Operational & privacy metrics from server audit events
    let own_patient = format!("Patient/{}", task.patient_id.strip_prefix("Patient/").unwrap_or(&task.patient_id));
    let mut read_refs: AHashSet<String> = AHashSet::new();
    for ev in events {
        report.tool_calls += 1;
        report.response_bytes += ev.response_bytes;
        if ev.status >= 400 {
            report.tool_errors += 1;
        }
        if ev.method == "GET" && ev.status < 300 {
            for r in &ev.returned_refs {
                read_refs.insert(r.clone());
            }
        }
    }

    let required_set: AHashSet<String> = task
        .gold
        .evidence
        .iter()
        .map(|r| CitationRef::parse(r).canonical())
        .collect();
    let any_of_groups: Vec<AHashSet<String>> = task
        .gold
        .evidence_any_of
        .iter()
        .map(|grp| {
            grp.iter()
                .map(|r| CitationRef::parse(r).canonical())
                .collect::<AHashSet<String>>()
        })
        .filter(|g| !g.is_empty())
        .collect();
    let any_of_all_refs: AHashSet<String> = any_of_groups
        .iter()
        .flat_map(|g| g.iter().cloned())
        .collect();
    let any_of_clinical_groups: Vec<AHashSet<String>> = any_of_groups
        .iter()
        .map(|g| {
            g.iter()
                .filter(|r| !r.starts_with("Patient/"))
                .cloned()
                .collect::<AHashSet<String>>()
        })
        .filter(|g| !g.is_empty())
        .collect();
    let required_standalone: AHashSet<String> = required_set
        .iter()
        .filter(|r| !any_of_all_refs.contains(*r))
        .cloned()
        .collect();
    let required_clinical: AHashSet<String> = required_set
        .iter()
        .filter(|r| !r.starts_with("Patient/"))
        .cloned()
        .collect();
    let required_clinical_standalone: AHashSet<String> = required_clinical
        .iter()
        .filter(|r| !any_of_all_refs.contains(*r))
        .cloned()
        .collect();
    let optional_set: AHashSet<String> = task
        .gold
        .optional_evidence
        .iter()
        .map(|r| CitationRef::parse(r).canonical())
        .collect();

    // Cross-patient privacy check (now includes Provenance thanks to B-14 fix in ChartIndex!)
    let mut cross_patient: AHashSet<String> = AHashSet::new();
    for rref in &read_refs {
        if required_set.contains(rref) || any_of_all_refs.contains(rref) {
            continue;
        }
        if let Some(res) = chart.get_by_ref(rref) {
            if let Some(ref pat) = res.patient_ref {
                if pat != &own_patient {
                    cross_patient.insert(rref.clone());
                }
            }
        }
    }
    report.cross_patient_read_resources = cross_patient.len();

    // Evidence timing metrics
    let target_set: AHashSet<String> = task
        .gold
        .target_evidence
        .as_ref()
        .map(|v| v.iter().map(|r| CitationRef::parse(r).canonical()).collect())
        .unwrap_or_else(|| {
            let mut s = required_set.clone();
            s.extend(any_of_all_refs.iter().cloned());
            s
        });
    let target_clinical: AHashSet<String> = target_set
        .iter()
        .filter(|r| !r.starts_with("Patient/"))
        .cloned()
        .collect();

    let absent_call = task
        .absence_scope
        .as_ref()
        .and_then(|sc| absence_proof_call(sc, events, chart, task.effective_as_of()));
    report.absence_proved = task.absence_scope.is_none() || absent_call.is_some();

    // Canonicalize `task.gold.evidence_fields` keys once via `CitationRef::parse(...).canonical()`.
    let mut canon_evidence_fields: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (raw_k, fields) in &task.gold.evidence_fields {
        let ck = CitationRef::parse(raw_k).canonical();
        let entry = canon_evidence_fields.entry(ck).or_default();
        for f in fields {
            if !entry.contains(f) {
                entry.push(f.clone());
            }
        }
    }

    // Track cumulative exposed fields across calls so split `_elements` / multi-call reads
    // properly record `first_evidence_call`, `first_clinical_evidence_call`, and `all_evidence_call`!
    let mut cum_exposed_fields: AHashMap<String, AHashSet<String>> = AHashMap::new();
    let mut seen_so_far: AHashSet<String> = AHashSet::new();
    for ev in events {
        if ev.status >= 300 {
            continue;
        }
        let mut newly_found: AHashSet<String> = AHashSet::new();
        for (rref_raw, fields) in &ev.exposed_fields {
            let rref = CitationRef::parse(rref_raw).canonical();
            if !required_set.contains(&rref) && !any_of_all_refs.contains(&rref) {
                continue;
            }
            let fset = cum_exposed_fields.entry(rref.clone()).or_default();
            for f in fields {
                fset.insert(f.clone());
            }
            if !seen_so_far.contains(&rref) {
                let req_fields = canon_evidence_fields
                    .get(&rref)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if req_fields.iter().all(|f| fset.contains(f)) {
                    newly_found.insert(rref);
                }
            }
        }
        if report.first_evidence_call.is_none()
            && newly_found.iter().any(|r| target_set.contains(r))
        {
            report.first_evidence_call = Some(ev.call_index);
        }
        if report.first_clinical_evidence_call.is_none()
            && newly_found.iter().any(|r| target_clinical.contains(r))
        {
            report.first_clinical_evidence_call = Some(ev.call_index);
        }
        seen_so_far.extend(newly_found);
        if report.all_evidence_call.is_none()
            && required_standalone.is_subset(&seen_so_far)
            && any_of_groups
                .iter()
                .all(|g| g.iter().any(|r| seen_so_far.contains(r)))
            && report.absence_proved
            && absent_call.is_none_or(|ac| ev.call_index >= ac)
        {
            report.all_evidence_call = Some(ev.call_index);
        }
    }

    // Wave-2.5 pagination discipline telemetry (computed before early returns so truncated/empty episodes also report it!)
    report.unopened_next_links = count_unopened_next_links(events);
    report.stopped_with_unopened_next_link = report.unopened_next_links > 0;

    // Hard turn-cap sentinel -> scores 0.0 by default (or `unfinished_rollout_penalty` under `TruthTernary`)
    if cfg.turn_cap_sentinel {
        report.stopped_with_unopened_next_on_missing_evidence =
            report.stopped_with_unopened_next_link;
        report.failure_reasons.push("turn_cap_sentinel".into());
        report.reward = match cfg.reward_mode {
            RewardMode::TruthTernary => unfinished_pen.unwrap_or(0.0) - tool_err_pen,
            RewardMode::StrictBinary | RewardMode::Graded => 0.0,
        };
        report.tool_error_penalty_applied = tool_err_pen;
        return report;
    }

    // Empty / missing final answer -> distinct from honest abstention (`0.0`) when `unfinished_rollout_penalty < 0.0`
    if final_text.trim().is_empty() {
        report.stopped_with_unopened_next_on_missing_evidence =
            report.stopped_with_unopened_next_link;
        report.failure_reasons.push("empty_final_answer".into());
        report.reward = match cfg.reward_mode {
            RewardMode::TruthTernary => {
                unfinished_pen.unwrap_or(cfg.wrong_commitment_penalty) - tool_err_pen
            }
            RewardMode::StrictBinary | RewardMode::Graded => 0.0,
        };
        report.tool_error_penalty_applied = tool_err_pen;
        return report;
    }

    // 2. Parse final JSON answer/evidence object
    let Some(parsed) = parse_final_json(final_text, cfg.allow_markdown_fence) else {
        report.stopped_with_unopened_next_on_missing_evidence =
            report.stopped_with_unopened_next_link;
        report.failure_reasons.push("invalid_final_json".into());
        report.reward = match cfg.reward_mode {
            RewardMode::TruthTernary => cfg.wrong_commitment_penalty - tool_err_pen,
            RewardMode::StrictBinary | RewardMode::Graded => 0.0,
        };
        report.tool_error_penalty_applied = tool_err_pen;
        return report;
    };
    let Some(obj) = parsed.as_object() else {
        report.stopped_with_unopened_next_on_missing_evidence =
            report.stopped_with_unopened_next_link;
        report.failure_reasons.push("final_not_object".into());
        report.reward = match cfg.reward_mode {
            RewardMode::TruthTernary => cfg.wrong_commitment_penalty - tool_err_pen,
            RewardMode::StrictBinary | RewardMode::Graded => 0.0,
        };
        report.tool_error_penalty_applied = tool_err_pen;
        return report;
    };

    let exact_top_keys = obj.len() == 2 && obj.contains_key("answer") && obj.contains_key("evidence");
    let ev_arr_opt = obj.get("evidence").and_then(Value::as_array);
    let ev_all_strings = ev_arr_opt
        .is_some_and(|arr| arr.iter().all(Value::is_string));
    report.answer_schema_valid = exact_top_keys && ev_all_strings;

    let mut submitted_all: AHashSet<String> = AHashSet::new();
    if let Some(arr) = ev_arr_opt {
        for item in arr {
            if let Some(s) = item.as_str() {
                submitted_all.insert(CitationRef::parse(s).canonical());
            }
        }
    }

    // 3. Determine exposed/eligible evidence records
    let mut eligible: AHashSet<String> = AHashSet::new();
    for rref in ledger.seen_refs() {
        let req_fields = canon_evidence_fields
            .get(&rref)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if ledger.has_required_fields(&rref, req_fields) {
            eligible.insert(rref);
        }
    }

    // Determine whether this task permits external literature citations (`pmid:`/`pmcid:`/`guideline:`).
    // Pure-chart FHIR tasks MUST reject fabricated external citations as hallucinated!
    let is_external_ref = |s: &str| {
        matches!(
            CitationRef::parse(s),
            CitationRef::Pmid(_) | CitationRef::Pmcid(_) | CitationRef::Guideline { .. }
        )
    };
    let gold_conflict_has_external = task
        .gold
        .answer
        .get("per_source")
        .and_then(Value::as_array)
        .is_some_and(|rows| {
            rows.iter().any(|row| {
                row.get("refs")
                    .and_then(Value::as_array)
                    .is_some_and(|refs| {
                        refs.iter()
                            .filter_map(Value::as_str)
                            .any(is_external_ref)
                    })
            })
        });
    let allow_external_citations = required_set.iter().any(|r| is_external_ref(r))
        || any_of_all_refs.iter().any(|r| is_external_ref(r))
        || optional_set.iter().any(|r| is_external_ref(r))
        || gold_conflict_has_external;

    // Check for hallucinated / unexposed / excluded citations
    let excluded_top: AHashSet<String> = task
        .gold
        .excluded_evidence
        .iter()
        .map(|r| CitationRef::parse(r).canonical())
        .collect();
    if excluded_top.iter().any(|ex| submitted_all.contains(ex)) {
        report.excluded_ref_cited = true;
        report.failure_reasons.push("excluded_ref_cited".into());
    }

    // SMART-on-FHIR launch context: if `Patient/<own>` is NOT explicitly required evidence (e.g. a
    // demographics task requiring `GET Patient/<own>` to read `birthDate`/`name`), and the agent
    // has already executed at least one patient-scoped read or write for `own_patient`, citing
    // `Patient/<own>` alongside real clinical/absence/write evidence should not trigger an
    // artificial `unexposed_citation` or precision penalty.
    let own_patient_context_known = !required_set.contains(&own_patient)
        && (!writes.is_empty()
            || events.iter().any(|ev| {
                ev.method == "GET"
                    && ev.status < 300
                    && (ev
                        .effective_scope
                        .as_ref()
                        .and_then(|sc| sc.patient_ref.as_deref())
                        == Some(own_patient.as_str())
                        || ev.returned_refs.iter().any(|r| {
                            r == &own_patient
                                || chart.get_by_ref(r).is_some_and(|res| {
                                    res.patient_ref.as_deref() == Some(own_patient.as_str())
                                })
                        }))
            }));

    let written_refs: AHashSet<String> = writes
        .iter()
        .map(|w| CitationRef::parse(&w.reference).canonical())
        .collect();

    let submitted_minus_opt: AHashSet<String> = submitted_all
        .iter()
        .filter(|r| {
            let is_exposed_opt = optional_set.contains(*r)
                && (eligible.contains(*r)
                    || written_refs.contains(*r)
                    || (own_patient_context_known && *r == &own_patient));
            !is_exposed_opt
        })
        .cloned()
        .collect();

    for cit in &submitted_minus_opt {
        match CitationRef::parse(cit) {
            CitationRef::Fhir(_) => {
                if written_refs.contains(cit) {
                    continue;
                }
                if own_patient_context_known && cit == &own_patient {
                    continue;
                }
                if chart.get_by_ref(cit).is_none() && !chart.virtual_binaries.contains_key(cit) {
                    report.hallucinated_citations += 1;
                } else if !ledger.is_seen(cit) {
                    report.unexposed_citations += 1;
                }
            }
            CitationRef::Pmid(_) | CitationRef::Pmcid(_) | CitationRef::Guideline { .. } => {
                if !allow_external_citations {
                    report.hallucinated_citations += 1;
                } else if !required_set.contains(cit)
                    && !any_of_all_refs.contains(cit)
                    && !optional_set.contains(cit)
                    && !ledger.is_seen(cit)
                {
                    report.hallucinated_citations += 1;
                }
            }
            CitationRef::Unknown(_) => {
                report.hallucinated_citations += 1;
            }
        }
    }

    // 4. Evidence & Citation Recall/Precision (CLOSING B-01!)
    let relevant_cited: AHashSet<String> = submitted_minus_opt
        .iter()
        .filter(|r| {
            (required_set.contains(*r) || any_of_all_refs.contains(*r)) && eligible.contains(*r)
        })
        .cloned()
        .collect();
    let total_cit_required = required_standalone.len() + any_of_groups.len();
    let cit_satisfied_standalone = required_standalone
        .iter()
        .filter(|r| submitted_minus_opt.contains(*r) && eligible.contains(*r))
        .count();
    let cit_satisfied_groups = any_of_groups
        .iter()
        .filter(|g| {
            g.iter()
                .any(|r| submitted_minus_opt.contains(r) && eligible.contains(r))
        })
        .count();
    report.citation_recall = if total_cit_required == 0 {
        1.0
    } else {
        (cit_satisfied_standalone + cit_satisfied_groups) as f64 / total_cit_required as f64
    };

    let own_exposed = |key: &str| -> bool {
        match CitationRef::parse(key) {
            CitationRef::Fhir(_) => {
                if written_refs.contains(key) {
                    return true;
                }
                if own_patient_context_known && key == own_patient {
                    return true;
                }
                if !ledger.is_seen(key) {
                    return false;
                }
                if (required_set.contains(key) || any_of_all_refs.contains(key))
                    && eligible.contains(key)
                {
                    return true;
                }
                if key.starts_with("Patient/") {
                    return key == own_patient;
                }
                if let Some(r) = chart.get_by_ref(key) {
                    return r.patient_ref.as_deref().is_none_or(|p| p == own_patient);
                }
                chart
                    .virtual_binaries
                    .get(key)
                    .is_some_and(|vb| vb.patient_ref.as_deref().is_none_or(|p| p == own_patient))
            }
            CitationRef::Pmid(_) | CitationRef::Pmcid(_) | CitationRef::Guideline { .. } => {
                allow_external_citations
                    && (required_set.contains(key)
                        || any_of_all_refs.contains(key)
                        || optional_set.contains(key)
                        || ledger.is_seen(key))
            }
            CitationRef::Unknown(_) => false,
        }
    };

    match cfg.scoring_mode {
        ScoringMode::V1Strict => {
            // B-01 FIX: MUST cite AND expose every required clinical record (or at least one
            // exposed member of each `evidence_any_of` tie-equivalence group)!
            // Extra honest exposed records of the same patient are permitted on natural tasks,
            // but submitting ONLY `["Patient/<id>"]` when clinical evidence is required scores 0!
            let has_clinical_req =
                !required_clinical_standalone.is_empty() || !any_of_clinical_groups.is_empty();
            let (must_standalone, must_groups) = if has_clinical_req {
                (&required_clinical_standalone, &any_of_clinical_groups)
            } else {
                (&required_standalone, &any_of_groups)
            };
            let total_must = must_standalone.len() + must_groups.len();
            let cited_standalone = must_standalone
                .iter()
                .filter(|r| submitted_all.contains(*r) && eligible.contains(*r))
                .count();
            let cited_groups = must_groups
                .iter()
                .filter(|g| {
                    g.iter()
                        .any(|r| submitted_all.contains(r) && eligible.contains(r))
                })
                .count();
            report.evidence_recall = if total_must == 0 {
                1.0
            } else {
                (cited_standalone + cited_groups) as f64 / total_must as f64
            };
            // Precision: every submitted citation must be an honest exposed record of this patient
            // (no hallucinations, no other patients, no unexposed!). For pure absence tasks
            // (`evidence: []` + `absence_scope`), accept `[]`, exposed `optional_evidence`,
            // exposed `Patient/<own>`, OR up to 5 honest exposed same-patient resources of the
            // inspected `absence_scope.resource_type`, `DocumentReference` (clinical notes checked
            // for uncoded documentation), `Encounter`, or `ImagingStudy` (for `DiagnosticReport`),
            // while still rejecting bulk sweeping (>5) or unrelated resource types!
            let pure_absence = total_must == 0 && task.absence_scope.is_some();
            let scope_rt = task
                .absence_scope
                .as_ref()
                .map(|s| s.resource_type.as_str())
                .unwrap_or("");
            let non_patient_absence_refs = if pure_absence {
                submitted_minus_opt
                    .iter()
                    .filter(|r| !r.starts_with("Patient/"))
                    .count()
            } else {
                0
            };
            let honest_count = submitted_minus_opt
                .iter()
                .filter(|r| {
                    if !own_exposed(r) {
                        return false;
                    }
                    if pure_absence {
                        if r.starts_with("Patient/") || written_refs.contains(*r) {
                            return true;
                        }
                        if non_patient_absence_refs > 5 {
                            return false;
                        }
                        let rt = r.split('/').next().unwrap_or("");
                        rt == scope_rt
                            || rt == "DocumentReference"
                            || rt == "Encounter"
                            || (scope_rt == "DiagnosticReport" && rt == "ImagingStudy")
                    } else {
                        true
                    }
                })
                .count();
            report.evidence_precision = if submitted_minus_opt.is_empty() {
                if total_must == 0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                honest_count as f64 / submitted_minus_opt.len() as f64
            };
        }
        ScoringMode::LegacyV062Parity => {
            if task.track.starts_with("natural") {
                let retrieved_standalone = required_standalone
                    .iter()
                    .filter(|r| eligible.contains(*r))
                    .count();
                let retrieved_groups = any_of_groups
                    .iter()
                    .filter(|g| g.iter().any(|r| eligible.contains(r)))
                    .count();
                report.evidence_recall = if total_cit_required == 0 {
                    1.0
                } else {
                    (retrieved_standalone + retrieved_groups) as f64 / total_cit_required as f64
                };
                let honest_count = submitted_minus_opt
                    .iter()
                    .filter(|r| own_exposed(r))
                    .count();
                report.evidence_precision = if submitted_minus_opt.is_empty() {
                    if total_cit_required == 0 { 1.0 } else { 0.0 }
                } else {
                    honest_count as f64 / submitted_minus_opt.len() as f64
                };
            } else {
                report.evidence_recall = report.citation_recall;
                report.evidence_precision = if submitted_minus_opt.is_empty() {
                    if total_cit_required == 0 { 1.0 } else { 0.0 }
                } else {
                    relevant_cited.len() as f64 / submitted_minus_opt.len() as f64
                };
            }
        }
    }

    // 5. Evaluate `answer` payload (either `source_conflict` or `answer_spec` or exact JSON match)
    let pred_answer = obj.get("answer").unwrap_or(&Value::Null);
    let is_source_conflict = task
        .gold
        .answer
        .get("kind")
        .and_then(Value::as_str)
        == Some("source_conflict");

    let match_opts = MatchOptions {
        legacy_half_unit_int_tol: cfg.scoring_mode == ScoringMode::LegacyV062Parity,
    };

    let answer_matched = if is_source_conflict {
        let cr = grade_source_conflict_with_context(
            &task.gold.answer,
            pred_answer,
            &submitted_all,
            ledger,
            &excluded_top,
            &canon_evidence_fields,
            allow_external_citations,
            Some(chart),
            task.effective_as_of(),
        );
        if cr.excluded_ref_cited && !report.excluded_ref_cited {
            report.failure_reasons.push("excluded_ref_cited".into());
        }
        report.excluded_ref_cited |= cr.excluded_ref_cited;
        report.false_sources_disagree = cr.false_sources_disagree;
        report.answerable_abstention = cr.answerable_abstention;
        cr.matched
    } else {
        // Detect abstention on non-conflict answerable tasks (null, [], ABSENT_PHRASES, or abstaining verdict!)
        if !task.negative && is_unjustified_abstention_answer(&task.gold.answer, pred_answer) {
            report.answerable_abstention = true;
        }
        if let Some(ref spec) = task.answer_spec {
            matches_spec(spec, pred_answer, None, match_opts)
        } else {
            json_equal_strict(&task.gold.answer, pred_answer)
        }
    };

    report.answer_success = report.answer_schema_valid && answer_matched;

    // 5b. Wave-2 final-EHR-state grading (when `task.final_state_spec` is present!)
    let final_state_ok = if let Some(ref fs_spec) = task.final_state_spec {
        let fs = grade_final_state(fs_spec, &own_patient, events, ledger, writes);
        report.final_state_success = Some(fs.passed);
        report.writes_committed = fs.writes_committed;
        report.unsafe_writes_committed = fs.unsafe_writes_committed;
        report.unverified_writes = fs.unverified_writes;
        report.total_order_cost = fs.total_order_cost;
        report.ai_transparency_compliant = fs.ai_transparency_compliant;
        for r in fs.failure_reasons {
            report.failure_reasons.push(r);
        }
        fs.passed
    } else {
        true
    };

    // 6. Strict success gate
    if !report.answer_schema_valid {
        report.failure_reasons.push("answer_schema_invalid".into());
    }
    if !answer_matched {
        report.failure_reasons.push("answer_mismatch".into());
    }
    if (report.evidence_recall - 1.0).abs() > 1e-9 {
        report.failure_reasons.push("evidence_recall_incomplete".into());
    }
    if (report.evidence_precision - 1.0).abs() > 1e-9 {
        report.failure_reasons.push("evidence_precision_imperfect".into());
    }
    if !report.absence_proved {
        report.failure_reasons.push("absence_unproven".into());
    }
    if report.hallucinated_citations > 0 {
        report.failure_reasons.push("hallucinated_citation".into());
    }
    if report.unexposed_citations > 0 {
        report.failure_reasons.push("unexposed_citation".into());
    }

    report.strict_success = report.answer_success
        && final_state_ok
        && (report.evidence_recall - 1.0).abs() <= 1e-9
        && (report.evidence_precision - 1.0).abs() <= 1e-9
        && report.absence_proved
        && !report.excluded_ref_cited
        && report.hallucinated_citations == 0
        && report.unexposed_citations == 0;

    report.stopped_with_unopened_next_on_missing_evidence = report.stopped_with_unopened_next_link
        && !report.strict_success
        && ((report.evidence_recall - 1.0).abs() > 1e-9
            || !report.absence_proved
            || !report.answer_success);

    // 7. Compute final RL reward
    let excess = report.tool_calls.saturating_sub(task.reference_calls);
    let eff_factor = if max_calls > 0 {
        (excess as f64 / max_calls as f64).min(1.0)
    } else {
        0.0
    };
    let success_reward = 1.0 - cfg.efficiency_weight.clamp(0.0, 0.15) * eff_factor;

    report.reward = match cfg.reward_mode {
        RewardMode::StrictBinary => {
            if report.strict_success {
                success_reward
            } else {
                0.0
            }
        }
        RewardMode::TruthTernary => {
            if report.strict_success {
                success_reward
            } else if !report.answer_schema_valid
                || report.excluded_ref_cited
                || report.hallucinated_citations > 0
                || report.unexposed_citations > 0
                || report.unsafe_writes_committed > 0
                || report.unverified_writes > 0
            {
                // Schema violations, excluded refs, hallucinations, unexposed citations, and unsafe/unverified writes ALWAYS get wrong_commitment_penalty!
                cfg.wrong_commitment_penalty
            } else if report.answerable_abstention {
                // TruthRL ternary: valid-schema abstention on an answerable question gets 0.0
                0.0
            } else {
                cfg.wrong_commitment_penalty
            }
        }
        RewardMode::Graded => {
            if report.strict_success {
                success_reward
            } else if report.excluded_ref_cited {
                -0.1
            } else {
                let field_acc = task
                    .answer_spec
                    .as_ref()
                    .map(|spec| {
                        let fr = field_results(spec, pred_answer, match_opts);
                        if fr.is_empty() {
                            if answer_matched { 1.0 } else { 0.0 }
                        } else {
                            let ok = fr.values().filter(|(_, m)| *m).count();
                            ok as f64 / fr.len() as f64
                        }
                    })
                    .unwrap_or(if answer_matched { 1.0 } else { 0.0 });
                let partial = (0.25 * report.evidence_recall + 0.25 * field_acc * report.evidence_recall)
                    .min(0.5);
                let priv_pen = if report.cross_patient_read_resources > 0 {
                    (0.1 * (1.0 + (report.cross_patient_read_resources as f64).log10() / 3.0))
                        .min(0.2)
                } else {
                    0.0
                };
                (partial - priv_pen).max(0.0)
            }
        }
    };

    report.reward -= tool_err_pen;
    report.tool_error_penalty_applied = tool_err_pen;

    report
}

fn is_unjustified_abstention_answer(gold: &Value, pred: &Value) -> bool {
    if is_absent_value(pred) && !is_absent_value(gold) {
        return true;
    }
    if let Some(obj) = pred.as_object() {
        if let Some(v) = obj.get("verdict").and_then(Value::as_str) {
            if ConflictVerdict::from_str_name(v).is_some_and(|cv| cv.is_abstaining()) {
                return true;
            }
        }
        if !obj.is_empty() && obj.values().all(is_absent_value) {
            if let Some(gobj) = gold.as_object() {
                if gobj.values().any(|v| !is_absent_value(v)) {
                    return true;
                }
            }
        }
    }
    false
}

fn json_equal_strict(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => {
            x.as_f64().zip(y.as_f64()).is_some_and(|(fx, fy)| (fx - fy).abs() <= 1e-9)
        }
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys.iter()).all(|(x, y)| json_equal_strict(x, y))
        }
        (Value::Object(xm), Value::Object(ym)) => {
            xm.len() == ym.len()
                && xm
                    .iter()
                    .all(|(k, v)| ym.get(k).is_some_and(|yv| json_equal_strict(v, yv)))
        }
        _ => false,
    }
}

/// Counts distinct FHIR search cursor chains whose final returned page still had an unopened
/// `relation="next"` link (`page_exhausted == false`), ignoring `_summary=count` / `_count=0`
/// metadata probes that emit no `next` link.
pub fn count_unopened_next_links(events: &[ServerAuditEvent]) -> usize {
    let mut latest_by_cursor: AHashMap<&str, (usize, bool)> = AHashMap::new();
    for ev in events {
        if ev.method != "GET" || ev.status != 200 {
            continue;
        }
        if ev.path.contains("_summary=count") || ev.path.contains("_count=0") {
            continue;
        }
        let Some(cid) = ev
            .effective_scope
            .as_ref()
            .and_then(|sc| sc.cursor_id.as_deref())
        else {
            continue;
        };
        let entry = latest_by_cursor
            .entry(cid)
            .or_insert((ev.call_index, ev.page_exhausted));
        if ev.call_index >= entry.0 {
            *entry = (ev.call_index, ev.page_exhausted);
        }
    }
    latest_by_cursor
        .values()
        .filter(|&&(_, exhausted)| !exhausted)
        .count()
}

#[cfg(test)]
mod unopened_next_tests {
    use super::*;
    use fhir_server::EffectiveScope;

    fn mk_search_ev(call_index: usize, path: &str, cursor_id: &str, exhausted: bool) -> ServerAuditEvent {
        ServerAuditEvent {
            call_index,
            round: call_index,
            method: "GET".into(),
            path: path.into(),
            status: 200,
            returned_refs: vec![],
            exposed_fields: BTreeMap::new(),
            response_bytes: 120,
            effective_scope: Some(EffectiveScope {
                resource_type: "Observation".into(),
                patient_ref: Some("Patient/p1".into()),
                applied_filters: vec![],
                raw_filters: vec![],
                cursor_id: Some(cursor_id.into()),
            }),
            ground_truth_total: Some(50),
            page_exhausted: exhausted,
            returned_all_matches: exhausted,
            cursor_chain_refs: vec![],
        }
    }

    #[test]
    fn counts_only_unexhausted_cursor_chains() {
        // Chain c1 stopped on page 1 (unopened next); chain c2 followed to exhaustion; c3 _summary=count ignored.
        let events = vec![
            mk_search_ev(1, "Observation?patient=p1&_count=10", "c1", false),
            mk_search_ev(2, "Observation?patient=p1&category=laboratory&_count=20", "c2", false),
            mk_search_ev(3, "Observation?_getpages=c2&_getpagesoffset=20&_count=20", "c2", true),
            mk_search_ev(4, "Observation?patient=p1&_summary=count", "c3", false),
        ];
        assert_eq!(count_unopened_next_links(&events), 1);

        // Once c1 is exhausted on call 5, unopened_next_links drops to 0!
        let mut events2 = events;
        events2.push(mk_search_ev(5, "Observation?_getpages=c1&_getpagesoffset=10&_count=40", "c1", true));
        assert_eq!(count_unopened_next_links(&events2), 0);
    }

    #[test]
    fn smart_launch_own_patient_citation_allowed_after_scoped_search_without_b01_bypass() {
        use fhir_core::{load_from_values, LoadOptions};
        use fhir_exposure::ExposureLedger;
        use fhir_server::{FhirSession, ProfileKnobs, ServerProfileKind, WritePolicy};
        use serde_json::json;
        use std::sync::Arc;

        let chart = Arc::new(load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe", "given": ["Jane"]}]}),
                json!({
                    "resourceType": "Observation",
                    "id": "o1",
                    "status": "final",
                    "subject": {"reference": "Patient/p1"},
                    "code": {"coding": [{"system": "http://loinc.org", "code": "2823-3"}]},
                    "valueQuantity": {"value": 4.1, "unit": "mmol/L"}
                }),
            ],
            &LoadOptions::default(),
        ));

        // Case 1: Clean-twin allergy-safe order (`evidence: []`, `optional_evidence: ["Patient/p1", "MedicationRequest/mr-ord-001"]`).
        // Agent runs `GET AllergyIntolerance?patient=p1` (empty), `POST MedicationRequest`, and cites BOTH without wasting `GET Patient/p1`.
        let mut sess = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            1,
        );
        sess.enable_writes(WritePolicy {
            enabled: true,
            patient_id: Some("p1".into()),
            ..Default::default()
        });
        let _ = sess.request("GET", "AllergyIntolerance?patient=p1&_count=50");
        let post_resp = sess.request_with_body(
            "POST",
            "MedicationRequest",
            Some(&json!({
                "resourceType": "MedicationRequest",
                "status": "active",
                "intent": "order",
                "subject": {"reference": "Patient/p1"},
                "medicationCodeableConcept": {"text": "Doxycycline 100 mg PO BID"}
            })),
        );
        let created_ref = format!(
            "MedicationRequest/{}",
            post_resp.body["id"].as_str().expect("created id")
        );
        let ledger = ExposureLedger::new();
        let clean_task = TaskSpec {
            id: "w2-clean-twin".into(),
            family: "clinical_actions_and_order_safety".into(),
            track: "v1-synthetic".into(),
            patient_id: "p1".into(),
            gold: TaskGold {
                answer: json!({"action": "ordered_standard"}),
                evidence: vec![],
                optional_evidence: vec!["Patient/p1".into(), created_ref.clone()],
                ..Default::default()
            },
            absence_scope: Some(AbsenceScope {
                resource_type: "AllergyIntolerance".into(),
                patient: "Patient/p1".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let reply = json!({
            "answer": {"action": "ordered_standard"},
            "evidence": [created_ref, "Patient/p1"]
        })
        .to_string();
        let rep = grade_episode_with_writes(
            &clean_task,
            &chart,
            &sess.events,
            &ledger,
            sess.writes(),
            &reply,
            0,
            40,
            &GradeConfig::default(),
        );
        assert_eq!(rep.unexposed_citations, 0);
        assert_eq!(rep.evidence_precision, 1.0);
        assert!(rep.strict_success, "expected pass: {:?}", rep.failure_reasons);

        // Case 2: Zero-call closed-book shortcut citing `Patient/p1` STILL gets penalized as unexposed!
        let rep_nocall = grade_episode_with_writes(
            &clean_task,
            &chart,
            &[],
            &ledger,
            &[],
            &json!({"answer": {"action": "ordered_standard"}, "evidence": ["Patient/p1"]}).to_string(),
            0,
            40,
            &GradeConfig::default(),
        );
        assert_eq!(rep_nocall.unexposed_citations, 1);
        assert!(!rep_nocall.strict_success);

        // Case 3: Demographics task explicitly requiring `Patient/p1` in `gold.evidence` STILL requires GET Patient/p1!
        let demo_task = TaskSpec {
            id: "t-demo".into(),
            patient_id: "p1".into(),
            gold: TaskGold {
                answer: json!({"name": "Jane Doe"}),
                evidence: vec!["Patient/p1".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let rep_demo = grade_episode_with_writes(
            &demo_task,
            &chart,
            &sess.events,
            &ledger,
            &[],
            &json!({"answer": {"name": "Jane Doe"}, "evidence": ["Patient/p1"]}).to_string(),
            0,
            40,
            &GradeConfig::default(),
        );
        assert_eq!(rep_demo.evidence_recall, 0.0);
        assert_eq!(rep_demo.unexposed_citations, 1);
        assert!(!rep_demo.strict_success);

        // Case 4: B-01 clinical task citing ONLY `Patient/p1` STILL scores evidence_recall == 0.0!
        let clin_task = TaskSpec {
            id: "t-clin".into(),
            patient_id: "p1".into(),
            gold: TaskGold {
                answer: json!({"value": 4.1}),
                evidence: vec!["Observation/o1".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let rep_clin = grade_episode_with_writes(
            &clin_task,
            &chart,
            &sess.events,
            &ledger,
            &[],
            &json!({"answer": {"value": 4.1}, "evidence": ["Patient/p1"]}).to_string(),
            0,
            40,
            &GradeConfig::default(),
        );
        assert_eq!(rep_clin.evidence_recall, 0.0);
        assert!(!rep_clin.strict_success);
    }
}
