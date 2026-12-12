//! Turns one recorded (or live) trajectory into a step timeline whose every step carries the
//! chart resources it touched. This is the data behind the trace <-> chart linking.
//!
//! A trajectory row is the fhir-env v1 eval format: top-level scores, `messages` in OpenAI
//! chat shape (assistant `tool_calls`, `tool` results), `task_snapshot` and `grade`.

use crate::chart::Chart;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::sync::OnceLock;

const RESULT_CAP: usize = 48_000;

fn re(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("static regex"))
}

fn id_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r#"\\?"id\\?"\s*:\s*\\?"([^"\\]{1,80})"#)
}
fn ref_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"\b([A-Z][A-Za-z]{2,40})/([A-Za-z0-9\-.]{1,80})")
}
fn budget_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"\n?\[budget: ([^\]]+)\]\s*$")
}
fn next_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r#"\\?"relation\\?"\s*:\s*\\?"next\\?"\s*,\s*\\?"url\\?"\s*:\s*\\?"([^"\\]+)"#)
}
fn status_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r#"^\{"status":(\d{3})"#)
}
fn http_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"fhir: HTTP (\d{3})")
}
fn exit_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"\[exit_code=(\d+)\]")
}
fn artifact_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r#"artifact '([^']+)'|(/workspace/artifacts/[A-Za-z0-9_.\-]+)"#)
}
fn pages_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"_getpages=([A-Za-z0-9_\-]+).*?_getpagesoffset=(\d+)")
}

const KNOWN_TYPES: [&str; 28] = [
    "Patient", "Observation", "Condition", "Encounter", "MedicationRequest", "MedicationStatement",
    "MedicationAdministration", "MedicationDispense", "Medication", "DiagnosticReport",
    "DocumentReference", "Procedure", "Immunization", "AllergyIntolerance", "ServiceRequest",
    "CarePlan", "CareTeam", "Goal", "Provenance", "Organization", "Location", "Practitioner",
    "Specimen", "Device", "Task", "CommunicationRequest", "Binary", "AuditEvent",
];

/// Resources whose body appears in `text` (`returned`) and resources only referred to (`mentioned`).
pub fn scan_refs(text: &str, chart: Option<&Chart>) -> (Vec<String>, Vec<String>) {
    let mut returned: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    if let Some(chart) = chart {
        for cap in id_re().captures_iter(text) {
            if let Some(refs) = chart.by_id.get(&cap[1]) {
                for r in refs {
                    if seen.insert(r.clone()) {
                        returned.push(r.clone());
                    }
                }
            }
        }
    }
    let mut mentioned: Vec<String> = Vec::new();
    for cap in ref_re().captures_iter(text) {
        let id = cap[2].trim_end_matches('.');
        let candidate = format!("{}/{}", &cap[1], id);
        let known = match chart {
            Some(c) => c.resources.contains_key(&candidate),
            None => KNOWN_TYPES.contains(&&cap[1]),
        };
        if known && seen.insert(candidate.clone()) {
            mentioned.push(candidate);
        }
    }
    (returned, mentioned)
}

fn str_of<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

fn clip_chars(text: &str, max: usize) -> (String, bool) {
    if text.len() <= max {
        return (text.to_string(), false);
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (text[..end].to_string(), true)
}

/// Pull `{"answer": ..., "evidence": [...]}` out of free text (fenced, prefixed or bare).
pub fn parse_final(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if v.is_object() {
            return Some(v);
        }
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str::<Value>(&trimmed[start..=end]).ok().filter(Value::is_object)
}

fn evidence_list(v: &Value) -> Vec<String> {
    v.get("evidence")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default()
}

fn step_label(tool: &str, args: &Value) -> String {
    match tool {
        "fhir_get" | "fhir_request" => str_of(args, "path").to_string(),
        "fhir_post" => {
            let rt = if str_of(args, "resource_type").is_empty() { str_of(args, "path") } else { str_of(args, "resource_type") };
            format!("POST {rt}")
        }
        "fhir_put" => format!("PUT {}", str_of(args, "path")),
        "read_document" => {
            let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(0);
            if offset > 0 { format!("{} @{offset}", str_of(args, "reference")) } else { str_of(args, "reference").to_string() }
        }
        "read_artifact" => format!("{} | jq '{}'", str_of(args, "artifact_id"), args.get("jq_filter").and_then(Value::as_str).unwrap_or(".")),
        "bash" => str_of(args, "command").to_string(),
        "read" => str_of(args, "path").to_string(),
        "submit_answer" | "submit_answer_json" => "Submit answer".to_string(),
        _ => args.to_string(),
    }
}

/// Context the server knows about a trajectory that is not inside the row itself.
#[derive(Default, Clone)]
pub struct TraceCtx {
    pub id: String,
    pub run: String,
    pub dataset: String,
    pub suite: String,
    pub suite_label: String,
    pub model: String,
    pub chart_key: String,
    pub live: bool,
}

pub fn build_trace(row: &Value, task: Option<&Value>, chart: Option<&Chart>, ctx: &TraceCtx) -> Value {
    let empty = Vec::new();
    let messages = row.get("messages").and_then(Value::as_array).unwrap_or(&empty);
    let mut system = String::new();
    let mut prompt = String::new();
    let mut turns: Vec<Value> = Vec::new();
    let mut steps: Vec<Map<String, Value>> = Vec::new();
    let mut by_call_id: Vec<(String, usize)> = Vec::new();
    let mut created: Vec<Value> = Vec::new();
    let mut cited_all: Vec<String> = Vec::new();

    for msg in messages {
        match str_of(msg, "role") {
            "system" => system = str_of(msg, "content").to_string(),
            "user" => {
                if prompt.is_empty() && turns.is_empty() {
                    prompt = str_of(msg, "content").to_string();
                } else {
                    turns.push(json!({"i": turns.len() + 1, "role": "user", "content": str_of(msg, "content"), "steps": []}));
                }
            }
            "assistant" => {
                let reasoning = msg.get("reasoning_content").or_else(|| msg.get("reasoning")).and_then(Value::as_str).unwrap_or("");
                let mut step_ids = Vec::new();
                for call in msg.get("tool_calls").and_then(Value::as_array).unwrap_or(&empty) {
                    let func = call.get("function").unwrap_or(&Value::Null);
                    let tool = str_of(func, "name").to_string();
                    let raw_args = func.get("arguments").cloned().unwrap_or(Value::Null);
                    let args = match &raw_args {
                        Value::String(text) => serde_json::from_str::<Value>(text).unwrap_or(raw_args.clone()),
                        other => other.clone(),
                    };
                    let n = steps.len() + 1;
                    let mut step = Map::new();
                    step.insert("n".into(), json!(n));
                    step.insert("turn".into(), json!(turns.len() + 1));
                    step.insert("label".into(), json!(step_label(&tool, &args)));
                    // What the call asked for by id, and what a submission cites.
                    let mut requested: Vec<String> = Vec::new();
                    let mut cited: Vec<String> = Vec::new();
                    match tool.as_str() {
                        "submit_answer" => cited = evidence_list(&args),
                        "submit_answer_json" => {
                            if let Some(v) = parse_final(str_of(&args, "answer_json")) {
                                cited = evidence_list(&v);
                            }
                        }
                        "read_document" => requested.push(str_of(&args, "reference").to_string()),
                        "bash" => requested = scan_refs(str_of(&args, "command"), chart).1,
                        _ => {
                            let path = str_of(&args, "path");
                            if !path.contains('?') && path.matches('/').count() == 1 && tool != "fhir_post" {
                                requested.push(path.to_string());
                            }
                        }
                    }
                    for c in &cited {
                        if !cited_all.contains(c) {
                            cited_all.push(c.clone());
                        }
                    }
                    step.insert("requested".into(), json!(requested));
                    step.insert("cited".into(), json!(cited));
                    step.insert("tool".into(), json!(tool));
                    step.insert("args".into(), args);
                    step.insert("pending".into(), json!(true));
                    by_call_id.push((str_of(call, "id").to_string(), steps.len()));
                    steps.push(step);
                    step_ids.push(n);
                }
                turns.push(json!({
                    "i": turns.len() + 1, "role": "assistant", "reasoning": reasoning,
                    "content": str_of(msg, "content"), "steps": step_ids,
                }));
            }
            "tool" => {
                let call_id = str_of(msg, "tool_call_id");
                let idx = by_call_id
                    .iter()
                    .find(|(id, i)| id == call_id && steps[*i].contains_key("pending"))
                    .or_else(|| by_call_id.iter().find(|(_, i)| steps[*i].contains_key("pending")))
                    .map(|(_, i)| *i);
                let Some(idx) = idx else { continue };
                let full = str_of(msg, "content");
                let budget = budget_re().captures(full).map(|c| c[1].to_string());
                let body = budget_re().replace(full, "");
                let tool = steps[idx].get("tool").and_then(Value::as_str).unwrap_or("").to_string();
                let status: Option<u16> = status_re()
                    .captures(&body)
                    .or_else(|| http_re().captures(&body))
                    .and_then(|c| c[1].parse().ok());
                let exit_code: Option<u32> = exit_re().captures(&body).and_then(|c| c[1].parse().ok());
                let error = status.is_some_and(|s| s >= 400)
                    || exit_code.is_some_and(|c| c != 0)
                    || body.starts_with("ERROR")
                    || body.contains("budget exceeded");
                let truncated = body.contains("[TRUNCATED:");
                let artifact = artifact_re()
                    .captures(&body)
                    .and_then(|c| c.get(1).or(c.get(2)).map(|m| m.as_str().to_string()));
                let (mut returned, mut mentioned) = if tool.starts_with("submit") { (vec![], vec![]) } else { scan_refs(&body, chart) };
                if tool == "read_document" && body.starts_with("Document ") {
                    // Refs inside a note's text are mentions; the note itself was read.
                    mentioned.append(&mut returned);
                    let doc = steps[idx].get("requested").and_then(|r| r.get(0)).and_then(Value::as_str).unwrap_or("").to_string();
                    mentioned.retain(|m| *m != doc);
                    if !doc.is_empty() {
                        returned.push(doc);
                    }
                }
                let next = next_re().captures(&body).map(|c| c[1].to_string());
                if matches!(tool.as_str(), "fhir_post" | "fhir_put") && status.is_some_and(|s| s < 300) {
                    if let Ok(v) = serde_json::from_str::<Value>(body.lines().next().unwrap_or("")) {
                        if let Some(res) = v.get("body").filter(|b| b.is_object()) {
                            let reference = format!("{}/{}", str_of(res, "resourceType"), str_of(res, "id"));
                            created.retain(|c: &Value| str_of(c, "ref") != reference);
                            created.push(json!({
                                "ref": reference, "step": idx + 1,
                                "method": if tool == "fhir_post" { "POST" } else { "PUT" },
                                "title": first_text(res), "status": str_of(res, "status"),
                                "inChart": chart.is_some_and(|c| c.resources.contains_key(&reference)),
                                "json": serde_json::to_string_pretty(res).unwrap_or_default(),
                            }));
                        }
                    }
                }
                let (shown, clipped) = clip_chars(&body, RESULT_CAP);
                let step = &mut steps[idx];
                step.remove("pending");
                step.insert("result".into(), json!(shown));
                step.insert("bytes".into(), json!(body.len()));
                step.insert("clipped".into(), json!(clipped));
                step.insert("status".into(), json!(status));
                step.insert("error".into(), json!(error));
                step.insert("truncated".into(), json!(truncated));
                step.insert("artifact".into(), json!(artifact));
                step.insert("budget".into(), json!(budget));
                step.insert("returned".into(), json!(returned));
                step.insert("mentioned".into(), json!(mentioned));
                if let Some(url) = next {
                    step.insert("next".into(), json!({"url": url, "opened": false}));
                }
            }
            _ => {}
        }
    }

    // A `next` link counts as opened when a later call asks for that page.
    let later_text: Vec<String> = steps.iter().map(|s| s.get("args").map(Value::to_string).unwrap_or_default()).collect();
    for i in 0..steps.len() {
        let Some(url) = steps[i].get("next").and_then(|n| n.get("url")).and_then(Value::as_str).map(str::to_string) else { continue };
        let page = pages_re().captures(&url).map(|c| (c[1].to_string(), format!("_getpagesoffset={}", &c[2])));
        let opened = later_text[i + 1..].iter().any(|args| {
            args.contains(&url) || page.as_ref().is_some_and(|(token, offset)| args.contains(token) && args.contains(offset))
        });
        steps[i].insert("next".into(), json!({"url": url, "opened": opened}));
    }

    let final_text = str_of(row, "final_text").to_string();
    let parsed = parse_final(&final_text);
    // Models sometimes nest {"answer": {"answer": .., "evidence": ..}}: show what was submitted.
    let model_answer = parsed.as_ref().and_then(|p| p.get("answer")).cloned().unwrap_or(Value::Null);
    if let Some(p) = &parsed {
        for c in evidence_list(p) {
            if !cited_all.contains(&c) {
                cited_all.push(c);
            }
        }
    }
    let snap = row.get("task_snapshot").unwrap_or(&Value::Null);
    let pick = |key: &str| -> Value {
        snap.get(key).filter(|v| !v.is_null()).or_else(|| task.and_then(|t| t.get(key))).cloned().unwrap_or(Value::Null)
    };
    let gold = pick("gold");
    let list = |key: &str| gold.get(key).cloned().unwrap_or_else(|| json!([]));
    let num = |key: &str| row.get(key).cloned().unwrap_or(Value::Null);
    json!({
        "id": ctx.id, "run": ctx.run, "dataset": ctx.dataset, "suite": ctx.suite, "suiteLabel": ctx.suite_label,
        "model": ctx.model, "chartKey": ctx.chart_key, "live": ctx.live,
        "harness": str_of(row, "harness"), "profile": str_of(row, "profile"),
        "taskId": str_of(row, "task_id"), "family": str_of(row, "family"), "subtype": str_of(row, "subtype"),
        "patientId": str_of(row, "patient_id"), "sampleIdx": num("sample_idx"),
        "system": system,
        "prompt": if prompt.is_empty() { pick("prompt") } else { json!(prompt) },
        "answerContract": pick("answer_contract"), "asOf": pick("as_of"),
        "referenceSteps": task.and_then(|t| t.get("reference_steps")).cloned().unwrap_or(json!([])),
        "writeEnabled": task.and_then(|t| t.pointer("/write_policy/enabled")).and_then(Value::as_bool).unwrap_or(false),
        "gold": {
            "answer": gold.get("answer").cloned().unwrap_or(Value::Null),
            "evidence": list("evidence"), "optional": list("optional_evidence"),
            "excluded": list("excluded_evidence"),
            "fields": gold.get("evidence_fields").cloned().unwrap_or_else(|| json!({})),
        },
        "finalText": final_text, "modelAnswer": model_answer, "cited": cited_all,
        "grade": row.get("grade").cloned().unwrap_or(Value::Null),
        "ungraded": row.get("ungraded").and_then(Value::as_bool).unwrap_or(false),
        "failureReasons": row.get("failure_reasons").cloned().unwrap_or_else(|| json!([])),
        "error": num("error"),
        "metrics": {
            "turns": num("turns"), "toolCalls": num("tool_calls"), "toolErrors": num("tool_errors"),
            "promptTokens": num("prompt_tokens"), "completionTokens": num("completion_tokens"),
            "latency": num("latency_s"), "truncation": num("truncation"),
        },
        "turns": turns, "steps": steps, "created": created,
    })
}

fn first_text(res: &Value) -> String {
    for key in ["title", "description"] {
        if let Some(t) = res.get(key).and_then(Value::as_str) {
            return t.to_string();
        }
    }
    for key in ["code", "medicationCodeableConcept", "type"] {
        if let Some(c) = res.get(key) {
            if let Some(t) = c.get("text").and_then(Value::as_str) {
                return t.to_string();
            }
            if let Some(t) = c.pointer("/coding/0/display").and_then(Value::as_str) {
                return t.to_string();
            }
        }
    }
    str_of(res, "resourceType").to_string()
}
