//! Live agent runs and exact replays, both through the in-process fhir-env `SessionManager`.
//!
//! The model is any OpenAI-compatible `/chat/completions` endpoint. API keys come from the
//! environment or `config.local.toml`, are used only as a request header, and are never
//! returned to the browser, written to disk or logged.

use crate::{Shared, store};
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::Json;
use ehrc_core::chart::Chart;
use ehrc_core::link::{build_trace, parse_final, TraceCtx};
use fhir_env_runtime::SessionManager;
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

// ---- endpoint configuration ------------------------------------------------------------------

struct Endpoint {
    name: String,
    base_url: String,
    model: String,
    api_key: String,
    note: String,
}

fn configured(app_dir: &Path) -> Vec<Endpoint> {
    let mut out = Vec::new();
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    if !env("EHRC_LLM_BASE_URL").is_empty() {
        out.push(Endpoint {
            name: if env("EHRC_LLM_NAME").is_empty() { "Environment".into() } else { env("EHRC_LLM_NAME") },
            base_url: env("EHRC_LLM_BASE_URL").trim_end_matches('/').to_string(),
            model: env("EHRC_LLM_MODEL"),
            api_key: env("EHRC_LLM_API_KEY"),
            note: "from EHRC_LLM_* environment variables".into(),
        });
    }
    if let Some(cfg) = std::fs::read_to_string(app_dir.join("config.local.toml")).ok().and_then(|t| t.parse::<toml::Table>().ok()) {
        for row in cfg.get("endpoints").and_then(|e| e.as_array()).into_iter().flatten() {
            let get = |k: &str| row.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
            if get("base_url").is_empty() {
                continue;
            }
            let key = if get("api_key").is_empty() && !get("api_key_env").is_empty() { env(&get("api_key_env")) } else { get("api_key") };
            out.push(Endpoint {
                name: if get("name").is_empty() { get("base_url") } else { get("name") },
                base_url: get("base_url").trim_end_matches('/').to_string(),
                model: get("model"),
                api_key: key,
                note: "from config.local.toml".into(),
            });
        }
    }
    // Local-first defaults; no model is assumed, the endpoint is asked what it serves.
    for (name, url, note) in [
        ("Local vLLM", "http://127.0.0.1:8000/v1", "vllm serve <model> --port 8000"),
        ("Local llama.cpp", "http://127.0.0.1:8080/v1", "llama-server -m <model.gguf> --jinja --port 8080"),
    ] {
        if !out.iter().any(|e| e.base_url == url) {
            out.push(Endpoint { name: name.into(), base_url: url.into(), model: String::new(), api_key: String::new(), note: note.into() });
        }
    }
    out
}

async fn list_models(http: &reqwest::Client, base: &str, key: &str) -> Option<Vec<String>> {
    let mut req = http.get(format!("{base}/models")).timeout(Duration::from_millis(1500));
    if !key.is_empty() {
        req = req.bearer_auth(key);
    }
    let body: Value = req.send().await.ok()?.error_for_status().ok()?.json().await.ok()?;
    Some(
        body.get("data")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|m| m.get("id").and_then(Value::as_str)).map(str::to_string).collect())
            .unwrap_or_default(),
    )
}

pub async fn endpoints(State(app): State<Shared>) -> Json<Value> {
    let mut out = Vec::new();
    for ep in configured(&app.app_dir) {
        let models = list_models(&app.http, &ep.base_url, &ep.api_key).await;
        out.push(json!({
            "name": ep.name, "baseUrl": ep.base_url, "model": ep.model, "hasKey": !ep.api_key.is_empty(),
            "note": ep.note, "reachable": models.is_some(), "models": models.unwrap_or_default(),
        }));
    }
    Json(json!(out))
}

// ---- fhir-env helpers --------------------------------------------------------------------------

fn action_of(tool: &str, args: &Value) -> Value {
    let mut action = args.as_object().cloned().unwrap_or_default();
    if tool == "fhir_post" && !action.contains_key("path") {
        if let Some(rt) = action.remove("resource_type") {
            action.insert("path".into(), rt);
        }
    }
    action.insert("tool".into(), json!(tool));
    Value::Object(action)
}

fn reset(env: &SessionManager, task: &Value, chart_path: &Path, profile: &str, max_turns: usize) -> Result<Value, String> {
    env.dispatch_rpc(
        "reset",
        json!({
            "task": task,
            "chart_path": chart_path.to_string_lossy(),
            "config": {"profile": profile, "max_turns": max_turns, "max_calls": max_turns * 2},
        }),
    )
}

/// Re-execute a recorded trace's tool calls. Returns per-step exposure and a fresh grade.
pub fn replay(env: &SessionManager, task: &Value, chart_path: &Path, profile: &str, detail: &Value, final_text: Option<&str>) -> Value {
    let out = match reset(env, task, chart_path, profile, 100_000) {
        Ok(v) => v,
        Err(e) => return json!({"available": false, "reason": format!("Replay could not start: {e}")}),
    };
    let ep = out["episode_id"].as_str().unwrap_or("").to_string();
    let mut steps = Vec::new();
    let mut done = false;
    for step in detail["steps"].as_array().into_iter().flatten() {
        let recorded = step["result"].as_str().unwrap_or("");
        // Calls the harness rejected before they reached the environment are not replayed.
        if done || recorded.starts_with("ERROR:") || step.get("pending").is_some() {
            steps.push(json!({"n": step["n"], "skipped": true, "exposed": {}}));
            continue;
        }
        let tool = step["tool"].as_str().unwrap_or("");
        match env.dispatch_rpc("step", json!({"episode_id": ep, "action": action_of(tool, &step["args"])})) {
            Ok(res) => {
                // The runtime appends a `[budget: ...]` line whose counters depend on the caps.
                let output = res["tool_output"].as_str().unwrap_or("");
                let output = output.rfind("\n[budget:").map_or(output, |i| &output[..i]);
                let head: String = output.chars().take(1500).collect();
                done = res["done"].as_bool().unwrap_or(false);
                steps.push(json!({
                    "n": step["n"], "exposed": res["exposed_delta"], "status": res["status"],
                    "match": tool.starts_with("submit") || recorded.starts_with(head.trim_end()),
                }));
            }
            Err(e) => steps.push(json!({"n": step["n"], "skipped": true, "exposed": {}, "error": e})),
        }
    }
    let grade = env.dispatch_rpc("grade", json!({"episode_id": ep, "final_text": final_text})).ok();
    let _ = env.dispatch_rpc("close", json!({"episode_id": ep}));
    json!({"available": true, "steps": steps, "grade": grade})
}

// ---- live runs ---------------------------------------------------------------------------------

fn today() -> String {
    // Civil date from the Unix epoch (UTC), without pulling in a date crate.
    let days = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() / 86_400).unwrap_or(0) as i64;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!("{:04}{:02}{:02}", yoe + era * 400 + i64::from(m <= 2), m, d)
}

struct Run {
    app: Shared,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    chart: Arc<Chart>,
    task: Value,
    ctx: TraceCtx,
    row: Map<String, Value>,
    messages: Vec<Value>,
    exposure: Vec<Value>,
}

impl Run {
    /// Push the whole trace so far; the browser renders it with the same code as a stored trace.
    async fn emit(&self, phase: &str, note: &str) -> bool {
        let mut row = self.row.clone();
        row.insert("messages".into(), Value::Array(self.messages.clone()));
        let trace = build_trace(&Value::Object(row), Some(&self.task), Some(&self.chart), &self.ctx);
        let payload = json!({"phase": phase, "note": note, "trace": trace, "exposure": self.exposure});
        self.tx.send(Ok(Event::default().data(payload.to_string()))).await.is_ok()
    }
}

pub async fn run(State(app): State<Shared>, Json(body): Json<Value>) -> Sse<ReceiverStream<Result<Event, Infallible>>> {
    let (tx, rx) = mpsc::channel(32);
    tokio::spawn(async move {
        let fail_tx = tx.clone();
        if let Err(message) = drive(app, body, tx).await {
            let _ = fail_tx.send(Ok(Event::default().data(json!({"phase": "error", "note": message}).to_string()))).await;
        }
    });
    Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default())
}

async fn drive(app: Shared, body: Value, tx: mpsc::Sender<Result<Event, Infallible>>) -> Result<(), String> {
    let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
    let dataset = text("dataset");
    let chart_key = text("chartKey");
    let patient = text("patientId");
    let mode = text("mode"); // "llm" or "reference"
    let profile = if text("profile").is_empty() { "hapi-stock".to_string() } else { text("profile") };
    let max_turns = body.get("maxTurns").and_then(Value::as_u64).unwrap_or(24).clamp(1, 60) as usize;

    let chart = app.store.chart(&chart_key, Some(&patient)).ok_or("Chart not found")?;
    let chart_path = app.store.chart_path(&chart_key).ok_or("Chart file not found")?;

    // A benchmark task (graded against gold) or a free-form question (ungraded).
    let known = app.store.tasks.get(&(dataset.clone(), text("taskId"))).map(|(si, t)| (app.store.suites[*si].key.clone(), t.clone()));
    let ungraded = known.is_none();
    let (suite, task) = match known {
        Some((suite, t)) => (suite, (*t).clone()),
        None => {
            if text("question").is_empty() {
                return Err("Enter a question or pick a benchmark task.".into());
            }
            let millis = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
            let as_of = text("asOf");
            (
                "live".to_string(),
                json!({
                    "id": format!("live-{millis}"), "family": "freeform", "track": "live", "patient_id": patient,
                    "prompt": text("question"), "as_of": if as_of.is_empty() { Value::Null } else { json!(as_of) },
                    "gold": {"answer": null, "evidence": []},
                }),
            )
        }
    };
    if mode == "reference" && ungraded {
        return Err("The scripted reference plan needs a benchmark task.".into());
    }

    // Resolve the endpoint. Keys stay server-side: a configured endpoint is addressed by name.
    let (base_url, api_key, mut model) = if mode == "reference" {
        (String::new(), String::new(), "reference-plan (no model)".to_string())
    } else {
        let wanted = text("endpoint");
        match configured(&app.app_dir).into_iter().find(|e| e.name == wanted) {
            Some(ep) => (ep.base_url, ep.api_key, if text("model").is_empty() { ep.model } else { text("model") }),
            None => {
                let base = text("baseUrl").trim_end_matches('/').to_string();
                if !(base.starts_with("http://") || base.starts_with("https://")) {
                    return Err("Choose an endpoint or enter a base URL such as http://127.0.0.1:8000/v1.".into());
                }
                (base, text("apiKey"), text("model"))
            }
        }
    };
    if mode != "reference" && model.is_empty() {
        model = list_models(&app.http, &base_url, &api_key)
            .await
            .and_then(|m| m.into_iter().next())
            .ok_or_else(|| format!("No model reachable at {base_url}. Start a server or pick another endpoint."))?;
    }

    let env = app.env.clone();
    let (task_c, path_c, profile_c) = (task.clone(), chart_path.clone(), profile.clone());
    let reset_out = tokio::task::spawn_blocking(move || reset(&env, &task_c, &path_c, &profile_c, max_turns))
        .await
        .map_err(|e| e.to_string())??;
    let ep = reset_out["episode_id"].as_str().unwrap_or("").to_string();

    let mut row = Map::new();
    for (k, v) in [
        ("task_id", task["id"].clone()), ("patient_id", json!(patient)), ("family", task["family"].clone()),
        ("subtype", task.get("subtype").cloned().unwrap_or(json!(""))), ("split", json!("live")),
        ("profile", json!(profile)), ("harness", json!("budget_fold_v3")), ("sample_idx", json!(0)),
        ("model", json!(model.rsplit('/').next().unwrap_or(&model).trim_end_matches(".gguf"))), ("suite", json!(suite)), ("chart_key", json!(chart_key)), ("ungraded", json!(ungraded)),
        ("task_snapshot", json!({
            "prompt": task["prompt"], "answer_contract": task.get("answer_contract"), "as_of": task.get("as_of"),
            "gold": if ungraded { Value::Null } else { task["gold"].clone() },
        })),
    ] {
        row.insert(k.into(), v);
    }
    let ctx = TraceCtx {
        id: "live".into(), run: "live".into(), dataset: dataset.clone(), suite_label: store::suite_label(&suite),
        suite, model: model.clone(), chart_key: chart_key.clone(), live: true,
    };
    let mut run = Run {
        app: app.clone(), tx, chart, task: task.clone(), ctx, row,
        messages: vec![
            json!({"role": "system", "content": reset_out["system_prompt"]}),
            json!({"role": "user", "content": reset_out["user_prompt"]}),
        ],
        exposure: Vec::new(),
    };
    let started = Instant::now();
    let (mut prompt_tokens, mut completion_tokens, mut turns, mut n_step) = (0u64, 0u64, 0usize, 0usize);
    let mut final_text: Option<String> = None;
    let mut failure: Option<String> = None;

    // One closure-free helper: execute a tool call in the environment and record it.
    async fn exec(run: &mut Run, ep: &str, n_step: &mut usize, call_id: &str, tool: &str, args: Value, usage: (u64, u64)) -> Result<(bool, Option<String>), String> {
        *n_step += 1;
        let env = run.app.env.clone();
        let params = json!({"episode_id": ep, "action": action_of(tool, &args), "prompt_tokens": usage.0, "completion_tokens": usage.1});
        let res = tokio::task::spawn_blocking(move || env.dispatch_rpc("step", params)).await.map_err(|e| e.to_string())?;
        let (content, done, submitted) = match res {
            Ok(v) => {
                run.exposure.push(json!({"n": *n_step, "exposed": v["exposed_delta"], "status": v["status"], "match": true}));
                (
                    v["tool_output"].as_str().unwrap_or("").to_string(),
                    v["done"].as_bool().unwrap_or(false),
                    v["submitted_final"].as_str().map(str::to_string),
                )
            }
            Err(e) => {
                run.exposure.push(json!({"n": *n_step, "exposed": {}, "skipped": true}));
                (format!("ERROR: {e}"), false, None)
            }
        };
        run.messages.push(json!({"role": "tool", "tool_call_id": call_id, "name": tool, "content": content}));
        Ok((done, submitted))
    }

    if mode == "reference" {
        // Scripted stand-in for a model: the task's own reference plan, then the gold answer.
        let plan = task.get("reference_steps").and_then(Value::as_array).cloned().unwrap_or_default();
        for (i, step) in plan.iter().enumerate() {
            let method = step["method"].as_str().unwrap_or("GET");
            let named = step.get("tool").and_then(Value::as_str);
            let path = step["path"].as_str().or(step["reference"].as_str()).or(step["artifact_id"].as_str()).unwrap_or("");
            let (tool, args) = match (named, method) {
                // Tool-shaped step: pass every other field through as the arguments.
                (Some(t), _) => {
                    let mut a = step.as_object().cloned().unwrap_or_default();
                    a.remove("tool");
                    (t, Value::Object(a))
                }
                (None, "POST") => ("fhir_post", json!({"path": path, "body": step["body"]})),
                (None, "PUT") => ("fhir_put", json!({"path": path, "body": step["body"]})),
                // The runtime only counts a note as read through read_document, so a
                // plain GET of one note is replayed with the tool a model would use.
                _ if path.starts_with("DocumentReference/") && !path.contains('?') => ("read_document", json!({"reference": path})),
                _ => ("fhir_get", json!({"path": path})),
            };
            let id = format!("ref-{i}");
            run.messages.push(json!({
                "role": "assistant", "content": "", "reasoning_content": format!("Reference plan step {} of {}.", i + 1, plan.len()),
                "tool_calls": [{"id": id, "type": "function", "function": {"name": tool, "arguments": args.to_string()}}],
            }));
            turns += 1;
            if !run.emit("tool", &format!("{tool} {path}")).await {
                return Ok(());
            }
            exec(&mut run, &ep, &mut n_step, &id, tool, args, (0, 0)).await?;
            tokio::time::sleep(Duration::from_millis(450)).await;
        }
        let args = json!({"answer": task["gold"]["answer"], "evidence": task["gold"]["evidence"]});
        run.messages.push(json!({
            "role": "assistant", "content": "", "reasoning_content": "Submitting the task's gold answer.",
            "tool_calls": [{"id": "ref-submit", "type": "function", "function": {"name": "submit_answer", "arguments": args.to_string()}}],
        }));
        turns += 1;
        let (_, submitted) = exec(&mut run, &ep, &mut n_step, "ref-submit", "submit_answer", args, (0, 0)).await?;
        final_text = submitted;
    } else {
        let temperature = body.get("temperature").and_then(Value::as_f64).unwrap_or(0.2);
        'outer: while turns < max_turns {
            turns += 1;
            if !run.emit("thinking", &format!("Waiting for {model} (turn {turns})")).await {
                break; // browser went away
            }
            let mut req = app
                .http
                .post(format!("{base_url}/chat/completions"))
                .timeout(Duration::from_secs(300))
                .json(&json!({
                    "model": model, "messages": run.messages, "tools": reset_out["tools_schema"],
                    "tool_choice": "auto", "temperature": temperature, "max_tokens": 4096,
                }));
            if !api_key.is_empty() {
                req = req.bearer_auth(&api_key);
            }
            let resp = match req.send().await {
                Ok(r) => r,
                Err(e) => {
                    failure = Some(format!("Model request failed: {}", e.without_url()));
                    break;
                }
            };
            let status = resp.status();
            let payload: Value = resp.json().await.unwrap_or(Value::Null);
            if !status.is_success() {
                let detail = payload.pointer("/error/message").and_then(Value::as_str).unwrap_or("no detail");
                failure = Some(format!("Model endpoint returned {status}: {detail}"));
                break;
            }
            let usage = (
                payload.pointer("/usage/prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
                payload.pointer("/usage/completion_tokens").and_then(Value::as_u64).unwrap_or(0),
            );
            prompt_tokens += usage.0;
            completion_tokens += usage.1;
            let Some(msg) = payload.pointer("/choices/0/message").cloned() else {
                failure = Some("Model endpoint returned no message.".into());
                break;
            };
            let calls = msg.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
            let mut assistant = json!({"role": "assistant", "content": msg.get("content").and_then(Value::as_str).unwrap_or("")});
            if let Some(r) = msg.get("reasoning_content").or_else(|| msg.get("reasoning")).filter(|r| r.is_string()) {
                assistant["reasoning_content"] = r.clone();
            }
            if !calls.is_empty() {
                assistant["tool_calls"] = json!(calls);
            }
            run.messages.push(assistant);
            if calls.is_empty() {
                final_text = Some(msg.get("content").and_then(Value::as_str).unwrap_or("").to_string());
                break;
            }
            for call in &calls {
                let tool = call.pointer("/function/name").and_then(Value::as_str).unwrap_or("").to_string();
                let id = call.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                let raw = call.pointer("/function/arguments").cloned().unwrap_or(Value::Null);
                let args = match &raw {
                    Value::String(t) => serde_json::from_str::<Value>(t).ok(),
                    Value::Object(_) => Some(raw.clone()),
                    _ => None,
                };
                let Some(args) = args.filter(Value::is_object) else {
                    n_step += 1;
                    run.exposure.push(json!({"n": n_step, "exposed": {}, "skipped": true}));
                    run.messages.push(json!({"role": "tool", "tool_call_id": id, "name": tool, "content": "ERROR: tool arguments were not a JSON object."}));
                    continue;
                };
                let (done, submitted) = exec(&mut run, &ep, &mut n_step, &id, &tool, args, usage).await?;
                if !run.emit("tool", &tool).await {
                    break 'outer;
                }
                if done {
                    final_text = submitted;
                    break 'outer;
                }
            }
        }
    }

    // Grade with the real grader, then persist in the same shape as an eval trajectory.
    let env = app.env.clone();
    let (ep_c, ft) = (ep.clone(), final_text.clone());
    let grade = tokio::task::spawn_blocking(move || {
        let g = env.dispatch_rpc("grade", json!({"episode_id": ep_c, "final_text": ft}));
        let _ = env.dispatch_rpc("close", json!({"episode_id": ep_c}));
        g
    })
    .await
    .map_err(|e| e.to_string())?
    .unwrap_or(Value::Null);
    let shown_final = final_text.clone().unwrap_or_default();
    let schema_ok = parse_final(&shown_final).is_some();
    run.row.insert("final_text".into(), json!(shown_final));
    run.row.insert("turns".into(), json!(turns));
    run.row.insert("tool_calls".into(), json!(n_step));
    run.row.insert("prompt_tokens".into(), json!(prompt_tokens));
    run.row.insert("completion_tokens".into(), json!(completion_tokens));
    run.row.insert("latency_s".into(), json!((started.elapsed().as_secs_f64() * 100.0).round() / 100.0));
    run.row.insert("error".into(), json!(failure));
    if !ungraded {
        for key in ["strict_success", "answer_success", "reward", "citation_recall", "tool_errors", "writes_committed", "stopped_with_unopened_next_link", "failure_reasons"] {
            run.row.insert(key.into(), grade.get(key).cloned().unwrap_or(Value::Null));
        }
    }
    run.row.insert("grade".into(), grade);
    let mut stored = run.row.clone();
    stored.insert("messages".into(), Value::Array(run.messages.clone()));
    let saved = app.store.save_live(&dataset, &today(), &Value::Object(stored));
    if let Some(id) = &saved {
        run.ctx.id = id.clone();
        run.ctx.run = id.split('/').nth(1).unwrap_or("live").to_string();
    }
    let note = match (&failure, final_text.is_some(), schema_ok) {
        (Some(f), _, _) => f.clone(),
        (None, false, _) => format!("Stopped after {turns} turns without an answer."),
        (None, true, false) => "Finished, but the final message was not the JSON answer object.".into(),
        _ => "Finished.".into(),
    };
    run.emit(if failure.is_some() { "failed" } else { "done" }, &note).await;
    Ok(())
}
