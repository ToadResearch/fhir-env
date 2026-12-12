//! Calder chart console backend.
//!
//! One binary: links the fhir-env Rust runtime in-process (the same `SessionManager` that
//! backs `fhir-env-server`), indexes local trajectories, normalises charts and serves the UI.

mod live;
mod store;

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use ehrc_core::link::build_trace;
use fhir_env_runtime::SessionManager;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use store::Store;
use tower_http::compression::CompressionLayer;
use tower_http::services::{ServeDir, ServeFile};

pub struct App {
    pub app_dir: PathBuf,
    pub store: Store,
    pub env: Arc<SessionManager>,
    pub http: reqwest::Client,
}

pub type Shared = Arc<App>;
type Params = Query<HashMap<String, String>>;
type ApiResult = Result<Json<Value>, (StatusCode, String)>;

fn bad(msg: impl Into<String>) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, msg.into())
}
fn missing(msg: impl Into<String>) -> (StatusCode, String) {
    (StatusCode::NOT_FOUND, msg.into())
}
fn param<'a>(q: &'a HashMap<String, String>, key: &str) -> Result<&'a str, (StatusCode, String)> {
    q.get(key).map(String::as_str).ok_or_else(|| bad(format!("missing `{key}`")))
}

async fn meta(State(app): State<Shared>) -> Json<Value> {
    let traces = app.store.traces.read();
    Json(json!({
        "product": "Calder",
        "datasets": app.store.datasets.iter().map(|d| json!({
            "key": d.key, "label": d.label, "restricted": d.restricted, "notice": d.notice,
            "traces": traces.iter().filter(|t| t.ctx.dataset == d.key).count(),
        })).collect::<Vec<_>>(),
        "suites": app.store.suites.iter().map(|x| json!({
            "dataset": x.dataset, "key": x.key, "label": store::suite_label(&x.key), "tasks": x.tasks.len(),
        })).collect::<Vec<_>>(),
        "env": app.env.dispatch_rpc("health", json!({})).unwrap_or(json!({"ok": false})),
        "profiles": ["hapi-stock", "epic-like", "oracle-like"],
    }))
}

async fn patients(State(app): State<Shared>, Query(q): Params) -> ApiResult {
    let dataset = param(&q, "dataset")?.to_string();
    let rows = tokio::task::spawn_blocking(move || app.store.patients(&dataset)).await.map_err(|e| bad(e.to_string()))?;
    Ok(Json(json!(rows)))
}

async fn chart(State(app): State<Shared>, Query(q): Params) -> ApiResult {
    let key = param(&q, "key")?.to_string();
    let patient = q.get("patient").cloned();
    tokio::task::spawn_blocking(move || {
        let chart = app.store.chart(&key, patient.as_deref()).ok_or_else(|| missing("chart not found"))?;
        Ok(Json(json!({"key": chart.key, "patient": chart.patient, "rows": chart.rows})))
    })
    .await
    .map_err(|e| bad(e.to_string()))?
}

async fn resource(State(app): State<Shared>, Query(q): Params) -> ApiResult {
    let chart = app.store.chart(param(&q, "key")?, None).ok_or_else(|| missing("chart not found"))?;
    chart.resource_detail(param(&q, "ref")?).map(Json).ok_or_else(|| missing("resource not in chart"))
}

async fn tasks(State(app): State<Shared>, Query(q): Params) -> ApiResult {
    Ok(Json(json!(app.store.patient_tasks(param(&q, "dataset")?, param(&q, "patient")?))))
}

async fn traces(State(app): State<Shared>, Query(q): Params) -> ApiResult {
    let dataset = param(&q, "dataset")?;
    let rows: Vec<Value> = app.store.traces.read().iter().filter(|t| t.ctx.dataset == dataset).map(|t| t.meta.clone()).collect();
    Ok(Json(json!(rows)))
}

async fn trace(State(app): State<Shared>, Query(q): Params) -> ApiResult {
    let id = param(&q, "id")?.to_string();
    tokio::task::spawn_blocking(move || {
        let entry = app.store.trace(&id).ok_or_else(|| missing("trace not found"))?;
        let row = store::inflate(&entry.blob).ok_or_else(|| bad("corrupt trace"))?;
        let task = app.store.tasks.get(&(entry.ctx.dataset.clone(), row["task_id"].as_str().unwrap_or("").to_string())).map(|t| t.1.clone());
        let chart = app.store.chart(&entry.ctx.chart_key, row["patient_id"].as_str());
        Ok(Json(build_trace(&row, task.as_deref(), chart.as_deref(), &entry.ctx)))
    })
    .await
    .map_err(|e| bad(e.to_string()))?
}

/// Re-run a recorded trace's tool calls through the real fhir-env runtime to recover exactly
/// which resources and fields each step exposed, and re-grade it with the local build.
async fn replay(State(app): State<Shared>, Query(q): Params) -> ApiResult {
    let id = param(&q, "id")?.to_string();
    tokio::task::spawn_blocking(move || {
        let entry = app.store.trace(&id).ok_or_else(|| missing("trace not found"))?;
        let row = store::inflate(&entry.blob).ok_or_else(|| bad("corrupt trace"))?;
        let harness = row["harness"].as_str().unwrap_or("");
        if harness != "budget_fold_v3" {
            return Ok(Json(json!({"available": false, "reason": format!("Exact replay covers the budget_fold_v3 tool harness; this trace used `{harness}` (bash sandbox, Linux only). Links below come from the recorded tool output.")})));
        }
        let key = (entry.ctx.dataset.clone(), row["task_id"].as_str().unwrap_or("").to_string());
        let Some((_, task)) = app.store.tasks.get(&key) else {
            return Ok(Json(json!({"available": false, "reason": "Task definition is not available locally."})));
        };
        let Some(path) = app.store.chart_path(&entry.ctx.chart_key) else {
            return Ok(Json(json!({"available": false, "reason": "Chart shard is not available locally."})));
        };
        let detail = build_trace(&row, Some(task), None, &entry.ctx);
        Ok(Json(live::replay(&app.env, task, &path, row["profile"].as_str().unwrap_or("hapi-stock"), &detail, row["final_text"].as_str())))
    })
    .await
    .map_err(|e| bad(e.to_string()))?
}

#[tokio::main]
async fn main() {
    let app_dir = std::env::var("EHRC_APP_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap_or_default());
    let data_dir = std::env::var("EHRC_DATA_DIR").map(PathBuf::from).unwrap_or_else(|_| app_dir.join("data"));
    let port: u16 = std::env::var("EHRC_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(8787);

    let started = std::time::Instant::now();
    let store = Store::open(data_dir.clone());
    eprintln!(
        "[calder] data {} | datasets {:?} | {} suites, {} tasks, {} traces indexed in {:.0?}",
        data_dir.display(),
        store.datasets.iter().map(|d| d.key).collect::<Vec<_>>(),
        store.suites.len(),
        store.tasks.len(),
        store.traces.read().len(),
        started.elapsed()
    );
    let app = Arc::new(App {
        app_dir: app_dir.clone(),
        store,
        env: Arc::new(SessionManager::new(64, None)),
        http: reqwest::Client::builder().connect_timeout(std::time::Duration::from_secs(5)).build().expect("http client"),
    });

    let dist = app_dir.join("web").join("dist");
    let mut router = Router::new()
        .route("/api/meta", get(meta))
        .route("/api/patients", get(patients))
        .route("/api/chart", get(chart))
        .route("/api/resource", get(resource))
        .route("/api/tasks", get(tasks))
        .route("/api/traces", get(traces))
        .route("/api/trace", get(trace))
        .route("/api/trace/replay", get(replay))
        .route("/api/live/endpoints", get(live::endpoints))
        .route("/api/live/run", post(live::run))
        .with_state(app)
        .layer(CompressionLayer::new());
    if dist.join("index.html").is_file() {
        router = router.fallback_service(ServeDir::new(&dist).fallback(ServeFile::new(dist.join("index.html"))));
    }
    // Loopback only: charts and keys never leave this machine.
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.expect("bind");
    eprintln!("[calder] listening on http://127.0.0.1:{port}");
    axum::serve(listener, router).await.expect("serve");
}
