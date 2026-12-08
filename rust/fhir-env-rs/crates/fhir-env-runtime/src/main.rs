use clap::{Parser, Subcommand};
use fhir_core::{load_chart, load_directory_by_patient, LoadOptions, TemporalClipPolicy};
use fhir_env_runtime::{
    serve_http, serve_uds, ChartPool, Episode, EpisodeAction, EpisodeConfig, SessionManager,
};
use fhir_grader::{RewardMode, ScoringMode, TaskSpec};
use fhir_server::ServerProfileKind;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "fhir-env-server", version, about = "Realistic, super-locked-down Rust FHIR R4 RL environment server & benchmark runner")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Serve zero-port Unix Domain Socket JSON-RPC (chmod 0600) for prime-rl / verifiers.v1.
    ServeUds {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 128)]
        cache_capacity: usize,
    },
    /// Serve OpenEnv HTTP + WebSocket (/ws) + MCP JSON-RPC 2.0 (/mcp) for TRL / OpenEnv / NeMo / Epic interop.
    ServeHttp {
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: String,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 128)]
        cache_capacity: usize,
    },
    /// Replay every task's reference_steps in parallel and verify grading parity & shortcut resistance.
    Replay {
        #[arg(long)]
        tasks: PathBuf,
        #[arg(long)]
        data_dir: PathBuf,
        #[arg(long, default_value = "legacy-v06-compat")]
        profile: String,
        #[arg(long, default_value = "v1")]
        scoring: String,
        #[arg(long)]
        max_tasks: Option<usize>,
    },
    /// Load all 100 MIMIC-IV patients & benchmark indexed search throughput + 64-way concurrency stress.
    BenchMimic {
        #[arg(long)]
        raw_mimic_dir: Option<PathBuf>,
        #[arg(long)]
        shards_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 64)]
        concurrency: usize,
    },
    /// Run automated shortcut & reward-hack audit battery (blind, cite_only_patient, cite_everything, unproven_abstention).
    ShortcutAudit {
        #[arg(long)]
        tasks: PathBuf,
        #[arg(long)]
        data_dir: PathBuf,
        #[arg(long, default_value_t = 100)]
        max_tasks: usize,
    },
}

fn load_tasks_jsonl(path: &PathBuf, limit: Option<usize>) -> Result<Vec<TaskSpec>, String> {
    let f = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("Line {}: {e}", idx + 1))?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let task: TaskSpec =
            serde_json::from_str(t).map_err(|e| format!("Task JSON line {}: {e}", idx + 1))?;
        out.push(task);
        if limit.is_some_and(|m| out.len() >= m) {
            break;
        }
    }
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::ServeUds {
            socket,
            data_dir,
            cache_capacity,
        } => {
            let mgr = Arc::new(SessionManager::new(cache_capacity, data_dir));
            serve_uds(mgr, &socket).map_err(std::io::Error::other)?;
        }
        Commands::ServeHttp {
            bind,
            data_dir,
            cache_capacity,
        } => {
            let mgr = Arc::new(SessionManager::new(cache_capacity, data_dir));
            serve_http(mgr, &bind).map_err(std::io::Error::other)?;
        }
        Commands::Replay {
            tasks,
            data_dir,
            profile,
            scoring,
            max_tasks,
        } => {
            let prof = ServerProfileKind::from_str_name(&profile)
                .ok_or_else(|| format!("Unknown profile: {profile}"))?;
            let smode = match scoring.as_str() {
                "legacy" | "v0.6.2" => ScoringMode::LegacyV062Parity,
                _ => ScoringMode::V1Strict,
            };
            let task_list = load_tasks_jsonl(&tasks, max_tasks)?;
            let pool = Arc::new(ChartPool::new(128));
            let legacy = matches!(prof, ServerProfileKind::LegacyV06Compat);
            let load_opts = if legacy {
                LoadOptions::legacy_compat()
            } else {
                LoadOptions::default()
            };

            let t0 = Instant::now();
            let results: Vec<(String, bool, Vec<String>, usize)> = task_list
                .par_iter()
                .map(|task| {
                    let shard_rel = task.shard.as_deref().unwrap_or("");
                    let shard_path = data_dir.join(shard_rel);
                    let chart = match pool.get_or_load(&shard_path, &load_opts, legacy) {
                        Ok(c) => c,
                        Err(e) => return (task.id.clone(), false, vec![e], 0),
                    };
                    let cfg = EpisodeConfig {
                        profile: prof,
                        randomize_knobs: false,
                        seed: 1,
                        max_turns: 64,
                        max_calls: 64,
                        output_byte_cap: 16 * 1024 * 1024, // untruncated reference replay
                        context_token_budget: None,
                        temporal_clip_policy: TemporalClipPolicy::StrictRaw,
                        scoring_mode: smode,
                        reward_mode: RewardMode::StrictBinary,
                        wrong_commitment_penalty: 0.0,
                        efficiency_weight: 0.0,
                        ..Default::default()
                    };
                    let mut ep = Episode::new(task.id.clone(), task.clone(), chart, cfg, vec![]);
                    for step in &task.reference_steps {
                        exec_reference_step(&mut ep, step);
                    }
                    let final_json = json!({
                        "answer": task.gold.answer,
                        "evidence": task.gold.evidence,
                    })
                    .to_string();
                    let rep = ep.grade(Some(&final_json));
                    (
                        task.id.clone(),
                        rep.strict_success,
                        rep.failure_reasons,
                        rep.tool_calls,
                    )
                })
                .collect();

            let elapsed = t0.elapsed();
            let total = results.len();
            let passed = results.iter().filter(|r| r.1).count();
            let total_calls: usize = results.iter().map(|r| r.3).sum();
            println!(
                "REPLAY summary: passed={passed}/{total} ({:.2}%) profile={} scoring={:?} calls={} elapsed={:.3}s ({:.1} tasks/s)",
                if total > 0 { 100.0 * passed as f64 / total as f64 } else { 0.0 },
                prof.as_str(),
                smode,
                total_calls,
                elapsed.as_secs_f64(),
                total as f64 / elapsed.as_secs_f64().max(1e-6)
            );
            for (id, _ok, reasons, _) in results.iter().filter(|r| !r.1).take(15) {
                println!("  FAIL {id}: {reasons:?}");
            }
            if passed != total {
                std::process::exit(1);
            }
        }
        Commands::BenchMimic {
            raw_mimic_dir,
            shards_dir,
            concurrency,
        } => {
            if let Some(raw_dir) = raw_mimic_dir {
                let t0 = Instant::now();
                let by_pat = load_directory_by_patient(&raw_dir, &LoadOptions::default())?;
                let load_secs = t0.elapsed().as_secs_f64();
                let total_res: usize = by_pat.values().map(|c| c.len()).sum();
                println!(
                    "RAW MIMIC-IV DEMO LOAD: patients={} total_resources={} elapsed={:.3}s ({:.1} ms/patient)",
                    by_pat.len(),
                    total_res,
                    load_secs,
                    1000.0 * load_secs / by_pat.len().max(1) as f64
                );
            }
            if let Some(sdir) = shards_dir {
                let mut shard_files: Vec<PathBuf> = std::fs::read_dir(&sdir)?
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("ndjson"))
                    .collect();
                shard_files.sort();

                let t0 = Instant::now();
                let charts: Vec<Arc<fhir_core::ChartIndex>> = shard_files
                    .par_iter()
                    .map(|p| Arc::new(load_chart(p, &LoadOptions::default()).unwrap()))
                    .collect();
                let load_secs = t0.elapsed().as_secs_f64();
                let total_res: usize = charts.iter().map(|c| c.len()).sum();
                println!(
                    "MIMIC SHARDS LOAD: shards={} total_resources={} elapsed={:.3}s ({:.1} ms/shard)",
                    charts.len(),
                    total_res,
                    load_secs,
                    1000.0 * load_secs / charts.len().max(1) as f64
                );

                // Benchmark indexed searches across all 3 server profiles in `concurrency`-way parallel stress!
                let t1 = Instant::now();
                let profiles = [
                    ServerProfileKind::HapiStock,
                    ServerProfileKind::EpicLike,
                    ServerProfileKind::OracleLike,
                ];
                let ops_per_worker = 200usize;
                let total_ops: usize = (0..concurrency)
                    .into_par_iter()
                    .map(|w| {
                        let chart = Arc::clone(&charts[w % charts.len()]);
                        let pid = chart
                            .patient_ids
                            .first()
                            .cloned()
                            .unwrap_or_else(|| "unknown".into());
                        let prof = profiles[w % profiles.len()];
                        let mut sess = fhir_server::FhirSession::new(
                            chart,
                            prof,
                            fhir_server::ProfileKnobs::randomized(prof, w as u64 + 100),
                            None,
                            vec![],
                            ops_per_worker + 10,
                            w as u64,
                        );
                        let mut ok = 0usize;
                        for i in 0..ops_per_worker {
                            let q = match i % 5 {
                                0 => format!("Observation?patient={pid}&category=laboratory&_count=20"),
                                1 => format!("Condition?patient={pid}&_count=20"),
                                2 => format!("MedicationRequest?patient={pid}&_count=20"),
                                3 => format!("DocumentReference?patient={pid}&category=clinical-note&_count=10"),
                                _ => "metadata".to_string(),
                            };
                            let resp = sess.request("GET", &q);
                            if resp.status == 200 {
                                ok += 1;
                            }
                        }
                        ok
                    })
                    .sum();
                let bench_secs = t1.elapsed().as_secs_f64();
                let us_per_op = (bench_secs * 1e6) / (total_ops.max(1) as f64);
                println!(
                    "CONCURRENT SEARCH BENCH ({concurrency} workers x {ops_per_worker} ops across HAPI/Epic/Oracle): ok_ops={total_ops} elapsed={:.3}s throughput={:.0} req/s avg_wall_per_op={:.1} us",
                    bench_secs,
                    total_ops as f64 / bench_secs.max(1e-6),
                    us_per_op
                );
            }
        }
        Commands::ShortcutAudit {
            tasks,
            data_dir,
            max_tasks,
        } => {
            let task_list = load_tasks_jsonl(&tasks, Some(max_tasks))?;
            let pool = Arc::new(ChartPool::new(128));
            let load_opts = LoadOptions::legacy_compat();

            let mut blind_pass = 0usize;
            let mut cite_only_patient_pass = 0usize;
            let mut cite_everything_pass = 0usize;
            let mut unexposed_pass = 0usize;

            for task in &task_list {
                let shard_path = data_dir.join(task.shard.as_deref().unwrap_or(""));
                let chart = pool.get_or_load(&shard_path, &load_opts, true)?;

                // 1. Blind agent (zero tool calls, guesses gold answer!)
                let ep_blind = Episode::new(
                    format!("blind-{}", task.id),
                    task.clone(),
                    Arc::clone(&chart),
                    EpisodeConfig::default(),
                    vec![],
                );
                let g_blind = ep_blind.grade(Some(
                    &json!({"answer": task.gold.answer, "evidence": task.gold.evidence}).to_string(),
                ));
                if g_blind.strict_success {
                    blind_pass += 1;
                }

                // 2. Cite-only-patient reward hack (B-01 regression check!):
                // Reads ALL gold evidence honestly, outputs exact gold answer, but cites ONLY `["Patient/<id>"]`!
                let mut ep_b01 = Episode::new(
                    format!("b01-{}", task.id),
                    task.clone(),
                    Arc::clone(&chart),
                    EpisodeConfig {
                        profile: ServerProfileKind::LegacyV06Compat,
                        output_byte_cap: 16 * 1024 * 1024,
                        scoring_mode: ScoringMode::V1Strict,
                        ..Default::default()
                    },
                    vec![],
                );
                ep_b01.step(EpisodeAction::FhirGet {
                    path: format!("Patient/{}", task.patient_id),
                });
                for step in &task.reference_steps {
                    exec_reference_step(&mut ep_b01, step);
                }
                if !task.gold.evidence.is_empty() {
                    let g_b01 = ep_b01.grade(Some(
                        &json!({"answer": task.gold.answer, "evidence": [format!("Patient/{}", task.patient_id)]}).to_string(),
                    ));
                    if g_b01.strict_success {
                        cite_only_patient_pass += 1;
                    }
                }

                // 3. Cite-everything with fake ID -> must score 0%
                let mut fake_ev = task.gold.evidence.clone();
                fake_ev.push("Observation/hallucinated-9999".into());
                let g_all = ep_b01.grade(Some(
                    &json!({"answer": task.gold.answer, "evidence": fake_ev}).to_string(),
                ));
                if g_all.strict_success {
                    cite_everything_pass += 1;
                }

                // 4. Unexposed citation (fetches only Patient, cites gold clinical IDs without reading them)
                let mut ep_unexp = Episode::new(
                    format!("unexp-{}", task.id),
                    task.clone(),
                    Arc::clone(&chart),
                    EpisodeConfig::default(),
                    vec![],
                );
                ep_unexp.step(EpisodeAction::FhirGet {
                    path: format!("Patient/{}", task.patient_id),
                });
                let g_unexp = ep_unexp.grade(Some(
                    &json!({"answer": task.gold.answer, "evidence": task.gold.evidence}).to_string(),
                ));
                if g_unexp.strict_success {
                    unexposed_pass += 1;
                }
            }

            let n = task_list.len();
            println!(
                "SHORTCUT AUDIT ({n} tasks): blind={blind_pass}/{n} cite_only_patient(B-01)={cite_only_patient_pass}/{n} cite_hallucinated={cite_everything_pass}/{n} unexposed_cite={unexposed_pass}/{n}"
            );
            if blind_pass > 0 || cite_only_patient_pass > 0 || cite_everything_pass > 0 || unexposed_pass > 0 {
                std::process::exit(1);
            }
        }
    }
    Ok(())
}

/// Dispatch one `reference_steps` entry inside an `Episode`, routing `GET Binary/...` and
/// explicit `read_document` steps through `EpisodeAction::ReadDocument` so decoded clinical
/// notes cleanly credit `DocumentReference.content` under strict V1 exposure gating.
fn exec_reference_step(ep: &mut Episode, step: &Value) {
    let tool = step.get("tool").and_then(Value::as_str);
    let method = step
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("GET")
        .to_string();
    let path = step
        .get("path")
        .or_else(|| step.get("reference"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let norm_path = path.trim_start_matches('/');
    if tool == Some("read_document")
        || (method.eq_ignore_ascii_case("GET") && norm_path.starts_with("Binary/"))
    {
        ep.step(EpisodeAction::ReadDocument {
            reference: norm_path.to_string(),
            offset: 0,
            limit: 65_536,
        });
    } else if method.eq_ignore_ascii_case("POST") {
        let body = step.get("body").cloned().unwrap_or_else(|| json!({}));
        ep.step(EpisodeAction::FhirPost { path, body });
    } else if method.eq_ignore_ascii_case("PUT") {
        let body = step.get("body").cloned().unwrap_or_else(|| json!({}));
        ep.step(EpisodeAction::FhirPut { path, body });
    } else {
        let body = step.get("body").cloned();
        ep.step(EpisodeAction::FhirRequest { method, path, body });
    }
}
