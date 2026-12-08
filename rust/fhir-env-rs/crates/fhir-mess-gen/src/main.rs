use clap::{ArgAction, Parser, Subcommand};
use fhir_mess_gen::audit::run_pillar5_audit;
use fhir_mess_gen::io::{load_raw_patients_compact, write_jsonl, write_ndjson};
use fhir_mess_gen::mimic_v03::build_mimic_v03;
use fhir_mess_gen::passes::{process_patient, PatientPassStats};
use fhir_mess_gen::task_compiler::{
    compile_patient_tasks_for_mode, split_compiled_tasks, CompiledTask,
};
use fhir_mess_gen::{FactLedgerEntry, OpenNotePrompt, PipelineConfig, PipelineMode};
use rayon::prelude::*;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "fhir-mess-gen",
    version,
    about = "7-pass deterministic FHIR realism/mess post-processor, matched raw-baseline builder, task compiler, Pillar-5 auditor, and MIMIC-demo v0.3 eval builder"
)]
struct Cli {
    /// Optional Rayon worker thread count (defaults to RAYON_NUM_THREADS / CPU count).
    #[arg(long, global = true)]
    threads: Option<usize>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run deterministic realism/mess (or matched raw-baseline) post-processing over Synthea FHIR R4 BulkNdjson, multi-shard dirs, or Bundle JSON.
    Process {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 20261128)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        max_patients: usize,
        #[arg(long, value_enum, default_value_t = PipelineMode::Realistic)]
        mode: PipelineMode,
        /// Write per-patient shards compressed as `.ndjson.gz`.
        #[arg(long, default_value_t = false)]
        gzip: bool,
    },
    /// Process + compile train/dev/heldout tasks from raw charts.
    CompileTasks {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 20261128)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        max_patients: usize,
        #[arg(long, value_enum, default_value_t = PipelineMode::Realistic)]
        mode: PipelineMode,
        /// Write per-patient shards compressed as `.ndjson.gz`.
        #[arg(long, default_value_t = false)]
        gzip: bool,
    },
    /// End-to-end process + compile-tasks + Pillar-5 audit gate in one reproducible command.
    Pipeline {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 20261128)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        max_patients: usize,
        #[arg(long, value_enum, default_value_t = PipelineMode::Realistic)]
        mode: PipelineMode,
        /// Write per-patient shards compressed as `.ndjson.gz`.
        #[arg(long, default_value_t = false)]
        gzip: bool,
        /// Skip running the Pillar-5 audit gate inside `pipeline` (run `audit-corpus` separately).
        #[arg(long, default_value_t = false)]
        skip_audit: bool,
    },
    /// Run the Pillar-5 Automated Gate: numeric Census Report + No-Hint Lint + Split/Template Holdouts
    /// + 100% Cross-Profile V1Strict Replay (hapi-stock, epic-like, oracle-like) + full Shortcut Battery.
    AuditCorpus {
        #[arg(long)]
        shards_dir: PathBuf,
        #[arg(long)]
        data_dir: PathBuf,
        #[arg(long, num_args = 1..)]
        tasks: Vec<PathBuf>,
        #[arg(long, default_value_t = true, action = ArgAction::Set)]
        enforce_synthetic_census: bool,
        #[arg(long)]
        report_json: Option<PathBuf>,
    },
    /// Build additive MIMIC-Demo v0.3 Eval-Only Suite (read-only on mimic-demo-v0.2).
    BuildMimicV03 {
        #[arg(long)]
        mimic_v02_dir: PathBuf,
        #[arg(long)]
        mimic_notes_dir: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        report_json: Option<PathBuf>,
    },
}

fn shard_ext(gzip_shards: bool) -> &'static str {
    if gzip_shards {
        "ndjson.gz"
    } else {
        "ndjson"
    }
}

struct PerPatientMetadata {
    ledger: Vec<FactLedgerEntry>,
    open_note_prompts: Vec<OpenNotePrompt>,
    stats: PatientPassStats,
    tasks: Vec<CompiledTask>,
}

/// Memory-bounded streaming pipeline: loads patients into compact ~250 KB gzipped buffers,
/// then processes, writes `shards/<pid>.ndjson[.gz]`, compiles tasks, and immediately drops
/// each patient's full resource DOM per thread (~6-12 GB peak RAM for 2,000+ patients!).
fn run_streaming_stage(
    input: &PathBuf,
    output: &PathBuf,
    seed: u64,
    max_patients: usize,
    mode: PipelineMode,
    gzip_shards: bool,
    compile_tasks: bool,
) -> Result<Option<(PathBuf, PathBuf, PathBuf)>, String> {
    let t0 = Instant::now();
    let compact_patients = load_raw_patients_compact(input, max_patients)?;
    let load_secs = t0.elapsed().as_secs_f64();
    let n = compact_patients.len();
    if n == 0 {
        return Err(format!("No patients found in {}", input.display()));
    }

    let cfg = PipelineConfig {
        mode,
        seed,
        max_patients,
        gzip_shards,
        ..Default::default()
    };
    let shards_dir = output.join("shards");
    fs::create_dir_all(&shards_dir).map_err(|e| e.to_string())?;
    let ext = shard_ext(gzip_shards);

    let t_proc = Instant::now();
    let per_patient: Result<Vec<PerPatientMetadata>, String> = compact_patients
        .into_par_iter()
        .enumerate()
        .map(|(rank, compact)| {
            let raw = compact.into_raw()?;
            let processed = process_patient(&raw, rank, n, &cfg)?;
            drop(raw);

            let shard_rel = format!("shards/{}.{ext}", processed.patient_id);
            write_ndjson(&output.join(&shard_rel), &processed.resources)?;

            let tasks = if compile_tasks {
                compile_patient_tasks_for_mode(&processed, rank, n, &shard_rel, seed, mode)
            } else {
                Vec::new()
            };

            // Drop `processed.resources` immediately; retain only lightweight metadata & tasks.
            Ok(PerPatientMetadata {
                ledger: processed.ledger,
                open_note_prompts: processed.open_note_prompts,
                stats: processed.stats,
                tasks,
            })
        })
        .collect();
    let per_patient = per_patient?;
    let proc_secs = t_proc.elapsed().as_secs_f64();

    let mut all_ledger: Vec<FactLedgerEntry> = Vec::new();
    let mut all_prompts: Vec<OpenNotePrompt> = Vec::new();
    let mut all_stats: Vec<PatientPassStats> = Vec::with_capacity(n);
    let mut all_tasks: Vec<CompiledTask> = Vec::new();

    for pm in per_patient {
        all_ledger.extend(pm.ledger);
        all_prompts.extend(pm.open_note_prompts);
        all_stats.push(pm.stats);
        all_tasks.extend(pm.tasks);
    }

    write_jsonl(&output.join("fact_ledger.jsonl"), &all_ledger)?;
    write_jsonl(&output.join("open_note_prompts.jsonl"), &all_prompts)?;
    write_jsonl(&output.join("patient_stats.jsonl"), &all_stats)?;

    let mean_cf = if all_stats.is_empty() {
        0.0
    } else {
        all_stats.iter().map(|s| s.mean_copy_forward_ratio).sum::<f64>() / all_stats.len() as f64
    };
    let total_clamps: usize = all_stats.iter().map(|s| s.sanity_clamps).sum();
    let total_viols: usize = all_stats.iter().map(|s| s.sanity_violations_after).sum();
    let total_leaks: usize = all_stats.iter().map(|s| s.future_leakage_violations).sum();

    println!(
        "PROCESS COMPLETE [mode={} gzip={}]: patients={n} ledger_entries={} open_note_prompts={} sanity_clamps={total_clamps} sanity_violations={total_viols} future_leaks={total_leaks} mean_copy_forward={:.1}% (load={load_secs:.2}s proc+write+compile={proc_secs:.2}s total={:.2}s)",
        mode.as_str(),
        gzip_shards,
        all_ledger.len(),
        all_prompts.len(),
        mean_cf * 100.0,
        t0.elapsed().as_secs_f64()
    );

    if !compile_tasks {
        return Ok(None);
    }

    let (train, dev, heldout, by_family) = split_compiled_tasks(all_tasks);
    let tasks_dir = output.join("tasks");
    fs::create_dir_all(&tasks_dir).map_err(|e| e.to_string())?;
    let train_p = tasks_dir.join("train.jsonl");
    let dev_p = tasks_dir.join("dev.jsonl");
    let held_p = tasks_dir.join("heldout.jsonl");
    write_jsonl(&train_p, &train)?;
    write_jsonl(&dev_p, &dev)?;
    write_jsonl(&held_p, &heldout)?;

    let suite_ver = match mode {
        PipelineMode::Realistic => "synthea-realistic-v1.1",
        PipelineMode::RawBaseline => "synthea-raw-baseline-v1.1",
    };
    let manifest = json!({
        "suite_version": suite_ver,
        "mode": mode.as_str(),
        "gzip_shards": gzip_shards,
        "seed": seed,
        "patients": n,
        "splits": {"train": train.len(), "dev": dev.len(), "heldout": heldout.len()},
        "families": by_family,
    });
    fs::write(
        output.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    println!(
        "COMPILE-TASKS COMPLETE [mode={}]: train={} dev={} heldout={} total={} families={}",
        mode.as_str(),
        train.len(),
        dev.len(),
        heldout.len(),
        train.len() + dev.len() + heldout.len(),
        by_family.len(),
    );

    Ok(Some((train_p, dev_p, held_p)))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    if let Some(t) = cli.threads {
        if t > 0 {
            let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
        }
    }
    match cli.command {
        Commands::Process {
            input,
            output,
            seed,
            max_patients,
            mode,
            gzip,
        } => {
            run_streaming_stage(&input, &output, seed, max_patients, mode, gzip, false)?;
        }
        Commands::CompileTasks {
            input,
            output,
            seed,
            max_patients,
            mode,
            gzip,
        } => {
            run_streaming_stage(&input, &output, seed, max_patients, mode, gzip, true)?;
        }
        Commands::Pipeline {
            input,
            output,
            seed,
            max_patients,
            mode,
            gzip,
            skip_audit,
        } => {
            let (train_p, dev_p, held_p) =
                run_streaming_stage(&input, &output, seed, max_patients, mode, gzip, true)?
                    .ok_or("compile stage unexpectedly returned None")?;
            if !skip_audit {
                let enforce_census = mode == PipelineMode::Realistic;
                let audit = run_pillar5_audit(
                    &output.join("shards"),
                    &output,
                    &[train_p, dev_p, held_p],
                    enforce_census,
                )?;
                let pretty = serde_json::to_string_pretty(&audit)?;
                fs::write(output.join("pillar5_audit_report.json"), &pretty)?;
                println!("{pretty}");
                if !audit.overall_pass {
                    eprintln!("PILLAR-5 AUDIT FAILED: {:?}", audit.gate_failures);
                    std::process::exit(1);
                }
            }
        }
        Commands::AuditCorpus {
            shards_dir,
            data_dir,
            tasks,
            enforce_synthetic_census,
            report_json,
        } => {
            let audit =
                run_pillar5_audit(&shards_dir, &data_dir, &tasks, enforce_synthetic_census)?;
            let pretty = serde_json::to_string_pretty(&audit)?;
            if let Some(rp) = report_json {
                fs::write(&rp, &pretty)?;
            }
            println!("{pretty}");
            if !audit.overall_pass {
                eprintln!("PILLAR-5 AUDIT FAILED: {:?}", audit.gate_failures);
                std::process::exit(1);
            }
        }
        Commands::BuildMimicV03 {
            mimic_v02_dir,
            mimic_notes_dir,
            output,
            report_json,
        } => {
            let report = build_mimic_v03(&mimic_v02_dir, &mimic_notes_dir, &output)?;
            let pretty = serde_json::to_string_pretty(&report)?;
            let rpath = report_json.unwrap_or_else(|| output.join("mimic_v03_audit_report.json"));
            fs::write(&rpath, &pretty)?;
            println!("{pretty}");
            if !report.overall_pass {
                eprintln!("MIMIC-V03 AUDIT FAILED!");
                std::process::exit(1);
            }
        }
    }
    Ok(())
}
