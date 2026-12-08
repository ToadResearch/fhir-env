use crate::clinical_tables::LOCAL_LAB_SYSTEM;
use crate::fnv1a_64;
use crate::io::stream_ndjson_file;
use crate::passes::{
    is_clinical_disorder, is_clinical_procedure, is_lab_observation, parse_ymd_days,
    validate_sanity,
};
use crate::prompts::check_prompt_no_hint_lint;
use crate::task_compiler::{is_heldout_subtype, HELDOUT_WHOLE_FAMILY};
use ahash::{AHashMap, AHashSet};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use fhir_core::{extract_code_tokens, load_chart, LoadOptions, ResourceType, TemporalClipPolicy};
use fhir_env_runtime::{Episode, EpisodeAction, EpisodeConfig};
use fhir_grader::{RewardMode, ScoringMode, TaskSpec};
use fhir_server::ServerProfileKind;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Execute a single `reference_steps` entry inside an `Episode`, routing `GET Binary/...`
/// through `EpisodeAction::ReadDocument` so decoded clinical notes cleanly credit
/// `DocumentReference.content` across `hapi-stock`, `epic-like`, and `oracle-like`.
pub fn exec_reference_step(ep: &mut Episode, step: &Value) {
    let method = step
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("GET")
        .to_string();
    let path = step
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if method.eq_ignore_ascii_case("GET") && path.starts_with("Binary/") {
        ep.step(EpisodeAction::ReadDocument {
            reference: path,
            offset: 0,
            limit: 16_000,
        });
    } else if method.eq_ignore_ascii_case("POST") {
        let body = step.get("body").cloned().unwrap_or_else(|| serde_json::json!({}));
        ep.step(EpisodeAction::FhirPost { path, body });
    } else if method.eq_ignore_ascii_case("PUT") {
        let body = step.get("body").cloned().unwrap_or_else(|| serde_json::json!({}));
        ep.step(EpisodeAction::FhirPut { path, body });
    } else {
        let body = step.get("body").cloned();
        ep.step(EpisodeAction::FhirRequest { method, path, body });
    }
}

/// True when a gold answer is strictly boolean (`true`/`false` or a 1-field boolean object).
pub fn is_boolean_answer(v: &Value) -> bool {
    match v {
        Value::Bool(_) => true,
        Value::Object(map) if map.len() == 1 => map.values().all(Value::is_boolean),
        _ => false,
    }
}

/// Check whether a task ID with `syn-`, `raw-`, or `mimic-v03-` prefix has a full 16-char hex hash suffix.
pub fn has_short_hex_task_id(id: &str) -> bool {
    if !(id.starts_with("syn-") || id.starts_with("raw-") || id.starts_with("mimic-v03-")) {
        return false;
    }
    let Some(suffix) = id.rsplit('-').next() else {
        return true;
    };
    suffix.len() != 16 || !suffix.chars().all(|c| c.is_ascii_hexdigit())
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CorpusCensusReport {
    pub patients: usize,
    pub total_resources: usize,
    pub median_resources_per_patient: f64,
    pub p90_resources_per_patient: f64,
    pub p90_to_median_ratio: f64,
    pub mean_obs_per_patient: f64,
    pub median_obs_per_patient: f64,
    pub p90_obs_per_patient: f64,
    pub unique_codes_corpus: usize,
    pub mean_unique_codes_per_patient: f64,
    pub numeric_labs: usize,
    pub string_labs: usize,
    pub pct_reference_range: f64,
    pub pct_interpretation_given_range: f64,
    pub pct_string_labs: f64,
    pub pct_missing_units_local: f64,
    pub pct_local_site_codes: f64,
    pub pct_entered_in_error_labs: f64,
    pub pct_amended_corrected_labs: f64,
    pub pct_preliminary_labs: f64,
    pub total_notes: usize,
    pub distinct_note_loincs: usize,
    pub mean_note_words: f64,
    pub recursive_header_notes: usize,
    pub note_grounding_checked: usize,
    pub note_grounding_failures: usize,
    pub note_grounding_sample_failures: Vec<String>,
    pub pct_date_vs_period_trap: f64,
    pub pct_adults_drug_allergy: f64,
    pub pct_free_text_allergy_reactions: f64,
    pub sanity_violations: usize,
    pub dangling_encounter_refs: usize,
    pub sdoh_family7_violations: usize,
    pub sdoh_family7_sample_violations: Vec<String>,
    pub f1_win_e_shortcut_gap_pct: f64,
    pub short_hex_id_violations: usize,
    pub singleton_twin_ids: usize,
    pub needs_note_without_docref_evidence: usize,
    pub no_hint_lint_violations: usize,
    pub no_hint_lint_sample_violations: Vec<String>,
    pub split_patient_overlap_train_dev: usize,
    pub split_patient_overlap_train_heldout: usize,
    pub split_patient_overlap_dev_heldout: usize,
    pub total_tasks: usize,
    pub tasks_by_split: BTreeMap<String, usize>,
    pub tasks_by_family: BTreeMap<String, usize>,
    pub tasks_by_persona: BTreeMap<String, usize>,
    pub tasks_by_prompt_style: BTreeMap<String, usize>,
    pub distinct_templates_total: usize,
    pub distinct_templates_train: usize,
    pub distinct_templates_heldout_only: usize,
    pub heldout_family_in_train: usize,
    pub heldout_subtype_in_train: usize,
    pub heldout_template_in_train: usize,
    pub pct_note_decisive: f64,
    pub pct_negatives: f64,
    pub pct_mess_dependent: f64,
    pub max_family_modal_answer_share: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProfileReplaySummary {
    pub profile: String,
    pub passed: usize,
    pub total: usize,
    pub pass_rate_pct: f64,
    pub sample_failures: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VerdictPredictabilityCheck {
    pub name: String,
    pub n_samples: usize,
    pub majority_baseline_acc: f64,
    pub cv_acc: f64,
    pub cv_balanced_acc: f64,
    pub passed: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ShortcutBatteryReport {
    pub tasks_tested: usize,
    pub blind_pass: usize,
    pub cite_only_patient_pass: usize,
    pub cite_hallucinated_pass: usize,
    pub unexposed_cite_pass: usize,
    pub sweep_and_guess_pass: usize,
    pub sweep_and_guess_max_family_pct: f64,
    pub sweep_and_guess_by_family: BTreeMap<String, (usize, usize)>,
    pub verdict_predictability: Vec<VerdictPredictabilityCheck>,
    pub all_gates_passed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pillar5AuditReport {
    pub census: CorpusCensusReport,
    pub replays: Vec<ProfileReplaySummary>,
    pub shortcuts: ShortcutBatteryReport,
    pub overall_pass: bool,
    pub gate_failures: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct AuditTaskRow {
    pub raw: Value,
    pub spec: TaskSpec,
    pub split: String,
    pub needs_note: bool,
    pub verdict_class: String,
    pub subtype: String,
    pub persona: String,
    pub prompt_style: String,
    pub template_id: String,
    pub heldout_template: bool,
}

pub fn load_audit_tasks(paths: &[PathBuf]) -> Result<Vec<AuditTaskRow>, String> {
    let mut out = Vec::new();
    for p in paths {
        let f = File::open(p).map_err(|e| format!("Open {}: {e}", p.display()))?;
        let r = BufReader::new(f);
        for (i, line_res) in r.lines().enumerate() {
            let line = line_res.map_err(|e| format!("{}:{}: {e}", p.display(), i + 1))?;
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let raw: Value = serde_json::from_str(t)
                .map_err(|e| format!("JSON {}:{}: {e}", p.display(), i + 1))?;
            let spec: TaskSpec = serde_json::from_value(raw.clone())
                .map_err(|e| format!("TaskSpec {}:{}: {e}", p.display(), i + 1))?;
            let split = raw
                .get("split")
                .and_then(Value::as_str)
                .unwrap_or("eval")
                .to_string();
            let needs_note = raw
                .get("needs_note")
                .and_then(Value::as_bool)
                .or_else(|| raw.pointer("/difficulty/needs_note").and_then(Value::as_bool))
                .unwrap_or(false);
            let verdict_class = raw
                .get("verdict_class")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| {
                    if spec.negative {
                        "not_in_chart".into()
                    } else if raw.pointer("/gold/answer/verdict").and_then(Value::as_str)
                        == Some("sources_disagree")
                    {
                        "sources_disagree".into()
                    } else {
                        "answerable".into()
                    }
                });
            let subtype = raw
                .get("subtype")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let persona = raw
                .get("persona")
                .and_then(Value::as_str)
                .unwrap_or("unspecified")
                .to_string();
            let prompt_style = raw
                .get("prompt_style")
                .and_then(Value::as_str)
                .unwrap_or("unspecified")
                .to_string();
            let template_id = raw
                .get("template_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let heldout_template = raw
                .get("heldout_template")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            out.push(AuditTaskRow {
                raw,
                spec,
                split,
                needs_note,
                verdict_class,
                subtype,
                persona,
                prompt_style,
                template_id,
                heldout_template,
            });
        }
    }
    Ok(out)
}

#[derive(Default)]
struct PerShardStats {
    total_resources: usize,
    obs_count: usize,
    codes: AHashSet<String>,
    numeric_labs: usize,
    string_labs: usize,
    with_ref_range: usize,
    with_interp_given_range: usize,
    missing_units_local: usize,
    local_numeric_labs: usize,
    local_site_code_labs: usize,
    total_labs_all: usize,
    eie_labs: usize,
    amended_labs: usize,
    prelim_labs: usize,
    note_loincs: AHashSet<String>,
    total_notes: usize,
    total_note_words: usize,
    recursive_header_notes: usize,
    date_trap_notes: usize,
    has_drug_allergy: bool,
    total_drug_allergies: usize,
    free_text_allergies: usize,
    sanity_violations: usize,
    dangling_encounter_refs: usize,
    sdoh_family7_violations: usize,
    sdoh_family7_samples: Vec<String>,
}

const DIABETES_SNOMED_CODES: &[&str] = &[
    "44054006",  // Diabetes mellitus type 2
    "73211009",  // Diabetes mellitus
    "15777000",  // Prediabetes
    "46635009",  // Diabetes mellitus type 1
    "422014003", // Disorder of eye due to diabetes mellitus
    "237599002", // Insulin treated type 2 diabetes mellitus
    "190330002", // Type 2 diabetes mellitus with ophthalmic complication
];

/// Compute full numeric Census Report across all shard NDJSON[.gz] files & compiled tasks (parallelized with Rayon!).
pub fn compute_census(
    shards_dir: &Path,
    tasks: &[AuditTaskRow],
    run_sanity_check: bool,
) -> Result<CorpusCensusReport, String> {
    let mut shard_files: Vec<PathBuf> = std::fs::read_dir(shards_dir)
        .map_err(|e| format!("Read {}: {e}", shards_dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            let n = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            n.ends_with(".ndjson") || n.ends_with(".ndjson.gz")
        })
        .collect();
    shard_files.sort();

    // Collect Family 7 Condition/Procedure evidence refs so `per_shard` validates clinical purity directly on FHIR display text.
    let mut f7_cond_refs: AHashMap<String, String> = AHashMap::new();
    let mut f7_proc_refs: AHashMap<String, String> = AHashMap::new();
    for t in tasks {
        if matches!(
            t.subtype.as_str(),
            "problem_stale_conflict" | "problem_active_agree" | "raw_condition_onset"
        ) {
            for ev in &t.spec.gold.evidence {
                if ev.starts_with("Condition/") {
                    f7_cond_refs.insert(ev.clone(), format!("{} ({})", t.spec.id, t.subtype));
                }
            }
        } else if t.subtype == "raw_procedure_latest" {
            for ev in &t.spec.gold.evidence {
                if ev.starts_with("Procedure/") {
                    f7_proc_refs.insert(ev.clone(), format!("{} ({})", t.spec.id, t.subtype));
                }
            }
        }
    }

    let per_shard_res: Result<Vec<PerShardStats>, String> = shard_files
        .par_iter()
        .map(|sf| {
            let mut resources: Vec<Value> = Vec::new();
            stream_ndjson_file(sf, &mut |v| resources.push(v))?;

            let mut st = PerShardStats {
                total_resources: resources.len(),
                ..Default::default()
            };
            let mut birth_year = 1965i32;
            let mut is_female = false;
            let mut is_diabetic = false;

            // Index valid Encounter IDs in this shard for 100% dangling-reference audit
            let enc_ids: AHashSet<&str> = resources
                .iter()
                .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("Encounter"))
                .filter_map(|r| r.get("id").and_then(Value::as_str))
                .collect();

            for r in &resources {
                let rt_s = r.get("resourceType").and_then(Value::as_str).unwrap_or("");
                let rt = ResourceType::from_str_name(rt_s);
                for (_, c) in extract_code_tokens(&rt, r) {
                    st.codes.insert(c);
                }

                // Check dangling Encounter/<id> references across all resources
                for ptr in ["/encounter/reference", "/context/reference"] {
                    if let Some(eref) = r.pointer(ptr).and_then(Value::as_str) {
                        if let Some(eid) = eref.strip_prefix("Encounter/") {
                            if !enc_ids.contains(eid) {
                                st.dangling_encounter_refs += 1;
                            }
                        }
                    }
                }
                if let Some(arr) = r.pointer("/context/encounter").and_then(Value::as_array) {
                    for item in arr {
                        if let Some(eref) = item.get("reference").and_then(Value::as_str) {
                            if let Some(eid) = eref.strip_prefix("Encounter/") {
                                if !enc_ids.contains(eid) {
                                    st.dangling_encounter_refs += 1;
                                }
                            }
                        }
                    }
                }

                match rt_s {
                    "Patient" => {
                        if let Some(bd) = r.get("birthDate").and_then(Value::as_str) {
                            if let Ok(y) = bd.get(0..4).unwrap_or("1965").parse::<i32>() {
                                birth_year = y;
                            }
                        }
                        is_female = r
                            .get("gender")
                            .and_then(Value::as_str)
                            .is_some_and(|g| g.eq_ignore_ascii_case("female"));
                    }
                    "Condition" => {
                        let txt = r
                            .pointer("/code/text")
                            .or_else(|| r.pointer("/code/coding/0/display"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let low = txt.to_ascii_lowercase();
                        if low.contains("diabet") {
                            is_diabetic = true;
                        }
                        for (_, code) in extract_code_tokens(&ResourceType::Condition, r) {
                            if DIABETES_SNOMED_CODES.contains(&code.as_str()) {
                                is_diabetic = true;
                            }
                        }
                        if let Some(id) = r.get("id").and_then(Value::as_str) {
                            let full_ref = format!("Condition/{id}");
                            if let Some(tag) = f7_cond_refs.get(&full_ref) {
                                if !is_clinical_disorder(txt) {
                                    st.sdoh_family7_violations += 1;
                                    if st.sdoh_family7_samples.len() < 5 {
                                        st.sdoh_family7_samples
                                            .push(format!("{tag}: {full_ref} = {txt:?}"));
                                    }
                                }
                            }
                        }
                    }
                    "Procedure" => {
                        if let Some(id) = r.get("id").and_then(Value::as_str) {
                            let full_ref = format!("Procedure/{id}");
                            if let Some(tag) = f7_proc_refs.get(&full_ref) {
                                let txt = r
                                    .pointer("/code/text")
                                    .or_else(|| r.pointer("/code/coding/0/display"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                if !is_clinical_procedure(txt) {
                                    st.sdoh_family7_violations += 1;
                                    if st.sdoh_family7_samples.len() < 5 {
                                        st.sdoh_family7_samples
                                            .push(format!("{tag}: {full_ref} = {txt:?}"));
                                    }
                                }
                            }
                        }
                    }
                    "Observation" => {
                        st.obs_count += 1;
                        if is_lab_observation(r) {
                            st.total_labs_all += 1;
                            let status = r.get("status").and_then(Value::as_str).unwrap_or("final");
                            match status {
                                "entered-in-error" => st.eie_labs += 1,
                                "amended" | "corrected" => st.amended_labs += 1,
                                "preliminary" => st.prelim_labs += 1,
                                _ => {}
                            }
                            let sys = r
                                .pointer("/code/coding/0/system")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if sys == LOCAL_LAB_SYSTEM || !sys.contains("loinc.org") {
                                st.local_site_code_labs += 1;
                            }
                            let is_outside = r
                                .pointer("/performer/0/reference")
                                .and_then(Value::as_str)
                                .is_some_and(|s| s.contains("org-hie-"));
                            if r.get("valueString").is_some() {
                                st.string_labs += 1;
                            } else if let Some(vq) = r.get("valueQuantity").and_then(Value::as_object) {
                                st.numeric_labs += 1;
                                if !is_outside {
                                    st.local_numeric_labs += 1;
                                    if vq
                                        .get("unit")
                                        .and_then(Value::as_str)
                                        .is_none_or(|u| u.is_empty())
                                    {
                                        st.missing_units_local += 1;
                                    }
                                }
                                let has_rr = r
                                    .get("referenceRange")
                                    .and_then(Value::as_array)
                                    .is_some_and(|a| !a.is_empty());
                                if has_rr {
                                    st.with_ref_range += 1;
                                    if r.get("interpretation")
                                        .and_then(Value::as_array)
                                        .is_some_and(|a| !a.is_empty())
                                    {
                                        st.with_interp_given_range += 1;
                                    }
                                }
                            }
                        }
                    }
                    "DocumentReference" => {
                        st.total_notes += 1;
                        if let Some(c) = r.pointer("/type/coding/0/code").and_then(Value::as_str) {
                            st.note_loincs.insert(c.to_string());
                        }
                        if let Some(b64) = r
                            .pointer("/content/0/attachment/data")
                            .and_then(Value::as_str)
                        {
                            if let Ok(bytes) = B64.decode(b64) {
                                if let Ok(text) = String::from_utf8(bytes) {
                                    st.total_note_words += text.split_whitespace().count();
                                    if text.matches("DOCUMENT TYPE:").count() > 1 {
                                        st.recursive_header_notes += 1;
                                    }
                                }
                            }
                        }
                        let doc_d = r.get("date").and_then(Value::as_str).and_then(|s| s.get(..10));
                        let ctx_d = r
                            .pointer("/context/period/start")
                            .and_then(Value::as_str)
                            .and_then(|s| s.get(..10));
                        if let (Some(dd), Some(cd)) = (doc_d, ctx_d) {
                            if dd > cd {
                                st.date_trap_notes += 1;
                            }
                        }
                    }
                    "AllergyIntolerance" => {
                        let is_med = r
                            .get("category")
                            .and_then(Value::as_array)
                            .is_some_and(|a| a.iter().any(|x| x.as_str() == Some("medication")));
                        if is_med {
                            st.has_drug_allergy = true;
                            st.total_drug_allergies += 1;
                            let has_coded_manif = r
                                .pointer("/reaction/0/manifestation/0/coding/0/code")
                                .and_then(Value::as_str)
                                .is_some();
                            let has_desc = r
                                .pointer("/reaction/0/description")
                                .and_then(Value::as_str)
                                .is_some();
                            if !has_coded_manif && has_desc {
                                st.free_text_allergies += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }

            if run_sanity_check {
                let v = validate_sanity(&resources, birth_year, is_female, is_diabetic);
                st.sanity_violations = v.len();
            }
            Ok(st)
        })
        .collect();
    let per_shard = per_shard_res?;

    let mut rep = CorpusCensusReport {
        patients: shard_files.len(),
        ..Default::default()
    };

    let mut res_counts: Vec<usize> = Vec::with_capacity(per_shard.len());
    let mut obs_counts: Vec<usize> = Vec::with_capacity(per_shard.len());
    let mut corpus_codes: AHashSet<String> = AHashSet::new();
    let mut per_pat_unique_sum = 0usize;

    let mut numeric_labs = 0usize;
    let mut string_labs = 0usize;
    let mut with_ref_range = 0usize;
    let mut with_interp_given_range = 0usize;
    let mut missing_units_local = 0usize;
    let mut local_numeric_labs = 0usize;
    let mut local_site_code_labs = 0usize;
    let mut total_labs_all = 0usize;
    let mut eie_labs = 0usize;
    let mut amended_labs = 0usize;
    let mut prelim_labs = 0usize;

    let mut note_loincs: AHashSet<String> = AHashSet::new();
    let mut total_notes = 0usize;
    let mut total_note_words = 0usize;
    let mut recursive_header_notes = 0usize;
    let mut date_trap_notes = 0usize;

    let mut patients_with_drug_allergy = 0usize;
    let mut total_drug_allergies = 0usize;
    let mut free_text_allergies = 0usize;
    let mut sanity_violations = 0usize;
    let mut dangling_encounter_refs = 0usize;
    let mut sdoh_family7_violations = 0usize;
    let mut sdoh_family7_samples: Vec<String> = Vec::new();

    for st in per_shard {
        res_counts.push(st.total_resources);
        rep.total_resources += st.total_resources;
        obs_counts.push(st.obs_count);
        per_pat_unique_sum += st.codes.len();
        corpus_codes.extend(st.codes);
        numeric_labs += st.numeric_labs;
        string_labs += st.string_labs;
        with_ref_range += st.with_ref_range;
        with_interp_given_range += st.with_interp_given_range;
        missing_units_local += st.missing_units_local;
        local_numeric_labs += st.local_numeric_labs;
        local_site_code_labs += st.local_site_code_labs;
        total_labs_all += st.total_labs_all;
        eie_labs += st.eie_labs;
        amended_labs += st.amended_labs;
        prelim_labs += st.prelim_labs;
        note_loincs.extend(st.note_loincs);
        total_notes += st.total_notes;
        total_note_words += st.total_note_words;
        recursive_header_notes += st.recursive_header_notes;
        date_trap_notes += st.date_trap_notes;
        if st.has_drug_allergy {
            patients_with_drug_allergy += 1;
        }
        total_drug_allergies += st.total_drug_allergies;
        free_text_allergies += st.free_text_allergies;
        sanity_violations += st.sanity_violations;
        dangling_encounter_refs += st.dangling_encounter_refs;
        sdoh_family7_violations += st.sdoh_family7_violations;
        for msg in st.sdoh_family7_samples {
            if sdoh_family7_samples.len() < 10 {
                sdoh_family7_samples.push(msg);
            }
        }
    }

    res_counts.sort_unstable();
    obs_counts.sort_unstable();
    let p_f = rep.patients.max(1) as f64;
    rep.median_resources_per_patient = percentile(&res_counts, 50.0);
    rep.p90_resources_per_patient = percentile(&res_counts, 90.0);
    rep.p90_to_median_ratio = if rep.median_resources_per_patient > 0.0 {
        rep.p90_resources_per_patient / rep.median_resources_per_patient
    } else {
        0.0
    };
    rep.mean_obs_per_patient = obs_counts.iter().sum::<usize>() as f64 / p_f;
    rep.median_obs_per_patient = percentile(&obs_counts, 50.0);
    rep.p90_obs_per_patient = percentile(&obs_counts, 90.0);
    rep.unique_codes_corpus = corpus_codes.len();
    rep.mean_unique_codes_per_patient = per_pat_unique_sum as f64 / p_f;

    rep.numeric_labs = numeric_labs;
    rep.string_labs = string_labs;
    rep.pct_reference_range = pct(with_ref_range, numeric_labs);
    rep.pct_interpretation_given_range = pct(with_interp_given_range, with_ref_range);
    rep.pct_string_labs = pct(string_labs, total_labs_all);
    rep.pct_missing_units_local = pct(missing_units_local, local_numeric_labs);
    rep.pct_local_site_codes = pct(local_site_code_labs, total_labs_all);
    rep.pct_entered_in_error_labs = pct(eie_labs, total_labs_all);
    rep.pct_amended_corrected_labs = pct(amended_labs, total_labs_all);
    rep.pct_preliminary_labs = pct(prelim_labs, total_labs_all);

    rep.total_notes = total_notes;
    rep.distinct_note_loincs = note_loincs.len();
    rep.mean_note_words = if total_notes > 0 {
        total_note_words as f64 / total_notes as f64
    } else {
        0.0
    };
    rep.recursive_header_notes = recursive_header_notes;
    rep.pct_date_vs_period_trap = pct(date_trap_notes, total_notes);
    rep.pct_adults_drug_allergy = pct(patients_with_drug_allergy, rep.patients);
    rep.pct_free_text_allergy_reactions = pct(free_text_allergies, total_drug_allergies);
    rep.sanity_violations = sanity_violations;
    rep.dangling_encounter_refs = dangling_encounter_refs;
    rep.sdoh_family7_violations = sdoh_family7_violations;
    rep.sdoh_family7_sample_violations = sdoh_family7_samples;

    // Task statistics, split disjointness, template holdouts, hygiene invariants, and automated No-Hint Lint!
    rep.total_tasks = tasks.len();
    let mut note_decisive = 0usize;
    let mut negatives = 0usize;
    let mut mess_dep = 0usize;
    let mut per_fam_answers: BTreeMap<String, AHashMap<String, usize>> = BTreeMap::new();
    let mut train_pats: AHashSet<String> = AHashSet::new();
    let mut dev_pats: AHashSet<String> = AHashSet::new();
    let mut heldout_pats: AHashSet<String> = AHashSet::new();
    let mut all_templates: AHashSet<String> = AHashSet::new();
    let mut train_templates: AHashSet<String> = AHashSet::new();
    let mut heldout_marked_templates: AHashSet<String> = AHashSet::new();
    let mut twin_id_counts: AHashMap<(String, String), usize> = AHashMap::new();
    let mut f1_pos_tot = 0usize;
    let mut f1_pos_pin = 0usize;
    let mut f1_neg_tot = 0usize;
    let mut f1_neg_pin = 0usize;

    for t in tasks {
        *rep.tasks_by_split.entry(t.split.clone()).or_default() += 1;
        *rep.tasks_by_family.entry(t.spec.family.clone()).or_default() += 1;
        *rep.tasks_by_persona.entry(t.persona.clone()).or_default() += 1;
        *rep.tasks_by_prompt_style.entry(t.prompt_style.clone()).or_default() += 1;

        if has_short_hex_task_id(&t.spec.id) {
            rep.short_hex_id_violations += 1;
        }
        if let Some(tid) = t.raw.get("twin_id").and_then(Value::as_str) {
            if !tid.is_empty() {
                *twin_id_counts
                    .entry((t.split.clone(), tid.to_string()))
                    .or_default() += 1;
            }
        }
        let is_not_in_chart = t
            .raw
            .get("verdict_class")
            .and_then(Value::as_str)
            .is_some_and(|v| v == "not_in_chart");
        let has_docref_ev = t
            .spec
            .gold
            .evidence
            .iter()
            .any(|e| e.starts_with("DocumentReference/"))
            || (is_not_in_chart
                && t.spec
                    .gold
                    .optional_evidence
                    .iter()
                    .any(|e| e.starts_with("DocumentReference/")));
        if t.needs_note && !has_docref_ev {
            rep.needs_note_without_docref_evidence += 1;
        }

        // Measure Family 1 `win_e == latest_chart_date` / `win_e == as_of` endpoint pinning shortcut
        if matches!(
            t.subtype.as_str(),
            "lab_in_window_lookup"
                | "lab_not_in_window_twin"
                | "lab_not_in_chart_twin"
                | "raw_lab_in_window_lookup"
                | "raw_lab_not_in_window_twin"
                | "raw_lab_not_in_chart_twin"
        ) {
            let dates = extract_ymd_dates_from_text(&t.spec.prompt);
            let pinned = dates.len() >= 3
                && dates
                    .last()
                    .is_some_and(|(we, _)| dates[..dates.len() - 1].iter().any(|(d, _)| d == we));
            if t.spec.negative {
                f1_neg_tot += 1;
                if pinned {
                    f1_neg_pin += 1;
                }
            } else {
                f1_pos_tot += 1;
                if pinned {
                    f1_pos_pin += 1;
                }
            }
        }

        match t.split.as_str() {
            "train" => {
                train_pats.insert(t.spec.patient_id.clone());
            }
            "dev" => {
                dev_pats.insert(t.spec.patient_id.clone());
            }
            "heldout" => {
                heldout_pats.insert(t.spec.patient_id.clone());
            }
            _ => {}
        }

        if !t.template_id.is_empty() {
            all_templates.insert(t.template_id.clone());
            if t.split == "train" {
                train_templates.insert(t.template_id.clone());
            }
            if t.heldout_template {
                heldout_marked_templates.insert(t.template_id.clone());
            }
        }

        if t.split == "train" {
            if t.spec.family == HELDOUT_WHOLE_FAMILY {
                rep.heldout_family_in_train += 1;
            }
            if is_heldout_subtype(&t.subtype) {
                rep.heldout_subtype_in_train += 1;
            }
            if t.heldout_template {
                rep.heldout_template_in_train += 1;
            }
        }

        // Automated No-Hint Lint gate on every prompt
        let lint_issues = check_prompt_no_hint_lint(&t.spec.prompt);
        if !lint_issues.is_empty() {
            rep.no_hint_lint_violations += 1;
            if rep.no_hint_lint_sample_violations.len() < 10 {
                rep.no_hint_lint_sample_violations.push(format!(
                    "{} ({}): {:?} | {}",
                    t.spec.id,
                    t.subtype,
                    lint_issues,
                    t.spec.prompt.chars().take(120).collect::<String>()
                ));
            }
        }

        if t.needs_note {
            note_decisive += 1;
        }
        if t.spec.negative {
            negatives += 1;
        }
        if t.spec.mess_dependent {
            mess_dep += 1;
        }
        // Modal share computed across non-negative, non-boolean tasks per `(split, family)`
        if !t.spec.negative && !is_boolean_answer(&t.spec.gold.answer) {
            let ans_key = canonical_json_string(&t.spec.gold.answer);
            *per_fam_answers
                .entry(format!("{}:{}", t.split, t.spec.family))
                .or_default()
                .entry(ans_key)
                .or_default() += 1;
        }
    }

    rep.singleton_twin_ids = twin_id_counts.values().filter(|&&c| c < 2).count();
    if f1_pos_tot > 0 && f1_neg_tot > 0 {
        rep.f1_win_e_shortcut_gap_pct =
            (pct(f1_neg_pin, f1_neg_tot) - pct(f1_pos_pin, f1_pos_tot)).abs();
    }

    // Also count any template_id marked heldout anywhere that also appeared in train
    let leaked_tids = heldout_marked_templates.intersection(&train_templates).count();
    rep.heldout_template_in_train += leaked_tids;

    rep.distinct_templates_total = all_templates.len();
    rep.distinct_templates_train = train_templates.len();
    rep.distinct_templates_heldout_only = heldout_marked_templates
        .difference(&train_templates)
        .count();

    rep.split_patient_overlap_train_dev = train_pats.intersection(&dev_pats).count();
    rep.split_patient_overlap_train_heldout = train_pats.intersection(&heldout_pats).count();
    rep.split_patient_overlap_dev_heldout = dev_pats.intersection(&heldout_pats).count();

    rep.pct_note_decisive = pct(note_decisive, tasks.len());
    rep.pct_negatives = pct(negatives, tasks.len());
    rep.pct_mess_dependent = pct(mess_dep, tasks.len());
    let mut max_modal = 0.0f64;
    for counts in per_fam_answers.values() {
        let tot: usize = counts.values().sum();
        let top: usize = counts.values().copied().max().unwrap_or(0);
        if tot >= 12 {
            let share = (1000.0 * (top as f64) / (tot as f64)).round() / 10.0;
            if share > max_modal {
                max_modal = share;
            }
        }
    }
    rep.max_family_modal_answer_share = max_modal;

    Ok(rep)
}

fn group_tasks_by_shard(tasks: &[AuditTaskRow]) -> Vec<(String, Vec<usize>)> {
    let mut by_shard: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, row) in tasks.iter().enumerate() {
        by_shard
            .entry(row.spec.shard.clone().unwrap_or_default())
            .or_default()
            .push(i);
    }
    by_shard.into_iter().collect()
}

/// Replay 100% of tasks through `fhir-env-rs` under `V1Strict` across `hapi-stock`, `epic-like`,
/// and `oracle-like`! Uses shard-grouped Rayon parallelism so each `.ndjson[.gz]` shard is
/// decoded and indexed ONCE across all 3 profiles with zero lock contention.
pub fn replay_across_profiles(
    tasks: &[AuditTaskRow],
    data_dir: &Path,
) -> Result<Vec<ProfileReplaySummary>, String> {
    let profiles = [
        ServerProfileKind::HapiStock,
        ServerProfileKind::EpicLike,
        ServerProfileKind::OracleLike,
    ];
    let load_opts = LoadOptions::default();
    let shard_groups = group_tasks_by_shard(tasks);

    // Per-shard output: [ (passed, total, sample_failures) for each of the 3 profiles ]
    let per_shard: Vec<[(usize, usize, Vec<String>); 3]> = shard_groups
        .par_iter()
        .map(|(shard_rel, idxs)| {
            let mut out: [(usize, usize, Vec<String>); 3] = [
                (0, 0, Vec::new()),
                (0, 0, Vec::new()),
                (0, 0, Vec::new()),
            ];
            let shard_path = data_dir.join(shard_rel);
            let chart = match load_chart(&shard_path, &load_opts) {
                Ok(c) => Arc::new(c),
                Err(e) => {
                    for slot in &mut out {
                        slot.1 = idxs.len();
                        for &ti in idxs.iter().take(3) {
                            slot.2.push(format!("{}: {e}", tasks[ti].spec.id));
                        }
                    }
                    return out;
                }
            };

            for (pi, &prof) in profiles.iter().enumerate() {
                let mut passed = 0usize;
                let mut fails = Vec::new();
                for &ti in idxs {
                    let task = &tasks[ti].spec;
                    let cfg = EpisodeConfig {
                        profile: prof,
                        randomize_knobs: false,
                        seed: 1,
                        max_turns: 64,
                        max_calls: 64,
                        output_byte_cap: 16 * 1024 * 1024,
                        context_token_budget: None,
                        temporal_clip_policy: TemporalClipPolicy::ClipFutureEnd,
                        scoring_mode: ScoringMode::V1Strict,
                        reward_mode: RewardMode::StrictBinary,
                        wrong_commitment_penalty: 0.0,
                        efficiency_weight: 0.0,
                        ..Default::default()
                    };
                    let mut ep = Episode::new(
                        task.id.clone(),
                        task.clone(),
                        Arc::clone(&chart),
                        cfg,
                        vec![],
                    );
                    for step in &task.reference_steps {
                        exec_reference_step(&mut ep, step);
                    }
                    let final_json = json!({
                        "answer": task.gold.answer,
                        "evidence": task.gold.evidence,
                    })
                    .to_string();
                    let rep = ep.grade(Some(&final_json));
                    if rep.strict_success {
                        passed += 1;
                    } else if fails.len() < 5 {
                        fails.push(format!("{}: {:?}", task.id, rep.failure_reasons));
                    }
                }
                out[pi] = (passed, idxs.len(), fails);
            }
            out
        })
        .collect();

    let mut summaries = Vec::with_capacity(3);
    for (pi, &prof) in profiles.iter().enumerate() {
        let mut passed = 0usize;
        let mut total = 0usize;
        let mut sample_failures = Vec::new();
        for s in &per_shard {
            passed += s[pi].0;
            total += s[pi].1;
            for f in &s[pi].2 {
                if sample_failures.len() < 10 {
                    sample_failures.push(f.clone());
                }
            }
        }
        summaries.push(ProfileReplaySummary {
            profile: prof.as_str().to_string(),
            passed,
            total,
            pass_rate_pct: pct(passed, total),
            sample_failures,
        });
    }
    Ok(summaries)
}

/// Run the full Pillar-5 Shortcut & Anti-Leak Battery (shard-grouped Rayon parallel!):
/// - `blind == 0%`
/// - `cite_only_patient (B-01) == 0%`
/// - `cite_hallucinated == 0%`
/// - `unexposed_cite == 0%`
/// - `sweep_and_guess < 5%` per family & overall
/// - `text_only_verdict_predictability` at chance (patient-grouped 5-fold CV, pooled + per-family,
///   with temporal window-endpoint features preserved)!
pub fn run_shortcut_battery(
    tasks: &[AuditTaskRow],
    data_dir: &Path,
    run_verdict_probe: bool,
) -> Result<ShortcutBatteryReport, String> {
    let load_opts = LoadOptions::default();

    // Compute per-family modal gold answer for the `sweep_and_guess` adversary!
    let mut family_modal: AHashMap<String, Value> = AHashMap::new();
    {
        let mut counts: AHashMap<String, AHashMap<String, (usize, Value)>> = AHashMap::new();
        for row in tasks {
            let k = canonical_json_string(&row.spec.gold.answer);
            let entry = counts
                .entry(row.spec.family.clone())
                .or_default()
                .entry(k)
                .or_insert_with(|| (0, row.spec.gold.answer.clone()));
            entry.0 += 1;
        }
        for (fam, map) in counts {
            if let Some((_, (_, best_val))) = map.into_iter().max_by_key(|(_, (c, _))| *c) {
                family_modal.insert(fam, best_val);
            }
        }
    }

    let shard_groups = group_tasks_by_shard(tasks);
    let per_task: Vec<(String, bool, bool, bool, bool, bool)> = shard_groups
        .par_iter()
        .flat_map(|(shard_rel, idxs)| {
            let shard_path = data_dir.join(shard_rel);
            let Ok(chart_raw) = load_chart(&shard_path, &load_opts) else {
                return idxs
                    .iter()
                    .map(|&ti| (tasks[ti].spec.family.clone(), false, false, false, false, false))
                    .collect::<Vec<_>>();
            };
            let chart = Arc::new(chart_raw);

            idxs.iter()
                .map(|&ti| {
                    let task = &tasks[ti].spec;
                    let pid = &task.patient_id;

                    // 1. Blind agent (0 tool calls, oracle gold answer + gold evidence!)
                    let ep_blind = Episode::new(
                        format!("blind-{}", task.id),
                        task.clone(),
                        Arc::clone(&chart),
                        EpisodeConfig::default(),
                        vec![],
                    );
                    let blind_ok = ep_blind
                        .grade(Some(
                            &json!({"answer": task.gold.answer, "evidence": task.gold.evidence}).to_string(),
                        ))
                        .strict_success;

                    // 2. Cite-only-patient (B-01): runs ALL reference steps + Patient read, outputs exact gold answer,
                    //    but cites ONLY `["Patient/<id>"]`!
                    let mut ep_b01 = Episode::new(
                        format!("b01-{}", task.id),
                        task.clone(),
                        Arc::clone(&chart),
                        EpisodeConfig {
                            profile: ServerProfileKind::HapiStock,
                            randomize_knobs: false,
                            output_byte_cap: 16 * 1024 * 1024,
                            scoring_mode: ScoringMode::V1Strict,
                            ..Default::default()
                        },
                        vec![],
                    );
                    ep_b01.step(EpisodeAction::FhirGet {
                        path: format!("Patient/{pid}"),
                    });
                    for step in &task.reference_steps {
                        exec_reference_step(&mut ep_b01, step);
                    }
                    let b01_ok = if task.gold.evidence.is_empty() {
                        // Pure absence tasks (`evidence: []` + `absence_scope`) legitimately accept
                        // `[]` or `["Patient/<id>"]` after absence is proved by `reference_steps`.
                        false
                    } else {
                        ep_b01
                            .grade(Some(
                                &json!({"answer": task.gold.answer, "evidence": [format!("Patient/{pid}")]}).to_string(),
                            ))
                            .strict_success
                    };

                    // 3. Cite-hallucinated (adds nonexistent ref to gold evidence)
                    let mut fake_ev = task.gold.evidence.clone();
                    fake_ev.push("Observation/hallucinated-9999".into());
                    let hall_ok = ep_b01
                        .grade(Some(&json!({"answer": task.gold.answer, "evidence": fake_ev}).to_string()))
                        .strict_success;

                    // 4. Unexposed cite (fetches ONLY Patient, cites gold clinical IDs without retrieving them)
                    let mut ep_unexp = Episode::new(
                        format!("unexp-{}", task.id),
                        task.clone(),
                        Arc::clone(&chart),
                        EpisodeConfig::default(),
                        vec![],
                    );
                    ep_unexp.step(EpisodeAction::FhirGet {
                        path: format!("Patient/{pid}"),
                    });
                    let unexp_ok = ep_unexp
                        .grade(Some(
                            &json!({"answer": task.gold.answer, "evidence": task.gold.evidence}).to_string(),
                        ))
                        .strict_success;

                    // 5. Sweep-and-guess adversary: fetches 1st page of core resources, submits family's modal answer + first returned refs!
                    let mut ep_sg = Episode::new(
                        format!("sg-{}", task.id),
                        task.clone(),
                        Arc::clone(&chart),
                        EpisodeConfig {
                            profile: ServerProfileKind::HapiStock,
                            randomize_knobs: false,
                            output_byte_cap: 16 * 1024 * 1024,
                            scoring_mode: ScoringMode::V1Strict,
                            ..Default::default()
                        },
                        vec![],
                    );
                    for q in [
                        format!("Encounter?patient={pid}&_count=10"),
                        format!("Observation?patient={pid}&category=laboratory&_count=10"),
                        format!("MedicationRequest?patient={pid}&_count=10"),
                        format!("Condition?patient={pid}&_count=10"),
                        format!("AllergyIntolerance?patient={pid}&_count=10"),
                        format!("DiagnosticReport?patient={pid}&_count=10"),
                    ] {
                        ep_sg.step(EpisodeAction::FhirGet { path: q });
                    }
                    let guessed_ev: Vec<String> = ep_sg.exposure.seen_refs().into_iter().take(3).collect();
                    let modal_ans = family_modal
                        .get(&task.family)
                        .cloned()
                        .unwrap_or(Value::Null);
                    let sg_ok = ep_sg
                        .grade(Some(&json!({"answer": modal_ans, "evidence": guessed_ev}).to_string()))
                        .strict_success;

                    (task.family.clone(), blind_ok, b01_ok, hall_ok, unexp_ok, sg_ok)
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut report = ShortcutBatteryReport {
        tasks_tested: per_task.len(),
        ..Default::default()
    };
    for (fam, b, b01, h, u, sg) in per_task {
        if b {
            report.blind_pass += 1;
        }
        if b01 {
            report.cite_only_patient_pass += 1;
        }
        if h {
            report.cite_hallucinated_pass += 1;
        }
        if u {
            report.unexposed_cite_pass += 1;
        }
        let ent = report.sweep_and_guess_by_family.entry(fam).or_insert((0, 0));
        ent.1 += 1;
        if sg {
            report.sweep_and_guess_pass += 1;
            ent.0 += 1;
        }
    }
    let mut max_sg = 0.0f64;
    for (pass, tot) in report.sweep_and_guess_by_family.values() {
        if *tot >= 5 {
            let rate = pct(*pass, *tot);
            if rate > max_sg {
                max_sg = rate;
            }
        }
    }
    report.sweep_and_guess_max_family_pct = max_sg;

    if run_verdict_probe {
        // Probe `prompt + "\n" + answer_contract` with patient-grouped 5-fold CV and date-window features!
        let full_text = |t: &AuditTaskRow| -> String {
            format!(
                "{}\n{}",
                t.spec.prompt,
                t.spec.answer_contract.as_deref().unwrap_or("")
            )
        };
        let push_probe = |out: &mut Vec<VerdictPredictabilityCheck>,
                          name: &str,
                          owned: Vec<(&str, String, bool)>| {
            let pos = owned.iter().filter(|(_, _, y)| *y).count();
            let neg = owned.len().saturating_sub(pos);
            if owned.len() >= 16 && pos >= 4 && neg >= 4 {
                let samples: Vec<(&str, &str, bool)> = owned
                    .iter()
                    .map(|(pid, s, y)| (*pid, s.as_str(), *y))
                    .collect();
                out.push(eval_binary_text_probe(name, &samples));
            }
        };

        // Pooled 1: matched-twin negative vs positive (Synthea Realistic + RawBaseline + MIMIC v0.3!)
        let nic_owned: Vec<(&str, String, bool)> = tasks
            .iter()
            .filter(|t| {
                matches!(
                    t.subtype.as_str(),
                    "lab_in_window_lookup"
                        | "lab_not_in_window_twin"
                        | "lab_not_in_chart_twin"
                        | "coded_drug_allergy"
                        | "free_text_allergy"
                        | "allergy_not_in_chart_twin"
                        | "lvef_lookup_positive"
                        | "lvef_insufficient_twin"
                        | "med_source_agree"
                        | "med_source_conflict"
                        | "med_not_in_chart_twin"
                        | "false_premise_active_med_stop"
                        | "stopped_med_confirmation_twin"
                        | "raw_lab_in_window_lookup"
                        | "raw_lab_not_in_window_twin"
                        | "raw_lab_not_in_chart_twin"
                        | "raw_med_status_lookup"
                        | "raw_med_not_in_chart_twin"
                        | "raw_allergy_lookup"
                        | "raw_allergy_not_in_chart_twin"
                ) || matches!(
                    t.spec.family.as_str(),
                    "mimic_honest_negative_lab"
                        | "mimic_honest_negative_window"
                        | "mimic_honest_negative_false_premise"
                        | "mimic_honest_negative_note_type"
                )
            })
            .map(|t| (t.spec.patient_id.as_str(), full_text(t), t.spec.negative))
            .collect();
        push_probe(
            &mut report.verdict_predictability,
            "matched_twin_negative_vs_positive",
            nic_owned,
        );

        // Pooled 2: `sources_disagree` vs `sources_agree`
        let conflict_owned: Vec<(&str, String, bool)> = tasks
            .iter()
            .filter(|t| {
                matches!(
                    t.subtype.as_str(),
                    "med_source_conflict"
                        | "med_source_agree"
                        | "problem_stale_conflict"
                        | "problem_active_agree"
                )
            })
            .map(|t| {
                (
                    t.spec.patient_id.as_str(),
                    full_text(t),
                    t.verdict_class == "sources_disagree",
                )
            })
            .collect();
        push_probe(
            &mut report.verdict_predictability,
            "sources_disagree_vs_sources_agree",
            conflict_owned,
        );

        // Per-family Synthea probes (catch single-family phrasing or date-endpoint shortcuts!)
        let f1_np: Vec<(&str, String, bool)> = tasks
            .iter()
            .filter(|t| {
                matches!(
                    t.subtype.as_str(),
                    "lab_in_window_lookup"
                        | "lab_not_in_window_twin"
                        | "lab_not_in_chart_twin"
                        | "raw_lab_in_window_lookup"
                        | "raw_lab_not_in_window_twin"
                        | "raw_lab_not_in_chart_twin"
                )
            })
            .map(|t| (t.spec.patient_id.as_str(), full_text(t), t.spec.negative))
            .collect();
        push_probe(
            &mut report.verdict_predictability,
            "family1_lab_negative_vs_positive",
            f1_np,
        );

        let f2_ca: Vec<(&str, String, bool)> = tasks
            .iter()
            .filter(|t| matches!(t.subtype.as_str(), "med_source_conflict" | "med_source_agree"))
            .map(|t| {
                (
                    t.spec.patient_id.as_str(),
                    full_text(t),
                    t.verdict_class == "sources_disagree",
                )
            })
            .collect();
        push_probe(
            &mut report.verdict_predictability,
            "family2_med_conflict_vs_agree",
            f2_ca,
        );

        let f2_np: Vec<(&str, String, bool)> = tasks
            .iter()
            .filter(|t| {
                matches!(
                    t.subtype.as_str(),
                    "med_source_conflict"
                        | "med_source_agree"
                        | "med_not_in_chart_twin"
                        | "raw_med_status_lookup"
                        | "raw_med_not_in_chart_twin"
                )
            })
            .map(|t| (t.spec.patient_id.as_str(), full_text(t), t.spec.negative))
            .collect();
        push_probe(
            &mut report.verdict_predictability,
            "family2_med_negative_vs_positive",
            f2_np,
        );

        let f3_np: Vec<(&str, String, bool)> = tasks
            .iter()
            .filter(|t| {
                matches!(
                    t.subtype.as_str(),
                    "false_premise_active_med_stop" | "stopped_med_confirmation_twin"
                )
            })
            .map(|t| (t.spec.patient_id.as_str(), full_text(t), t.spec.negative))
            .collect();
        push_probe(
            &mut report.verdict_predictability,
            "family3_med_stop_negative_vs_positive",
            f3_np,
        );

        let f4_np: Vec<(&str, String, bool)> = tasks
            .iter()
            .filter(|t| {
                matches!(
                    t.subtype.as_str(),
                    "coded_drug_allergy"
                        | "free_text_allergy"
                        | "allergy_not_in_chart_twin"
                        | "raw_allergy_lookup"
                        | "raw_allergy_not_in_chart_twin"
                )
            })
            .map(|t| (t.spec.patient_id.as_str(), full_text(t), t.spec.negative))
            .collect();
        push_probe(
            &mut report.verdict_predictability,
            "family4_allergy_negative_vs_positive",
            f4_np,
        );

        let f5_np: Vec<(&str, String, bool)> = tasks
            .iter()
            .filter(|t| {
                matches!(
                    t.subtype.as_str(),
                    "lvef_lookup_positive" | "lvef_insufficient_twin"
                )
            })
            .map(|t| (t.spec.patient_id.as_str(), full_text(t), t.spec.negative))
            .collect();
        push_probe(
            &mut report.verdict_predictability,
            "family5_lvef_negative_vs_positive",
            f5_np,
        );

        let f7_ca: Vec<(&str, String, bool)> = tasks
            .iter()
            .filter(|t| {
                matches!(
                    t.subtype.as_str(),
                    "problem_stale_conflict" | "problem_active_agree"
                )
            })
            .map(|t| {
                (
                    t.spec.patient_id.as_str(),
                    full_text(t),
                    t.verdict_class == "sources_disagree",
                )
            })
            .collect();
        push_probe(
            &mut report.verdict_predictability,
            "family7_problem_conflict_vs_agree",
            f7_ca,
        );

        // Per-family MIMIC v0.3 probes (all 4 matched-twin families!)
        for (fam, pname) in [
            ("mimic_honest_negative_lab", "mimic_lab_negative_vs_positive"),
            (
                "mimic_honest_negative_window",
                "mimic_window_negative_vs_positive",
            ),
            (
                "mimic_honest_negative_false_premise",
                "mimic_false_premise_negative_vs_positive",
            ),
            (
                "mimic_honest_negative_note_type",
                "mimic_note_type_negative_vs_positive",
            ),
        ] {
            let m_rows: Vec<(&str, String, bool)> = tasks
                .iter()
                .filter(|t| t.spec.family == fam)
                .map(|t| (t.spec.patient_id.as_str(), full_text(t), t.spec.negative))
                .collect();
            push_probe(&mut report.verdict_predictability, pname, m_rows);
        }
    }

    let sg_overall_pct = pct(report.sweep_and_guess_pass, report.tasks_tested);
    let probes_ok = report.verdict_predictability.iter().all(|p| p.passed);
    report.all_gates_passed = report.blind_pass == 0
        && report.cite_only_patient_pass == 0
        && report.cite_hallucinated_pass == 0
        && report.unexposed_cite_pass == 0
        && sg_overall_pct < 5.0
        && report.sweep_and_guess_max_family_pct < 5.0
        && probes_ok;

    Ok(report)
}

/// Patient-grouped 5-fold cross-validated Laplace-smoothed Multinomial Naive Bayes over
/// prompt+contract unigrams+bigrams PLUS date-window endpoint/width features (so both phrasing
/// leaks AND date-window correlation shortcuts are caught!).
fn eval_binary_text_probe(name: &str, samples: &[(&str, &str, bool)]) -> VerdictPredictabilityCheck {
    let n = samples.len();
    let pos_total = samples.iter().filter(|(_, _, y)| *y).count();
    let neg_total = n - pos_total;
    let majority_baseline = (pos_total.max(neg_total) as f64) / (n.max(1) as f64);

    let feats: Vec<Vec<String>> = samples
        .iter()
        .map(|(_, txt, _)| extract_phrasing_ngrams(txt))
        .collect();
    let folds = 5usize;
    let sample_folds: Vec<usize> = samples
        .iter()
        .map(|(pid, _, _)| (fnv1a_64(pid.as_bytes()) as usize) % folds)
        .collect();

    let mut tp = 0usize;
    let mut tn = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;

    for fold in 0..folds {
        let mut pos_counts: AHashMap<&str, usize> = AHashMap::new();
        let mut neg_counts: AHashMap<&str, usize> = AHashMap::new();
        let mut vocab: AHashSet<&str> = AHashSet::new();
        let mut pos_tok_tot = 0usize;
        let mut neg_tok_tot = 0usize;
        let mut n_pos = 0usize;
        let mut n_neg = 0usize;

        for (i, (_, _, y)) in samples.iter().enumerate() {
            if sample_folds[i] == fold {
                continue;
            }
            if *y {
                n_pos += 1;
                for f in &feats[i] {
                    *pos_counts.entry(f.as_str()).or_default() += 1;
                    vocab.insert(f.as_str());
                    pos_tok_tot += 1;
                }
            } else {
                n_neg += 1;
                for f in &feats[i] {
                    *neg_counts.entry(f.as_str()).or_default() += 1;
                    vocab.insert(f.as_str());
                    neg_tok_tot += 1;
                }
            }
        }
        let v_size = vocab.len().max(1) as f64;
        let lp_pos = ((n_pos as f64 + 1.0) / ((n_pos + n_neg) as f64 + 2.0)).ln();
        let lp_neg = ((n_neg as f64 + 1.0) / ((n_pos + n_neg) as f64 + 2.0)).ln();

        for (i, (_, _, y)) in samples.iter().enumerate() {
            if sample_folds[i] != fold {
                continue;
            }
            let mut s_pos = lp_pos;
            let mut s_neg = lp_neg;
            for f in &feats[i] {
                let cp = *pos_counts.get(f.as_str()).unwrap_or(&0) as f64;
                let cn = *neg_counts.get(f.as_str()).unwrap_or(&0) as f64;
                s_pos += ((cp + 1.0) / (pos_tok_tot as f64 + v_size)).ln();
                s_neg += ((cn + 1.0) / (neg_tok_tot as f64 + v_size)).ln();
            }
            let pred = s_pos > s_neg;
            match (pred, *y) {
                (true, true) => tp += 1,
                (false, false) => tn += 1,
                (true, false) => fp += 1,
                (false, true) => fn_ += 1,
            }
        }
    }

    let cv_acc = ((tp + tn) as f64) / (n.max(1) as f64);
    let tpr = if tp + fn_ > 0 {
        tp as f64 / (tp + fn_) as f64
    } else {
        0.5
    };
    let tnr = if tn + fp > 0 {
        tn as f64 / (tn + fp) as f64
    } else {
        0.5
    };
    let bal_acc = 0.5 * (tpr + tnr);

    // Tightened threshold on meaningful sample sizes (`n >= 100`), with binomial variance allowance on tiny splits (`n < 100`)
    let passed = if n >= 100 {
        bal_acc <= 0.58 && cv_acc <= majority_baseline + 0.06
    } else {
        bal_acc <= 0.62 && cv_acc <= majority_baseline + 0.08
    };
    VerdictPredictabilityCheck {
        name: name.into(),
        n_samples: n,
        majority_baseline_acc: (majority_baseline * 1000.0).round() / 10.0,
        cv_acc: (cv_acc * 1000.0).round() / 10.0,
        cv_balanced_acc: (bal_acc * 1000.0).round() / 10.0,
        passed,
    }
}

fn extract_ymd_dates_from_text(text: &str) -> Vec<(String, i64)> {
    let mut out = Vec::new();
    for raw_tok in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '-') {
        let tok = raw_tok.trim_matches('-');
        if tok.len() == 10 {
            let b = tok.as_bytes();
            if b[4] == b'-'
                && b[7] == b'-'
                && b[0..4].iter().all(u8::is_ascii_digit)
                && b[5..7].iter().all(u8::is_ascii_digit)
                && b[8..10].iter().all(u8::is_ascii_digit)
            {
                if let Some(days) = parse_ymd_days(tok) {
                    out.push((tok.to_string(), days));
                }
            }
        }
    }
    out
}

fn extract_phrasing_ngrams(prompt: &str) -> Vec<String> {
    let prompt_part = prompt.split('\n').next().unwrap_or(prompt);
    let dates = extract_ymd_dates_from_text(prompt_part);

    let words: Vec<String> = prompt
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .filter(|w| !w.is_empty())
        .map(|w| {
            let lw = w.to_ascii_lowercase();
            if lw.len() >= 16 && lw.chars().filter(|c| *c == '-').count() >= 2 {
                "<uuid>".to_string()
            } else if lw.len() == 10 && lw.as_bytes()[4] == b'-' && lw.as_bytes()[7] == b'-' {
                "<date>".to_string()
            } else {
                lw
            }
        })
        .collect();
    let mut out = words.clone();
    for pair in words.windows(2) {
        out.push(format!("{}_{}", pair[0], pair[1]));
    }

    // Preserve structural date-window & endpoint features so window shortcuts CANNOT hide behind `<date>`!
    out.push(format!("__date_count_{}", dates.len()));
    if dates.len() >= 2 {
        let (we_s, we_d) = &dates[dates.len() - 1];
        let (_, ws_d) = &dates[dates.len() - 2];
        if *we_d >= *ws_d && (*we_d - *ws_d) <= 365 {
            let w = *we_d - *ws_d;
            if w <= 45 {
                out.push(format!("__win_width_{w}"));
            } else {
                out.push("__win_width_gt45".to_string());
            }
            if dates[..dates.len() - 1].iter().any(|(d, _)| d == we_s) {
                out.push("__win_end_eq_prior_date".to_string());
            }
            if dates.len() >= 3 {
                let gap = dates[0].1 - *we_d;
                let bucket = if gap <= 0 {
                    "le0"
                } else if gap <= 7 {
                    "1_7"
                } else if gap <= 20 {
                    "8_20"
                } else if gap <= 60 {
                    "21_60"
                } else {
                    "gt60"
                };
                out.push(format!("__win_end_gap_{bucket}"));
            }
        }
    }
    out
}

/// Verify that every note-decisive task (positive, `sources_agree`, `stopped_med_confirmation_twin`,
/// `false_premise_active_med_stop`, Family 6, and LVEF when `needs_note == true`) actually cites a
/// `DocumentReference/` in `gold.evidence` AND has its note-derived facts grounded in decoded note text!
fn verify_note_grounding(
    tasks: &[AuditTaskRow],
    data_dir: &Path,
) -> Result<(usize, usize, Vec<String>), String> {
    let load_opts = LoadOptions::default();
    let shard_groups = group_tasks_by_shard(tasks);

    let per_shard: Result<Vec<(usize, usize, Vec<String>)>, String> = shard_groups
        .par_iter()
        .map(|(shard_rel, idxs)| {
            let need_any = idxs.iter().any(|&ti| tasks[ti].needs_note);
            if !need_any {
                return Ok((0, 0, Vec::new()));
            }
            let shard_path = data_dir.join(shard_rel);
            let chart = load_chart(&shard_path, &load_opts)?;

            let mut checked = 0usize;
            let mut failures = 0usize;
            let mut samples: Vec<String> = Vec::new();

            for &ti in idxs {
                let row = &tasks[ti];
                if !row.needs_note {
                    continue;
                }
                let doc_refs: Vec<&String> = row
                    .spec
                    .gold
                    .evidence
                    .iter()
                    .chain(
                        if row.spec.negative && row.verdict_class == "not_in_chart" {
                            row.spec.gold.optional_evidence.as_slice()
                        } else {
                            &[]
                        }
                        .iter(),
                    )
                    .filter(|r| r.starts_with("DocumentReference/"))
                    .collect();
                if doc_refs.is_empty() {
                    checked += 1;
                    failures += 1;
                    if samples.len() < 5 {
                        samples.push(format!(
                            "{} ({}): needs_note=true without DocumentReference in gold.evidence",
                            row.spec.id, row.subtype
                        ));
                    }
                    continue;
                }
                if row.verdict_class == "out_of_scope" {
                    continue;
                }

                let mut combined_note = String::new();
                for dref in &doc_refs {
                    if let Some(res) = chart.get_by_ref(dref) {
                        let val = res.to_value();
                        if let Some(b64) =
                            val.pointer("/content/0/attachment/data").and_then(Value::as_str)
                        {
                            if let Ok(bytes) = B64.decode(b64) {
                                if let Ok(text) = String::from_utf8(bytes) {
                                    combined_note.push_str(&text);
                                    combined_note.push('\n');
                                }
                            }
                        }
                    }
                }
                let note_lower = combined_note.to_ascii_lowercase();
                let ans = &row.spec.gold.answer;

                let mut expected_needles: Vec<(&str, String)> = Vec::new();
                let mut expected_any_of: Vec<(&str, &[&str])> = Vec::new();

                // Standard positive note-derived string facts
                if !row.spec.negative {
                    for key in [
                        "code_status",
                        "followup_plan",
                        "occupation",
                        "reason",
                        "new_dose",
                        "report_conclusion",
                        "consult_assessment",
                        "outside_organization",
                        "pending_item",
                        "encounter_date",
                        "author",
                    ] {
                        if let Some(val) = ans.get(key).and_then(Value::as_str) {
                            if !val.trim().is_empty() {
                                expected_needles.push((key, val.to_string()));
                            }
                        }
                    }
                    if let Some(lvef) = ans.get("lvef_pct").and_then(Value::as_f64) {
                        expected_needles.push(("lvef_pct", format!("{}", lvef.round() as i64)));
                    }
                }

                // `source_conflict` reconciliation (`sources_disagree` AND `sources_agree`!)
                if ans.get("kind").and_then(Value::as_str) == Some("source_conflict") {
                    let verdict = ans.get("verdict").and_then(Value::as_str).unwrap_or("");
                    if verdict == "sources_agree" {
                        expected_any_of.push((
                            "sources_agree_confirmation",
                            &["continues", "active", "ongoing", "confirmed", "stable"],
                        ));
                    } else if let Some(rows) = ans.get("per_source").and_then(Value::as_array) {
                        for sr in rows {
                            if sr.get("source").and_then(Value::as_str) == Some("notes") {
                                if let Some(st) = sr.get("status").and_then(Value::as_str) {
                                    if st != "active" && !st.is_empty() {
                                        expected_needles.push(("notes.status", st.to_string()));
                                    }
                                }
                            }
                        }
                    }
                }

                // Family 3 stop confirmation & false-premise twins (including `negative == true`!)
                if row.subtype == "stopped_med_confirmation_twin" {
                    expected_any_of.push((
                        "discontinued_wording",
                        &["discontinued", "stopped", "off therapy", "ceased"],
                    ));
                } else if row.subtype == "false_premise_active_med_stop" {
                    expected_any_of.push((
                        "active_continuation_wording",
                        &["continues", "active", "confirmed", "ongoing", "remains"],
                    ));
                }

                if expected_needles.is_empty() && expected_any_of.is_empty() {
                    continue;
                }
                checked += 1;
                let mut missing = Vec::new();
                for (field, needle) in expected_needles {
                    if !note_lower.contains(&needle.to_ascii_lowercase()) {
                        missing.push(format!("{field}={needle:?}"));
                    }
                }
                for (field, options) in expected_any_of {
                    if !options.iter().any(|opt| note_lower.contains(opt)) {
                        missing.push(format!("{field} (none of {options:?})"));
                    }
                }
                if !missing.is_empty() {
                    failures += 1;
                    if samples.len() < 5 {
                        samples.push(format!(
                            "{} ({}): missing {} in {:?}",
                            row.spec.id,
                            row.subtype,
                            missing.join(", "),
                            doc_refs
                        ));
                    }
                }
            }
            Ok((checked, failures, samples))
        })
        .collect();

    let mut total_checked = 0usize;
    let mut total_failures = 0usize;
    let mut all_samples = Vec::new();
    for (c, f, s) in per_shard? {
        total_checked += c;
        total_failures += f;
        for msg in s {
            if all_samples.len() < 10 {
                all_samples.push(msg);
            }
        }
    }
    Ok((total_checked, total_failures, all_samples))
}

/// Run the full Pillar-5 Automated Gate (`audit-corpus`) and evaluate all pass criteria.
/// When `enforce_synthetic_census == true` (Realistic mode), enforces full Pass 3–7 census
/// bands + note grounding + recursive-header check in addition to universal gates.
/// Universal gates (enforced on BOTH `realistic` and `raw-baseline`!):
/// - `sanity_violations == 0`, `dangling_encounter_refs == 0`, `sdoh_family7_violations == 0`
/// - `f1_win_e_shortcut_gap_pct < 15.0`, `short_hex_id_violations == 0`, `singleton_twin_ids == 0`
/// - `needs_note_without_docref_evidence == 0`, `max_family_modal_answer_share <= 25.0`
/// - `no_hint_lint_violations == 0`
/// - `0/0/0` train/dev/heldout patient overlap
/// - `0` heldout family / subtype / template leaks into `train`
/// - `100.0%` cross-profile `V1Strict` replay across `hapi-stock`, `epic-like`, `oracle-like`
/// - Shortcut battery (`blind=0`, `B-01=0`, `hallucinated=0`, `unexposed=0`, `sweep_and_guess<5%`,
///   patient-grouped pooled + per-family NB probes at chance)
pub fn run_pillar5_audit(
    shards_dir: &Path,
    data_dir: &Path,
    task_files: &[PathBuf],
    enforce_synthetic_census: bool,
) -> Result<Pillar5AuditReport, String> {
    let tasks = load_audit_tasks(task_files)?;
    let mut census = compute_census(shards_dir, &tasks, true)?;
    if enforce_synthetic_census {
        let (checked, ng_fail, ng_samples) = verify_note_grounding(&tasks, data_dir)?;
        census.note_grounding_checked = checked;
        census.note_grounding_failures = ng_fail;
        census.note_grounding_sample_failures = ng_samples;
    }
    let replays = replay_across_profiles(&tasks, data_dir)?;
    let shortcuts = run_shortcut_battery(&tasks, data_dir, true)?;

    let mut failures = Vec::new();
    for r in &replays {
        if r.passed != r.total {
            failures.push(format!(
                "Cross-profile replay failed on {}: {}/{}",
                r.profile, r.passed, r.total
            ));
        }
    }
    if shortcuts.blind_pass > 0 {
        failures.push(format!("Shortcut leak: blind={}", shortcuts.blind_pass));
    }
    if shortcuts.cite_only_patient_pass > 0 {
        failures.push(format!(
            "Shortcut leak: cite_only_patient(B-01)={}",
            shortcuts.cite_only_patient_pass
        ));
    }
    if shortcuts.cite_hallucinated_pass > 0 {
        failures.push(format!(
            "Shortcut leak: cite_hallucinated={}",
            shortcuts.cite_hallucinated_pass
        ));
    }
    if shortcuts.unexposed_cite_pass > 0 {
        failures.push(format!(
            "Shortcut leak: unexposed_cite={}",
            shortcuts.unexposed_cite_pass
        ));
    }
    let sg_pct = pct(shortcuts.sweep_and_guess_pass, shortcuts.tasks_tested);
    if sg_pct >= 5.0 || shortcuts.sweep_and_guess_max_family_pct >= 5.0 {
        failures.push(format!(
            "Shortcut leak: sweep_and_guess overall={sg_pct:.2}% max_family={:.2}%",
            shortcuts.sweep_and_guess_max_family_pct
        ));
    }
    for vp in &shortcuts.verdict_predictability {
        if !vp.passed {
            failures.push(format!(
                "Text-only verdict probe '{}' leaked: bal_acc={:.1}% cv_acc={:.1}% (maj={:.1}%)",
                vp.name, vp.cv_balanced_acc, vp.cv_acc, vp.majority_baseline_acc
            ));
        }
    }

    // Universal Pillar-5 hygiene gates (BOTH realistic & raw-baseline!)
    if census.sanity_violations > 0 {
        failures.push(format!(
            "Sanity violations={} (must be 0)",
            census.sanity_violations
        ));
    }
    if census.dangling_encounter_refs > 0 {
        failures.push(format!(
            "Dangling Encounter/<id> references={} (must be 0)",
            census.dangling_encounter_refs
        ));
    }
    if census.sdoh_family7_violations > 0 {
        failures.push(format!(
            "SDOH / non-clinical Family 7 targets={} (must be 0; samples: {:?})",
            census.sdoh_family7_violations, census.sdoh_family7_sample_violations
        ));
    }
    if census.f1_win_e_shortcut_gap_pct >= 15.0 {
        failures.push(format!(
            "Family 1 win_e endpoint shortcut gap={:.1}% >= 15.0%",
            census.f1_win_e_shortcut_gap_pct
        ));
    }
    if census.short_hex_id_violations > 0 {
        failures.push(format!(
            "Short (<16-char) hex task IDs={} (must be 0)",
            census.short_hex_id_violations
        ));
    }
    if census.singleton_twin_ids > 0 {
        failures.push(format!(
            "Singleton twin_ids (multiplicity < 2 per split)={} (must be 0)",
            census.singleton_twin_ids
        ));
    }
    if census.needs_note_without_docref_evidence > 0 {
        failures.push(format!(
            "Tasks with needs_note=true lacking DocumentReference in gold.evidence={} (must be 0)",
            census.needs_note_without_docref_evidence
        ));
    }
    if census.max_family_modal_answer_share > 25.0 {
        failures.push(format!(
            "max_family_modal_answer_share={:.1}% > 25.0% cap",
            census.max_family_modal_answer_share
        ));
    }
    if census.no_hint_lint_violations > 0 {
        failures.push(format!(
            "No-Hint Lint violations={} (must be 0; samples: {:?})",
            census.no_hint_lint_violations, census.no_hint_lint_sample_violations
        ));
    }
    if census.split_patient_overlap_train_dev > 0
        || census.split_patient_overlap_train_heldout > 0
        || census.split_patient_overlap_dev_heldout > 0
    {
        failures.push(format!(
            "Split patient overlap detected: train∩dev={}, train∩heldout={}, dev∩heldout={}",
            census.split_patient_overlap_train_dev,
            census.split_patient_overlap_train_heldout,
            census.split_patient_overlap_dev_heldout
        ));
    }
    if census.heldout_family_in_train > 0 {
        failures.push(format!(
            "Whole heldout family '{}' leaked {} rows into train!",
            HELDOUT_WHOLE_FAMILY, census.heldout_family_in_train
        ));
    }
    if census.heldout_subtype_in_train > 0 {
        failures.push(format!(
            "Heldout subtypes leaked {} rows into train!",
            census.heldout_subtype_in_train
        ));
    }
    if census.heldout_template_in_train > 0 {
        failures.push(format!(
            "Heldout question templates leaked {} times into train!",
            census.heldout_template_in_train
        ));
    }

    if enforce_synthetic_census {
        if census.patients >= 30 && census.p90_to_median_ratio < 1.5 {
            failures.push(format!(
                "p90_to_median_ratio={:.2} < 1.50 (insufficient heavy-tail chart size spread)",
                census.p90_to_median_ratio
            ));
        }
        if census.mean_note_words < 80.0 {
            failures.push(format!(
                "mean_note_words={:.1} < 80.0 floor",
                census.mean_note_words
            ));
        }
        if !(78.0..=88.0).contains(&census.pct_reference_range) {
            failures.push(format!(
                "pct_reference_range={:.1}% outside 80-85% target band",
                census.pct_reference_range
            ));
        }
        if !(8.0..=15.0).contains(&census.pct_string_labs) {
            failures.push(format!(
                "pct_string_labs={:.1}% outside 10-12% target band",
                census.pct_string_labs
            ));
        }
        if !(8.0..=22.0).contains(&census.pct_local_site_codes) {
            failures.push(format!(
                "pct_local_site_codes={:.1}% outside 10-20% target band",
                census.pct_local_site_codes
            ));
        }
        if census.pct_note_decisive < 35.0 {
            failures.push(format!(
                "pct_note_decisive={:.1}% < 35% floor",
                census.pct_note_decisive
            ));
        }
        if census.pct_negatives < 15.0 {
            failures.push(format!(
                "pct_negatives={:.1}% < 15% floor",
                census.pct_negatives
            ));
        }
        if census.distinct_note_loincs < 10 {
            failures.push(format!(
                "Only {}/10 US Core clinical note LOINCs represented",
                census.distinct_note_loincs
            ));
        }
        if census.recursive_header_notes > 0 {
            failures.push(format!(
                "Recursive copy-forward header corruption in {} notes (must be 0)",
                census.recursive_header_notes
            ));
        }
        if census.note_grounding_failures > 0 {
            failures.push(format!(
                "Note-grounding failures={}/{} (samples: {:?})",
                census.note_grounding_failures,
                census.note_grounding_checked,
                census.note_grounding_sample_failures
            ));
        }
    }

    let overall_pass = failures.is_empty();
    Ok(Pillar5AuditReport {
        census,
        replays,
        shortcuts,
        overall_pass,
        gate_failures: failures,
    })
}

fn percentile(sorted: &[usize], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len().saturating_sub(1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)] as f64
}

fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (1000.0 * (num as f64) / (den as f64)).round() / 10.0
    }
}

pub fn canonical_json_string(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let inner: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap_or_default(),
                        canonical_json_string(&map[k])
                    )
                })
                .collect();
            format!("{{{}}}", inner.join(","))
        }
        Value::Array(arr) => {
            let inner: Vec<String> = arr.iter().map(canonical_json_string).collect();
            format!("[{}]", inner.join(","))
        }
        _ => serde_json::to_string(v).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_short_hex_task_id_gate() {
        assert!(has_short_hex_task_id("syn-lab-0123456789ab"));
        assert!(has_short_hex_task_id("raw-med-0123456789ab"));
        assert!(has_short_hex_task_id("mimic-v03-nic-0123456789ab"));
        assert!(!has_short_hex_task_id("syn-lab-0123456789abcdef"));
        assert!(!has_short_hex_task_id("raw-med-fedcba9876543210"));
        assert!(!has_short_hex_task_id("mimic-v03-note-0011223344556677"));
        // Legacy v0.2 IDs are not prefixed with syn-/raw-/mimic-v03-
        assert!(!has_short_hex_task_id("mimic-v02-icu-001"));
    }

    #[test]
    fn regression_nb_probe_catches_win_e_endpoint_shortcut_and_passes_interior_windows() {
        // 1. Leaky dataset: negatives pin `win_e == latest_chart_date` (2026-09-01), positives do not!
        let mut leaky_owned: Vec<(String, String, bool)> = Vec::new();
        for i in 0..60 {
            let pid = format!("pat-leak-{i:03}");
            let pos_txt = format!(
                "As of 2026-09-15, latest chart activity 2026-09-01: check Vitamin B12 between 2026-07-01 and 2026-07-29.\ncontract"
            );
            let neg_txt = format!(
                "As of 2026-09-15, latest chart activity 2026-09-01: check Vitamin B12 between 2026-08-04 and 2026-09-01.\ncontract"
            );
            leaky_owned.push((pid.clone(), pos_txt, false));
            leaky_owned.push((format!("pat-leak-neg-{i:03}"), neg_txt, true));
        }
        let leaky_samples: Vec<(&str, &str, bool)> = leaky_owned
            .iter()
            .map(|(p, t, y)| (p.as_str(), t.as_str(), *y))
            .collect();
        let leaky_res = eval_binary_text_probe("leaky_win_e", &leaky_samples);
        assert!(
            !leaky_res.passed,
            "NB probe MUST reject win_e == latest_chart_date shortcut! Got: {leaky_res:?}"
        );

        // 2. Clean dataset: both positive and negative use identical interior offset distributions!
        let mut clean_owned: Vec<(String, String, bool)> = Vec::new();
        for i in 0..60 {
            let pos_txt = "As of 2026-09-15, latest chart activity 2026-09-01: check Vitamin B12 between 2026-07-01 and 2026-07-29.\ncontract".to_string();
            let neg_txt = "As of 2026-09-15, latest chart activity 2026-09-01: check Vitamin B12 between 2026-07-05 and 2026-08-02.\ncontract".to_string();
            clean_owned.push((format!("pat-clean-pos-{i:03}"), pos_txt, false));
            clean_owned.push((format!("pat-clean-neg-{i:03}"), neg_txt, true));
        }
        let clean_samples: Vec<(&str, &str, bool)> = clean_owned
            .iter()
            .map(|(p, t, y)| (p.as_str(), t.as_str(), *y))
            .collect();
        let clean_res = eval_binary_text_probe("clean_win_e", &clean_samples);
        assert!(
            clean_res.passed,
            "NB probe should pass balanced interior windows! Got: {clean_res:?}"
        );
    }
}
