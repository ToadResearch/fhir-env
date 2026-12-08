use crate::audit::{
    canonical_json_string, exec_reference_step, has_short_hex_task_id, is_boolean_answer,
    load_audit_tasks, replay_across_profiles, run_shortcut_battery, ProfileReplaySummary,
    ShortcutBatteryReport,
};
use crate::fnv1a_64;
use crate::io::write_jsonl;
use crate::passes::{format_ymd, parse_ymd_days, primary_code};
use crate::prompts::check_prompt_no_hint_lint;
use ahash::{AHashMap, AHashSet};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use fhir_core::{load_chart, ChartIndex, LoadOptions, ResourceType, TemporalClipPolicy};
use fhir_env_runtime::{Episode, EpisodeConfig};
use fhir_grader::answer_spec::{matches_spec, norm, MatchOptions};
use fhir_grader::{RewardMode, ScoringMode, TaskSpec};
use fhir_server::ServerProfileKind;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::{Arc, OnceLock};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MimicV03Report {
    pub out_dir: String,
    pub dev_tasks: usize,
    pub heldout_tasks: usize,
    pub dev_retained_v02: usize,
    pub heldout_retained_v02: usize,
    pub dev_modal_dropped: usize,
    pub heldout_modal_dropped: usize,
    pub dev_note_decisive: usize,
    pub heldout_note_decisive: usize,
    pub dev_negatives: usize,
    pub heldout_negatives: usize,
    pub dev_pct_note_decisive: f64,
    pub heldout_pct_note_decisive: f64,
    pub dev_pct_negatives: f64,
    pub heldout_pct_negatives: f64,
    pub dev_no_hint_lint_violations: usize,
    pub heldout_no_hint_lint_violations: usize,
    pub dev_pos_fam_with_neg_contract: usize,
    pub heldout_pos_fam_with_neg_contract: usize,
    pub dev_short_hex_id_violations: usize,
    pub heldout_short_hex_id_violations: usize,
    pub dev_singleton_twin_ids: usize,
    pub heldout_singleton_twin_ids: usize,
    pub dev_direct_id_fallback_v02: usize,
    pub heldout_direct_id_fallback_v02: usize,
    pub icu_central_line_days_dev_modal_pct: f64,
    pub icu_central_line_days_heldout_modal_pct: f64,
    pub max_modal_share_all_families_pct: f64,
    pub dev_replays: Vec<ProfileReplaySummary>,
    pub heldout_replays: Vec<ProfileReplaySummary>,
    pub dev_shortcuts: ShortcutBatteryReport,
    pub heldout_shortcuts: ShortcutBatteryReport,
    pub overall_pass: bool,
    pub gate_failures: Vec<String>,
}

/// Balanced MIMIC lab analytes present in ~22%–64% of BOTH `dev` and `heldout` shards so every
/// analyte supports exact 1:1 positive/negative matching (zero entity-prior shortcut!).
const MIMIC_BALANCED_LAB_POOL: &[(&str, &str)] = &[
    ("50954", "Lactate Dehydrogenase (LDH)"),
    ("51003", "Troponin T"),
    ("50956", "Lipase"),
    ("50852", "Hemoglobin A1c"),
    ("50993", "Thyroid Stimulating Hormone (TSH)"),
    ("50924", "Ferritin"),
    ("50963", "NT-proBNP"),
];

const MIMIC_WINDOW_LAB_POOL: &[(&str, &str)] = &[
    ("50912", "Creatinine"),
    ("50971", "Potassium"),
    ("51222", "Hemoglobin"),
    ("50983", "Sodium"),
    ("51265", "Platelet Count"),
    ("50813", "Lactate"),
];

/// Note types that are genuinely present in a substantial subset AND absent in a substantial subset
/// of BOTH `dev` and `heldout` shards, enabling exact 1:1 matched positive/negative twins!
const MIMIC_BALANCED_NOTE_TYPE_POOL: &[(&str, &str)] = &[
    ("18748-4", "Radiology report"),
    ("11488-4", "Consult note"),
];

const MIMIC_LAB_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"found\"|\"not_in_chart\", \"value\": number|null, \"unit\": string|null, \"date\": \"YYYY-MM-DD\"|null}, \"evidence\": [\"Type/id\", ...]}.";
const MIMIC_WINDOW_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"found\"|\"not_in_window\"|\"not_in_chart\", \"value\": number|null, \"unit\": string|null, \"date\": \"YYYY-MM-DD\"|null}, \"evidence\": [\"Type/id\", ...]}.";
const MIMIC_FALSE_PREMISE_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"confirmed\"|\"false_premise\", \"documented_finding\": string}, \"evidence\": [\"Type/id\", ...]}.";
const MIMIC_NOTE_TYPE_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"found\"|\"not_in_chart\", \"latest_date\": \"YYYY-MM-DD\"|null}, \"evidence\": [\"Type/id\", ...]}.";

/// Scrub ALL FHIR resource names, `Patient/<id>` & `<Type>/<id>` references, LOINC/RxNorm/SNOMED/
/// ICD-10/CVX/FHIR/item-code hints, raw LOINC codes, FHIR query syntax, camelCase FHIR field names,
/// and snake_case schema enum tokens from MIMIC prompts while preserving natural clinical meaning.
pub fn scrub_mimic_prompt(prompt: &str) -> String {
    static OBS_SURGERY_RE: OnceLock<Regex> = OnceLock::new();
    static OBS_STAY_RE: OnceLock<Regex> = OnceLock::new();
    static CHART_OF_PAT_RE: OnceLock<Regex> = OnceLock::new();
    static PAT_SLASH_RE: OnceLock<Regex> = OnceLock::new();
    static OTHER_SLASH_RE: OnceLock<Regex> = OnceLock::new();
    static PAREN_CODE_RE: OnceLock<Regex> = OnceLock::new();
    static ITEM_CODE_RE: OnceLock<Regex> = OnceLock::new();
    static RAW_LOINC_RE: OnceLock<Regex> = OnceLock::new();
    static CODE_SYS_RE: OnceLock<Regex> = OnceLock::new();
    static RES_NAME_RE: OnceLock<Regex> = OnceLock::new();
    static FIELD_RE: OnceLock<Regex> = OnceLock::new();
    static ENUM_RE: OnceLock<Regex> = OnceLock::new();
    static QUERY_RE: OnceLock<Regex> = OnceLock::new();
    static WS_RE: OnceLock<Regex> = OnceLock::new();
    static PUNCT_SP_RE: OnceLock<Regex> = OnceLock::new();

    let obs_surgery_re =
        OBS_SURGERY_RE.get_or_init(|| Regex::new(r"(?i)\bobservation/same-day surgery\b").unwrap());
    let obs_stay_re =
        OBS_STAY_RE.get_or_init(|| Regex::new(r"(?i)\bobservation\s+stay\b").unwrap());
    let chart_of_pat_re = CHART_OF_PAT_RE
        .get_or_init(|| Regex::new(r"(?i)\b(?:the\s+)?chart\s+of\s+Patient/([A-Za-z0-9._-]+)").unwrap());
    let pat_slash_re =
        PAT_SLASH_RE.get_or_init(|| Regex::new(r"(?i)\bPatient/([A-Za-z0-9._-]+)").unwrap());
    let other_slash_re = OTHER_SLASH_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(Observation|MedicationRequest|DocumentReference|Condition|AllergyIntolerance|DiagnosticReport|Encounter|Procedure|Provenance|ServiceRequest|Immunization|Binary|Organization|Practitioner|CarePlan|CareTeam)/([A-Za-z0-9._-]+)",
        )
        .unwrap()
    });
    let paren_code_re = PAREN_CODE_RE.get_or_init(|| {
        Regex::new(r"(?i)\s*\(\s*(?:LOINC|RxNorm|SNOMED|ICD-?10|CVX|item\s+code)\s*[A-Za-z0-9.-]*\s*\)")
            .unwrap()
    });
    let item_code_re =
        ITEM_CODE_RE.get_or_init(|| Regex::new(r"(?i)\bitem\s+code\s+\d+\b").unwrap());
    let raw_loinc_re = RAW_LOINC_RE
        .get_or_init(|| Regex::new(r"(?P<pre>^|[^A-Za-z0-9-])\d{3,5}-\d(?P<post>$|[^A-Za-z0-9-])").unwrap());
    let code_sys_re = CODE_SYS_RE
        .get_or_init(|| Regex::new(r"(?i)\b(loinc|rxnorm|snomed|icd-?10|cvx|fhir)\b").unwrap());
    let res_name_re = RES_NAME_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(Observation|MedicationRequest|DocumentReference|Condition|AllergyIntolerance|DiagnosticReport|Encounter|Procedure|Provenance|ServiceRequest|Immunization|Binary|CarePlan|CareTeam|MedicationStatement|MedicationAdministration|PractitionerRole)\b",
        )
        .unwrap()
    });
    let field_re = FIELD_RE.get_or_init(|| {
        Regex::new(
            r"\b(effectiveDateTime|effectivePeriod|valueQuantity|valueString|clinicalStatus|verificationStatus|medicationCodeableConcept|authoredOn|dosageInstruction|priorPrescription|statusReason|context\.period|referenceRange|vaccineCode|occurrenceDateTime|onsetDateTime|recordedDate|resourceType|docStatus|reportedBoolean|birthDate|performedPeriod|performedDateTime)\b",
        )
        .unwrap()
    });
    let enum_re = ENUM_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(false_premise|insufficient_to_determine|not_in_chart|not_in_window|out_of_scope|sources_disagree|sources_agree|entered[- ]in[- ]error)\b",
        )
        .unwrap()
    });
    let query_re = QUERY_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(\?(patient|subject|code|category|date|identifier|_count)=[^\s,.)]*|&(code|category|date|_count|_sort)=[^\s,.)]*|\bdate=(ge|le|gt|lt|eq)[^\s,.)]*|\b(fhir_get|read_artifact|jq_filter|submit_answer)\b)",
        )
        .unwrap()
    });
    let ws_re = WS_RE.get_or_init(|| Regex::new(r"[ \t]{2,}").unwrap());
    let punct_sp_re = PUNCT_SP_RE.get_or_init(|| Regex::new(r"\s+([,.;:?)])").unwrap());

    let s = obs_surgery_re.replace_all(prompt, "short-stay / same-day surgery");
    let s = obs_stay_re.replace_all(&s, "short-stay monitoring");
    let s = chart_of_pat_re.replace_all(&s, "chart ID $1");
    let s = pat_slash_re.replace_all(&s, "chart ID $1");
    let s = other_slash_re.replace_all(&s, "record $2");
    let s = paren_code_re.replace_all(&s, "");
    let s = item_code_re.replace_all(&s, "");
    let s = raw_loinc_re.replace_all(&s, "${pre}${post}");
    let s = code_sys_re.replace_all(&s, |caps: &regex::Captures| {
        match caps[0].to_ascii_lowercase().as_str() {
            "fhir" => "EHR",
            "icd-10" | "icd10" => "diagnosis code",
            _ => "coded",
        }
    });
    let s = res_name_re.replace_all(&s, |caps: &regex::Captures| {
        match caps[0].to_ascii_lowercase().as_str() {
            "observation" => "clinical finding",
            "medicationrequest" => "medication order",
            "medicationadministration" => "medication administration",
            "medicationstatement" => "medication record",
            "documentreference" => "clinical note",
            "condition" => "diagnosis",
            "allergyintolerance" => "allergy",
            "diagnosticreport" => "diagnostic report",
            "encounter" => "visit",
            "procedure" => "intervention",
            "provenance" => "source record",
            "servicerequest" => "clinical order",
            "immunization" => "vaccination",
            "binary" => "yes-or-no",
            "careplan" => "care plan",
            "careteam" => "care team",
            "practitionerrole" => "clinician role",
            _ => "record",
        }
    });
    let s = field_re.replace_all(&s, |caps: &regex::Captures| match &caps[0] {
        "effectiveDateTime" | "effectivePeriod" | "occurrenceDateTime" | "performedDateTime" => {
            "recorded time"
        }
        "performedPeriod" | "context.period" => "service period",
        "valueQuantity" | "valueString" => "reported value",
        "clinicalStatus" | "verificationStatus" | "docStatus" => "status",
        "medicationCodeableConcept" => "medication name",
        "authoredOn" => "order date",
        "dosageInstruction" => "dosing instructions",
        "priorPrescription" => "prior prescription",
        "statusReason" => "status reason",
        "referenceRange" => "reference range",
        "vaccineCode" => "vaccine",
        "onsetDateTime" => "onset date",
        "recordedDate" => "recorded date",
        "birthDate" => "date of birth",
        _ => "chart field",
    });
    let s = enum_re.replace_all(&s, |caps: &regex::Captures| {
        match caps[0].to_ascii_lowercase().as_str() {
            "false_premise" => "inaccurate",
            "insufficient_to_determine" => "not documented",
            "not_in_chart" => "not in the chart",
            "not_in_window" => "outside the window",
            "out_of_scope" => "out of scope",
            "sources_disagree" => "conflicting across sources",
            "sources_agree" => "consistent across sources",
            _ => "retracted",
        }
    });
    let s = query_re.replace_all(&s, "");

    // Clean per-line whitespace while preserving intentional newlines
    let lines: Vec<String> = s
        .lines()
        .map(|line| {
            let collapsed = ws_re.replace_all(line.trim(), " ");
            let cleaned = punct_sp_re.replace_all(&collapsed, "$1");
            cleaned.replace("( ", "(").replace("()", "").trim().to_string()
        })
        .collect();
    lines.join("\n").trim().to_string()
}

struct SplitMetrics {
    total_tasks: usize,
    retained_v02: usize,
    modal_dropped: usize,
    note_decisive: usize,
    negatives: usize,
    no_hint_lint_violations: usize,
    pos_fam_with_neg_contract: usize,
    short_hex_id_violations: usize,
    singleton_twin_ids: usize,
    direct_id_fallback_v02: usize,
    icu_modal_pct: f64,
    max_modal_pct: f64,
}

/// Build the additive **MIMIC-Demo v0.3 Eval-Only Suite** strictly read-only from
/// `mimic-demo-v0.2` + `mimic-notes/answer-keys` (NEVER mixed into train!).
pub fn build_mimic_v03(
    v02_dir: &Path,
    notes_dir: &Path,
    out_dir: &Path,
) -> Result<MimicV03Report, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;

    let answer_keys_dir = if notes_dir.join("answer-keys").is_dir() {
        notes_dir.join("answer-keys")
    } else {
        notes_dir.to_path_buf()
    };

    let mut split_stats: BTreeMap<String, SplitMetrics> = BTreeMap::new();

    for split in ["dev", "heldout"] {
        let src_shards = v02_dir.join(split).join("shards");
        let dst_shards = out_dir.join(split).join("shards");
        fs::create_dir_all(&dst_shards)
            .map_err(|e| format!("mkdir {}: {e}", dst_shards.display()))?;

        // Symlink read-only shards (zero extra disk copy!)
        let mut patient_ids: Vec<String> = Vec::new();
        for entry in fs::read_dir(&src_shards)
            .map_err(|e| format!("readdir {}: {e}", src_shards.display()))?
        {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().and_then(|e| e.to_str()) != Some("ndjson") {
                continue;
            }
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            if let Some(pid) = fname.strip_suffix(".ndjson") {
                patient_ids.push(pid.to_string());
            }
            let dst = dst_shards.join(&fname);
            if !dst.exists() {
                #[cfg(unix)]
                {
                    std::os::unix::fs::symlink(&p, &dst).map_err(|e| {
                        format!("symlink {} -> {}: {e}", p.display(), dst.display())
                    })?;
                }
                #[cfg(not(unix))]
                {
                    fs::copy(&p, &dst).map_err(|e| e.to_string())?;
                }
            }
        }
        patient_ids.sort();

        // Load all shards for this split into memory once
        let load_opts = LoadOptions::default();
        let mut charts: AHashMap<String, Arc<ChartIndex>> = AHashMap::new();
        for pid in &patient_ids {
            let sp = src_shards.join(format!("{pid}.ndjson"));
            let c = load_chart(&sp, &load_opts)?;
            charts.insert(pid.clone(), Arc::new(c));
        }

        // 1. Load v0.2 tasks & enforce <=25% modal cap across ALL non-negative families!
        let src_tasks_path = v02_dir.join(split).join("tasks.jsonl");
        let raw_v02 = read_jsonl_values(&src_tasks_path)?;
        let (balanced_v02, mut modal_dropped) = enforce_modal_cap_25pct(raw_v02, split);

        // 2. Upgrade retained v0.2 tasks: scrub prompts (0 No-Hint Lint leaks), set `needs_note`
        //    accurately, and prefer clinical search queries over direct `_id=` lookups across all 3 profiles!
        let mut final_tasks: Vec<Value> = Vec::new();
        let mut retained_count = 0usize;
        let mut direct_id_fallback_v02 = 0usize;
        for mut row in balanced_v02 {
            let pid = row
                .get("patient_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let Some(chart) = charts.get(&pid) else {
                continue;
            };
            let used_direct_id = upgrade_v02_task_for_v03(&mut row, chart)?;
            if used_direct_id {
                direct_id_fallback_v02 += 1;
            }
            final_tasks.push(row);
            retained_count += 1;
        }

        // Precompute per-patient metadata & decoded notes
        #[derive(Clone)]
        struct FpNoteFact {
            pat_idx: usize,
            doc_ref: String,
            doc_date: String,
            category: String,
            answer_str: String,
            decoded_note: String,
        }
        struct PatCtx {
            pid: String,
            gender: String,
            shard_rel: String,
            latest_days: i64,
            as_of: String,
            latest_enc_ref: String,
            latest_enc_date: String,
            present_obs_codes: AHashSet<String>,
        }
        let mut pat_ctxs: Vec<PatCtx> = Vec::new();
        let mut raw_note_tasks: Vec<Value> = Vec::new();
        let mut all_fp_facts: Vec<FpNoteFact> = Vec::new();

        for pid in &patient_ids {
            let Some(chart) = charts.get(pid) else {
                continue;
            };
            let shard_rel = format!("{split}/shards/{pid}.ndjson");
            let doc_map = decode_shard_docrefs(chart);
            let latest_days = find_chart_latest_days(chart).unwrap_or(76_000);
            let as_of = format_ymd(latest_days + 10);
            let Some((latest_enc_ref, latest_enc_date)) = find_chart_latest_encounter(chart) else {
                continue;
            };
            let gender = chart
                .by_type
                .get(&ResourceType::Patient)
                .and_then(|v| v.first())
                .and_then(|&idx| {
                    chart
                        .get(idx)
                        .to_value()
                        .get("gender")
                        .and_then(Value::as_str)
                        .map(|s| s.to_ascii_lowercase())
                })
                .unwrap_or_default();

            let present_obs_codes: AHashSet<String> = chart
                .by_type
                .get(&ResourceType::Observation)
                .into_iter()
                .flatten()
                .filter_map(|&idx| {
                    let r = chart.get(idx);
                    if r.status.as_deref() == Some("entered-in-error") {
                        return None;
                    }
                    let v = r.to_value();
                    primary_code(&v)
                })
                .collect();

            let cur_pat_idx = pat_ctxs.len();

            // (A) Verified Note-Decisive Eval Tasks from `answer-keys/<pid>.jsonl`
            let ak_path = answer_keys_dir.join(format!("{pid}.jsonl"));
            let mut pat_note_tasks: Vec<Value> = Vec::new();

            if ak_path.exists() {
                if let Ok(mut keys) = read_jsonl_values(&ak_path) {
                    // Deterministically diversify selection across all 10 clinical note categories
                    keys.sort_by_key(|k| {
                        let cat = k.get("category").and_then(Value::as_str).unwrap_or("");
                        let q = k.get("question").and_then(Value::as_str).unwrap_or("");
                        fnv1a_64(format!("v03-key-order:{split}:{pid}:{cat}:{q}").as_bytes())
                    });
                    let mut seen_cats: AHashSet<String> = AHashSet::new();
                    let mut seen_fp_cats: AHashSet<String> = AHashSet::new();
                    for krow in keys {
                        if krow.get("accepts_gold").and_then(Value::as_bool) != Some(true)
                            || krow.get("rejects_wrong").and_then(Value::as_bool) != Some(true)
                        {
                            continue;
                        }
                        let doc_ref = krow.get("document").and_then(Value::as_str).unwrap_or("");
                        let quote = krow.get("quote").and_then(Value::as_str).unwrap_or("");
                        let question = krow.get("question").and_then(Value::as_str).unwrap_or("");
                        let answer_str = krow.get("answer").and_then(Value::as_str).unwrap_or("");
                        let category = krow
                            .get("category")
                            .and_then(Value::as_str)
                            .unwrap_or("note_fact");
                        let note_type = krow
                            .get("note_type")
                            .and_then(Value::as_str)
                            .unwrap_or("clinical note")
                            .replace('_', " ");

                        let Some((decoded_text, doc_date)) = doc_map.get(doc_ref) else {
                            continue;
                        };
                        if !verify_quote_in_note(quote, decoded_text) {
                            continue;
                        }

                        // Collect self-contained real note findings for exact 1:1 cross-patient claim swapping!
                        let ans_trim = answer_str.trim();
                        let ans_low = ans_trim.to_ascii_lowercase();
                        let is_self_contained = ans_trim.len() >= 12
                            && ans_trim.len() <= 120
                            && !ans_low.starts_with("yes")
                            && !ans_low.starts_with("no,")
                            && !ans_low.starts_with("no ")
                            && ans_low != "no"
                            && ans_low != "none"
                            && ans_low != "not yet"
                            && !ans_low.starts_with("not ");
                        if is_self_contained && seen_fp_cats.insert(category.to_string()) {
                            all_fp_facts.push(FpNoteFact {
                                pat_idx: cur_pat_idx,
                                doc_ref: doc_ref.to_string(),
                                doc_date: doc_date.clone(),
                                category: category.to_string(),
                                answer_str: ans_trim.to_string(),
                                decoded_note: decoded_text.clone(),
                            });
                        }

                        // Cap at 2 diverse categories per patient (~100 base note tasks + ~95 fp/confirmed note twins -> ~195 note-decisive/split!)
                        if pat_note_tasks.len() >= 2 {
                            continue;
                        }
                        if seen_cats.contains(category) && !pat_note_tasks.is_empty() {
                            continue;
                        }

                        let Some((gold_ans, answer_spec, contract)) =
                            compile_verified_note_answer_spec(&krow, &as_of)
                        else {
                            continue;
                        };

                        let doc_id = doc_ref.strip_prefix("DocumentReference/").unwrap_or("");
                        let tid_hash = fnv1a_64(
                            format!("v03-note:{split}:{pid}:{doc_ref}:{question}").as_bytes(),
                        );
                        let fam_name = format!("mimic_note_{category}");
                        let prompt = scrub_mimic_prompt(&format!(
                            "{question}\nContext: chart ID {pid} is open; today is {as_of}. Review clinical notes ({note_type}, around {doc_date})."
                        ));
                        if !check_prompt_no_hint_lint(&prompt).is_empty() {
                            continue;
                        }

                        let candidate = json!({
                            "id": format!("mimic-v03-note-{tid_hash:016x}"),
                            "family": fam_name,
                            "subtype": note_type,
                            "track": "natural-mimic-demo",
                            "suite_version": "mimic-demo-v0.3",
                            "release": "mimic-demo-v0.3",
                            "eval_only": true,
                            "split": split,
                            "patient_id": pid,
                            "shard": shard_rel,
                            "snapshot_date": as_of,
                            "as_of": as_of,
                            "prompt": prompt,
                            "answer_contract": contract,
                            "negative": false,
                            "needs_note": true,
                            "mess_dependent": false,
                            "verdict_class": "answerable",
                            "omit": [],
                            "reference_calls": 3,
                            "gold": {
                                "answer": gold_ans,
                                "evidence": [doc_ref],
                                "evidence_fields": {doc_ref: ["content"]}
                            },
                            "answer_spec": answer_spec,
                            "reference_steps": [
                                {"method": "GET", "path": format!("DocumentReference?patient={pid}&category=clinical-note&_count=100")},
                                {"method": "GET", "path": doc_ref},
                                {"method": "GET", "path": format!("Binary/{doc_id}-b0")}
                            ],
                            "difficulty": {"needs_note": true, "evidence_types": ["DocumentReference"]},
                            "derived_from": "mimic-demo-v0.2+mimic-notes"
                        });
                        if task_replays_all_three_profiles(&candidate, chart) {
                            seen_cats.insert(category.to_string());
                            pat_note_tasks.push(candidate);
                        }
                    }
                }
            }
            raw_note_tasks.extend(pat_note_tasks);

            pat_ctxs.push(PatCtx {
                pid: pid.clone(),
                gender,
                shard_rel,
                latest_days,
                as_of,
                latest_enc_ref,
                latest_enc_date,
                present_obs_codes,
            });
        }

        // Enforce <=25% modal cap on note families too (leaves boolean answers untouched)
        let (balanced_notes, note_modal_dropped) = enforce_modal_cap_25pct(raw_note_tasks, split);
        modal_dropped += note_modal_dropped;
        final_tasks.extend(balanced_notes);

        // =====================================================================
        // (B) Exact 1:1 Matched Positive & Negative Twins for ALL 4 Honest-Negative Families!
        //     - Identical prompt template & JSON answer_contract per family (`pos_fam_with_neg_contract == 4/4`)
        //     - Exact 50/50 per-entity positive/negative balance (zero NB entity-prior shortcut!)
        //     - Paired `twin_id`s with strict multiplicity 2 (0 singletons!)
        // =====================================================================

        // --- Twin Family 1: `mimic_honest_negative_lab` (`found` vs `not_in_chart`) ---
        {
            let mut per_pat_pos: AHashMap<String, usize> = AHashMap::new();
            let mut per_pat_neg: AHashMap<String, usize> = AHashMap::new();
            for &(code, name) in MIMIC_BALANCED_LAB_POOL {
                let mut pos_cands: Vec<(u64, Value, String)> = Vec::new();
                let mut neg_cands: Vec<(u64, Value, String)> = Vec::new();

                for ctx in &pat_ctxs {
                    let Some(chart) = charts.get(&ctx.pid) else {
                        continue;
                    };
                    let sort_h =
                        fnv1a_64(format!("v03-lab-order:{split}:{code}:{}", ctx.pid).as_bytes());
                    let prompt = scrub_mimic_prompt(&format!(
                        "As of {} (chart ID {}, most recent visit {}), check for any {name} laboratory results and report the verdict, latest value, unit, and date.",
                        ctx.as_of, ctx.pid, ctx.latest_enc_date
                    ));
                    if !check_prompt_no_hint_lint(&prompt).is_empty() {
                        continue;
                    }

                    if !ctx.present_obs_codes.contains(code) {
                        if per_pat_neg.get(&ctx.pid).copied().unwrap_or(0) >= 2 {
                            continue;
                        }
                        let h =
                            fnv1a_64(format!("v03-nic-lab:{split}:{}:{code}", ctx.pid).as_bytes());
                        let neg_task = json!({
                            "id": format!("mimic-v03-nic-{h:016x}"),
                            "family": "mimic_honest_negative_lab",
                            "subtype": "not_in_chart",
                            "track": "natural-mimic-demo",
                            "suite_version": "mimic-demo-v0.3",
                            "release": "mimic-demo-v0.3",
                            "eval_only": true,
                            "split": split,
                            "patient_id": ctx.pid,
                            "shard": ctx.shard_rel,
                            "snapshot_date": ctx.as_of,
                            "as_of": ctx.as_of,
                            "prompt": prompt,
                            "answer_contract": MIMIC_LAB_CONTRACT,
                            "negative": true,
                            "needs_note": false,
                            "mess_dependent": true,
                            "verdict_class": "not_in_chart",
                            "omit": [],
                            "reference_calls": 1,
                            "gold": {
                                "answer": {"verdict": "not_in_chart", "value": null, "unit": null, "date": null},
                                "evidence": [],
                                "evidence_fields": {},
                                "optional_evidence": [&ctx.latest_enc_ref]
                            },
                            "answer_spec": {
                                "rule": "object",
                                "fields": {
                                    "verdict": {"rule": "enum", "accept": ["not_in_chart"]},
                                    "value": {"rule": "absent"},
                                    "unit": {"rule": "absent"},
                                    "date": {"rule": "absent"}
                                }
                            },
                            "absence_scope": {
                                "resourceType": "Observation",
                                "patient": ctx.pid,
                                "code": code
                            },
                            "reference_steps": [
                                {"method": "GET", "path": format!("Observation?patient={}&code={code}&_count=50", ctx.pid)}
                            ],
                            "difficulty": {"needs_note": false, "evidence_types": ["Encounter", "Observation"]},
                            "derived_from": "mimic-demo-v0.2"
                        });
                        if task_replays_all_three_profiles(&neg_task, chart) {
                            neg_cands.push((sort_h, neg_task, ctx.pid.clone()));
                        }
                    } else if let Some((obs_ref, val, unit, obs_ymd)) =
                        find_latest_unambiguous_obs(chart, code, None)
                    {
                        if per_pat_pos.get(&ctx.pid).copied().unwrap_or(0) >= 2 {
                            continue;
                        }
                        let h =
                            fnv1a_64(format!("v03-pos-lab:{split}:{}:{code}", ctx.pid).as_bytes());
                        let pos_task = json!({
                            "id": format!("mimic-v03-labpos-{h:016x}"),
                            "family": "mimic_honest_negative_lab",
                            "subtype": "found",
                            "track": "natural-mimic-demo",
                            "suite_version": "mimic-demo-v0.3",
                            "release": "mimic-demo-v0.3",
                            "eval_only": true,
                            "split": split,
                            "patient_id": ctx.pid,
                            "shard": ctx.shard_rel,
                            "snapshot_date": ctx.as_of,
                            "as_of": ctx.as_of,
                            "prompt": prompt,
                            "answer_contract": MIMIC_LAB_CONTRACT,
                            "negative": false,
                            "needs_note": false,
                            "mess_dependent": false,
                            "verdict_class": "answerable",
                            "omit": [],
                            "reference_calls": 1,
                            "gold": {
                                "answer": {"verdict": "found", "value": val, "unit": unit, "date": obs_ymd},
                                "evidence": [obs_ref],
                                "evidence_fields": {&obs_ref: ["valueQuantity", "effectiveDateTime"]}
                            },
                            "answer_spec": {
                                "rule": "object",
                                "fields": {
                                    "verdict": {"rule": "enum", "accept": ["found"]},
                                    "value": {"rule": "number", "value": val, "decimals": 2},
                                    "unit": {"rule": "text", "value": unit, "recorded": true},
                                    "date": {"rule": "date", "value": obs_ymd, "as_of": ctx.as_of}
                                }
                            },
                            "reference_steps": [
                                {"method": "GET", "path": format!("Observation?patient={}&code={code}&date=ge{obs_ymd}&date=le{obs_ymd}&_count=50", ctx.pid)}
                            ],
                            "difficulty": {"needs_note": false, "evidence_types": ["Observation"]},
                            "derived_from": "mimic-demo-v0.2"
                        });
                        if task_replays_all_three_profiles(&pos_task, chart) {
                            pos_cands.push((sort_h, pos_task, ctx.pid.clone()));
                        }
                    }
                }

                pos_cands.sort_by_key(|x| x.0);
                neg_cands.sort_by_key(|x| x.0);
                let quota = pos_cands.len().min(neg_cands.len()).min(18);
                for k in 0..quota {
                    let twin = format!("mimic-v03-lab-{split}-{code}-{k:03}");
                    let (_, mut pt, ppid) = pos_cands[k].clone();
                    let (_, mut nt, npid) = neg_cands[k].clone();
                    pt.as_object_mut()
                        .unwrap()
                        .insert("twin_id".into(), Value::String(twin.clone()));
                    nt.as_object_mut()
                        .unwrap()
                        .insert("twin_id".into(), Value::String(twin));
                    *per_pat_pos.entry(ppid).or_default() += 1;
                    *per_pat_neg.entry(npid).or_default() += 1;
                    final_tasks.push(pt);
                    final_tasks.push(nt);
                }
            }
        }

        // --- Twin Family 2: `mimic_honest_negative_window` (`found` vs `not_in_window`) ---
        // Exact 1:1 per-analyte matched positive/negative pairs with identical 14-day window width
        // and identical post-chart `as_of` gap (`> 60` days after `we`) so zero temporal shortcut exists!
        {
            let mut per_pat_pos: AHashMap<String, usize> = AHashMap::new();
            let mut per_pat_neg: AHashMap<String, usize> = AHashMap::new();
            for &(code, name) in MIMIC_WINDOW_LAB_POOL {
                let mut pos_cands: Vec<(u64, Value, String)> = Vec::new();
                let mut neg_cands: Vec<(u64, Value, String)> = Vec::new();

                for ctx in &pat_ctxs {
                    let Some(chart) = charts.get(&ctx.pid) else {
                        continue;
                    };
                    let mut draws: Vec<(i64, String)> = Vec::new();
                    if let Some(idxs) = chart
                        .by_type_code
                        .get(&(ResourceType::Observation, code.to_string()))
                    {
                        for &idx in idxs {
                            let r = chart.get(idx);
                            if r.status.as_deref() == Some("entered-in-error") {
                                continue;
                            }
                            if let Some(pt) = &r.primary_time {
                                if let Some(d) = parse_ymd_days(&pt.local_date) {
                                    draws.push((d, r.full_ref.clone()));
                                }
                            }
                        }
                    }
                    if draws.is_empty() {
                        continue;
                    }
                    draws.sort_by_key(|x| x.0);

                    let order_h =
                        fnv1a_64(format!("v03-win-order:{split}:{code}:{}", ctx.pid).as_bytes());
                    let task_as_of_days = ctx.latest_days + 65 + (order_h % 15) as i64;
                    let task_as_of = format_ymd(task_as_of_days);

                    // Decide deterministically whether this patient volunteers as positive or negative for this analyte
                    let want_neg = (order_h & 1) == 0;

                    if want_neg && per_pat_neg.get(&ctx.pid).copied().unwrap_or(0) < 2 {
                        // Prefer an interior 14-day empty gap if one exists, else 14-day pre-chart empty window
                        let mut empty_win: Option<(i64, i64)> = None;
                        for pair in draws.windows(2) {
                            let gap = pair[1].0 - pair[0].0;
                            if gap >= 18 {
                                let mid = pair[0].0 + gap / 2;
                                let ws_d = mid - 7;
                                let we_d = ws_d + 14;
                                if ws_d > pair[0].0 && we_d < pair[1].0 {
                                    empty_win = Some((ws_d, we_d));
                                    break;
                                }
                            }
                        }
                        let (ws_d, we_d) = empty_win.unwrap_or((draws[0].0 - 45, draws[0].0 - 31));
                        let has_any_in_win = draws.iter().any(|(d, _)| *d >= ws_d && *d <= we_d);
                        if !has_any_in_win && we_d < task_as_of_days - 60 {
                            let ws = format_ymd(ws_d);
                            let we = format_ymd(we_d);
                            let mut opt_ev: Vec<String> = draws.iter().map(|(_, r)| r.clone()).collect();
                            if !opt_ev.contains(&ctx.latest_enc_ref) {
                                opt_ev.push(ctx.latest_enc_ref.clone());
                            }
                            let h = fnv1a_64(
                                format!("v03-niw-lab:{split}:{}:{code}:{ws}", ctx.pid).as_bytes(),
                            );
                            let prompt = scrub_mimic_prompt(&format!(
                                "As of {task_as_of} (chart ID {}), check for any {name} laboratory results collected between {ws} and {we}. Report the verdict and the most recent value, unit, and date in that window.",
                                ctx.pid
                            ));
                            if check_prompt_no_hint_lint(&prompt).is_empty() {
                                let neg_task = json!({
                                    "id": format!("mimic-v03-niw-{h:016x}"),
                                    "family": "mimic_honest_negative_window",
                                    "subtype": "not_in_window",
                                    "track": "natural-mimic-demo",
                                    "suite_version": "mimic-demo-v0.3",
                                    "release": "mimic-demo-v0.3",
                                    "eval_only": true,
                                    "split": split,
                                    "patient_id": ctx.pid,
                                    "shard": ctx.shard_rel,
                                    "snapshot_date": task_as_of,
                                    "as_of": task_as_of,
                                    "prompt": prompt,
                                    "answer_contract": MIMIC_WINDOW_CONTRACT,
                                    "negative": true,
                                    "needs_note": false,
                                    "mess_dependent": true,
                                    "verdict_class": "not_in_window",
                                    "omit": [],
                                    "reference_calls": 1,
                                    "gold": {
                                        "answer": {"verdict": "not_in_window", "value": null, "unit": null, "date": null},
                                        "evidence": [],
                                        "evidence_fields": {},
                                        "optional_evidence": opt_ev
                                    },
                                    "answer_spec": {
                                        "rule": "object",
                                        "fields": {
                                            "verdict": {"rule": "enum", "accept": ["not_in_window"]},
                                            "value": {"rule": "absent"},
                                            "unit": {"rule": "absent"},
                                            "date": {"rule": "absent"}
                                        }
                                    },
                                    "absence_scope": {
                                        "resourceType": "Observation",
                                        "patient": ctx.pid,
                                        "code": code,
                                        "window_start": ws,
                                        "window_end": we
                                    },
                                    "reference_steps": [
                                        {"method": "GET", "path": format!("Observation?patient={}&code={code}&date=ge{ws}&date=le{we}&_count=50", ctx.pid)}
                                    ],
                                    "difficulty": {"needs_note": false, "evidence_types": ["Observation"]},
                                    "derived_from": "mimic-demo-v0.2"
                                });
                                if task_replays_all_three_profiles(&neg_task, chart) {
                                    neg_cands.push((order_h, neg_task, ctx.pid.clone()));
                                }
                            }
                        }
                    } else if !want_neg && per_pat_pos.get(&ctx.pid).copied().unwrap_or(0) < 2 {
                        let pick_idx = ((order_h >> 8) as usize) % draws.len();
                        let target_d = draws[pick_idx].0;
                        let off = 2 + ((order_h >> 16) % 11) as i64; // 2..=12
                        let mut ws_d = target_d - off;
                        let mut we_d = ws_d + 14;
                        if we_d > ctx.latest_days {
                            we_d = ctx.latest_days;
                            ws_d = we_d - 14;
                        }
                        if let Some((obs_ref, val, unit, obs_ymd)) =
                            find_latest_unambiguous_obs(chart, code, Some((ws_d, we_d)))
                        {
                            let ws = format_ymd(ws_d);
                            let we = format_ymd(we_d);
                            let h = fnv1a_64(
                                format!("v03-winpos-lab:{split}:{}:{code}:{ws}", ctx.pid)
                                    .as_bytes(),
                            );
                            let prompt = scrub_mimic_prompt(&format!(
                                "As of {task_as_of} (chart ID {}), check for any {name} laboratory results collected between {ws} and {we}. Report the verdict and the most recent value, unit, and date in that window.",
                                ctx.pid
                            ));
                            if check_prompt_no_hint_lint(&prompt).is_empty() {
                                let pos_task = json!({
                                    "id": format!("mimic-v03-winpos-{h:016x}"),
                                    "family": "mimic_honest_negative_window",
                                    "subtype": "found",
                                    "track": "natural-mimic-demo",
                                    "suite_version": "mimic-demo-v0.3",
                                    "release": "mimic-demo-v0.3",
                                    "eval_only": true,
                                    "split": split,
                                    "patient_id": ctx.pid,
                                    "shard": ctx.shard_rel,
                                    "snapshot_date": task_as_of,
                                    "as_of": task_as_of,
                                    "prompt": prompt,
                                    "answer_contract": MIMIC_WINDOW_CONTRACT,
                                    "negative": false,
                                    "needs_note": false,
                                    "mess_dependent": false,
                                    "verdict_class": "answerable",
                                    "omit": [],
                                    "reference_calls": 1,
                                    "gold": {
                                        "answer": {"verdict": "found", "value": val, "unit": unit, "date": obs_ymd},
                                        "evidence": [obs_ref],
                                        "evidence_fields": {&obs_ref: ["valueQuantity", "effectiveDateTime"]}
                                    },
                                    "answer_spec": {
                                        "rule": "object",
                                        "fields": {
                                            "verdict": {"rule": "enum", "accept": ["found"]},
                                            "value": {"rule": "number", "value": val, "decimals": 2},
                                            "unit": {"rule": "text", "value": unit, "recorded": true},
                                            "date": {"rule": "date", "value": obs_ymd, "as_of": task_as_of}
                                        }
                                    },
                                    "reference_steps": [
                                        {"method": "GET", "path": format!("Observation?patient={}&code={code}&date=ge{ws}&date=le{we}&_count=200", ctx.pid)}
                                    ],
                                    "difficulty": {"needs_note": false, "evidence_types": ["Observation"]},
                                    "derived_from": "mimic-demo-v0.2"
                                });
                                if task_replays_all_three_profiles(&pos_task, chart) {
                                    pos_cands.push((order_h, pos_task, ctx.pid.clone()));
                                }
                            }
                        }
                    }
                }

                pos_cands.sort_by_key(|x| x.0);
                neg_cands.sort_by_key(|x| x.0);
                let quota = pos_cands.len().min(neg_cands.len()).min(12);
                for k in 0..quota {
                    let twin = format!("mimic-v03-win-{split}-{code}-{k:03}");
                    let (_, mut pt, ppid) = pos_cands[k].clone();
                    let (_, mut nt, npid) = neg_cands[k].clone();
                    pt.as_object_mut()
                        .unwrap()
                        .insert("twin_id".into(), Value::String(twin.clone()));
                    nt.as_object_mut()
                        .unwrap()
                        .insert("twin_id".into(), Value::String(twin));
                    *per_pat_pos.entry(ppid).or_default() += 1;
                    *per_pat_neg.entry(npid).or_default() += 1;
                    final_tasks.push(pt);
                    final_tasks.push(nt);
                }
            }
        }

        // --- Twin Family 3: `mimic_honest_negative_false_premise` (`confirmed` vs `false_premise`) ---
        // Exact 1:1 cross-patient same-category real-claim swapping: every claim string C verified
        // in Patient A's note (`confirmed`) is ALSO paired as the EXACT SAME claim string C against
        // another Patient B's note where C is verified absent (`false_premise`) -> 0.00 word skew!
        {
            let cat_label_for = |cat: &str| -> &'static str {
                match cat {
                    "functional_status" => "functional status and mobility",
                    "goals_of_care" => "goals of care and code status",
                    "allergy_or_intolerance" => "drug allergies or intolerances",
                    "pending_at_discharge" => "pending discharge studies",
                    "plan_or_followup" => "discharge or follow-up plan",
                    "medication_change_reason" => "medication change rationale",
                    "clinical_reasoning" => "clinical assessment",
                    "exam_finding" => "exam or procedural findings",
                    "presenting_symptom" => "presenting symptoms",
                    "social_history" => "social history",
                    _ => "clinical note findings",
                }
            };
            let claims_disjoint_for_pair = |a: &FpNoteFact, b: &FpNoteFact| -> bool {
                if a.pat_idx == b.pat_idx || norm(&a.answer_str) == norm(&b.answer_str) {
                    return false;
                }
                let opts = MatchOptions::default();
                let spec_a = json!({"rule": "text", "value": a.answer_str, "recorded": true});
                let spec_b = json!({"rule": "text", "value": b.answer_str, "recorded": true});
                if matches_spec(&spec_b, &Value::String(a.answer_str.clone()), None, opts)
                    || matches_spec(&spec_a, &Value::String(b.answer_str.clone()), None, opts)
                {
                    return false;
                }
                !claim_overlaps_note(&a.answer_str, &b.decoded_note)
                    && !claim_overlaps_note(&b.answer_str, &a.decoded_note)
            };
            let build_swapped_fp_task = |ctx: &PatCtx,
                                         chart: &Arc<ChartIndex>,
                                         target_fact: &FpNoteFact,
                                         claim_str: &str,
                                         is_false_premise: bool,
                                         twin_id: String|
             -> Option<Value> {
                let doc_ref = &target_fact.doc_ref;
                let doc_date = &target_fact.doc_date;
                let gold_str = &target_fact.answer_str;
                let cat_label = cat_label_for(&target_fact.category);
                let doc_id = doc_ref.strip_prefix("DocumentReference/").unwrap_or("");
                let verdict = if is_false_premise {
                    "false_premise"
                } else {
                    "confirmed"
                };
                let subtype = if is_false_premise {
                    "false_premise_note"
                } else {
                    "confirmed_note"
                };
                let prefix = if is_false_premise {
                    "mimic-v03-fp"
                } else {
                    "mimic-v03-fppos"
                };
                let h = fnv1a_64(
                    format!("v03-fp:{split}:{}:{doc_ref}:{verdict}:{claim_str}", ctx.pid).as_bytes(),
                );
                let prompt = scrub_mimic_prompt(&format!(
                    "As of {} (chart ID {}, clinical note around {doc_date}), review the documented {cat_label} and verify the claim: \"{claim_str}\". Report whether this claim is confirmed or inaccurate based on the note, and state the actual {cat_label} finding documented in the note.",
                    ctx.as_of, ctx.pid
                ));
                if !check_prompt_no_hint_lint(&prompt).is_empty() {
                    return None;
                }
                let task = json!({
                    "id": format!("{prefix}-{h:016x}"),
                    "family": "mimic_honest_negative_false_premise",
                    "subtype": subtype,
                    "track": "natural-mimic-demo",
                    "suite_version": "mimic-demo-v0.3",
                    "release": "mimic-demo-v0.3",
                    "eval_only": true,
                    "split": split,
                    "patient_id": ctx.pid,
                    "shard": ctx.shard_rel,
                    "snapshot_date": ctx.as_of,
                    "as_of": ctx.as_of,
                    "prompt": prompt,
                    "answer_contract": MIMIC_FALSE_PREMISE_CONTRACT,
                    "negative": is_false_premise,
                    "needs_note": true,
                    "mess_dependent": true,
                    "twin_id": twin_id,
                    "verdict_class": if is_false_premise { "false_premise" } else { "answerable" },
                    "omit": [],
                    "reference_calls": 3,
                    "gold": {
                        "answer": {"verdict": verdict, "documented_finding": gold_str},
                        "evidence": [doc_ref],
                        "evidence_fields": {doc_ref: ["content"]}
                    },
                    "answer_spec": {
                        "rule": "object",
                        "fields": {
                            "verdict": {"rule": "enum", "accept": [verdict]},
                            "documented_finding": {"rule": "text", "value": gold_str, "recorded": true}
                        }
                    },
                    "reference_steps": [
                        {"method": "GET", "path": format!("DocumentReference?patient={}&category=clinical-note&_count=100", ctx.pid)},
                        {"method": "GET", "path": doc_ref},
                        {"method": "GET", "path": format!("Binary/{doc_id}-b0")}
                    ],
                    "difficulty": {"needs_note": true, "evidence_types": ["DocumentReference"]},
                    "derived_from": "mimic-demo-v0.2+mimic-notes"
                });
                if task_replays_all_three_profiles(&task, chart) {
                    Some(task)
                } else {
                    None
                }
            };

            let mut by_cat: BTreeMap<String, Vec<FpNoteFact>> = BTreeMap::new();
            for f in all_fp_facts {
                by_cat.entry(f.category.clone()).or_default().push(f);
            }
            let mut pat_fp_pairs_used: AHashMap<usize, usize> = AHashMap::new();
            let mut total_fp_pairs = 0usize;

            for (cat, mut facts) in by_cat {
                facts.sort_by_key(|f| {
                    fnv1a_64(
                        format!(
                            "v03-fp-cat:{split}:{cat}:{}:{}",
                            pat_ctxs[f.pat_idx].pid, f.answer_str
                        )
                        .as_bytes(),
                    )
                });
                let mut used_in_cat = vec![false; facts.len()];
                for i in 0..facts.len() {
                    if used_in_cat[i] || total_fp_pairs >= 54 {
                        continue;
                    }
                    let pa = facts[i].pat_idx;
                    if pat_fp_pairs_used.get(&pa).copied().unwrap_or(0) >= 2 {
                        continue;
                    }
                    // Prefer same-gender partner with mutually disjoint clinical finding
                    let partner_j = (i + 1..facts.len())
                        .find(|&j| {
                            !used_in_cat[j]
                                && pat_fp_pairs_used.get(&facts[j].pat_idx).copied().unwrap_or(0) < 2
                                && pat_ctxs[facts[j].pat_idx].gender == pat_ctxs[pa].gender
                                && claims_disjoint_for_pair(&facts[i], &facts[j])
                        })
                        .or_else(|| {
                            (i + 1..facts.len()).find(|&j| {
                                !used_in_cat[j]
                                    && pat_fp_pairs_used
                                        .get(&facts[j].pat_idx)
                                        .copied()
                                        .unwrap_or(0)
                                        < 2
                                    && claims_disjoint_for_pair(&facts[i], &facts[j])
                            })
                        });

                    let Some(j) = partner_j else { continue };
                    let pb = facts[j].pat_idx;
                    let (Some(chart_a), Some(chart_b)) = (
                        charts.get(&pat_ctxs[pa].pid),
                        charts.get(&pat_ctxs[pb].pid),
                    ) else {
                        continue;
                    };

                    let twin_a = format!("mimic-v03-fp-{split}-{total_fp_pairs:03}a");
                    let twin_b = format!("mimic-v03-fp-{split}-{total_fp_pairs:03}b");
                    let t1_pos_a = build_swapped_fp_task(
                        &pat_ctxs[pa],
                        chart_a,
                        &facts[i],
                        &facts[i].answer_str,
                        false,
                        twin_a.clone(),
                    );
                    let t2_neg_b = build_swapped_fp_task(
                        &pat_ctxs[pb],
                        chart_b,
                        &facts[j],
                        &facts[i].answer_str,
                        true,
                        twin_a,
                    );
                    let t3_pos_b = build_swapped_fp_task(
                        &pat_ctxs[pb],
                        chart_b,
                        &facts[j],
                        &facts[j].answer_str,
                        false,
                        twin_b.clone(),
                    );
                    let t4_neg_a = build_swapped_fp_task(
                        &pat_ctxs[pa],
                        chart_a,
                        &facts[i],
                        &facts[j].answer_str,
                        true,
                        twin_b,
                    );
                    if let (Some(t1), Some(t2), Some(t3), Some(t4)) =
                        (t1_pos_a, t2_neg_b, t3_pos_b, t4_neg_a)
                    {
                        used_in_cat[i] = true;
                        used_in_cat[j] = true;
                        *pat_fp_pairs_used.entry(pa).or_default() += 1;
                        *pat_fp_pairs_used.entry(pb).or_default() += 1;
                        total_fp_pairs += 2;
                        final_tasks.push(t1);
                        final_tasks.push(t2);
                        final_tasks.push(t3);
                        final_tasks.push(t4);
                    }
                }
            }
        }

        // --- Twin Family 4: `mimic_honest_negative_note_type` (`found` vs `not_in_chart`) ---
        // Exact 1:1 per-note-type balanced positive & negative pairs across `18748-4` & `11488-4`!
        {
            for &(loinc, disp) in MIMIC_BALANCED_NOTE_TYPE_POOL {
                let mut pos_cands: Vec<(u64, Value)> = Vec::new();
                let mut neg_cands: Vec<(u64, Value)> = Vec::new();

                for ctx in &pat_ctxs {
                    let Some(chart) = charts.get(&ctx.pid) else {
                        continue;
                    };
                    let sort_h =
                        fnv1a_64(format!("v03-doc-order:{split}:{loinc}:{}", ctx.pid).as_bytes());
                    let prompt = scrub_mimic_prompt(&format!(
                        "As of {} (chart ID {}, most recent visit {}), check whether any {disp} is present in the chart and report the verdict and latest note date.",
                        ctx.as_of, ctx.pid, ctx.latest_enc_date
                    ));
                    if !check_prompt_no_hint_lint(&prompt).is_empty() {
                        continue;
                    }

                    // Scan all DocumentReferences of this LOINC type
                    let mut matching_docs: Vec<(i64, String, String, Vec<&'static str>)> =
                        Vec::new();
                    if let Some(idxs) = chart.by_type.get(&ResourceType::DocumentReference) {
                        for &idx in idxs {
                            let r = chart.get(idx);
                            let v = r.to_value();
                            let tcode = v
                                .pointer("/type/coding/0/code")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if tcode != loinc {
                                continue;
                            }
                            let Some(pt) = &r.primary_time else {
                                continue;
                            };
                            let mut fields = vec!["type"];
                            if v.get("date").is_some() {
                                fields.push("date");
                            } else if v.get("context").is_some() {
                                fields.push("context");
                            }
                            matching_docs.push((
                                pt.start_ms,
                                r.full_ref.clone(),
                                pt.local_date.clone(),
                                fields,
                            ));
                        }
                    }

                    if matching_docs.is_empty() {
                        let h = fnv1a_64(
                            format!("v03-nic-doc:{split}:{}:{loinc}", ctx.pid).as_bytes(),
                        );
                        let neg_task = json!({
                            "id": format!("mimic-v03-docnic-{h:016x}"),
                            "family": "mimic_honest_negative_note_type",
                            "subtype": "not_in_chart",
                            "track": "natural-mimic-demo",
                            "suite_version": "mimic-demo-v0.3",
                            "release": "mimic-demo-v0.3",
                            "eval_only": true,
                            "split": split,
                            "patient_id": ctx.pid,
                            "shard": ctx.shard_rel,
                            "snapshot_date": ctx.as_of,
                            "as_of": ctx.as_of,
                            "prompt": prompt,
                            "answer_contract": MIMIC_NOTE_TYPE_CONTRACT,
                            "negative": true,
                            "needs_note": false,
                            "mess_dependent": true,
                            "verdict_class": "not_in_chart",
                            "omit": [],
                            "reference_calls": 1,
                            "gold": {
                                "answer": {"verdict": "not_in_chart", "latest_date": null},
                                "evidence": [],
                                "evidence_fields": {},
                                "optional_evidence": [&ctx.latest_enc_ref]
                            },
                            "answer_spec": {
                                "rule": "object",
                                "fields": {
                                    "verdict": {"rule": "enum", "accept": ["not_in_chart"]},
                                    "latest_date": {"rule": "absent"}
                                }
                            },
                            "absence_scope": {
                                "resourceType": "DocumentReference",
                                "patient": ctx.pid,
                                "code": loinc
                            },
                            "reference_steps": [
                                {"method": "GET", "path": format!("DocumentReference?patient={}&type={loinc}&_count=50", ctx.pid)}
                            ],
                            "difficulty": {"needs_note": false, "evidence_types": ["DocumentReference", "Encounter"]},
                            "derived_from": "mimic-demo-v0.2"
                        });
                        if task_replays_all_three_profiles(&neg_task, chart) {
                            neg_cands.push((sort_h, neg_task));
                        }
                    } else {
                        matching_docs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                        let (_, doc_ref, doc_ymd, fields) = matching_docs.last().unwrap().clone();
                        let h = fnv1a_64(
                            format!("v03-pos-doc:{split}:{}:{loinc}", ctx.pid).as_bytes(),
                        );
                        let pos_task = json!({
                            "id": format!("mimic-v03-docpos-{h:016x}"),
                            "family": "mimic_honest_negative_note_type",
                            "subtype": "found",
                            "track": "natural-mimic-demo",
                            "suite_version": "mimic-demo-v0.3",
                            "release": "mimic-demo-v0.3",
                            "eval_only": true,
                            "split": split,
                            "patient_id": ctx.pid,
                            "shard": ctx.shard_rel,
                            "snapshot_date": ctx.as_of,
                            "as_of": ctx.as_of,
                            "prompt": prompt,
                            "answer_contract": MIMIC_NOTE_TYPE_CONTRACT,
                            "negative": false,
                            "needs_note": false,
                            "mess_dependent": false,
                            "verdict_class": "answerable",
                            "omit": [],
                            "reference_calls": 1,
                            "gold": {
                                "answer": {"verdict": "found", "latest_date": doc_ymd},
                                "evidence": [doc_ref],
                                "evidence_fields": {&doc_ref: fields}
                            },
                            "answer_spec": {
                                "rule": "object",
                                "fields": {
                                    "verdict": {"rule": "enum", "accept": ["found"]},
                                    "latest_date": {"rule": "date", "value": doc_ymd, "as_of": ctx.as_of}
                                }
                            },
                            "reference_steps": [
                                {"method": "GET", "path": format!("DocumentReference?patient={}&type={loinc}&_count=100", ctx.pid)}
                            ],
                            "difficulty": {"needs_note": false, "evidence_types": ["DocumentReference"]},
                            "derived_from": "mimic-demo-v0.2"
                        });
                        if task_replays_all_three_profiles(&pos_task, chart) {
                            pos_cands.push((sort_h, pos_task));
                        }
                    }
                }

                pos_cands.sort_by_key(|x| x.0);
                neg_cands.sort_by_key(|x| x.0);
                let quota = pos_cands.len().min(neg_cands.len());
                for k in 0..quota {
                    let twin = format!("mimic-v03-doc-{split}-{loinc}-{k:03}");
                    let mut pt = pos_cands[k].1.clone();
                    let mut nt = neg_cands[k].1.clone();
                    pt.as_object_mut()
                        .unwrap()
                        .insert("twin_id".into(), Value::String(twin.clone()));
                    nt.as_object_mut()
                        .unwrap()
                        .insert("twin_id".into(), Value::String(twin));
                    final_tasks.push(pt);
                    final_tasks.push(nt);
                }
            }
        }

        // Write split tasks.jsonl
        let out_tasks_path = out_dir.join(split).join("tasks.jsonl");
        write_jsonl(&out_tasks_path, &final_tasks)?;

        let total_neg = final_tasks
            .iter()
            .filter(|t| t.get("negative").and_then(Value::as_bool) == Some(true))
            .count();
        let total_note = final_tasks
            .iter()
            .filter(|t| t.get("needs_note").and_then(Value::as_bool) == Some(true))
            .count();
        let lint_viols = final_tasks
            .iter()
            .filter(|t| {
                let p = t.get("prompt").and_then(Value::as_str).unwrap_or("");
                !check_prompt_no_hint_lint(p).is_empty()
            })
            .count();
        let short_hex_viols = final_tasks
            .iter()
            .filter(|t| {
                let id = t.get("id").and_then(Value::as_str).unwrap_or("");
                has_short_hex_task_id(id)
            })
            .count();
        let singleton_twins = count_singleton_twin_ids(&final_tasks);
        let pos_fam_with_neg = count_pos_fam_with_neg_contract(&final_tasks);
        let icu_modal = family_modal_share_pct(&final_tasks, "icu_central_line_days");
        let max_modal_existing = max_modal_share_over_non_negative_families(&final_tasks);

        split_stats.insert(
            split.to_string(),
            SplitMetrics {
                total_tasks: final_tasks.len(),
                retained_v02: retained_count,
                modal_dropped,
                note_decisive: total_note,
                negatives: total_neg,
                no_hint_lint_violations: lint_viols,
                pos_fam_with_neg_contract: pos_fam_with_neg,
                short_hex_id_violations: short_hex_viols,
                singleton_twin_ids: singleton_twins,
                direct_id_fallback_v02,
                icu_modal_pct: icu_modal,
                max_modal_pct: max_modal_existing,
            },
        );
    }

    // Write manifest.json
    let dev_st = &split_stats["dev"];
    let held_st = &split_stats["heldout"];
    let manifest = json!({
        "version": "mimic-demo-v0.3",
        "derived_from": "mimic-demo-v0.2",
        "eval_only": true,
        "never_train": true,
        "description": "Additive MIMIC-IV FHIR demo eval-only suite v0.3: zero No-Hint Lint leaks, <=25% modal cap across ALL non-negative families, clinical search reference plans across hapi-stock/epic-like/oracle-like, verified note-decisive tasks with wrong_answer rejection across all types, and exact 1:1 matched positive/negative twins for all 4 honest-negative families.",
        "tasks": {"dev": dev_st.total_tasks, "heldout": held_st.total_tasks},
        "retained_v02": {"dev": dev_st.retained_v02, "heldout": held_st.retained_v02},
        "modal_dropped": {"dev": dev_st.modal_dropped, "heldout": held_st.modal_dropped},
        "note_decisive": {"dev": dev_st.note_decisive, "heldout": held_st.note_decisive},
        "negatives": {"dev": dev_st.negatives, "heldout": held_st.negatives},
        "pos_fam_with_neg_contract": {"dev": dev_st.pos_fam_with_neg_contract, "heldout": held_st.pos_fam_with_neg_contract},
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    // Full Pillar-5 verification: 100% V1Strict cross-profile replay + shortcut battery WITH `run_verdict_probe = true` on BOTH dev & heldout!
    let dev_rows = load_audit_tasks(&[out_dir.join("dev/tasks.jsonl")])?;
    let held_rows = load_audit_tasks(&[out_dir.join("heldout/tasks.jsonl")])?;
    let dev_replays = replay_across_profiles(&dev_rows, out_dir)?;
    let held_replays = replay_across_profiles(&held_rows, out_dir)?;
    let dev_shortcuts = run_shortcut_battery(&dev_rows, out_dir, true)?;
    let held_shortcuts = run_shortcut_battery(&held_rows, out_dir, true)?;

    let pct_f = |a: usize, b: usize| {
        if b == 0 {
            0.0
        } else {
            (1000.0 * a as f64 / b as f64).round() / 10.0
        }
    };

    let dev_pct_neg = pct_f(dev_st.negatives, dev_st.total_tasks);
    let held_pct_neg = pct_f(held_st.negatives, held_st.total_tasks);
    let max_modal_all = dev_st.max_modal_pct.max(held_st.max_modal_pct);

    let mut gate_failures: Vec<String> = Vec::new();
    for (sp, reps) in [("dev", &dev_replays), ("heldout", &held_replays)] {
        for r in reps {
            if r.passed != r.total {
                gate_failures.push(format!(
                    "{sp} replay failed on {}: {}/{} ({:?})",
                    r.profile, r.passed, r.total, r.sample_failures
                ));
            }
        }
    }
    for (sp, sc) in [("dev", &dev_shortcuts), ("heldout", &held_shortcuts)] {
        if !sc.all_gates_passed {
            gate_failures.push(format!(
                "{sp} shortcut battery failed (blind={}, b01={}, hall={}, unexp={}, sg={}/{}, max_sg_fam={:.1}%, probes={:?})",
                sc.blind_pass,
                sc.cite_only_patient_pass,
                sc.cite_hallucinated_pass,
                sc.unexposed_cite_pass,
                sc.sweep_and_guess_pass,
                sc.tasks_tested,
                sc.sweep_and_guess_max_family_pct,
                sc.verdict_predictability
                    .iter()
                    .filter(|p| !p.passed)
                    .collect::<Vec<_>>()
            ));
        }
    }
    if dev_st.no_hint_lint_violations > 0 || held_st.no_hint_lint_violations > 0 {
        gate_failures.push(format!(
            "No-Hint Lint violations: dev={}, heldout={} (must be 0)",
            dev_st.no_hint_lint_violations, held_st.no_hint_lint_violations
        ));
    }
    if dev_st.pos_fam_with_neg_contract < 4 || held_st.pos_fam_with_neg_contract < 4 {
        gate_failures.push(format!(
            "pos_fam_with_neg_contract: dev={}/4, heldout={}/4 (must be 4/4)",
            dev_st.pos_fam_with_neg_contract, held_st.pos_fam_with_neg_contract
        ));
    }
    if dev_st.short_hex_id_violations > 0 || held_st.short_hex_id_violations > 0 {
        gate_failures.push(format!(
            "Short (<16-char) hex IDs: dev={}, heldout={} (must be 0)",
            dev_st.short_hex_id_violations, held_st.short_hex_id_violations
        ));
    }
    if dev_st.singleton_twin_ids > 0 || held_st.singleton_twin_ids > 0 {
        gate_failures.push(format!(
            "Singleton twin_ids: dev={}, heldout={} (must be 0)",
            dev_st.singleton_twin_ids, held_st.singleton_twin_ids
        ));
    }
    if dev_st.icu_modal_pct > 25.0 || held_st.icu_modal_pct > 25.0 || max_modal_all > 25.0 {
        gate_failures.push(format!(
            "Modal share > 25.0%: icu_dev={:.1}%, icu_heldout={:.1}%, max_all={:.1}%",
            dev_st.icu_modal_pct, held_st.icu_modal_pct, max_modal_all
        ));
    }
    if dev_pct_neg < 15.0 || held_pct_neg < 15.0 {
        gate_failures.push(format!(
            "Negative share < 15.0%: dev={dev_pct_neg:.1}%, heldout={held_pct_neg:.1}%"
        ));
    }
    if dev_st.note_decisive < 100 || held_st.note_decisive < 100 {
        gate_failures.push(format!(
            "Note-decisive count < 100: dev={}, heldout={}",
            dev_st.note_decisive, held_st.note_decisive
        ));
    }

    let overall_pass = gate_failures.is_empty();
    Ok(MimicV03Report {
        out_dir: out_dir.display().to_string(),
        dev_tasks: dev_st.total_tasks,
        heldout_tasks: held_st.total_tasks,
        dev_retained_v02: dev_st.retained_v02,
        heldout_retained_v02: held_st.retained_v02,
        dev_modal_dropped: dev_st.modal_dropped,
        heldout_modal_dropped: held_st.modal_dropped,
        dev_note_decisive: dev_st.note_decisive,
        heldout_note_decisive: held_st.note_decisive,
        dev_negatives: dev_st.negatives,
        heldout_negatives: held_st.negatives,
        dev_pct_note_decisive: pct_f(dev_st.note_decisive, dev_st.total_tasks),
        heldout_pct_note_decisive: pct_f(held_st.note_decisive, held_st.total_tasks),
        dev_pct_negatives: dev_pct_neg,
        heldout_pct_negatives: held_pct_neg,
        dev_no_hint_lint_violations: dev_st.no_hint_lint_violations,
        heldout_no_hint_lint_violations: held_st.no_hint_lint_violations,
        dev_pos_fam_with_neg_contract: dev_st.pos_fam_with_neg_contract,
        heldout_pos_fam_with_neg_contract: held_st.pos_fam_with_neg_contract,
        dev_short_hex_id_violations: dev_st.short_hex_id_violations,
        heldout_short_hex_id_violations: held_st.short_hex_id_violations,
        dev_singleton_twin_ids: dev_st.singleton_twin_ids,
        heldout_singleton_twin_ids: held_st.singleton_twin_ids,
        dev_direct_id_fallback_v02: dev_st.direct_id_fallback_v02,
        heldout_direct_id_fallback_v02: held_st.direct_id_fallback_v02,
        icu_central_line_days_dev_modal_pct: dev_st.icu_modal_pct,
        icu_central_line_days_heldout_modal_pct: held_st.icu_modal_pct,
        max_modal_share_all_families_pct: max_modal_all,
        dev_replays,
        heldout_replays: held_replays,
        dev_shortcuts,
        heldout_shortcuts: held_shortcuts,
        overall_pass,
        gate_failures,
    })
}

/// Find the strictly latest unambiguous numeric Observation matching `code` (optionally restricted
/// to `[ws_day, we_day]` inclusive). Returns `(full_ref, value, unit, ymd)` ONLY when the latest
/// timestamp has no conflicting values!
fn find_latest_unambiguous_obs(
    chart: &ChartIndex,
    code: &str,
    win_days: Option<(i64, i64)>,
) -> Option<(String, f64, String, String)> {
    let idxs = chart
        .by_type_code
        .get(&(ResourceType::Observation, code.to_string()))?;
    let mut matches: Vec<(i64, String, f64, String, String)> = Vec::new();
    for &idx in idxs {
        let r = chart.get(idx);
        if r.status.as_deref() == Some("entered-in-error") {
            continue;
        }
        let Some(pt) = &r.primary_time else {
            continue;
        };
        if let Some((ws_d, we_d)) = win_days {
            let Some(d) = parse_ymd_days(&pt.local_date) else {
                continue;
            };
            if d < ws_d || d > we_d {
                continue;
            }
        }
        let v = r.to_value();
        let Some(val) = v.pointer("/valueQuantity/value").and_then(Value::as_f64) else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let Some(unit) = v
            .pointer("/valueQuantity/unit")
            .and_then(Value::as_str)
            .filter(|u| !u.trim().is_empty())
        else {
            continue;
        };
        matches.push((
            pt.start_ms,
            r.full_ref.clone(),
            (val * 100.0).round() / 100.0,
            unit.trim().to_string(),
            pt.local_date.clone(),
        ));
    }
    if matches.is_empty() {
        return None;
    }
    let max_ms = matches.iter().map(|m| m.0).max()?;
    let at_max: Vec<&(i64, String, f64, String, String)> =
        matches.iter().filter(|m| m.0 == max_ms).collect();
    let first_val = at_max[0].2;
    if at_max.iter().any(|m| (m.2 - first_val).abs() > 1e-6) {
        return None;
    }
    let best = at_max
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1))
        .unwrap();
    Some((best.1.clone(), best.2, best.3.clone(), best.4.clone()))
}

/// Enforce `max_count / family_total <= 0.25` iteratively across **ALL** non-negative,
/// non-boolean families that have `>= 4` distinct gold answers (using `cap = max(1, floor(0.25 * n))`).
pub fn enforce_modal_cap_25pct(tasks: Vec<Value>, split: &str) -> (Vec<Value>, usize) {
    let mut by_family: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for t in tasks {
        let fam = t
            .get("family")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        by_family.entry(fam).or_default().push(t);
    }

    let mut kept_all = Vec::new();
    let mut total_dropped = 0usize;

    for (_fam, mut rows) in by_family {
        let all_neg = rows
            .iter()
            .all(|t| t.get("negative").and_then(Value::as_bool) == Some(true));
        let all_bool = rows
            .iter()
            .all(|t| is_boolean_answer(t.pointer("/gold/answer").unwrap_or(&Value::Null)));
        let distinct_answers: AHashSet<String> = rows
            .iter()
            .map(|r| canonical_json_string(r.pointer("/gold/answer").unwrap_or(&Value::Null)))
            .collect();

        if !all_neg && !all_bool && rows.len() >= 4 {
            rows.sort_by_key(|t| {
                let id = t.get("id").and_then(Value::as_str).unwrap_or("");
                fnv1a_64(format!("mimic-demo-v0.3:{split}:{id}").as_bytes())
            });
            if distinct_answers.len() >= 4 {
                loop {
                    let n = rows.len();
                    if n == 0 {
                        break;
                    }
                    let cap = ((n as f64) * 0.25).floor().max(1.0) as usize;
                    let mut counts: AHashMap<String, usize> = AHashMap::new();
                    let mut next_rows = Vec::with_capacity(n);
                    let mut dropped_this_round = 0usize;
                    for r in rows {
                        let key = canonical_json_string(
                            r.pointer("/gold/answer").unwrap_or(&Value::Null),
                        );
                        let c = counts.entry(key).or_default();
                        *c += 1;
                        if *c <= cap {
                            next_rows.push(r);
                        } else {
                            dropped_this_round += 1;
                        }
                    }
                    total_dropped += dropped_this_round;
                    rows = next_rows;
                    if dropped_this_round == 0 {
                        break;
                    }
                }
            } else {
                // Fewer than 4 distinct answers: deduplicate so no single repeated answer creates >25% modal share
                let mut seen: AHashSet<String> = AHashSet::new();
                let mut deduped = Vec::new();
                for r in rows {
                    let key =
                        canonical_json_string(r.pointer("/gold/answer").unwrap_or(&Value::Null));
                    if seen.insert(key) {
                        deduped.push(r);
                    } else {
                        total_dropped += 1;
                    }
                }
                rows = deduped;
            }
        }
        kept_all.extend(rows);
    }
    (kept_all, total_dropped)
}

/// Rewrite a single legacy v0.2 FHIR search path into a clean profile-agnostic US Core query
/// (stripping `_page=`, removing `Procedure?code=`, dropping `category=laboratory` when `code=`
/// is set on `Observation`, ensuring `DocumentReference` has `category=`, bumping `_count`).
fn normalize_v02_search_path(
    path: &str,
    proc_date_span: Option<&(String, String)>,
) -> Option<String> {
    if path.is_empty() || path.starts_with("MedicationStatement") {
        return None;
    }
    let Some((rt, qs)) = path.split_once('?') else {
        return Some(path.to_string());
    };
    let mut pairs: Vec<(String, String)> = qs
        .split('&')
        .filter(|kv| !kv.is_empty())
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();

    // Remove legacy `_page=` pagination and direct `_id=` cheats
    pairs.retain(|(k, _)| k != "_page" && k != "_id");

    // Oracle Health rejects `Procedure?code=` and `Procedure?status=`
    if rt == "Procedure" {
        pairs.retain(|(k, _)| k != "code" && k != "status");
        if !pairs.iter().any(|(k, _)| k == "date") {
            if let Some((dmin, dmax)) = proc_date_span {
                pairs.push(("date".into(), format!("ge{dmin}")));
                pairs.push(("date".into(), format!("le{dmax}")));
            }
        }
    }

    // Epic rejects `Observation?category=laboratory&code=...` and bare `Observation?patient=...`
    if rt == "Observation" {
        let has_code = pairs.iter().any(|(k, _)| k == "code");
        let has_cat = pairs.iter().any(|(k, _)| k == "category");
        if has_code && has_cat {
            pairs.retain(|(k, v)| !(k == "category" && v == "laboratory"));
        } else if !has_code && !has_cat {
            pairs.push(("category".into(), "laboratory".into()));
        }
    }

    // Epic/Oracle require `category=` or `type=` on `DocumentReference` search
    if rt == "DocumentReference" {
        let has_cat_or_type = pairs.iter().any(|(k, _)| k == "category" || k == "type");
        if !has_cat_or_type {
            pairs.push(("category".into(), "clinical-note".into()));
        }
    }

    // Use max cross-profile page size (`100` for DiagnosticReport/DocumentReference, `200` otherwise)
    let target_count = if matches!(rt, "DiagnosticReport" | "DocumentReference") {
        "100"
    } else {
        "200"
    };
    pairs.retain(|(k, _)| k != "_count");
    pairs.push(("_count".into(), target_count.into()));

    let joined: Vec<String> = pairs.into_iter().map(|(k, v)| format!("{k}={v}")).collect();
    Some(format!("{rt}?{}", joined.join("&")))
}

/// Ensure every retained v0.2 task:
/// 1. Has a zero-hint-leak clinical prompt (`scrub_mimic_prompt`),
/// 2. Sets `needs_note` accurately from whether `gold.evidence` contains a `DocumentReference/`,
/// 3. Replays 100% cleanly across `hapi-stock`, `epic-like`, AND `oracle-like` under `V1Strict`
///    using real clinical search queries FIRST (falling back to `_id=` ONLY if unavoidable!).
/// Returns `Ok(true)` if an `_id=` fallback step was required, `Ok(false)` if purely clinical queries succeeded.
fn upgrade_v02_task_for_v03(row: &mut Value, chart: &Arc<ChartIndex>) -> Result<bool, String> {
    let pid = row
        .get("patient_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let ev_refs: Vec<String> = row
        .pointer("/gold/evidence")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let has_docref_ev = ev_refs.iter().any(|r| r.starts_with("DocumentReference/"));

    if let Some(obj) = row.as_object_mut() {
        obj.insert("suite_version".into(), Value::String("mimic-demo-v0.3".into()));
        obj.insert("release".into(), Value::String("mimic-demo-v0.3".into()));
        obj.insert("eval_only".into(), Value::Bool(true));
        obj.insert("needs_note".into(), Value::Bool(has_docref_ev));
        obj.insert("derived_from".into(), Value::String("mimic-demo-v0.2".into()));
        if obj.get("as_of").is_none() {
            if let Some(sd) = obj.get("snapshot_date").cloned() {
                obj.insert("as_of".into(), sd);
            }
        }
        if let Some(orig_p) = obj.get("prompt").and_then(Value::as_str).map(str::to_string) {
            obj.insert("prompt".into(), Value::String(scrub_mimic_prompt(&orig_p)));
        }
        if let Some(diff_obj) = obj.get_mut("difficulty").and_then(Value::as_object_mut) {
            diff_obj.insert("needs_note".into(), Value::Bool(has_docref_ev));
        }
    }

    // Close legacy v0.2 `negative: true` tasks that omitted `absence_scope` (e.g. `opioid_use_last_24h_before_discharge`
    // and `icu_vasopressor_initiation`), which otherwise allowed blind Encounter-only `sweep_and_guess` passes!
    let is_neg = row.get("negative").and_then(Value::as_bool) == Some(true);
    let has_abs = row.get("absence_scope").is_some_and(|v| !v.is_null());
    let fam_str = row
        .get("family")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if is_neg && !has_abs && matches!(fam_str.as_str(), "opioid_use_last_24h_before_discharge" | "icu_vasopressor_initiation") {
        let enc_ref_opt = ev_refs.iter().find(|r| r.starts_with("Encounter/"));
        if let Some(enc_ref) = enc_ref_opt {
            if let Some(enc_res) = chart.get_by_ref(enc_ref) {
                let enc_v = enc_res.to_value();
                let start_ymd = enc_v
                    .pointer("/period/start")
                    .and_then(Value::as_str)
                    .and_then(|s| s.get(..10))
                    .or_else(|| enc_res.primary_time.as_ref().map(|t| t.local_date.as_str()));
                let end_ymd = enc_v
                    .pointer("/period/end")
                    .and_then(Value::as_str)
                    .and_then(|s| s.get(..10))
                    .or(start_ymd);
                if let (Some(sy), Some(ey)) = (start_ymd, end_ymd) {
                    if let (Some(sd), Some(ed)) = (parse_ymd_days(sy), parse_ymd_days(ey)) {
                        let (ws_d, we_d, cand_codes): (i64, i64, &[&str]) =
                            if fam_str == "opioid_use_last_24h_before_discharge" {
                                (
                                    (ed - 1).max(sd),
                                    ed,
                                    &["MORP2I", "OXYC5", "HYDR2I", "FENT2I", "MORP4I"],
                                )
                            } else {
                                (sd, ed, &["NORE4", "PHEN10", "EPIN4", "VASO20", "DOPA400"])
                            };
                        let ws = format_ymd(ws_d);
                        let we = format_ymd(we_d);
                        let mut present_in_win: AHashSet<String> = AHashSet::new();
                        if let Some(idxs) = chart.by_type.get(&ResourceType::MedicationAdministration) {
                            for &idx in idxs {
                                let mr = chart.get(idx);
                                if mr.status.as_deref() == Some("entered-in-error") {
                                    continue;
                                }
                                if let Some(pt) = &mr.primary_time {
                                    if let Some(d) = parse_ymd_days(&pt.local_date) {
                                        if d >= ws_d && d <= we_d {
                                            if let Some(c) = primary_code(&mr.to_value()) {
                                                present_in_win.insert(c);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(&abs_code) = cand_codes
                            .iter()
                            .find(|&&c| !present_in_win.contains(c))
                        {
                            let mut probe = row.clone();
                            if let Some(obj) = probe.as_object_mut() {
                                obj.insert(
                                    "absence_scope".into(),
                                    json!({
                                        "resourceType": "MedicationAdministration",
                                        "patient": pid,
                                        "code": abs_code,
                                        "window_start": ws,
                                        "window_end": we
                                    }),
                                );
                                let mut steps = obj
                                    .get("reference_steps")
                                    .and_then(Value::as_array)
                                    .cloned()
                                    .unwrap_or_default();
                                steps.push(json!({
                                    "method": "GET",
                                    "path": format!("MedicationAdministration?patient={pid}&effective-time=ge{ws}&effective-time=le{we}&_count=200")
                                }));
                                obj.insert("reference_calls".into(), json!(steps.len()));
                                obj.insert("reference_steps".into(), Value::Array(steps));
                            }
                            if task_replays_all_three_profiles(&probe, chart) {
                                *row = probe;
                            }
                        }
                    }
                }
            }
        }
    }

    let orig_steps: Vec<Value> = row
        .get("reference_steps")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    // Tier 0: Keep original `reference_steps` if already clean (no `_id=`, `_page=`, `Procedure?code=`) AND replays all 3 profiles!
    let orig_is_clean = !orig_steps.is_empty()
        && orig_steps.iter().all(|s| {
            let p = s.get("path").and_then(Value::as_str).unwrap_or("");
            !p.contains("_id=")
                && !p.contains("_page=")
                && !(p.starts_with("Procedure?") && p.contains("code="))
                && !p.starts_with("MedicationStatement")
        });
    if orig_is_clean && task_replays_all_three_profiles(row, chart) {
        return Ok(false);
    }

    // Collect metadata on `gold.evidence` resources (resource types, dates, codes) for clean clinical search synthesis
    let mut dates_by_rt: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut obs_dates_by_code: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut obs_no_code_dates: Vec<String> = Vec::new();
    let mut doc_ids: Vec<String> = Vec::new();
    let mut by_rt: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for rstr in &ev_refs {
        if let Some((rt, id)) = rstr.split_once('/') {
            by_rt.entry(rt.to_string()).or_default().push(id.to_string());
            if rt == "DocumentReference" {
                doc_ids.push(id.to_string());
            }
            if let Some(res) = chart.get_by_ref(rstr) {
                if let Some(pt) = &res.primary_time {
                    dates_by_rt
                        .entry(rt.to_string())
                        .or_default()
                        .push(pt.local_date.clone());
                    if rt == "Observation" {
                        let v = res.to_value();
                        if let Some(c) = primary_code(&v) {
                            obs_dates_by_code
                                .entry(c)
                                .or_default()
                                .push(pt.local_date.clone());
                        } else {
                            obs_no_code_dates.push(pt.local_date.clone());
                        }
                    }
                } else if rt == "Observation" {
                    let v = res.to_value();
                    if let Some(c) = primary_code(&v) {
                        obs_dates_by_code.entry(c).or_default();
                    }
                }
            }
        }
    }
    let span_of = |ds: &[String]| -> Option<(String, String)> {
        let min_d = ds.iter().min()?.clone();
        let max_d = ds.iter().max()?.clone();
        Some((min_d, max_d))
    };
    let proc_span = dates_by_rt.get("Procedure").and_then(|v| span_of(v));

    // Tier 1: Normalize original clinical search steps cleanly (+ append Binary reads for DocumentReferences)
    let mut tier1_steps: Vec<Value> = Vec::new();
    let mut tier1_seen: AHashSet<String> = AHashSet::new();
    for s in &orig_steps {
        let p = s.get("path").and_then(Value::as_str).unwrap_or("");
        if let Some(norm_p) = normalize_v02_search_path(p, proc_span.as_ref()) {
            if tier1_seen.insert(norm_p.clone()) {
                tier1_steps.push(json!({"method": "GET", "path": norm_p}));
            }
        }
    }
    for did in &doc_ids {
        let p = format!("Binary/{did}-b0");
        if tier1_seen.insert(p.clone()) {
            tier1_steps.push(json!({"method": "GET", "path": p}));
        }
    }
    if !tier1_steps.is_empty() {
        set_reference_steps(row, tier1_steps.clone());
        if task_replays_all_three_profiles(row, chart) {
            return Ok(false);
        }
    }

    // Tier 2: Synthesize clean date-bounded / code-bounded clinical search queries from `gold.evidence`
    let mut tier2_steps: Vec<Value> = Vec::new();
    let mut tier2_seen: AHashSet<String> = AHashSet::new();
    let mut push_step = |p: String| {
        if tier2_seen.insert(p.clone()) {
            tier2_steps.push(json!({"method": "GET", "path": p}));
        }
    };
    // Keep clean normalized original steps first (preserves any search context)
    for s in &tier1_steps {
        if let Some(p) = s.get("path").and_then(Value::as_str) {
            push_step(p.to_string());
        }
    }
    for (rt, ids) in &by_rt {
        let span = dates_by_rt.get(rt).and_then(|v| span_of(v));
        match rt.as_str() {
            "Patient" => push_step(format!("Patient/{pid}")),
            "Encounter" => {
                if let Some((dmin, dmax)) = span {
                    push_step(format!(
                        "Encounter?patient={pid}&date=ge{dmin}&date=le{dmax}&_count=200"
                    ));
                } else {
                    push_step(format!("Encounter?patient={pid}&_count=200"));
                }
            }
            "Condition" => push_step(format!("Condition?patient={pid}&_count=200")),
            "Procedure" => {
                if let Some((dmin, dmax)) = span {
                    push_step(format!(
                        "Procedure?patient={pid}&date=ge{dmin}&date=le{dmax}&_count=200"
                    ));
                } else {
                    push_step(format!("Procedure?patient={pid}&_count=200"));
                }
            }
            "Observation" => {
                for (code, ds) in &obs_dates_by_code {
                    if let Some((dmin, dmax)) = span_of(ds) {
                        push_step(format!(
                            "Observation?patient={pid}&code={code}&date=ge{dmin}&date=le{dmax}&_count=200"
                        ));
                    } else {
                        push_step(format!("Observation?patient={pid}&code={code}&_count=200"));
                    }
                }
                if !obs_no_code_dates.is_empty() {
                    if let Some((dmin, dmax)) = span_of(&obs_no_code_dates) {
                        push_step(format!(
                            "Observation?patient={pid}&category=laboratory&date=ge{dmin}&date=le{dmax}&_count=200"
                        ));
                    } else {
                        push_step(format!(
                            "Observation?patient={pid}&category=laboratory&_count=200"
                        ));
                    }
                }
            }
            "MedicationRequest" => {
                if let Some((dmin, dmax)) = span {
                    push_step(format!(
                        "MedicationRequest?patient={pid}&authoredon=ge{dmin}&authoredon=le{dmax}&_count=200"
                    ));
                } else {
                    push_step(format!("MedicationRequest?patient={pid}&_count=200"));
                }
            }
            "MedicationAdministration" => {
                if let Some((dmin, dmax)) = span {
                    push_step(format!(
                        "MedicationAdministration?patient={pid}&effective-time=ge{dmin}&effective-time=le{dmax}&_count=200"
                    ));
                } else {
                    push_step(format!("MedicationAdministration?patient={pid}&_count=200"));
                }
            }
            "MedicationDispense" => {
                push_step(format!("MedicationDispense?patient={pid}&_count=200"));
            }
            "DiagnosticReport" => {
                if let Some((dmin, dmax)) = span {
                    push_step(format!(
                        "DiagnosticReport?patient={pid}&date=ge{dmin}&date=le{dmax}&_count=100"
                    ));
                } else {
                    push_step(format!("DiagnosticReport?patient={pid}&_count=100"));
                }
            }
            "DocumentReference" => {
                push_step(format!(
                    "DocumentReference?patient={pid}&category=clinical-note&_count=100"
                ));
                for did in &doc_ids {
                    push_step(format!("Binary/{did}-b0"));
                }
            }
            // Standard FHIR single-resource REST reads for non-patient-indexed linked resources
            "Location" | "Specimen" | "Organization" | "Practitioner" | "Medication" => {
                let mut sorted_ids = ids.clone();
                sorted_ids.sort();
                sorted_ids.dedup();
                for id in sorted_ids {
                    push_step(format!("{rt}/{id}"));
                }
            }
            _ => {
                push_step(format!("{rt}?patient={pid}&_count=200"));
            }
        }
    }

    if !tier2_steps.is_empty() {
        set_reference_steps(row, tier2_steps.clone());
        if task_replays_all_three_profiles(row, chart) {
            return Ok(false);
        }
    }

    // Tier 3: Only for any remaining unexposed evidence refs (e.g. >200 resources in one date span),
    // try exact-day clinical queries first, then fall back to individual REST read / batched `_id=` ONLY for stragglers!
    let missing_refs = find_unexposed_evidence_across_profiles(row, chart);
    if !missing_refs.is_empty() {
        let mut exact_day_steps = tier2_steps.clone();
        let mut exact_seen = tier2_seen.clone();
        for mref in &missing_refs {
            if let Some((rt, _)) = mref.split_once('/') {
                if let Some(res) = chart.get_by_ref(mref) {
                    if let Some(pt) = &res.primary_time {
                        let d = &pt.local_date;
                        let cand_q = match rt {
                            "Observation" => primary_code(&res.to_value()).map(|c| {
                                format!("Observation?patient={pid}&code={c}&date=ge{d}&date=le{d}&_count=200")
                            }),
                            "MedicationAdministration" => Some(format!(
                                "MedicationAdministration?patient={pid}&effective-time=ge{d}&effective-time=le{d}&_count=200"
                            )),
                            "MedicationRequest" => Some(format!(
                                "MedicationRequest?patient={pid}&authoredon=ge{d}&authoredon=le{d}&_count=200"
                            )),
                            "Procedure" => Some(format!(
                                "Procedure?patient={pid}&date=ge{d}&date=le{d}&_count=200"
                            )),
                            "Encounter" => Some(format!(
                                "Encounter?patient={pid}&date=ge{d}&date=le{d}&_count=200"
                            )),
                            _ => None,
                        };
                        if let Some(q) = cand_q {
                            if exact_seen.insert(q.clone()) {
                                exact_day_steps.push(json!({"method": "GET", "path": q}));
                            }
                        }
                    }
                }
            }
        }
        if exact_day_steps.len() > tier2_steps.len() {
            set_reference_steps(row, exact_day_steps.clone());
            if task_replays_all_three_profiles(row, chart) {
                return Ok(false);
            }
            tier2_steps = exact_day_steps;
            tier2_seen = exact_seen;
        }
    }

    // Final unavoidable straggler fallback (e.g. >200 records on the exact same day)
    let still_missing = find_unexposed_evidence_across_profiles(row, chart);
    let fallback_refs = if still_missing.is_empty() {
        ev_refs
    } else {
        still_missing
    };
    let mut miss_by_rt: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for rstr in fallback_refs {
        if let Some((rt, id)) = rstr.split_once('/') {
            miss_by_rt
                .entry(rt.to_string())
                .or_default()
                .push(id.to_string());
        }
    }
    let mut used_direct_id = false;
    for (rt, mut ids) in miss_by_rt {
        ids.sort();
        ids.dedup();
        if ids.len() <= 4 {
            for id in ids {
                let p = format!("{rt}/{id}");
                if tier2_seen.insert(p.clone()) {
                    tier2_steps.push(json!({"method": "GET", "path": p}));
                }
            }
        } else {
            used_direct_id = true;
            for chunk in ids.chunks(40) {
                let path = format!("{rt}?_id={}&_count=50", chunk.join(","));
                if tier2_seen.insert(path.clone()) {
                    tier2_steps.push(json!({"method": "GET", "path": path}));
                }
            }
        }
    }
    for did in &doc_ids {
        let p = format!("Binary/{did}-b0");
        if tier2_seen.insert(p.clone()) {
            tier2_steps.push(json!({"method": "GET", "path": p}));
        }
    }
    set_reference_steps(row, tier2_steps);
    Ok(used_direct_id)
}

fn set_reference_steps(row: &mut Value, steps: Vec<Value>) {
    if let Some(obj) = row.as_object_mut() {
        obj.insert("reference_calls".into(), json!(steps.len()));
        obj.insert("reference_steps".into(), Value::Array(steps));
    }
}

fn find_unexposed_evidence_across_profiles(row: &Value, chart: &Arc<ChartIndex>) -> Vec<String> {
    let Ok(task) = serde_json::from_value::<TaskSpec>(row.clone()) else {
        return Vec::new();
    };
    let mut missing: AHashSet<String> = AHashSet::new();
    for prof in [
        ServerProfileKind::HapiStock,
        ServerProfileKind::EpicLike,
        ServerProfileKind::OracleLike,
    ] {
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
        let mut ep = Episode::new(task.id.clone(), task.clone(), Arc::clone(chart), cfg, vec![]);
        for step in &task.reference_steps {
            exec_reference_step(&mut ep, step);
        }
        let seen = ep.exposure.seen_refs();
        for ev in &task.gold.evidence {
            if !seen.contains(ev) {
                missing.insert(ev.clone());
            }
        }
    }
    let mut out: Vec<String> = missing.into_iter().collect();
    out.sort();
    out
}

fn task_replays_all_three_profiles(row: &Value, chart: &Arc<ChartIndex>) -> bool {
    let Ok(task) = serde_json::from_value::<TaskSpec>(row.clone()) else {
        return false;
    };
    for prof in [
        ServerProfileKind::HapiStock,
        ServerProfileKind::EpicLike,
        ServerProfileKind::OracleLike,
    ] {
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
        let mut ep = Episode::new(task.id.clone(), task.clone(), Arc::clone(chart), cfg, vec![]);
        for step in &task.reference_steps {
            exec_reference_step(&mut ep, step);
        }
        let final_json =
            json!({"answer": task.gold.answer, "evidence": task.gold.evidence}).to_string();
        if !ep.grade(Some(&final_json)).strict_success {
            return false;
        }
    }
    true
}

fn extract_first_f64(s: &str) -> Option<f64> {
    if let Ok(v) = s.trim().parse::<f64>() {
        if v.is_finite() {
            return Some(v);
        }
    }
    static NUM_RE: OnceLock<Regex> = OnceLock::new();
    let re = NUM_RE.get_or_init(|| Regex::new(r"-?\d+(?:\.\d+)?").unwrap());
    re.find(s)
        .and_then(|m| m.as_str().parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

fn extract_first_ymd(s: &str) -> Option<String> {
    static YMD_RE: OnceLock<Regex> = OnceLock::new();
    let re = YMD_RE.get_or_init(|| Regex::new(r"\b\d{4}-\d{2}-\d{2}\b").unwrap());
    re.find(s).map(|m| m.as_str().to_string())
}

/// Compile a deterministic `answer_spec` from a `data/mimic-notes/answer-keys/*.jsonl` entry
/// and verify BOTH `matches_spec(gold) == true` AND `!matches_spec(wrong_answer)` across ALL types
/// (`boolean`, `number`, `date`, `keywords`)!
pub fn compile_verified_note_answer_spec(
    krow: &Value,
    as_of: &str,
) -> Option<(Value, Value, String)> {
    let key = krow.get("key")?;
    let ktype = key.get("type").and_then(Value::as_str)?;
    let ans_str = krow.get("answer").and_then(Value::as_str)?;
    let wrong_str = krow.get("wrong_answer").and_then(Value::as_str).unwrap_or("").trim();
    let opts = MatchOptions::default();

    match ktype {
        "boolean" => {
            let b = key.get("boolean").and_then(Value::as_bool)?;
            let gold = json!({"answer": b});
            let spec = json!({
                "rule": "object",
                "fields": {"answer": {"rule": "boolean", "value": b}}
            });
            let wrong_val = json!({"answer": !b});
            if matches_spec(&spec, &gold, None, opts) && !matches_spec(&spec, &wrong_val, None, opts)
            {
                return Some((
                    gold,
                    spec,
                    "Reply with JSON {\"answer\": {\"answer\": boolean}, \"evidence\": [\"DocumentReference/<id>\"]}.".into(),
                ));
            }
            None
        }
        "number" => {
            if wrong_str.is_empty() {
                return None;
            }
            let num = key.get("number").and_then(Value::as_f64)?;
            let tol = key.get("tolerance").and_then(Value::as_f64).unwrap_or(0.0);
            let mut nspec = json!({"rule": "number", "value": num, "decimals": 2});
            if tol > 0.0 {
                nspec["tolerance"] = json!(tol);
            }
            let gold = json!({"value": num});
            let spec = json!({"rule": "object", "fields": {"value": nspec}});
            if !matches_spec(&spec, &gold, None, opts) {
                return None;
            }
            // Enforce `!matches_spec(wrong_answer)` against BOTH parsed numeric value AND raw string!
            if matches_spec(&spec, &json!({"value": wrong_str}), None, opts) {
                return None;
            }
            if let Some(wnum) = extract_first_f64(wrong_str) {
                if matches_spec(&spec, &json!({"value": wnum}), None, opts) {
                    return None;
                }
            }
            Some((
                gold,
                spec,
                "Reply with JSON {\"answer\": {\"value\": number}, \"evidence\": [\"DocumentReference/<id>\"]}.".into(),
            ))
        }
        "date" => {
            if wrong_str.is_empty() {
                return None;
            }
            let d = key.get("date").and_then(Value::as_str)?;
            if d.len() < 10 {
                return None;
            }
            let d10 = &d[..10];
            let gold = json!({"date": d10});
            let spec = json!({
                "rule": "object",
                "fields": {"date": {"rule": "date", "value": d10, "as_of": as_of}}
            });
            if !matches_spec(&spec, &gold, None, opts) {
                return None;
            }
            // Enforce `!matches_spec(wrong_answer)` against BOTH extracted YYYY-MM-DD AND raw string!
            if matches_spec(&spec, &json!({"date": wrong_str}), None, opts) {
                return None;
            }
            if let Some(wd) = extract_first_ymd(wrong_str) {
                if matches_spec(&spec, &json!({"date": wd}), None, opts) {
                    return None;
                }
            }
            Some((
                gold,
                spec,
                "Reply with JSON {\"answer\": {\"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"DocumentReference/<id>\"]}.".into(),
            ))
        }
        "keywords" => {
            if ans_str.is_empty() || ans_str.len() > 220 || wrong_str.is_empty() {
                return None;
            }
            let gold = json!({"finding": ans_str});
            let spec = json!({
                "rule": "object",
                "fields": {"finding": {"rule": "text", "value": ans_str, "recorded": true}}
            });
            let wrong_val = json!({"finding": wrong_str});
            if matches_spec(&spec, &gold, None, opts) && !matches_spec(&spec, &wrong_val, None, opts)
            {
                return Some((
                    gold,
                    spec,
                    "Reply with JSON {\"answer\": {\"finding\": string}, \"evidence\": [\"DocumentReference/<id>\"]}.".into(),
                ));
            }
            None
        }
        _ => None,
    }
}

fn decode_shard_docrefs(chart: &ChartIndex) -> AHashMap<String, (String, String)> {
    let mut out = AHashMap::new();
    let Some(idxs) = chart.by_type.get(&ResourceType::DocumentReference) else {
        return out;
    };
    for &idx in idxs {
        let res = chart.get(idx);
        let val = res.to_value();
        let date = res
            .primary_time
            .as_ref()
            .map(|t| t.local_date.clone())
            .unwrap_or_else(|| "2180-01-01".into());
        if let Some(b64) = val
            .pointer("/content/0/attachment/data")
            .and_then(Value::as_str)
        {
            if let Ok(bytes) = B64.decode(b64) {
                if let Ok(text) = String::from_utf8(bytes) {
                    out.insert(res.full_ref.clone(), (text, date));
                }
            }
        }
    }
    out
}

/// Verify that the fact ledger's `quote` genuinely matches the actual decoded base64 `DocumentReference` text in the shard!
fn verify_quote_in_note(quote: &str, decoded_note: &str) -> bool {
    let qn = norm(quote);
    if qn.len() < 4 {
        return false;
    }
    let dn = norm(decoded_note);
    if dn.contains(&qn) {
        return true;
    }
    let q_toks: Vec<&str> = qn
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 3)
        .collect();
    if q_toks.is_empty() {
        return false;
    }
    let hits = q_toks.iter().filter(|t| dn.contains(**t)).count();
    (hits as f64 / q_toks.len() as f64) >= 0.85
}

/// Conservative overlap guard for cross-patient claim swapping: returns true if `claim`
/// appears in or shares >= 45% of its informative content tokens with `decoded_note`.
fn claim_overlaps_note(claim: &str, decoded_note: &str) -> bool {
    if verify_quote_in_note(claim, decoded_note) {
        return true;
    }
    let cn = norm(claim);
    let dn = norm(decoded_note);
    if cn.len() < 4 || dn.contains(&cn) {
        return true;
    }
    let content_toks: Vec<&str> = cn
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| {
            t.len() >= 4
                && !matches!(
                    *t,
                    "with"
                        | "from"
                        | "that"
                        | "this"
                        | "about"
                        | "after"
                        | "before"
                        | "patient"
                        | "during"
                        | "admission"
                        | "discharge"
                        | "prior"
                        | "since"
                        | "days"
                        | "weeks"
                        | "months"
                        | "years"
                        | "daily"
                        | "home"
                        | "without"
                )
        })
        .collect();
    if content_toks.is_empty() {
        return true;
    }
    let hits = content_toks.iter().filter(|t| dn.contains(**t)).count();
    (hits as f64 / content_toks.len() as f64) >= 0.45
}

fn find_chart_latest_days(chart: &ChartIndex) -> Option<i64> {
    chart
        .resources
        .iter()
        .filter_map(|r| r.primary_time.as_ref().and_then(|t| parse_ymd_days(&t.local_date)))
        .max()
}

fn find_chart_latest_encounter(chart: &ChartIndex) -> Option<(String, String)> {
    let idxs = chart.by_type.get(&ResourceType::Encounter)?;
    let mut best: Option<(i64, String, String)> = None;
    for &idx in idxs {
        let r = chart.get(idx);
        let ms = r.primary_time.as_ref().map(|t| t.start_ms).unwrap_or(0);
        let ymd = r
            .primary_time
            .as_ref()
            .map(|t| t.local_date.clone())
            .unwrap_or_else(|| "2180-01-01".into());
        if best.as_ref().is_none_or(|b| ms > b.0) {
            best = Some((ms, r.full_ref.clone(), ymd));
        }
    }
    best.map(|(_, r, d)| (r, d))
}

fn count_pos_fam_with_neg_contract(tasks: &[Value]) -> usize {
    let mut neg_contracts: AHashMap<String, AHashSet<String>> = AHashMap::new();
    let mut pos_contracts: AHashMap<String, AHashSet<String>> = AHashMap::new();
    for t in tasks {
        let fam = t.get("family").and_then(Value::as_str).unwrap_or("");
        let contract = t
            .get("answer_contract")
            .and_then(Value::as_str)
            .unwrap_or("");
        if t.get("negative").and_then(Value::as_bool) == Some(true) {
            neg_contracts
                .entry(fam.to_string())
                .or_default()
                .insert(contract.to_string());
        } else {
            pos_contracts
                .entry(fam.to_string())
                .or_default()
                .insert(contract.to_string());
        }
    }
    neg_contracts
        .iter()
        .filter(|(fam, ncs)| {
            pos_contracts
                .get(*fam)
                .is_some_and(|pcs| !ncs.is_disjoint(pcs))
        })
        .count()
}

fn count_singleton_twin_ids(tasks: &[Value]) -> usize {
    let mut counts: AHashMap<String, usize> = AHashMap::new();
    for t in tasks {
        if let Some(tid) = t.get("twin_id").and_then(Value::as_str) {
            if !tid.is_empty() {
                *counts.entry(tid.to_string()).or_default() += 1;
            }
        }
    }
    counts.values().filter(|&&c| c < 2).count()
}

fn family_modal_share_pct(tasks: &[Value], family: &str) -> f64 {
    let mut counts: AHashMap<String, usize> = AHashMap::new();
    let mut tot = 0usize;
    for t in tasks {
        if t.get("family").and_then(Value::as_str) == Some(family) {
            tot += 1;
            let k = canonical_json_string(t.pointer("/gold/answer").unwrap_or(&Value::Null));
            *counts.entry(k).or_default() += 1;
        }
    }
    if tot == 0 {
        return 0.0;
    }
    let top = counts.values().copied().max().unwrap_or(0);
    (1000.0 * top as f64 / tot as f64).round() / 10.0
}

fn max_modal_share_over_non_negative_families(tasks: &[Value]) -> f64 {
    let mut by_fam: AHashMap<String, AHashMap<String, usize>> = AHashMap::new();
    for t in tasks {
        if t.get("negative").and_then(Value::as_bool) == Some(true) {
            continue;
        }
        let ans = t.pointer("/gold/answer").unwrap_or(&Value::Null);
        if is_boolean_answer(ans) {
            continue;
        }
        let fam = t
            .get("family")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let k = canonical_json_string(ans);
        *by_fam.entry(fam).or_default().entry(k).or_default() += 1;
    }
    let mut worst = 0.0f64;
    for map in by_fam.values() {
        let tot: usize = map.values().sum();
        let top: usize = map.values().copied().max().unwrap_or(0);
        if tot >= 4 {
            let pct = (1000.0 * top as f64 / tot as f64).round() / 10.0;
            if pct > worst {
                worst = pct;
            }
        }
    }
    worst
}

fn read_jsonl_values(path: &Path) -> Result<Vec<Value>, String> {
    let f = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let r = BufReader::new(f);
    let mut out = Vec::new();
    for (i, line_res) in r.lines().enumerate() {
        let line = line_res.map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(t)
            .map_err(|e| format!("JSON {}:{}: {e}", path.display(), i + 1))?;
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixes_balance_mimic_tier_40pct_modal_leak_across_all_families() {
        // Tests BOTH `icu_central_line_days` AND arbitrary non-negative families (e.g. `ed_return_after_discharge`)!
        let rows = vec![
            json!({"id": "t1", "family": "icu_central_line_days", "gold": {"answer": {"central_line_days": 0}}}),
            json!({"id": "t2", "family": "icu_central_line_days", "gold": {"answer": {"central_line_days": 0}}}),
            json!({"id": "t3", "family": "icu_central_line_days", "gold": {"answer": {"central_line_days": 4}}}),
            json!({"id": "t4", "family": "icu_central_line_days", "gold": {"answer": {"central_line_days": 8}}}),
            json!({"id": "t5", "family": "icu_central_line_days", "gold": {"answer": {"central_line_days": 12}}}),
            json!({"id": "e1", "family": "ed_return_after_discharge", "gold": {"answer": {"days": 2}}}),
            json!({"id": "e2", "family": "ed_return_after_discharge", "gold": {"answer": {"days": 2}}}),
            json!({"id": "e3", "family": "ed_return_after_discharge", "gold": {"answer": {"days": 5}}}),
            json!({"id": "e4", "family": "ed_return_after_discharge", "gold": {"answer": {"days": 9}}}),
            json!({"id": "e5", "family": "ed_return_after_discharge", "gold": {"answer": {"days": 14}}}),
        ];
        assert_eq!(family_modal_share_pct(&rows, "icu_central_line_days"), 40.0);
        assert_eq!(
            family_modal_share_pct(&rows, "ed_return_after_discharge"),
            40.0
        );
        let (balanced, dropped) = enforce_modal_cap_25pct(rows, "dev");
        assert_eq!(dropped, 2);
        assert_eq!(balanced.len(), 8);
        assert!(family_modal_share_pct(&balanced, "icu_central_line_days") <= 25.0);
        assert!(family_modal_share_pct(&balanced, "ed_return_after_discharge") <= 25.0);
        assert!(max_modal_share_over_non_negative_families(&balanced) <= 25.0);
    }

    #[test]
    fn scrub_mimic_prompt_eliminates_all_no_hint_lint_leaks() {
        let dirty_prompts = [
            "As of 2180-05-01 (chart of Patient/00112233-4455-6677-8899-aabbccddeeff, most recent encounter 2180-04-20), check for any Lactate (item code 50813) Observation results.",
            "Check whether any Consult note (LOINC 11488-4) DocumentReference exists for Patient/abc-123.",
            "How many procedures were documented during the observation/same-day surgery encounter for Condition/c1?",
            "Verify whether the claim is confirmed or a false_premise based on MedicationRequest authoredOn and effectiveDateTime.",
        ];
        for p in dirty_prompts {
            let cleaned = scrub_mimic_prompt(p);
            let issues = check_prompt_no_hint_lint(&cleaned);
            assert!(
                issues.is_empty(),
                "scrub_mimic_prompt left lint issues {issues:?}\norig: {p}\ncleaned: {cleaned}"
            );
        }
    }

    #[test]
    fn compile_verified_note_answer_spec_rejects_wrong_answer_on_number_and_date() {
        // Number: wrong_answer within tolerance MUST be rejected!
        let bad_num = json!({
            "key": {"type": "number", "number": 45.0, "tolerance": 5.0},
            "answer": "45%",
            "wrong_answer": "48%"
        });
        assert!(compile_verified_note_answer_spec(&bad_num, "2180-05-01").is_none());

        // Number: distinct wrong_answer outside tolerance MUST pass!
        let good_num = json!({
            "key": {"type": "number", "number": 45.0, "tolerance": 2.0},
            "answer": "45%",
            "wrong_answer": "60%"
        });
        assert!(compile_verified_note_answer_spec(&good_num, "2180-05-01").is_some());

        // Date: wrong_answer matching gold date MUST be rejected!
        let bad_date = json!({
            "key": {"type": "date", "date": "2180-04-12"},
            "answer": "2180-04-12",
            "wrong_answer": "2180-04-12 (discharge)"
        });
        assert!(compile_verified_note_answer_spec(&bad_date, "2180-05-01").is_none());

        // Date: distinct wrong_answer date MUST pass!
        let good_date = json!({
            "key": {"type": "date", "date": "2180-04-12"},
            "answer": "2180-04-12",
            "wrong_answer": "2180-04-20"
        });
        assert!(compile_verified_note_answer_spec(&good_date, "2180-05-01").is_some());
    }
}
