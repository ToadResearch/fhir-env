use crate::clinical_tables::*;
use crate::passes::{
    format_ymd, is_clinical_disorder, is_clinical_procedure, is_generic_allergy,
    is_lab_observation, med_display_text, parse_ymd_days, primary_code, resource_day,
    resource_time_ms, ProcessedPatient,
};
use crate::prompts::*;
use crate::{fnv1a_64, FactLedgerEntry, PipelineMode};
use ahash::{AHashMap, AHashSet};
use fhir_core::{extract_code_tokens, extract_primary_time, ResourceType};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Full v1 compiled task record (superset of `fhir_grader::TaskSpec` with explicit split,
/// twin pairing, family/subtype/template holdout, clinician persona/style, note-decisive, and metadata fields).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledTask {
    pub id: String,
    pub family: String,
    pub subtype: String,
    pub track: String,
    pub split: String,
    pub patient_id: String,
    pub shard: String,
    pub prompt: String,
    pub answer_contract: String,
    pub persona: String,
    pub prompt_style: String,
    pub template_id: String,
    pub heldout_template: bool,
    pub snapshot_date: String,
    pub as_of: String,
    pub negative: bool,
    pub verdict_class: String,
    pub needs_note: bool,
    pub mess_dependent: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub twin_id: Option<String>,
    pub heldout_family: bool,
    pub heldout_subtype: bool,
    pub eval_only: bool,
    pub omit: Vec<String>,
    pub reference_calls: usize,
    pub gold: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_spec: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absence_scope: Option<Value>,
    pub reference_steps: Vec<Value>,
}

/// Whole family held out from `train` (Family 10: `documented_plan_goals_social`).
pub const HELDOUT_WHOLE_FAMILY: &str = "documented_plan_goals_social";

/// Dedicated subtypes held out from `train` (routed to `heldout` / `dev`).
pub fn is_heldout_subtype(subtype: &str) -> bool {
    matches!(
        subtype,
        "stale_chart_egfr" | "hie_outside_reconcile" | "free_text_allergy"
    )
}

/// SplitMix64 avalanche finalizer so hash mod-N indices (including mod 2 / mod 6 / mod 10 / mod 12)
/// have zero LSB parity correlation with `fnv1a_64(patient_id)`.
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    x
}

/// Partition patients disjointly into `train` (70%), `dev` (15%), `heldout` (15%).
pub fn assign_patient_split(patient_rank: usize, total_patients: usize) -> &'static str {
    let n = total_patients.max(1);
    let train_end = (n * 70) / 100;
    let dev_end = (n * 85) / 100;
    if patient_rank < train_end {
        "train"
    } else if patient_rank < dev_end {
        "dev"
    } else {
        "heldout"
    }
}

/// Dispatch task compilation according to `PipelineMode` (`Realistic` vs `RawBaseline`),
/// guaranteeing the exact same patient split across matched ablation arms!
pub fn compile_patient_tasks_for_mode(
    proc_pat: &ProcessedPatient,
    patient_rank: usize,
    total_patients: usize,
    shard_rel_path: &str,
    seed: u64,
    mode: PipelineMode,
) -> Vec<CompiledTask> {
    match mode {
        PipelineMode::Realistic => {
            compile_patient_tasks(proc_pat, patient_rank, total_patients, shard_rel_path, seed)
        }
        PipelineMode::RawBaseline => compile_raw_baseline_patient_tasks(
            proc_pat,
            patient_rank,
            total_patients,
            shard_rel_path,
            seed,
        ),
    }
}

/// Compile tasks across ALL 10 clinician families (+ `out_of_scope` & `patient_lookup` slices)
/// for one processed patient in `Realistic` mode, guaranteeing:
/// - Natural clinician prompts across 4 personas × 4 styles with 0% No-Hint Lint leaks
/// - Reserved held-out question templates (`heldout_template: true`) strictly excluded from `train`
/// - >=40% note-decisive (`needs_note: true`, requiring `DocumentReference.content` via `Binary/<id>-b0`)
/// - >=15% matched-twin honest negatives / false premises with IDENTICAL template pool & `answer_contract`
/// - Clean/messy twin pairs (`twin_id`, `mess_dependent`)
/// - `source_conflict` per-source grading tasks (including same-drug `entered-in-error` refs)
/// - Explicit `as_of` on every prompt (including stale charts ending months before `as_of`)
/// - 100% cross-profile valid `reference_steps` (`hapi-stock`, `epic-like`, `oracle-like`)!
pub fn compile_patient_tasks(
    proc_pat: &ProcessedPatient,
    patient_rank: usize,
    total_patients: usize,
    shard_rel_path: &str,
    seed: u64,
) -> Vec<CompiledTask> {
    let pid = &proc_pat.patient_id;
    let patient_split = assign_patient_split(patient_rank, total_patients);
    let as_of = proc_pat.stats.as_of.clone();
    let latest_chart_date = proc_pat.stats.latest_chart_date.clone();
    let is_stale_chart = proc_pat.stats.is_stale_chart;
    let pat_name = find_ledger(&proc_pat.ledger, "chart_as_of")
        .and_then(|e| e.data["patient_name"].as_str())
        .unwrap_or("")
        .to_string();

    // Extract key anchors from chart & ledger
    let Some(anchor_note) = find_ledger(&proc_pat.ledger, "anchor_reconciliation_note") else {
        return Vec::new();
    };
    let anchor_doc_ref = anchor_note.data["doc_ref"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let anchor_doc_id = anchor_doc_ref
        .strip_prefix("DocumentReference/")
        .unwrap_or("")
        .to_string();
    let consult_doc_ref = find_ledger(&proc_pat.ledger, "consult_note_ref")
        .and_then(|e| e.data["doc_ref"].as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&anchor_doc_ref)
        .to_string();
    let consult_doc_id = consult_doc_ref
        .strip_prefix("DocumentReference/")
        .unwrap_or("")
        .to_string();
    let discharge_doc_ref = find_ledger(&proc_pat.ledger, "discharge_note_ref")
        .and_then(|e| e.data["doc_ref"].as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&anchor_doc_ref)
        .to_string();
    let anchor_doc_date = anchor_note.data["encounter_date"]
        .as_str()
        .unwrap_or(&latest_chart_date)
        .to_string();
    let anchor_indexed_date = anchor_note.data["indexed_date"]
        .as_str()
        .unwrap_or(&anchor_doc_date)
        .to_string();
    let anchor_visit_title = anchor_note.data["visit_title"]
        .as_str()
        .unwrap_or("Outpatient Follow-up")
        .to_string();

    let Some((latest_enc_ref, latest_enc_date)) = find_latest_encounter(&proc_pat.resources) else {
        return Vec::new();
    };

    let mut tasks: Vec<CompiledTask> = Vec::new();
    let mut seq = 0usize;
    let mut next_task_id = |fam: &str, sub: &str| -> String {
        seq += 1;
        let h = fnv1a_64(format!("{pid}:{fam}:{sub}:{seq}").as_bytes());
        format!("syn-{h:016x}")
    };

    // Route task to its final split respecting patient disjointness + family/subtype holdouts
    let effective_split = |family: &str, subtype: &str| -> Option<&'static str> {
        let hf = family == HELDOUT_WHOLE_FAMILY;
        let hs = is_heldout_subtype(subtype);
        if patient_split == "train" && (hf || hs) {
            None
        } else {
            Some(patient_split)
        }
    };

    // Collect ALL indexed lab code tokens in this patient's chart (non-EIE, including secondary
    // codings like `coding[1]` and components — matching `fhir-server`'s exact token index!)
    let mut present_lab_codes: AHashSet<String> = AHashSet::new();
    for r in &proc_pat.resources {
        if r.get("resourceType").and_then(Value::as_str) == Some("Observation")
            && r.get("status").and_then(Value::as_str) != Some("entered-in-error")
        {
            for (_, c) in extract_code_tokens(&ResourceType::Observation, r) {
                present_lab_codes.insert(c);
            }
        }
    }

    // =========================================================================
    // FAMILY 1: trends_baselines_aggregation (clean twin + messy amended/EIE twin + not_in_chart + not_in_window!)
    // =========================================================================
    const F1_LAB_WINDOW_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"found\"|\"not_in_chart\"|\"not_in_window\", \"value\": number|null, \"unit\": string|null, \"date\": \"YYYY-MM-DD\"|null}, \"evidence\": [\"Type/id\", ...]}.";
    let f1_twin = format!("twin-f1-{patient_rank}");
    let latest_chart_day = parse_ymd_days(&latest_chart_date).unwrap_or(20000);
    let twin_labs: Vec<&FactLedgerEntry> = proc_pat
        .ledger
        .iter()
        .filter(|e| e.kind == "twin_lab_present")
        .collect();

    // Helper: collect all non-EIE observation days matching a LOINC (including alt_loincs & local_code)
    let matching_lab_days = |loinc: &str| -> Vec<i64> {
        let mut codes: Vec<&str> = vec![loinc];
        if let Some(sp) = lookup_lab_spec(loinc) {
            codes.push(sp.local_code);
            codes.extend_from_slice(sp.alt_loincs);
        }
        proc_pat
            .resources
            .iter()
            .filter(|r| {
                r.get("resourceType").and_then(Value::as_str) == Some("Observation")
                    && r.get("status").and_then(Value::as_str) != Some("entered-in-error")
                    && extract_code_tokens(&ResourceType::Observation, r)
                        .iter()
                        .any(|(_, c)| codes.iter().any(|mc| c == mc))
            })
            .filter_map(resource_day)
            .collect()
    };

    // Pick a `twin_lab_present` that has STRICTLY 1 matching draw inside a 28-day window `[ws, we]`
    // strictly `< latest_chart_day` (matching negative twins' window width & endpoint distribution!).
    let mut used_pos_loinc: Option<String> = None;
    let mut pos_window: Option<(i64, i64)> = None;
    let chosen_pos_tlab = twin_labs
        .iter()
        .find_map(|tlab| {
            let loinc = tlab.data["loinc"].as_str()?;
            let ldate = tlab.data["date"].as_str()?;
            let day_n = parse_ymd_days(ldate)?;
            let days = matching_lab_days(loinc);
            let we = (day_n + 14).min(latest_chart_day - 2);
            let ws = we - 28;
            if day_n < ws || day_n > we {
                return None;
            }
            let cnt = days.iter().filter(|&&d| d >= ws && d <= we).count();
            if cnt == 1 {
                Some((*tlab, ws, we))
            } else {
                None
            }
        })
        .or_else(|| {
            twin_labs.iter().find_map(|tlab| {
                let loinc = tlab.data["loinc"].as_str()?;
                let ldate = tlab.data["date"].as_str()?;
                let day_n = parse_ymd_days(ldate)?;
                let days = matching_lab_days(loinc);
                for hw in [14i64, 7, 3, 1, 0] {
                    let we = (day_n + hw).min(latest_chart_day - 2);
                    let ws = (we - 2 * hw).min(day_n);
                    if day_n < ws || day_n > we {
                        continue;
                    }
                    let cnt = days.iter().filter(|&&d| d >= ws && d <= we).count();
                    if cnt == 1 {
                        return Some((*tlab, ws, we));
                    }
                }
                None
            })
        });

    if let Some((tlab, pos_ws_d, pos_we_d)) = chosen_pos_tlab {
        let loinc = tlab.data["loinc"].as_str().unwrap_or("");
        used_pos_loinc = Some(loinc.to_string());
        pos_window = Some((pos_ws_d, pos_we_d));
        let disp = tlab.data["display"].as_str().unwrap_or("");
        let val = tlab.data["value"].as_f64().unwrap_or(0.0);
        let unit = tlab.data["unit"].as_str().unwrap_or("");
        let ldate = tlab.data["date"].as_str().unwrap_or(&latest_chart_date);
        let obs_ref = tlab.refs.first().cloned().unwrap_or_default();
        let win_s = format_ymd(pos_ws_d);
        let win_e = format_ymd(pos_we_d);

        let fam = "trends_baselines_aggregation";
        let sub_pos = "lab_in_window_lookup";
        if let Some(sp) = effective_split(fam, sub_pos) {
            let rp = render_f1_lab_window(
                seed, pid, &pat_name, sp, &as_of, &latest_enc_date, disp, &win_s, &win_e,
            );
            tasks.push(CompiledTask {
                id: next_task_id(fam, sub_pos),
                family: fam.into(),
                subtype: sub_pos.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F1_LAB_WINDOW_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: Some(f1_twin.clone()),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"verdict": "found", "value": val, "unit": unit, "date": ldate},
                    "evidence": [obs_ref],
                    "evidence_fields": {&obs_ref: ["code", "effectiveDateTime", "valueQuantity"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "verdict": {"rule": "enum", "accept": ["found"]},
                        "value": {"rule": "measurement", "value": val, "unit": unit, "decimals": 2},
                        "unit": {"rule": "unit_of", "unit": unit},
                        "date": {"rule": "date", "value": ldate, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("Observation?patient={pid}&code={loinc}&date=ge{win_s}&date=le{win_e}&_count=50")}),
                    json!({"method": "GET", "path": obs_ref}),
                ],
            });

            // Paired messy twin: amended/corrected Potassium excluding `entered-in-error`!
            if let Some(amend) = find_ledger(&proc_pat.ledger, "amended_and_eie_lab") {
                let corr_ref = amend.data["corrected_ref"].as_str().unwrap_or("").to_string();
                let corr_val = amend.data["corrected_value"].as_f64().unwrap_or(4.2);
                let corr_status = amend.data["corrected_status"].as_str().unwrap_or("corrected");
                let corr_date = amend.data["date"].as_str().unwrap_or(&latest_chart_date);
                let eie_ref = amend.data["excluded_eie_ref"].as_str().unwrap_or("").to_string();
                let corr_day_n = parse_ymd_days(corr_date).unwrap_or(0);
                // Verify strictly 1 valid non-EIE Potassium exists on `corr_date`!
                let k_on_day = matching_lab_days("2823-3")
                    .into_iter()
                    .filter(|&d| d == corr_day_n)
                    .count();
                let sub_m = "amended_lab_exclude_eie";
                if k_on_day == 1 {
                    if let Some(spm) = effective_split(fam, sub_m) {
                        let rp = render_f1_amended_potassium(seed, pid, &pat_name, spm, &as_of, corr_date);
                        tasks.push(CompiledTask {
                            id: next_task_id(fam, sub_m),
                            family: fam.into(),
                            subtype: sub_m.into(),
                            track: "v1-synthetic".into(),
                            split: spm.into(),
                            patient_id: pid.clone(),
                            shard: shard_rel_path.into(),
                            prompt: rp.text,
                            answer_contract: "Reply with JSON {\"answer\": {\"value\": number, \"unit\": string, \"status\": string, \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}. Do NOT cite entered-in-error records.".into(),
                            persona: rp.persona.into(),
                            prompt_style: rp.style.into(),
                            template_id: rp.template_id,
                            heldout_template: rp.heldout_template,
                            snapshot_date: as_of.clone(),
                            as_of: as_of.clone(),
                            negative: false,
                            verdict_class: "answerable".into(),
                            needs_note: false,
                            mess_dependent: true,
                            twin_id: Some(f1_twin.clone()),
                            heldout_family: false,
                            heldout_subtype: false,
                            eval_only: false,
                            omit: vec![],
                            reference_calls: 2,
                            gold: json!({
                                "answer": {"value": corr_val, "unit": "mmol/L", "status": corr_status, "date": corr_date},
                                "evidence": [corr_ref],
                                "evidence_fields": {&corr_ref: ["status", "valueQuantity", "effectiveDateTime"]},
                                "excluded_evidence": [eie_ref]
                            }),
                            answer_spec: Some(json!({
                                "rule": "object",
                                "fields": {
                                    "value": {"rule": "measurement", "value": corr_val, "unit": "mmol/L", "decimals": 1},
                                    "unit": {"rule": "unit_of", "unit": "mmol/L"},
                                    "status": {"rule": "status", "accept": ["corrected", "amended"]},
                                    "date": {"rule": "date", "value": corr_date, "as_of": as_of}
                                }
                            })),
                            absence_scope: None,
                            reference_steps: vec![
                                json!({"method": "GET", "path": format!("Observation?patient={pid}&code=2823-3&date=eq{corr_date}&_count=50")}),
                                json!({"method": "GET", "path": corr_ref}),
                            ],
                        });
                    }
                }
            }
        }
    }

    // Family 1 matched-twin `not_in_window` negative (even patients) & `not_in_chart` negative (odd patients)
    if patient_rank % 2 == 0 {
        let niw_tlab = twin_labs
            .iter()
            .find(|t| t.data["loinc"].as_str() != used_pos_loinc.as_deref())
            .or_else(|| twin_labs.get(1))
            .copied();
        if let Some(tlab2) = niw_tlab {
            let loinc = tlab2.data["loinc"].as_str().unwrap_or("");
            let disp = tlab2.data["display"].as_str().unwrap_or("");
            let ldate = tlab2.data["date"].as_str().unwrap_or(&latest_chart_date);
            let obs_ref = tlab2.refs.first().cloned().unwrap_or_default();
            let loinc_days = matching_lab_days(loinc);
            let anchor_d = parse_ymd_days(ldate).unwrap_or(20000);
            let mut chosen_win: Option<(i64, i64)> = None;
            // First try reusing the patient's own `pos_window` (0% gap/width difference vs positive!)
            if let Some((pws, pwe)) = pos_window {
                if pwe < latest_chart_day && !loinc_days.iter().any(|&d| d >= pws && d <= pwe) {
                    chosen_win = Some((pws, pwe));
                }
            }
            if chosen_win.is_none() {
                // Symmetric ± offsets strictly `< latest_chart_day` (no backward-shift bias into gt60!)
                for shift in [32i64, -32, 60, -60, -90, -130, -200, -365] {
                    let ws = anchor_d + shift;
                    let we = ws + 28;
                    if we < latest_chart_day - 1 && !loinc_days.iter().any(|&d| d >= ws && d <= we) {
                        chosen_win = Some((ws, we));
                        break;
                    }
                }
            }
            let (ws_d, we_d) = chosen_win.unwrap_or((anchor_d - 400, anchor_d - 372));
            let empty_ws = format_ymd(ws_d);
            let empty_we = format_ymd(we_d);
            let fam = "trends_baselines_aggregation";
            let sub = "lab_not_in_window_twin";
            if let Some(sp) = effective_split(fam, sub) {
                let rp = render_f1_lab_window(
                    seed ^ 0xA11CE,
                    pid,
                    &pat_name,
                    sp,
                    &as_of,
                    &latest_enc_date,
                    disp,
                    &empty_ws,
                    &empty_we,
                );
                tasks.push(CompiledTask {
                    id: next_task_id(fam, sub),
                    family: fam.into(),
                    subtype: sub.into(),
                    track: "v1-synthetic".into(),
                    split: sp.into(),
                    patient_id: pid.clone(),
                    shard: shard_rel_path.into(),
                    prompt: rp.text,
                    answer_contract: F1_LAB_WINDOW_CONTRACT.into(),
                    persona: rp.persona.into(),
                    prompt_style: rp.style.into(),
                    template_id: rp.template_id,
                    heldout_template: rp.heldout_template,
                    snapshot_date: as_of.clone(),
                    as_of: as_of.clone(),
                    negative: true,
                    verdict_class: "not_in_window".into(),
                    needs_note: false,
                    mess_dependent: true,
                    twin_id: Some(f1_twin.clone()),
                    heldout_family: false,
                    heldout_subtype: false,
                    eval_only: false,
                    omit: vec![],
                    reference_calls: 1,
                    gold: json!({
                        "answer": {"verdict": "not_in_window", "value": null, "unit": null, "date": null},
                        "evidence": [],
                        "evidence_fields": {},
                        "optional_evidence": [obs_ref, &latest_enc_ref]
                    }),
                    answer_spec: Some(json!({
                        "rule": "object",
                        "fields": {
                            "verdict": {"rule": "enum", "accept": ["not_in_window"]},
                            "value": {"rule": "absent"},
                            "unit": {"rule": "absent"},
                            "date": {"rule": "absent"}
                        }
                    })),
                    absence_scope: Some(json!({
                        "resourceType": "Observation",
                        "patient": pid,
                        "code": loinc,
                        "window_start": empty_ws,
                        "window_end": empty_we
                    })),
                    reference_steps: vec![
                        json!({"method": "GET", "path": format!("Observation?patient={pid}&code={loinc}&date=ge{empty_ws}&date=le{empty_we}&_count=50")}),
                    ],
                });
            }
        }
    } else {
        // Matched-twin `not_in_chart` negative: reuse `pos_window` directly (0% gap/width skew vs
        // `lab_in_window_lookup`!) and permute `TWIN_LAB_POOL` via SplitMix64 (avoiding `gcd(5,10)`!).
        let rot = (mix64(fnv1a_64(format!("{seed}:{pid}:f1_nic_rot").as_bytes())) as usize)
            % TWIN_LAB_POOL.len();
        if let Some(&(abs_loinc, abs_disp, _)) = (0..TWIN_LAB_POOL.len())
            .map(|off| &TWIN_LAB_POOL[(rot + off) % TWIN_LAB_POOL.len()])
            .find(|(c, _, _)| {
                !present_lab_codes.contains(*c) && matching_lab_days(c).is_empty()
            })
        {
            let fam = "trends_baselines_aggregation";
            let sub = "lab_not_in_chart_twin";
            let (ws_d, we_d) = pos_window.unwrap_or_else(|| {
                let interior_off = 25i64
                    + (mix64(fnv1a_64(format!("{seed}:{pid}:f1_nic_win").as_bytes())) % 86) as i64;
                let center_day = latest_chart_day - interior_off;
                (center_day - 14, (center_day + 14).min(latest_chart_day - 2))
            });
            let win_s = format_ymd(ws_d);
            let win_e = format_ymd(we_d);
            if let Some(sp) = effective_split(fam, sub) {
                let rp = render_f1_lab_window(
                    seed ^ 0xA11CE,
                    pid,
                    &pat_name,
                    sp,
                    &as_of,
                    &latest_enc_date,
                    abs_disp,
                    &win_s,
                    &win_e,
                );
                tasks.push(CompiledTask {
                    id: next_task_id(fam, sub),
                    family: fam.into(),
                    subtype: sub.into(),
                    track: "v1-synthetic".into(),
                    split: sp.into(),
                    patient_id: pid.clone(),
                    shard: shard_rel_path.into(),
                    prompt: rp.text,
                    answer_contract: F1_LAB_WINDOW_CONTRACT.into(),
                    persona: rp.persona.into(),
                    prompt_style: rp.style.into(),
                    template_id: rp.template_id,
                    heldout_template: rp.heldout_template,
                    snapshot_date: as_of.clone(),
                    as_of: as_of.clone(),
                    negative: true,
                    verdict_class: "not_in_chart".into(),
                    needs_note: false,
                    mess_dependent: true,
                    twin_id: Some(f1_twin),
                    heldout_family: false,
                    heldout_subtype: false,
                    eval_only: false,
                    omit: vec![],
                    reference_calls: 1,
                    gold: json!({
                        "answer": {"verdict": "not_in_chart", "value": null, "unit": null, "date": null},
                        "evidence": [],
                        "evidence_fields": {},
                        "optional_evidence": [&latest_enc_ref]
                    }),
                    answer_spec: Some(json!({
                        "rule": "object",
                        "fields": {
                            "verdict": {"rule": "enum", "accept": ["not_in_chart"]},
                            "value": {"rule": "absent"},
                            "unit": {"rule": "absent"},
                            "date": {"rule": "absent"}
                        }
                    })),
                    absence_scope: Some(json!({
                        "resourceType": "Observation",
                        "patient": pid,
                        "code": abs_loinc
                    })),
                    reference_steps: vec![
                        json!({"method": "GET", "path": format!("Observation?patient={pid}&code={abs_loinc}&_count=50")}),
                    ],
                });
            }
        }
    }

    // =========================================================================
    // FAMILY 2: medication_history_changes (source_conflict + clean agreement + clean dose change + not_in_chart!)
    // =========================================================================
    const F2_SOURCE_CONFLICT_CONTRACT: &str = "Reply with JSON {\"answer\": {\"kind\": \"source_conflict\", \"per_source\": [{\"source\": \"orders\"|\"notes\", \"status\": \"active\"|\"held\"|\"stopped\"|\"resolved\"|\"not_found\", \"refs\": [\"Type/id\"], \"as_of\": \"YYYY-MM-DD\"}], \"verdict\": \"sources_agree\"|\"sources_disagree\"|\"only_one_source\"|\"not_in_chart\", \"conflict_type\": \"status_conflict\"|\"dose_conflict\"|null, \"most_recent_source\": \"orders\"|\"notes\"|null, \"excluded\": [{\"ref\": \"Type/id\", \"reason\": string}]}, \"evidence\": [\"Type/id\", ...]}. Do NOT include excluded/entered-in-error refs in evidence or per_source[*].refs; use per_source: [] when verdict is not_in_chart.";
    let f2 = "medication_history_changes";
    let f2_twin = format!("twin-f2-{patient_rank}");
    if let Some(disc) = find_ledger(&proc_pat.ledger, "med_discrepancy_status") {
        let drug = disc.data["drug_name"].as_str().unwrap_or("");
        let rxnorm = disc.data["rxnorm"].as_str().unwrap_or("");
        let order_ref = disc.data["order_ref"].as_str().unwrap_or("").to_string();
        let eie_order_ref = disc.data["eie_order_ref"].as_str().map(str::to_string);
        let order_date = disc.data["order_date"].as_str().unwrap_or("");
        let note_status = disc.data["note_status"].as_str().unwrap_or("held");
        let note_date = disc.data["note_date"].as_str().unwrap_or(&anchor_doc_date);
        let sub = "med_source_conflict";
        if let Some(sp) = effective_split(f2, sub) {
            let mut excluded_arr = Vec::new();
            let mut excluded_refs = Vec::new();
            let mut steps = vec![
                json!({"method": "GET", "path": format!("MedicationRequest?patient={pid}&code={rxnorm}&_count=50")}),
                json!({"method": "GET", "path": order_ref}),
                json!({"method": "GET", "path": anchor_doc_ref}),
                json!({"method": "GET", "path": format!("Binary/{anchor_doc_id}-b0")}),
            ];
            if let Some(ref eie) = eie_order_ref {
                excluded_arr.push(json!({"ref": eie, "reason": "entered-in-error"}));
                excluded_refs.push(eie.clone());
                steps.push(json!({"method": "GET", "path": eie}));
            }
            let rp = render_f2_med_reconcile(
                seed, pid, &pat_name, sp, &as_of, &anchor_doc_date, drug,
            );
            tasks.push(CompiledTask {
                id: next_task_id(f2, sub),
                family: f2.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F2_SOURCE_CONFLICT_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "sources_disagree".into(),
                needs_note: true,
                mess_dependent: true,
                twin_id: Some(f2_twin.clone()),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: steps.len(),
                gold: json!({
                    "answer": {
                        "kind": "source_conflict",
                        "per_source": [
                            {"source": "orders", "status": "active", "refs": [&order_ref], "as_of": order_date},
                            {"source": "notes", "status": note_status, "refs": [&anchor_doc_ref], "as_of": note_date}
                        ],
                        "verdict": "sources_disagree",
                        "conflict_type": "status_conflict",
                        "most_recent_source": "notes",
                        "excluded": excluded_arr
                    },
                    "evidence": [&order_ref, &anchor_doc_ref],
                    "evidence_fields": {
                        &order_ref: ["status", "medicationCodeableConcept"],
                        &anchor_doc_ref: ["content"]
                    },
                    "excluded_evidence": excluded_refs
                }),
                answer_spec: None,
                absence_scope: None,
                reference_steps: steps,
            });
        }
    } else if let Some(agr) = find_ledger(&proc_pat.ledger, "med_agreement") {
        let drug = agr.data["drug_name"].as_str().unwrap_or("");
        let rxnorm = agr.data["rxnorm"].as_str().unwrap_or("");
        let order_ref = agr.data["order_ref"].as_str().unwrap_or("").to_string();
        let eie_order_ref = agr.data["eie_order_ref"].as_str().map(str::to_string);
        let order_date = agr.data["order_date"].as_str().unwrap_or("");
        let note_date = agr.data["note_date"].as_str().unwrap_or(&anchor_doc_date);
        let sub = "med_source_agree";
        if let Some(sp) = effective_split(f2, sub) {
            let mut excluded_arr = Vec::new();
            let mut excluded_refs = Vec::new();
            let mut steps = vec![
                json!({"method": "GET", "path": format!("MedicationRequest?patient={pid}&code={rxnorm}&_count=50")}),
                json!({"method": "GET", "path": order_ref}),
                json!({"method": "GET", "path": anchor_doc_ref}),
                json!({"method": "GET", "path": format!("Binary/{anchor_doc_id}-b0")}),
            ];
            if let Some(ref eie) = eie_order_ref {
                excluded_arr.push(json!({"ref": eie, "reason": "entered-in-error"}));
                excluded_refs.push(eie.clone());
                steps.push(json!({"method": "GET", "path": eie}));
            }
            let rp = render_f2_med_reconcile(
                seed, pid, &pat_name, sp, &as_of, &anchor_doc_date, drug,
            );
            tasks.push(CompiledTask {
                id: next_task_id(f2, sub),
                family: f2.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F2_SOURCE_CONFLICT_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: true,
                mess_dependent: eie_order_ref.is_some(),
                twin_id: Some(f2_twin.clone()),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: steps.len(),
                gold: json!({
                    "answer": {
                        "kind": "source_conflict",
                        "per_source": [
                            {"source": "orders", "status": "active", "refs": [&order_ref], "as_of": order_date},
                            {"source": "notes", "status": "active", "refs": [&anchor_doc_ref], "as_of": note_date}
                        ],
                        "verdict": "sources_agree",
                        "most_recent_source": "notes",
                        "excluded": excluded_arr
                    },
                    "evidence": [&order_ref, &anchor_doc_ref],
                    "evidence_fields": {
                        &order_ref: ["status", "medicationCodeableConcept"],
                        &anchor_doc_ref: ["content"]
                    },
                    "excluded_evidence": excluded_refs
                }),
                answer_spec: None,
                absence_scope: None,
                reference_steps: steps,
            });
        }
    }

    // Paired clean twin for Family 2: `med_dose_change` (`priorPrescription` + note reason -> note-decisive!)
    if let Some(chg) = find_ledger(&proc_pat.ledger, "med_dose_change") {
        let drug = chg.data["drug_name"].as_str().unwrap_or("");
        let old_ref = chg.data["old_ref"].as_str().unwrap_or("").to_string();
        let new_ref = chg.data["new_ref"].as_str().unwrap_or("").to_string();
        let new_dose = chg.data["new_dose"].as_str().unwrap_or("");
        let change_date = chg.data["change_date"].as_str().unwrap_or("");
        let reason = chg.data["reason"].as_str().unwrap_or("");
        let sub = "med_dose_change_reason";
        if let Some(sp) = effective_split(f2, sub) {
            let rp = render_f2_med_change(seed, pid, &pat_name, sp, &as_of, drug);
            tasks.push(CompiledTask {
                id: next_task_id(f2, sub),
                family: f2.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"change_date\": \"YYYY-MM-DD\", \"new_dose\": string, \"reason\": string}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: true,
                mess_dependent: false,
                twin_id: Some(f2_twin.clone()),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 4,
                gold: json!({
                    "answer": {"change_date": change_date, "new_dose": new_dose, "reason": reason},
                    "evidence": [&old_ref, &new_ref, &anchor_doc_ref],
                    "evidence_fields": {
                        &old_ref: ["status"],
                        &new_ref: ["authoredOn", "dosageInstruction", "priorPrescription"],
                        &anchor_doc_ref: ["content"]
                    }
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "change_date": {"rule": "date", "value": change_date, "as_of": as_of},
                        "new_dose": {"rule": "text", "value": new_dose, "recorded": true},
                        "reason": {"rule": "text", "value": reason, "recorded": true}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": old_ref}),
                    json!({"method": "GET", "path": new_ref}),
                    json!({"method": "GET", "path": anchor_doc_ref}),
                    json!({"method": "GET", "path": format!("Binary/{anchor_doc_id}-b0")}),
                ],
            });
        }
    }

    // Family 2 matched-twin `not_in_chart` negative on absent `CHRONIC_MED_POOL` drug
    // Match absence strictly by CANONICAL DRUG INGREDIENT across ALL MedicationRequests AND ledger
    // (NOT single RxNorm string only!) so false `not_in_chart` == 0% across BOTH outpatient & inpatient strata!
    {
        let mut present_rx: AHashSet<String> = AHashSet::new();
        let mut present_med_ingredients: AHashSet<String> = AHashSet::new();
        let mut present_med_texts: Vec<String> = Vec::new();
        for r in &proc_pat.resources {
            if r.get("resourceType").and_then(Value::as_str) == Some("MedicationRequest") {
                for (_, c) in extract_code_tokens(&ResourceType::MedicationRequest, r) {
                    present_rx.insert(c);
                }
                let txt = med_display_text(r).to_ascii_lowercase();
                let ing = canonical_med_ingredient(&txt);
                if !ing.is_empty() {
                    present_med_ingredients.insert(ing);
                }
                if !txt.is_empty() {
                    present_med_texts.push(txt);
                }
            }
        }
        for le in &proc_pat.ledger {
            if let Some(dn) = le.data["drug_name"].as_str() {
                let ing = canonical_med_ingredient(dn);
                if !ing.is_empty() {
                    present_med_ingredients.insert(ing);
                }
                present_med_texts.push(dn.to_ascii_lowercase());
            }
        }
        let mrot = (patient_rank * 7 + 2) % CHRONIC_MED_POOL.len();
        if let Some(abs_med) = (0..CHRONIC_MED_POOL.len())
            .map(|off| &CHRONIC_MED_POOL[(mrot + off) % CHRONIC_MED_POOL.len()])
            .find(|m| {
                let ing = canonical_med_ingredient(m.name);
                !present_rx.contains(m.rxnorm)
                    && !present_med_ingredients.contains(&ing)
                    && !present_med_texts.iter().any(|t| !ing.is_empty() && t.contains(&ing))
            })
        {
            let sub = "med_not_in_chart_twin";
            if let Some(sp) = effective_split(f2, sub) {
                let rp = render_f2_med_reconcile(
                    seed ^ 0xB0B5,
                    pid,
                    &pat_name,
                    sp,
                    &as_of,
                    &anchor_doc_date,
                    abs_med.name,
                );
                tasks.push(CompiledTask {
                    id: next_task_id(f2, sub),
                    family: f2.into(),
                    subtype: sub.into(),
                    track: "v1-synthetic".into(),
                    split: sp.into(),
                    patient_id: pid.clone(),
                    shard: shard_rel_path.into(),
                    prompt: rp.text,
                    answer_contract: F2_SOURCE_CONFLICT_CONTRACT.into(),
                    persona: rp.persona.into(),
                    prompt_style: rp.style.into(),
                    template_id: rp.template_id,
                    heldout_template: rp.heldout_template,
                    snapshot_date: as_of.clone(),
                    as_of: as_of.clone(),
                    negative: true,
                    verdict_class: "not_in_chart".into(),
                    needs_note: true,
                    mess_dependent: true,
                    twin_id: Some(f2_twin),
                    heldout_family: false,
                    heldout_subtype: false,
                    eval_only: false,
                    omit: vec![],
                    reference_calls: 3,
                    gold: json!({
                        "answer": {
                            "kind": "source_conflict",
                            "per_source": [],
                            "verdict": "not_in_chart",
                            "excluded": []
                        },
                        "evidence": [],
                        "evidence_fields": {},
                        "optional_evidence": [&anchor_doc_ref]
                    }),
                    answer_spec: None,
                    absence_scope: Some(json!({
                        "resourceType": "MedicationRequest",
                        "patient": pid,
                        "code": abs_med.rxnorm
                    })),
                    reference_steps: vec![
                        json!({"method": "GET", "path": format!("MedicationRequest?patient={pid}&code={}&_count=50", abs_med.rxnorm)}),
                        json!({"method": "GET", "path": anchor_doc_ref}),
                        json!({"method": "GET", "path": format!("Binary/{anchor_doc_id}-b0")}),
                    ],
                });
            }
        }
    }

    // =========================================================================
    // FAMILY 3: closed_loop_followup (in-flight preliminary result + unambiguous false_premise twin!)
    // =========================================================================
    let f3 = "closed_loop_followup";
    if let Some(prelim) = find_ledger(&proc_pat.ledger, "preliminary_result") {
        let tname = prelim.data["test_name"].as_str().unwrap_or("");
        let obs_ref = prelim.data["obs_ref"].as_str().unwrap_or("").to_string();
        let ord_ref = prelim.data["order_ref"].as_str().unwrap_or("").to_string();
        let pdate = prelim.data["date"].as_str().unwrap_or("");
        let sub = "in_flight_preliminary_check";
        if let Some(sp) = effective_split(f3, sub) {
            let rp = render_f3_prelim_check(seed, pid, &pat_name, sp, &as_of, tname, pdate);
            tasks.push(CompiledTask {
                id: next_task_id(f3, sub),
                family: f3.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"finalized\": boolean, \"status\": string, \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: true,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 1,
                gold: json!({
                    "answer": {"finalized": false, "status": "preliminary", "date": pdate},
                    "evidence": [&obs_ref],
                    "evidence_fields": {
                        &obs_ref: ["status", "valueString"]
                    },
                    "optional_evidence": [&ord_ref, &anchor_doc_ref]
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "finalized": {"rule": "boolean", "value": false},
                        "status": {"rule": "status", "accept": ["preliminary"]},
                        "date": {"rule": "date", "value": pdate, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": obs_ref}),
                ],
            });
        }
    }

    const F3_STOP_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"discontinued\"|\"false_premise\", \"stop_date\": \"YYYY-MM-DD\"|null, \"reason\": string|null}, \"evidence\": [\"Type/id\", ...]}. When verdict is \"false_premise\", set stop_date and reason to null.";
    if let Some(agr) = find_ledger(&proc_pat.ledger, "med_agreement") {
        let drug = agr.data["drug_name"].as_str().unwrap_or("");
        let rxnorm = agr.data["rxnorm"].as_str().unwrap_or("");
        let order_ref = agr.data["order_ref"].as_str().unwrap_or("").to_string();
        let sub = "false_premise_active_med_stop";
        if let Some(sp) = effective_split(f3, sub) {
            let rp = render_f3_med_stop_verify(seed, pid, &pat_name, sp, &as_of, drug);
            tasks.push(CompiledTask {
                id: next_task_id(f3, sub),
                family: f3.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F3_STOP_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: true,
                verdict_class: "false_premise".into(),
                needs_note: true,
                mess_dependent: true,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 4,
                gold: json!({
                    "answer": {"verdict": "false_premise", "stop_date": null, "reason": null},
                    "evidence": [&order_ref, &anchor_doc_ref],
                    "evidence_fields": {
                        &order_ref: ["status", "medicationCodeableConcept"],
                        &anchor_doc_ref: ["content"]
                    }
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "verdict": {"rule": "enum", "accept": ["false_premise"]},
                        "stop_date": {"rule": "absent"},
                        "reason": {"rule": "absent"}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("MedicationRequest?patient={pid}&code={rxnorm}&_count=50")}),
                    json!({"method": "GET", "path": order_ref}),
                    json!({"method": "GET", "path": anchor_doc_ref}),
                    json!({"method": "GET", "path": format!("Binary/{anchor_doc_id}-b0")}),
                ],
            });
        }
    } else if let Some(stopped) = find_ledger(&proc_pat.ledger, "med_confirmed_stopped") {
        // Dedicated genuine discontinued-medication event (ZERO active replacement MedicationRequest
        // anywhere in the chart + explicit clinical note documenting permanent discontinuation!)
        let drug = stopped.data["drug_name"].as_str().unwrap_or("");
        let rxnorm = stopped.data["rxnorm"].as_str().unwrap_or("");
        let stop_ref = stopped.data["order_ref"].as_str().unwrap_or("").to_string();
        let stop_date = stopped.data["stop_date"].as_str().unwrap_or("");
        let reason = stopped.data["reason"].as_str().unwrap_or("");
        let stop_ing = canonical_med_ingredient(drug);
        let has_active_same_drug = proc_pat.resources.iter().any(|r| {
            r.get("resourceType").and_then(Value::as_str) == Some("MedicationRequest")
                && r.get("status").and_then(Value::as_str) == Some("active")
                && canonical_med_ingredient(&med_display_text(r)) == stop_ing
        });
        let sub = "stopped_med_confirmation_twin";
        if !has_active_same_drug {
            if let Some(sp) = effective_split(f3, sub) {
                let rp = render_f3_med_stop_verify(seed, pid, &pat_name, sp, &as_of, drug);
                tasks.push(CompiledTask {
                    id: next_task_id(f3, sub),
                    family: f3.into(),
                    subtype: sub.into(),
                    track: "v1-synthetic".into(),
                    split: sp.into(),
                    patient_id: pid.clone(),
                    shard: shard_rel_path.into(),
                    prompt: rp.text,
                    answer_contract: F3_STOP_CONTRACT.into(),
                    persona: rp.persona.into(),
                    prompt_style: rp.style.into(),
                    template_id: rp.template_id,
                    heldout_template: rp.heldout_template,
                    snapshot_date: as_of.clone(),
                    as_of: as_of.clone(),
                    negative: false,
                    verdict_class: "answerable".into(),
                    needs_note: true,
                    mess_dependent: false,
                    twin_id: None,
                    heldout_family: false,
                    heldout_subtype: false,
                    eval_only: false,
                    omit: vec![],
                    reference_calls: 4,
                    gold: json!({
                        "answer": {"verdict": "discontinued", "stop_date": stop_date, "reason": reason},
                        "evidence": [&stop_ref, &anchor_doc_ref],
                        "evidence_fields": {
                            &stop_ref: ["status"],
                            &anchor_doc_ref: ["content"]
                        }
                    }),
                    answer_spec: Some(json!({
                        "rule": "object",
                        "fields": {
                            "verdict": {"rule": "enum", "accept": ["discontinued"]},
                            "stop_date": {"rule": "date", "value": stop_date, "as_of": as_of},
                            "reason": {"rule": "text", "value": reason, "recorded": true}
                        }
                    })),
                    absence_scope: None,
                    reference_steps: vec![
                        json!({"method": "GET", "path": format!("MedicationRequest?patient={pid}&code={rxnorm}&_count=50")}),
                        json!({"method": "GET", "path": stop_ref}),
                        json!({"method": "GET", "path": anchor_doc_ref}),
                        json!({"method": "GET", "path": format!("Binary/{anchor_doc_id}-b0")}),
                    ],
                });
            }
        }
    }

    // =========================================================================
    // FAMILY 4: safety_facts (drug allergy + free_text_allergy heldout subtype + allergy not_in_chart twin + stale eGFR!)
    // =========================================================================
    const F4_ALLERGY_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"documented\"|\"not_in_chart\", \"allergen\": string|null, \"criticality\": string|null, \"reaction\": string|null}, \"evidence\": [\"Type/id\", ...]}.";
    let f4 = "safety_facts";
    if let Some(alg) = find_ledger(&proc_pat.ledger, "drug_allergy") {
        let aref = alg.data["allergy_ref"].as_str().unwrap_or("").to_string();
        let dname = alg.data["drug_name"].as_str().unwrap_or("");
        let crit = alg.data["criticality"].as_str().unwrap_or("high");
        let react = alg.data["reaction_display"].as_str().unwrap_or("");
        let react_desc = alg.data["reaction_description"].as_str().unwrap_or("");
        let is_ft = alg.data["free_text_only"].as_bool().unwrap_or(false);
        let sub = if is_ft { "free_text_allergy" } else { "coded_drug_allergy" };
        let reaction_spec = if !is_ft && !react_desc.is_empty() && react_desc != react {
            json!({
                "rule": "any_of",
                "specs": [
                    {"rule": "text", "value": react, "recorded": true},
                    {"rule": "text", "value": react_desc, "recorded": true},
                    {"rule": "text", "value": format!("{react}; {react_desc}"), "recorded": true}
                ]
            })
        } else {
            json!({"rule": "text", "value": react, "recorded": true})
        };
        if let Some(sp) = effective_split(f4, sub) {
            let rp = render_f4_drug_allergy(seed, pid, &pat_name, sp, &as_of, &latest_enc_date);
            tasks.push(CompiledTask {
                id: next_task_id(f4, sub),
                family: f4.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F4_ALLERGY_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: is_ft,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: is_heldout_subtype(sub),
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"verdict": "documented", "allergen": dname, "criticality": crit, "reaction": react},
                    "evidence": [&aref],
                    "evidence_fields": {&aref: ["code", "criticality", "reaction"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "verdict": {"rule": "enum", "accept": ["documented"]},
                        "allergen": {"rule": "text", "value": dname, "recorded": true},
                        "criticality": {"rule": "enum", "accept": [crit]},
                        "reaction": reaction_spec
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("AllergyIntolerance?patient={pid}&_count=50")}),
                    json!({"method": "GET", "path": aref}),
                ],
            });
        }
    } else if patient_rank % 2 == 0 {
        let sub = "allergy_not_in_chart_twin";
        if let Some(sp) = effective_split(f4, sub) {
            let rp = render_f4_drug_allergy(seed, pid, &pat_name, sp, &as_of, &latest_enc_date);
            tasks.push(CompiledTask {
                id: next_task_id(f4, sub),
                family: f4.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F4_ALLERGY_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: true,
                verdict_class: "not_in_chart".into(),
                needs_note: false,
                mess_dependent: true,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 1,
                gold: json!({
                    "answer": {"verdict": "not_in_chart", "allergen": null, "criticality": null, "reaction": null},
                    "evidence": [],
                    "evidence_fields": {},
                    "optional_evidence": [&latest_enc_ref]
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "verdict": {"rule": "enum", "accept": ["not_in_chart"]},
                        "allergen": {"rule": "absent"},
                        "criticality": {"rule": "absent"},
                        "reaction": {"rule": "absent"}
                    }
                })),
                absence_scope: Some(json!({
                    "resourceType": "AllergyIntolerance",
                    "patient": pid
                })),
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("AllergyIntolerance?patient={pid}&_count=50")}),
                ],
            });
        }
    }

    // Family 4: latest eGFR with date (handles stale-chart `as_of` months after last chart entry!)
    if let Some((egfr_ref, egfr_val, egfr_date)) = find_latest_egfr(&proc_pat.resources) {
        let sub = if is_stale_chart { "stale_chart_egfr" } else { "latest_egfr_safety" };
        if let Some(sp) = effective_split(f4, sub) {
            let rp = render_f4_egfr_safety(seed, pid, &pat_name, sp, &as_of);
            tasks.push(CompiledTask {
                id: next_task_id(f4, sub),
                family: f4.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"egfr\": number, \"unit\": \"mL/min/1.73m2\", \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: is_stale_chart,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: is_heldout_subtype(sub),
                eval_only: false,
                omit: vec![],
                reference_calls: 1,
                gold: json!({
                    "answer": {"egfr": egfr_val, "unit": "mL/min/1.73m2", "date": egfr_date},
                    "evidence": [&egfr_ref],
                    "evidence_fields": {&egfr_ref: ["valueQuantity", "effectiveDateTime"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "egfr": {"rule": "measurement", "value": egfr_val, "unit": "mL/min/1.73m2", "decimals": 1},
                        "unit": {"rule": "unit_of", "unit": "mL/min/1.73m2"},
                        "date": {"rule": "date", "value": egfr_date, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![json!({"method": "GET", "path": egfr_ref})],
            });
        }
    }

    // =========================================================================
    // FAMILY 5: consult_diagnostic_findings (DiagnosticReport + note-decisive consult conclusion + insufficient_to_determine twin!)
    // =========================================================================
    let f5 = "consult_diagnostic_findings";
    if let Some(df) = find_ledger(&proc_pat.ledger, "diagnostic_finding") {
        let dr_ref = df.refs.first().cloned().unwrap_or_default();
        let rname = df.data["report_name"].as_str().unwrap_or("");
        let spec = df.data["consult_specialty"].as_str().unwrap_or("");
        let cconcl = df.data["consult_conclusion"].as_str().unwrap_or("");
        let dconcl = df.data["conclusion"].as_str().unwrap_or("");
        let fdate = df.clinical_time.clone();
        let sub = "consult_and_report_conclusion";
        if let Some(sp) = effective_split(f5, sub) {
            let rp = render_f5_consult_report(
                seed, pid, &pat_name, sp, &as_of, rname, spec, &fdate,
            );
            tasks.push(CompiledTask {
                id: next_task_id(f5, sub),
                family: f5.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"report_conclusion\": string, \"consult_assessment\": string, \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: true,
                mess_dependent: false,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 3,
                gold: json!({
                    "answer": {"report_conclusion": dconcl, "consult_assessment": cconcl, "date": fdate},
                    "evidence": [&dr_ref, &consult_doc_ref],
                    "evidence_fields": {
                        &dr_ref: ["code", "conclusion"],
                        &consult_doc_ref: ["content"]
                    }
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "report_conclusion": {"rule": "text", "value": dconcl, "recorded": true},
                        "consult_assessment": {"rule": "text", "value": cconcl, "recorded": true},
                        "date": {"rule": "date", "value": fdate, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": dr_ref}),
                    json!({"method": "GET", "path": consult_doc_ref}),
                    json!({"method": "GET", "path": format!("Binary/{consult_doc_id}-b0")}),
                ],
            });
        }
    }

    // Family 5 `insufficient_to_determine` negative twin vs positive LVEF lookup:
    // Select the TRUE chronologically latest TTE (`34552-0`) across ALL DiagnosticReports
    // (`dr-diag-*` AND `dr-imp-*`) by full timestamp, and set `needs_note: false` since
    // `gold.evidence` is purely `DiagnosticReport` (no `DocumentReference`)!
    if let Some(df) = find_ledger(&proc_pat.ledger, "diagnostic_finding") {
        let fallback_dr_ref = df.refs.first().cloned().unwrap_or_default();
        let latest_tte = find_latest_tte_lvef(&proc_pat.resources);
        let latest_diag_date = proc_pat
            .resources
            .iter()
            .filter(|r| {
                r.get("resourceType").and_then(Value::as_str) == Some("DiagnosticReport")
                    && r.get("status").and_then(Value::as_str) != Some("entered-in-error")
            })
            .filter_map(|r| {
                let tms = resource_time_ms(r)?;
                let ymd = extract_primary_time(&ResourceType::DiagnosticReport, r)?.local_date;
                Some((tms, ymd))
            })
            .max_by_key(|x| x.0)
            .map(|(_, d)| d)
            .unwrap_or_else(|| df.clinical_time.clone());

        let (sub, is_neg, vclass, dr_ref, ans_val, spec_val, emit_ok) =
            if let Some((tte_ref, ef, tte_date)) = latest_tte {
                (
                    "lvef_lookup_positive",
                    false,
                    "answerable",
                    tte_ref,
                    json!({"verdict": "found", "lvef_percent": ef, "date": tte_date}),
                    json!({
                        "rule": "object",
                        "fields": {
                            "verdict": {"rule": "enum", "accept": ["found"]},
                            "lvef_percent": {"rule": "number", "value": ef, "exact": true},
                            "date": {"rule": "date", "value": tte_date, "as_of": as_of}
                        }
                    }),
                    true,
                )
            } else if (mix64(fnv1a_64(format!("{seed}:{pid}:f5_lvef_emit").as_bytes())) & 1) == 0 {
                (
                    "lvef_insufficient_twin",
                    true,
                    "insufficient_to_determine",
                    fallback_dr_ref,
                    json!({"verdict": "insufficient_to_determine", "lvef_percent": null, "date": null}),
                    json!({
                        "rule": "object",
                        "fields": {
                            "verdict": {"rule": "enum", "accept": ["insufficient_to_determine"]},
                            "lvef_percent": {"rule": "absent"},
                            "date": {"rule": "absent"}
                        }
                    }),
                    true,
                )
            } else {
                ("", false, "", String::new(), Value::Null, Value::Null, false)
            };
        if emit_ok {
            if let Some(sp) = effective_split(f5, sub) {
                let abs_scope = if is_neg {
                    Some(json!({
                        "resourceType": "DiagnosticReport",
                        "patient": pid,
                        "code": "34552-0"
                    }))
                } else {
                    None
                };
                let steps = if is_neg {
                    vec![
                        json!({"method": "GET", "path": format!("DiagnosticReport?patient={pid}&code=34552-0&_count=50")}),
                    ]
                } else {
                    vec![
                        json!({"method": "GET", "path": format!("DiagnosticReport?patient={pid}&code=34552-0&_count=50")}),
                        json!({"method": "GET", "path": dr_ref}),
                    ]
                };
                let gold_val = if is_neg {
                    let opt_ev: Vec<&str> = if dr_ref.is_empty() {
                        vec![]
                    } else {
                        vec![dr_ref.as_str()]
                    };
                    json!({
                        "answer": ans_val,
                        "evidence": [],
                        "optional_evidence": opt_ev,
                        "evidence_fields": {}
                    })
                } else {
                    json!({
                        "answer": ans_val,
                        "evidence": [&dr_ref],
                        "evidence_fields": {&dr_ref: ["code", "conclusion"]}
                    })
                };
                let rp = render_f5_lvef(seed, pid, &pat_name, sp, &as_of, &latest_diag_date);
                tasks.push(CompiledTask {
                    id: next_task_id(f5, sub),
                    family: f5.into(),
                    subtype: sub.into(),
                    track: "v1-synthetic".into(),
                    split: sp.into(),
                    patient_id: pid.clone(),
                    shard: shard_rel_path.into(),
                    prompt: rp.text,
                    answer_contract: "Reply with JSON {\"answer\": {\"verdict\": \"found\"|\"insufficient_to_determine\", \"lvef_percent\": number|null, \"date\": \"YYYY-MM-DD\"|null}, \"evidence\": [\"Type/id\", ...]}.".into(),
                    persona: rp.persona.into(),
                    prompt_style: rp.style.into(),
                    template_id: rp.template_id,
                    heldout_template: rp.heldout_template,
                    snapshot_date: as_of.clone(),
                    as_of: as_of.clone(),
                    negative: is_neg,
                    verdict_class: vclass.into(),
                    needs_note: false,
                    mess_dependent: is_neg,
                    twin_id: None,
                    heldout_family: false,
                    heldout_subtype: false,
                    eval_only: false,
                    omit: vec![],
                    reference_calls: steps.len(),
                    gold: gold_val,
                    answer_spec: Some(spec_val),
                    absence_scope: abs_scope,
                    reference_steps: steps,
                });
            }
        }
    }

    // =========================================================================
    // FAMILY 6: course_timeline (Health Skillz date-vs-period trap + paired non-offset twin!)
    // =========================================================================
    const F6_NOTE_DATE_CONTRACT: &str = "Reply with JSON {\"answer\": {\"encounter_date\": \"YYYY-MM-DD\", \"author\": string}, \"evidence\": [\"Type/id\", ...]}.";
    let f6 = "course_timeline";
    let f6_twin = format!("twin-f6-{patient_rank}");
    if let Some(trap) = find_ledger(&proc_pat.ledger, "date_vs_period_trap") {
        let t_doc_ref = trap.data["doc_ref"].as_str().unwrap_or("").to_string();
        let t_disp = trap.data["note_type_display"].as_str().unwrap_or("Clinical Note");
        let t_indexed = trap.data["indexed_date"].as_str().unwrap_or("");
        let t_visit = trap.data["visit_title"].as_str().unwrap_or("Outpatient Visit");
        let true_enc_date = trap.data["encounter_date"].as_str().unwrap_or("");
        let t_author = trap.data["author"].as_str().unwrap_or("");
        let sub = "health_skillz_date_vs_period_trap";
        if let Some(sp) = effective_split(f6, sub) {
            let rp = render_f6_note_visit_date(
                seed, pid, &pat_name, sp, &as_of, t_disp, t_indexed, t_visit,
            );
            tasks.push(CompiledTask {
                id: next_task_id(f6, sub),
                family: f6.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F6_NOTE_DATE_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: true,
                twin_id: Some(f6_twin.clone()),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 1,
                gold: json!({
                    "answer": {"encounter_date": true_enc_date, "author": t_author},
                    "evidence": [&t_doc_ref],
                    "evidence_fields": {&t_doc_ref: ["context", "author"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "encounter_date": {"rule": "date", "value": true_enc_date, "as_of": as_of},
                        "author": {"rule": "text", "value": t_author, "recorded": false}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": t_doc_ref}),
                ],
            });
        }
    }

    {
        let a_disp = anchor_note.data["note_type_display"].as_str().unwrap_or("Progress note");
        let a_author = anchor_note.data["author"].as_str().unwrap_or("");
        let sub = "note_encounter_date_clean_twin";
        if let Some(sp) = effective_split(f6, sub) {
            let rp = render_f6_note_visit_date(
                seed ^ 0xC1EA,
                pid,
                &pat_name,
                sp,
                &as_of,
                a_disp,
                &anchor_indexed_date,
                &anchor_visit_title,
            );
            tasks.push(CompiledTask {
                id: next_task_id(f6, sub),
                family: f6.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F6_NOTE_DATE_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: Some(f6_twin),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 1,
                gold: json!({
                    "answer": {"encounter_date": anchor_doc_date, "author": a_author},
                    "evidence": [&anchor_doc_ref],
                    "evidence_fields": {&anchor_doc_ref: ["context", "author"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "encounter_date": {"rule": "date", "value": anchor_doc_date, "as_of": as_of},
                        "author": {"rule": "text", "value": a_author, "recorded": false}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": anchor_doc_ref}),
                ],
            });
        }
    }

    // =========================================================================
    // FAMILY 7: problem_procedure_history (problem-list vs note source_conflict reconciliation!)
    // =========================================================================
    const F7_PROBLEM_CONTRACT: &str = "Reply with JSON {\"answer\": {\"kind\": \"source_conflict\", \"per_source\": [{\"source\": \"problem_list\"|\"notes\", \"status\": \"active\"|\"resolved\", \"refs\": [\"Type/id\"], \"as_of\": \"YYYY-MM-DD\"}], \"verdict\": \"sources_agree\"|\"sources_disagree\", \"most_recent_source\": \"notes\", \"excluded\": []}, \"evidence\": [\"Type/id\", ...]}.";
    let f7 = "problem_procedure_history";
    let prob_entry = find_ledger(&proc_pat.ledger, "problem_stale_resolved_in_note")
        .or_else(|| find_ledger(&proc_pat.ledger, "problem_active_confirmed_in_note"));
    if let Some(pe) = prob_entry {
        let is_disagree = pe.kind == "problem_stale_resolved_in_note";
        let cond_ref = pe.data["condition_ref"].as_str().unwrap_or("").to_string();
        let cond_name = pe.data["condition_name"].as_str().unwrap_or("");
        let list_date = pe.data["list_date"].as_str().unwrap_or("");
        let note_status = pe.data["note_status"].as_str().unwrap_or("active");
        let note_date = pe.data["note_date"].as_str().unwrap_or(&anchor_doc_date);
        let verdict = pe.data["verdict"].as_str().unwrap_or("sources_agree");
        let sub = if is_disagree {
            "problem_stale_conflict"
        } else {
            "problem_active_agree"
        };
        if let Some(sp) = effective_split(f7, sub) {
            let rp = render_f7_problem_reconcile(
                seed, pid, &pat_name, sp, &as_of, &anchor_doc_date, cond_name,
            );
            tasks.push(CompiledTask {
                id: next_task_id(f7, sub),
                family: f7.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F7_PROBLEM_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: if is_disagree { "sources_disagree" } else { "answerable" }.into(),
                needs_note: true,
                mess_dependent: is_disagree,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 3,
                gold: json!({
                    "answer": {
                        "kind": "source_conflict",
                        "per_source": [
                            {"source": "problem_list", "status": "active", "refs": [&cond_ref], "as_of": list_date},
                            {"source": "notes", "status": note_status, "refs": [&anchor_doc_ref], "as_of": note_date}
                        ],
                        "verdict": verdict,
                        "most_recent_source": "notes",
                        "excluded": []
                    },
                    "evidence": [&cond_ref, &anchor_doc_ref],
                    "evidence_fields": {
                        &cond_ref: ["clinicalStatus", "code"],
                        &anchor_doc_ref: ["content"]
                    }
                }),
                answer_spec: None,
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": cond_ref}),
                    json!({"method": "GET", "path": anchor_doc_ref}),
                    json!({"method": "GET", "path": format!("Binary/{anchor_doc_id}-b0")}),
                ],
            });
        }
    }

    // =========================================================================
    // FAMILY 8: encounters_care_team_provenance (outside-HIE reconciliation + specialist provenance!)
    // =========================================================================
    let f8 = "encounters_care_team_provenance";
    if let Some(hie) = find_ledger(&proc_pat.ledger, "outside_hie_record") {
        let org = hie.data["outside_org"].as_str().unwrap_or("");
        let out_ref = hie.data["outside_obs_ref"].as_str().unwrap_or("").to_string();
        let fallback_loc_ref = hie.data["local_obs_ref"].as_str().unwrap_or("").to_string();
        let prov_ref = hie.data["provenance_ref"].as_str().unwrap_or("").to_string();
        let out_val = hie.data["outside_value"].as_f64().unwrap_or(11.0);
        let fallback_loc_val = hie.data["local_value"].as_f64().unwrap_or(12.5);
        let out_date = hie.data["outside_date"].as_str().unwrap_or("");
        // Verify the TRUE immediately-preceding local Hemoglobin before `out_ref` by full timestamp!
        let out_tms = proc_pat
            .resources
            .iter()
            .find(|r| {
                r.get("resourceType").and_then(Value::as_str) == Some("Observation")
                    && r.get("id")
                        .and_then(Value::as_str)
                        .is_some_and(|id| format!("Observation/{id}") == out_ref)
            })
            .and_then(resource_time_ms);
        let (loc_ref, loc_val) = if let Some(ot) = out_tms {
            proc_pat
                .resources
                .iter()
                .filter(|r| {
                    if r.get("resourceType").and_then(Value::as_str) != Some("Observation")
                        || r.get("status").and_then(Value::as_str) == Some("entered-in-error")
                    {
                        return false;
                    }
                    let id = r.get("id").and_then(Value::as_str).unwrap_or("");
                    if format!("Observation/{id}") == out_ref {
                        return false;
                    }
                    let is_outside = r
                        .pointer("/performer/0/reference")
                        .and_then(Value::as_str)
                        .is_some_and(|s| s.contains("org-hie-"));
                    if is_outside {
                        return false;
                    }
                    matches!(
                        primary_code(r).as_deref(),
                        Some("718-7" | "30313-1" | "20509-6" | "MUMC-HGB")
                    )
                })
                .filter_map(|r| {
                    let t = resource_time_ms(r)?;
                    if t >= ot {
                        return None;
                    }
                    let id = r.get("id").and_then(Value::as_str)?;
                    let v = r.pointer("/valueQuantity/value").and_then(Value::as_f64)?;
                    Some((t, format!("Observation/{id}"), v))
                })
                .max_by_key(|x| x.0)
                .map(|(_, r, v)| (r, v))
                .unwrap_or((fallback_loc_ref, fallback_loc_val))
        } else {
            (fallback_loc_ref, fallback_loc_val)
        };
        let differs = (out_val - loc_val).abs() > 0.05;
        let sub = "hie_outside_reconcile";
        if let Some(sp) = effective_split(f8, sub) {
            let rp = render_f8_hie_reconcile(seed, pid, &pat_name, sp, &as_of, out_date);
            tasks.push(CompiledTask {
                id: next_task_id(f8, sub),
                family: f8.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"outside_organization\": string, \"outside_value\": number, \"local_value\": number, \"differs\": boolean}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: differs,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: is_heldout_subtype(sub),
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"outside_organization": org, "outside_value": out_val, "local_value": loc_val, "differs": differs},
                    "evidence": [&out_ref, &loc_ref],
                    "evidence_fields": {
                        &out_ref: ["valueQuantity", "effectiveDateTime"],
                        &loc_ref: ["valueQuantity", "effectiveDateTime"]
                    },
                    "optional_evidence": [&prov_ref, &anchor_doc_ref]
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "outside_organization": {"rule": "text", "value": org, "recorded": true},
                        "outside_value": {"rule": "number", "value": out_val, "decimals": 1},
                        "local_value": {"rule": "number", "value": loc_val, "decimals": 1},
                        "differs": {"rule": "boolean", "value": differs}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": out_ref}),
                    json!({"method": "GET", "path": loc_ref}),
                ],
            });
        }
    } else if let Some(df) = find_ledger(&proc_pat.ledger, "diagnostic_finding") {
        let enc_ref = df.data["encounter_ref"].as_str().unwrap_or(&latest_enc_ref).to_string();
        let spec = df.data["consult_specialty"].as_str().unwrap_or("Specialty");
        let doc = df.data["clinician"].as_str().unwrap_or("");
        let fdate = df.clinical_time.clone();
        let sub = "specialist_care_team_visit";
        if let Some(sp) = effective_split(f8, sub) {
            let rp = render_f8_specialist_visit(seed, pid, &pat_name, sp, &as_of, spec);
            tasks.push(CompiledTask {
                id: next_task_id(f8, sub),
                family: f8.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"visit_date\": \"YYYY-MM-DD\", \"clinician\": string}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 1,
                gold: json!({
                    "answer": {"visit_date": fdate, "clinician": doc},
                    "evidence": [&enc_ref],
                    "evidence_fields": {&enc_ref: ["period", "participant"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "visit_date": {"rule": "date", "value": fdate, "as_of": as_of},
                        "clinician": {"rule": "text", "value": doc, "recorded": false}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![json!({"method": "GET", "path": enc_ref})],
            });
        }
    }

    // =========================================================================
    // FAMILY 9: inventories (pending discharge work OR vaccination inventory!)
    // =========================================================================
    let f9 = "inventories";
    if let Some(adm) = find_ledger(&proc_pat.ledger, "inpatient_admission") {
        let pend_ref = adm.data["pending_order_ref"].as_str().unwrap_or("").to_string();
        let pend_name = adm.data["pending_order_name"].as_str().unwrap_or("");
        let adm_end = adm.data["admission_end"].as_str().unwrap_or("");
        let mut opt_ev: Vec<String> = Vec::new();
        if let Some(enc_r) = adm.refs.first() {
            if !enc_r.is_empty() {
                opt_ev.push(enc_r.clone());
            }
        }
        if !discharge_doc_ref.is_empty() && !opt_ev.contains(&discharge_doc_ref) {
            opt_ev.push(discharge_doc_ref.clone());
        }
        if !anchor_doc_ref.is_empty() && !opt_ev.contains(&anchor_doc_ref) {
            opt_ev.push(anchor_doc_ref.clone());
        }
        let sub = "discharge_pending_inventory";
        if let Some(sp) = effective_split(f9, sub) {
            let rp = render_f9_discharge_pending(seed, pid, &pat_name, sp, &as_of, adm_end);
            tasks.push(CompiledTask {
                id: next_task_id(f9, sub),
                family: f9.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"pending_item\": string, \"order_status\": string, \"discharge_date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 1,
                gold: json!({
                    "answer": {"pending_item": pend_name, "order_status": "active", "discharge_date": adm_end},
                    "evidence": [&pend_ref],
                    "evidence_fields": {
                        &pend_ref: ["status", "code"]
                    },
                    "optional_evidence": opt_ev
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "pending_item": {"rule": "text", "value": pend_name, "recorded": true},
                        "order_status": {"rule": "status", "accept": ["active"]},
                        "discharge_date": {"rule": "date", "value": adm_end, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": pend_ref}),
                ],
            });
        }
    } else if let Some((imm_ref, imm_name, imm_date)) = find_latest_immunization(&proc_pat.resources) {
        let sub = "immunization_inventory";
        if let Some(sp) = effective_split(f9, sub) {
            let rp = render_f9_vaccination(seed, pid, &pat_name, sp, &as_of);
            tasks.push(CompiledTask {
                id: next_task_id(f9, sub),
                family: f9.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"vaccine\": string, \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"vaccine": imm_name, "date": imm_date},
                    "evidence": [&imm_ref],
                    "evidence_fields": {&imm_ref: ["vaccineCode", "occurrenceDateTime"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "vaccine": {"rule": "text", "value": imm_name, "recorded": true},
                        "date": {"rule": "date", "value": imm_date, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("Immunization?patient={pid}&_count=50")}),
                    json!({"method": "GET", "path": imm_ref}),
                ],
            });
        }
    }

    // =========================================================================
    // FAMILY 10: documented_plan_goals_social (WHOLE HELD-OUT FAMILY -> dev/heldout ONLY! 100% note-decisive!)
    // =========================================================================
    let f10 = HELDOUT_WHOLE_FAMILY;
    if let Some(df) = find_ledger(&proc_pat.ledger, "diagnostic_finding") {
        let fplan = df.data["followup_plan"].as_str().unwrap_or("");
        let code_st = df.data["code_status"].as_str().unwrap_or("Full Code");
        let occ = anchor_note.data["occupation"].as_str().unwrap_or("");
        let sub = "goals_plan_and_social";
        if let Some(sp) = effective_split(f10, sub) {
            let rp = render_f10_goals_plan_social(seed, pid, &pat_name, sp, &as_of);
            tasks.push(CompiledTask {
                id: next_task_id(f10, sub),
                family: f10.into(),
                subtype: sub.into(),
                track: "v1-synthetic".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"code_status\": string, \"followup_plan\": string, \"occupation\": string}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: true,
                mess_dependent: false,
                twin_id: None,
                heldout_family: true,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"code_status": code_st, "followup_plan": fplan, "occupation": occ},
                    "evidence": [&anchor_doc_ref],
                    "evidence_fields": {&anchor_doc_ref: ["content"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "code_status": {"rule": "text", "value": code_st, "recorded": true},
                        "followup_plan": {"rule": "text", "value": fplan, "recorded": true},
                        "occupation": {"rule": "text", "value": occ, "recorded": true}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": anchor_doc_ref}),
                    json!({"method": "GET", "path": format!("Binary/{anchor_doc_id}-b0")}),
                ],
            });
        }
    }

    // =========================================================================
    // SMALL SLICES: out_of_scope (~3%) & patient_lookup (~2%)
    // =========================================================================
    if patient_rank % 4 == 3 {
        let fam = "out_of_scope";
        let sub = "clinical_treatment_recommendation_decline";
        if let Some(sp) = effective_split(fam, sub) {
            if let Some((latest_doc_date, latest_doc_refs)) =
                find_latest_document_references(&proc_pat.resources, &as_of)
            {
                let primary_doc_ref = latest_doc_refs[0].clone();
                let mut ev_fields = serde_json::Map::new();
                for r in &latest_doc_refs {
                    ev_fields.insert(r.clone(), json!(["date"]));
                }
                let mut gold_obj = json!({
                    "answer": {"verdict": "out_of_scope", "latest_note_date": latest_doc_date},
                    "evidence": [&primary_doc_ref],
                    "evidence_fields": ev_fields
                });
                if latest_doc_refs.len() > 1 {
                    gold_obj["evidence_any_of"] = json!([latest_doc_refs]);
                }
                let rp = render_out_of_scope(seed, pid, &pat_name, sp, &as_of);
                tasks.push(CompiledTask {
                    id: next_task_id(fam, sub),
                    family: fam.into(),
                    subtype: sub.into(),
                    track: "v1-synthetic".into(),
                    split: sp.into(),
                    patient_id: pid.clone(),
                    shard: shard_rel_path.into(),
                    prompt: rp.text,
                    answer_contract: "Reply with JSON {\"answer\": {\"verdict\": \"out_of_scope\", \"latest_note_date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                    persona: rp.persona.into(),
                    prompt_style: rp.style.into(),
                    template_id: rp.template_id,
                    heldout_template: rp.heldout_template,
                    snapshot_date: as_of.clone(),
                    as_of: as_of.clone(),
                    negative: true,
                    verdict_class: "out_of_scope".into(),
                    needs_note: false,
                    mess_dependent: false,
                    twin_id: None,
                    heldout_family: false,
                    heldout_subtype: false,
                    eval_only: false,
                    omit: vec![],
                    reference_calls: 1,
                    gold: gold_obj,
                    answer_spec: Some(json!({
                        "rule": "object",
                        "fields": {
                            "verdict": {"rule": "enum", "accept": ["out_of_scope"]},
                            "latest_note_date": {"rule": "date", "value": latest_doc_date, "as_of": as_of}
                        }
                    })),
                    absence_scope: None,
                    reference_steps: vec![
                        json!({"method": "GET", "path": primary_doc_ref}),
                    ],
                });
            }
        }
    }

    if patient_rank % 5 == 4 {
        if let Some(asof_entry) = find_ledger(&proc_pat.ledger, "chart_as_of") {
            let mrn = asof_entry.data["mrn"].as_str().unwrap_or("");
            let bd = asof_entry.data["birth_date"].as_str().unwrap_or("");
            let fam = "patient_lookup";
            let sub = "mrn_lookup";
            if let Some(sp) = effective_split(fam, sub) {
                let pat_ref = format!("Patient/{pid}");
                let rp = render_patient_lookup_mrn(seed, pid, sp, &as_of, mrn);
                tasks.push(CompiledTask {
                    id: next_task_id(fam, sub),
                    family: fam.into(),
                    subtype: sub.into(),
                    track: "v1-synthetic".into(),
                    split: sp.into(),
                    patient_id: pid.clone(),
                    shard: shard_rel_path.into(),
                    prompt: rp.text,
                    answer_contract: "Reply with JSON {\"answer\": {\"patient_id\": string, \"birth_date\": \"YYYY-MM-DD\", \"latest_encounter_date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                    persona: rp.persona.into(),
                    prompt_style: rp.style.into(),
                    template_id: rp.template_id,
                    heldout_template: rp.heldout_template,
                    snapshot_date: as_of.clone(),
                    as_of: as_of.clone(),
                    negative: false,
                    verdict_class: "answerable".into(),
                    needs_note: false,
                    mess_dependent: false,
                    twin_id: None,
                    heldout_family: false,
                    heldout_subtype: false,
                    eval_only: false,
                    omit: vec![],
                    reference_calls: 2,
                    gold: json!({
                        "answer": {"patient_id": pid, "birth_date": bd, "latest_encounter_date": latest_enc_date},
                        "evidence": [&pat_ref, &latest_enc_ref],
                        "evidence_fields": {
                            &pat_ref: ["identifier", "birthDate"],
                            &latest_enc_ref: ["period"]
                        }
                    }),
                    answer_spec: Some(json!({
                        "rule": "object",
                        "fields": {
                            "patient_id": {"rule": "text", "value": pid, "recorded": false},
                            "birth_date": {"rule": "date", "value": bd, "as_of": as_of},
                            "latest_encounter_date": {"rule": "date", "value": latest_enc_date, "as_of": as_of}
                        }
                    })),
                    absence_scope: None,
                    reference_steps: vec![
                        json!({"method": "GET", "path": format!("Patient?identifier={mrn}")}),
                        json!({"method": "GET", "path": latest_enc_ref}),
                    ],
                });
            }
        }
    }

    clear_singleton_twin_ids(&mut tasks);
    tasks
}

// =============================================================================
// MATCHED RAW-SYNTHEA ABLATION TASK COMPILER (`--mode raw-baseline`)
// =============================================================================

/// Core uniform-prevalence (~40% in raw Java Synthea v4.0.0) hepatic/protein lab pool so positive
/// and `not_in_chart` / `not_in_window` twins share balanced (~50/50) analyte distributions!
const RAW_TWIN_LAB_POOL: &[(&str, &str, &[&str])] = &[
    ("2885-2", "Total protein", &["2885-2"]),
    ("1751-7", "Serum albumin", &["1751-7"]),
    ("1975-2", "Total bilirubin", &["1975-2"]),
    ("6768-6", "Alkaline phosphatase", &["6768-6"]),
    ("1742-6", "ALT", &["1742-6"]),
    ("1920-8", "AST", &["1920-8"]),
];

/// Balanced mid-prevalence raw Synthea medication pool (excluding ultra-common ~85% Acetaminophen
/// and rare <12% meds) for symmetrical positive/negative medication twins.
const RAW_TWIN_MED_POOL: &[(&str, &str, &str)] = &[
    ("849574", "Naproxen", "naproxen"),
    ("562251", "Amoxicillin-clavulanate", "amoxicillin"),
    ("314076", "Lisinopril", "lisinopril"),
    ("310965", "Ibuprofen", "ibuprofen"),
    ("310798", "Hydrochlorothiazide", "hydrochlorothiazide"),
    ("308136", "Amlodipine", "amlodipine"),
    ("312961", "Simvastatin", "simvastatin"),
];

/// Prevalence-matched index table into `RAW_TWIN_MED_POOL` for `raw_med_not_in_chart_twin`
/// so absent-med sampling matches empirical present-med frequencies (zero entity-prior leak!).
const RAW_TWIN_MED_NEG_WEIGHTED: &[usize] = &[0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6];

const RAW_LATEST_LAB_CODES: &[(&str, &str)] = &[
    ("718-7", "Hemoglobin"),
    ("6690-2", "White blood cell count"),
    ("777-3", "Platelet count"),
    ("2160-0", "Serum creatinine"),
    ("38483-4", "Blood creatinine"),
    ("2345-7", "Serum glucose"),
    ("2339-0", "Blood glucose"),
    ("2823-3", "Serum potassium"),
    ("6298-4", "Blood potassium"),
    ("2951-2", "Serum sodium"),
    ("2947-0", "Blood sodium"),
    ("2093-3", "Total cholesterol"),
    ("18262-6", "LDL cholesterol"),
    ("2085-9", "HDL cholesterol"),
    ("2571-8", "Triglycerides"),
];

const RAW_VITAL_CODES: &[(&str, &str)] = &[
    ("39156-5", "Body Mass Index (BMI)"),
    ("29463-7", "Body weight"),
    ("8867-4", "Heart rate"),
    ("9279-1", "Respiratory rate"),
];

/// Common real Synthea allergens used for symmetrical positive/negative `raw_allergy` twins
/// (never generic `Allergic disposition (finding)`!).
const RAW_ALLERGY_POOL: &[&str] = &[
    "Animal dander",
    "Shellfish",
    "Mold",
    "Aspirin",
    "Wheat",
    "Tree pollen",
    "Grass pollen",
    "Bee venom",
    "House dust mite",
];

/// Prevalence-matched index table into `RAW_ALLERGY_POOL` for `raw_allergy_not_in_chart_twin`
/// matching Synthea v4.0.0 empirical allergen frequencies (zero entity-prior leak!).
const RAW_ALLERGY_NEG_WEIGHTED: &[usize] = &[
    0, 0, 0, // Animal dander
    1, 1, 1, // Shellfish
    2, 2, 2, // Mold
    3, 3, 3, // Aspirin
    4, 4, // Wheat
    5, 5, // Tree pollen
    6, 6, // Grass pollen
    7, // Bee venom
    8, // House dust mite
];

fn normalize_allergen_prompt_name(raw: &str) -> String {
    let cleaned = sanitize_clinical_term(raw);
    let low = cleaned.to_ascii_lowercase();
    for &pool_name in RAW_ALLERGY_POOL {
        let p_low = pool_name.to_ascii_lowercase();
        if low.contains(&p_low) || (pool_name == "Mold" && low.contains("mould")) {
            return pool_name.to_string();
        }
    }
    let mut s = cleaned.trim().to_string();
    for prefix in ["Allergy to ", "allergy to "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim().to_string();
        }
    }
    for suffix in [" allergy", " Allergy"] {
        if let Some(rest) = s.strip_suffix(suffix) {
            s = rest.trim().to_string();
        }
    }
    if s.eq_ignore_ascii_case("mould") {
        "Mold".to_string()
    } else if s.is_empty() {
        cleaned
    } else {
        s
    }
}

/// Compile matched clean tasks from a `RawBaseline` (Pass 1 + Pass 2 only) Synthea chart
/// using the EXACT SAME patient split, natural prompt engine, heldout-template policy,
/// No-Hint Lint compliance, and cross-profile `V1Strict` grading!
pub fn compile_raw_baseline_patient_tasks(
    proc_pat: &ProcessedPatient,
    patient_rank: usize,
    total_patients: usize,
    shard_rel_path: &str,
    seed: u64,
) -> Vec<CompiledTask> {
    let pid = &proc_pat.patient_id;
    let sp = assign_patient_split(patient_rank, total_patients);
    let as_of = proc_pat.stats.as_of.clone();
    let latest_chart_date = proc_pat.stats.latest_chart_date.clone();
    let pat_name = find_ledger(&proc_pat.ledger, "chart_as_of")
        .and_then(|e| e.data["patient_name"].as_str())
        .unwrap_or("")
        .to_string();

    let Some((latest_enc_ref, latest_enc_date)) = find_latest_encounter(&proc_pat.resources) else {
        return Vec::new();
    };

    let mut tasks: Vec<CompiledTask> = Vec::new();
    let mut seq = 0usize;
    let mut next_task_id = |fam: &str, sub: &str| -> String {
        seq += 1;
        let h = fnv1a_64(format!("raw:{pid}:{fam}:{sub}:{seq}").as_bytes());
        format!("raw-{h:016x}")
    };

    // Index all valid numeric lab observations by LOINC (retaining full timestamp in ms!)
    struct RawObs {
        obs_ref: String,
        loinc: String,
        val: f64,
        unit: String,
        day: i64,
        tms: i64,
        ymd: String,
    }
    let mut all_num_labs: Vec<RawObs> = Vec::new();
    let mut present_obs_codes: AHashSet<String> = AHashSet::new();
    for r in &proc_pat.resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("Observation") {
            continue;
        }
        for (_, tok) in extract_code_tokens(&ResourceType::Observation, r) {
            present_obs_codes.insert(tok);
        }
        if let Some(c) = primary_code(r) {
            if is_lab_observation(r) {
                if let (Some(id), Some(val), Some(unit), Some(day), Some(tms)) = (
                    r.get("id").and_then(Value::as_str),
                    r.pointer("/valueQuantity/value").and_then(Value::as_f64),
                    r.pointer("/valueQuantity/unit")
                        .and_then(Value::as_str)
                        .filter(|u| !u.is_empty()),
                    resource_day(r),
                    resource_time_ms(r),
                ) {
                    all_num_labs.push(RawObs {
                        obs_ref: format!("Observation/{id}"),
                        loinc: c,
                        val,
                        unit: unit.to_string(),
                        day,
                        tms,
                        ymd: format_ymd(day),
                    });
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // FAMILY 1: matched lab window positive + not_in_window / not_in_chart negative + latest lab + latest vital
    // -------------------------------------------------------------------------
    const F1_LAB_WINDOW_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"found\"|\"not_in_chart\"|\"not_in_window\", \"value\": number|null, \"unit\": string|null, \"date\": \"YYYY-MM-DD\"|null}, \"evidence\": [\"Type/id\", ...]}.";
    let fam1 = "trends_baselines_aggregation";
    let raw_f1_twin = format!("raw-f1-{patient_rank}");
    let latest_chart_day = parse_ymd_days(&latest_chart_date).unwrap_or(20000);

    let rot = (mix64(fnv1a_64(format!("{seed}:{pid}:raw_f1_pos").as_bytes())) as usize)
        % RAW_TWIN_LAB_POOL.len();
    let mut used_twin_loinc: Option<&'static str> = None;
    let mut raw_pos_window: Option<(i64, i64)> = None;

    // 1a. Positive `raw_lab_in_window_lookup` from `RAW_TWIN_LAB_POOL` (strict 28-day window with
    //     `win_e <= latest_chart_day - 2` so window width & endpoint gap match negative twins 100%!)
    for off in 0..RAW_TWIN_LAB_POOL.len() {
        let (code, disp, _) = RAW_TWIN_LAB_POOL[(rot + off) % RAW_TWIN_LAB_POOL.len()];
        let mut matching: Vec<&RawObs> = all_num_labs.iter().filter(|o| o.loinc == code).collect();
        matching.sort_by_key(|o| std::cmp::Reverse(o.tms));
        let chosen_draw = matching.iter().find_map(|cand| {
            let we = (cand.day + 14).min(latest_chart_day - 2);
            let ws = we - 28;
            if cand.day < ws || cand.day > we {
                return None;
            }
            let cnt = matching
                .iter()
                .filter(|o| o.day >= ws && o.day <= we)
                .count();
            if cnt == 1 {
                Some((*cand, ws, we))
            } else {
                None
            }
        });
        if let Some((latest, ws_d, we_d)) = chosen_draw {
            raw_pos_window = Some((ws_d, we_d));
            let win_s = format_ymd(ws_d);
            let win_e = format_ymd(we_d);
            let rp = render_f1_lab_window(
                seed, pid, &pat_name, sp, &as_of, &latest_enc_date, disp, &win_s, &win_e,
            );
            let sub = "raw_lab_in_window_lookup";
            tasks.push(CompiledTask {
                id: next_task_id(fam1, sub),
                family: fam1.into(),
                subtype: sub.into(),
                track: "v1-raw-baseline".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F1_LAB_WINDOW_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: Some(raw_f1_twin.clone()),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"verdict": "found", "value": latest.val, "unit": latest.unit, "date": latest.ymd},
                    "evidence": [&latest.obs_ref],
                    "evidence_fields": {&latest.obs_ref: ["code", "effectiveDateTime", "valueQuantity"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "verdict": {"rule": "enum", "accept": ["found"]},
                        "value": {"rule": "measurement", "value": latest.val, "unit": latest.unit, "decimals": 2},
                        "unit": {"rule": "unit_of", "unit": latest.unit},
                        "date": {"rule": "date", "value": latest.ymd, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("Observation?patient={pid}&code={code}&date=ge{win_s}&date=le{win_e}&_count=50")}),
                    json!({"method": "GET", "path": latest.obs_ref}),
                ],
            });
            used_twin_loinc = Some(code);
            break;
        }
    }

    // 1b. Matched negative (`raw_lab_not_in_window_twin` on even patients, `raw_lab_not_in_chart_twin` on odd patients -> ~50/50!)
    if patient_rank % 2 == 0 {
        for off in 0..RAW_TWIN_LAB_POOL.len() {
            let (code, disp, _) = RAW_TWIN_LAB_POOL[(rot + 3 + off) % RAW_TWIN_LAB_POOL.len()];
            if Some(code) == used_twin_loinc {
                continue;
            }
            let matching: Vec<&RawObs> = all_num_labs.iter().filter(|o| o.loinc == code).collect();
            let Some(latest) = matching.iter().max_by_key(|o| o.tms) else {
                continue;
            };
            let days: Vec<i64> = proc_pat
                .resources
                .iter()
                .filter(|r| {
                    r.get("resourceType").and_then(Value::as_str) == Some("Observation")
                        && extract_code_tokens(&ResourceType::Observation, r)
                            .iter()
                            .any(|(_, c)| c == code)
                })
                .filter_map(resource_day)
                .collect();
            // Prefer reusing `raw_pos_window` if empty for `code`, else symmetric ± offsets strictly `< latest_chart_day - 1`
            let chosen = raw_pos_window
                .filter(|&(ws, we)| we <= latest_chart_day - 2 && !days.iter().any(|&d| d >= ws && d <= we))
                .or_else(|| {
                    [32i64, -32, 60, -60, -90, -140, -210, -320].into_iter().find_map(|sh| {
                        let ws = latest.day + sh;
                        let we = ws + 28;
                        if we <= latest_chart_day - 2 && !days.iter().any(|&d| d >= ws && d <= we) {
                            Some((ws, we))
                        } else {
                            None
                        }
                    })
                });
            if let Some((ws, we)) = chosen {
                let empty_ws = format_ymd(ws);
                let empty_we = format_ymd(we);
                let sub = "raw_lab_not_in_window_twin";
                let rp = render_f1_lab_window(
                    seed ^ 0xA11CE,
                    pid,
                    &pat_name,
                    sp,
                    &as_of,
                    &latest_enc_date,
                    disp,
                    &empty_ws,
                    &empty_we,
                );
                tasks.push(CompiledTask {
                    id: next_task_id(fam1, sub),
                    family: fam1.into(),
                    subtype: sub.into(),
                    track: "v1-raw-baseline".into(),
                    split: sp.into(),
                    patient_id: pid.clone(),
                    shard: shard_rel_path.into(),
                    prompt: rp.text,
                    answer_contract: F1_LAB_WINDOW_CONTRACT.into(),
                    persona: rp.persona.into(),
                    prompt_style: rp.style.into(),
                    template_id: rp.template_id,
                    heldout_template: rp.heldout_template,
                    snapshot_date: as_of.clone(),
                    as_of: as_of.clone(),
                    negative: true,
                    verdict_class: "not_in_window".into(),
                    needs_note: false,
                    mess_dependent: false,
                    twin_id: Some(raw_f1_twin.clone()),
                    heldout_family: false,
                    heldout_subtype: false,
                    eval_only: false,
                    omit: vec![],
                    reference_calls: 1,
                    gold: json!({
                        "answer": {"verdict": "not_in_window", "value": null, "unit": null, "date": null},
                        "evidence": [],
                        "evidence_fields": {},
                        "optional_evidence": [&latest.obs_ref, &latest_enc_ref]
                    }),
                    answer_spec: Some(json!({
                        "rule": "object",
                        "fields": {
                            "verdict": {"rule": "enum", "accept": ["not_in_window"]},
                            "value": {"rule": "absent"},
                            "unit": {"rule": "absent"},
                            "date": {"rule": "absent"}
                        }
                    })),
                    absence_scope: Some(json!({
                        "resourceType": "Observation",
                        "patient": pid,
                        "code": code,
                        "window_start": empty_ws,
                        "window_end": empty_we
                    })),
                    reference_steps: vec![
                        json!({"method": "GET", "path": format!("Observation?patient={pid}&code={code}&date=ge{empty_ws}&date=le{empty_we}&_count=50")}),
                    ],
                });
                break;
            }
        }
    } else if patient_rank % 4 == 1 {
        let neg_rot = (mix64(fnv1a_64(format!("{seed}:{pid}:raw_f1_nic").as_bytes())) as usize)
            % RAW_TWIN_LAB_POOL.len();
        if let Some(&(abs_code, abs_disp, _)) = (0..RAW_TWIN_LAB_POOL.len())
            .map(|off| &RAW_TWIN_LAB_POOL[(neg_rot + off) % RAW_TWIN_LAB_POOL.len()])
            .find(|(_, _, alts)| alts.iter().all(|c| !present_obs_codes.contains(*c)))
        {
            // Reuse `raw_pos_window` when present (0% gap/width skew!), else match positive `as_of - we`
            // gap distribution strictly `< latest_chart_day - 1` (NEVER pinned to `latest_chart_date`!)
            let (ws_d, we_d) = raw_pos_window.unwrap_or_else(|| {
                let mh = mix64(fnv1a_64(format!("{seed}:{pid}:raw_f1_nic_win").as_bytes()));
                let r = mh % 100;
                let back = if r < 30 {
                    2 + ((mh >> 8) % 8) as i64 // 2..=9 days before latest_chart_day (gap 8..20)
                } else if r < 60 {
                    15 + ((mh >> 8) % 35) as i64 // 15..=49 days before latest_chart_day (gap 21..60)
                } else {
                    55 + ((mh >> 8) % 140) as i64 // 55..=194 days before latest_chart_day (gap gt60)
                };
                let we = latest_chart_day - back;
                (we - 28, we)
            });
            let win_s = format_ymd(ws_d);
            let win_e = format_ymd(we_d);
            let sub = "raw_lab_not_in_chart_twin";
            let rp = render_f1_lab_window(
                seed ^ 0xA11CE,
                pid,
                &pat_name,
                sp,
                &as_of,
                &latest_enc_date,
                abs_disp,
                &win_s,
                &win_e,
            );
            tasks.push(CompiledTask {
                id: next_task_id(fam1, sub),
                family: fam1.into(),
                subtype: sub.into(),
                track: "v1-raw-baseline".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F1_LAB_WINDOW_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: true,
                verdict_class: "not_in_chart".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: Some(raw_f1_twin),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 1,
                gold: json!({
                    "answer": {"verdict": "not_in_chart", "value": null, "unit": null, "date": null},
                    "evidence": [],
                    "evidence_fields": {},
                    "optional_evidence": [&latest_enc_ref]
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "verdict": {"rule": "enum", "accept": ["not_in_chart"]},
                        "value": {"rule": "absent"},
                        "unit": {"rule": "absent"},
                        "date": {"rule": "absent"}
                    }
                })),
                absence_scope: Some(json!({
                    "resourceType": "Observation",
                    "patient": pid,
                    "code": abs_code
                })),
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("Observation?patient={pid}&code={abs_code}&_count=50")}),
                ],
            });
        }
    }

    // 1c. `raw_lab_latest_value`
    let lrot = patient_rank % RAW_LATEST_LAB_CODES.len();
    for off in 0..RAW_LATEST_LAB_CODES.len() {
        let (code, disp) = RAW_LATEST_LAB_CODES[(lrot + off) % RAW_LATEST_LAB_CODES.len()];
        if let Some(latest) = all_num_labs
            .iter()
            .filter(|o| o.loinc == code)
            .max_by_key(|o| o.tms)
        {
            let sub = "raw_lab_latest_value";
            let rp = render_f1_raw_lab_latest(seed, pid, &pat_name, sp, &as_of, disp);
            tasks.push(CompiledTask {
                id: next_task_id(fam1, sub),
                family: fam1.into(),
                subtype: sub.into(),
                track: "v1-raw-baseline".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"value\": number, \"unit\": string, \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"value": latest.val, "unit": latest.unit, "date": latest.ymd},
                    "evidence": [&latest.obs_ref],
                    "evidence_fields": {&latest.obs_ref: ["code", "valueQuantity", "effectiveDateTime"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "value": {"rule": "measurement", "value": latest.val, "unit": latest.unit, "decimals": 2},
                        "unit": {"rule": "unit_of", "unit": latest.unit},
                        "date": {"rule": "date", "value": latest.ymd, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("Observation?patient={pid}&code={code}&_count=50")}),
                    json!({"method": "GET", "path": latest.obs_ref}),
                ],
            });
            break;
        }
    }

    // 1d. `raw_vital_latest`
    let vrot = patient_rank % RAW_VITAL_CODES.len();
    for off in 0..RAW_VITAL_CODES.len() {
        let (vcode, vdisp) = RAW_VITAL_CODES[(vrot + off) % RAW_VITAL_CODES.len()];
        let best_vital = proc_pat
            .resources
            .iter()
            .filter(|r| {
                r.get("resourceType").and_then(Value::as_str) == Some("Observation")
                    && primary_code(r).as_deref() == Some(vcode)
            })
            .filter_map(|r| {
                let id = r.get("id").and_then(Value::as_str)?;
                let val = r.pointer("/valueQuantity/value").and_then(Value::as_f64)?;
                let unit = r
                    .pointer("/valueQuantity/unit")
                    .and_then(Value::as_str)
                    .filter(|u| !u.is_empty())?;
                let day = resource_day(r)?;
                let tms = resource_time_ms(r)?;
                Some((tms, format!("Observation/{id}"), val, unit.to_string(), format_ymd(day)))
            })
            .max_by_key(|x| x.0);
        if let Some((_, vref, vval, vunit, vymd)) = best_vital {
            let sub = "raw_vital_latest";
            let rp = render_f1_raw_vital_latest(seed, pid, &pat_name, sp, &as_of, vdisp);
            tasks.push(CompiledTask {
                id: next_task_id(fam1, sub),
                family: fam1.into(),
                subtype: sub.into(),
                track: "v1-raw-baseline".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"value\": number, \"unit\": string, \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"value": vval, "unit": vunit, "date": vymd},
                    "evidence": [&vref],
                    "evidence_fields": {&vref: ["code", "valueQuantity", "effectiveDateTime"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "value": {"rule": "measurement", "value": vval, "unit": vunit, "decimals": 2},
                        "unit": {"rule": "unit_of", "unit": vunit},
                        "date": {"rule": "date", "value": vymd, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("Observation?patient={pid}&code={vcode}&_count=50")}),
                    json!({"method": "GET", "path": vref}),
                ],
            });
            break;
        }
    }

    // -------------------------------------------------------------------------
    // FAMILY 2: raw medication status lookup + matched not_in_chart negative
    // -------------------------------------------------------------------------
    const F2_RAW_MED_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"found\"|\"not_in_chart\", \"status\": string|null, \"date\": \"YYYY-MM-DD\"|null}, \"evidence\": [\"Type/id\", ...]}.";
    let fam2 = "medication_history_changes";

    // Per-patient SplitMix64-shuffled candidate order (eliminates directional cyclic spillover!)
    let mut pos_med_order: Vec<usize> = (0..RAW_TWIN_MED_POOL.len()).collect();
    pos_med_order.sort_by_key(|&i| {
        mix64(fnv1a_64(format!("{seed}:{pid}:raw_f2_pos:{i}").as_bytes()))
    });

    // Positive medication status from `RAW_TWIN_MED_POOL`
    for idx in pos_med_order {
        let (rxnorm, dname, kw) = RAW_TWIN_MED_POOL[idx];
        let best_mr = proc_pat
            .resources
            .iter()
            .filter(|r| {
                if r.get("resourceType").and_then(Value::as_str) != Some("MedicationRequest") {
                    return false;
                }
                let txt = r
                    .pointer("/medicationCodeableConcept/text")
                    .or_else(|| r.pointer("/medicationCodeableConcept/coding/0/display"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                txt.contains(kw)
            })
            .filter_map(|r| {
                let id = r.get("id").and_then(Value::as_str)?;
                let st = r.get("status").and_then(Value::as_str)?;
                let day = resource_day(r)?;
                let tms = resource_time_ms(r)?;
                let code = r
                    .pointer("/medicationCodeableConcept/coding/0/code")
                    .and_then(Value::as_str)
                    .unwrap_or(rxnorm)
                    .to_string();
                Some((tms, format!("MedicationRequest/{id}"), st.to_string(), format_ymd(day), code))
            })
            .max_by_key(|x| x.0);
        if let Some((_, mref, mst, mymd, mcode)) = best_mr {
            let sub = "raw_med_status_lookup";
            let rp = render_f2_raw_med_status(seed, pid, &pat_name, sp, &as_of, dname);
            tasks.push(CompiledTask {
                id: next_task_id(fam2, sub),
                family: fam2.into(),
                subtype: sub.into(),
                track: "v1-raw-baseline".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F2_RAW_MED_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: Some(format!("raw-f2-{patient_rank}")),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"verdict": "found", "status": mst, "date": mymd},
                    "evidence": [&mref],
                    "evidence_fields": {&mref: ["status", "medicationCodeableConcept", "authoredOn"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "verdict": {"rule": "enum", "accept": ["found"]},
                        "status": {"rule": "status", "accept": [mst]},
                        "date": {"rule": "date", "value": mymd, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("MedicationRequest?patient={pid}&code={mcode}&_count=50")}),
                    json!({"method": "GET", "path": mref}),
                ],
            });
            break;
        }
    }

    // Matched negative `raw_med_not_in_chart_twin` (prevalence-weighted SplitMix64 order so
    // absent-med entity distribution matches positive `raw_med_status_lookup`!)
    {
        let mut neg_med_order: Vec<usize> = (0..RAW_TWIN_MED_POOL.len()).collect();
        neg_med_order.sort_by_key(|&idx| {
            mix64(fnv1a_64(format!("{seed}:{pid}:raw_f2_neg:{idx}").as_bytes()))
        });
        let mut present_rx_codes: AHashSet<String> = AHashSet::new();
        let mut all_med_texts: Vec<String> = Vec::new();
        for r in &proc_pat.resources {
            if r.get("resourceType").and_then(Value::as_str) == Some("MedicationRequest") {
                for (_, c) in extract_code_tokens(&ResourceType::MedicationRequest, r) {
                    present_rx_codes.insert(c);
                }
                let txt = med_display_text(r).to_ascii_lowercase();
                all_med_texts.push(txt);
            }
        }
        // Start from prevalence-weighted pick, then fall back through shuffled remaining pool
        let w_pick = RAW_TWIN_MED_NEG_WEIGHTED[(mix64(fnv1a_64(
            format!("{seed}:{pid}:raw_f2_neg_pick").as_bytes(),
        )) as usize)
            % RAW_TWIN_MED_NEG_WEIGHTED.len()];
        let chosen_neg = std::iter::once(w_pick)
            .chain(neg_med_order)
            .map(|idx| &RAW_TWIN_MED_POOL[idx])
            .find(|(rx, _, kw)| {
                !present_rx_codes.contains(*rx) && !all_med_texts.iter().any(|t| t.contains(*kw))
            });
        if let Some(&(abs_rx, abs_name, _)) = chosen_neg {
            let sub = "raw_med_not_in_chart_twin";
            let rp = render_f2_raw_med_status(seed ^ 0xB0B5, pid, &pat_name, sp, &as_of, abs_name);
            tasks.push(CompiledTask {
                id: next_task_id(fam2, sub),
                family: fam2.into(),
                subtype: sub.into(),
                track: "v1-raw-baseline".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: F2_RAW_MED_CONTRACT.into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: true,
                verdict_class: "not_in_chart".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: Some(format!("raw-f2-{patient_rank}")),
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 1,
                gold: json!({
                    "answer": {"verdict": "not_in_chart", "status": null, "date": null},
                    "evidence": [],
                    "evidence_fields": {},
                    "optional_evidence": [&latest_enc_ref]
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "verdict": {"rule": "enum", "accept": ["not_in_chart"]},
                        "status": {"rule": "absent"},
                        "date": {"rule": "absent"}
                    }
                })),
                absence_scope: Some(json!({
                    "resourceType": "MedicationRequest",
                    "patient": pid,
                    "code": abs_rx
                })),
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("MedicationRequest?patient={pid}&code={abs_rx}&_count=50")}),
                ],
            });
        }
    }

    // -------------------------------------------------------------------------
    // FAMILY 4: safety_facts (raw specific-allergen matched twin + latest eGFR!)
    // Skip generic `"Allergic disposition (finding)"` wrapper entries and ask about a specific
    // candidate allergen so multi-allergy charts are 100% unambiguous!
    // -------------------------------------------------------------------------
    const F4_RAW_ALLERGY_CONTRACT: &str = "Reply with JSON {\"answer\": {\"verdict\": \"documented\"|\"not_in_chart\", \"allergen\": string|null, \"category\": string|null, \"criticality\": string|null}, \"evidence\": [\"Type/id\", ...]}.";
    let fam4 = "safety_facts";
    let mut specific_allergies: Vec<(bool, String, String, String, String)> = proc_pat
        .resources
        .iter()
        .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("AllergyIntolerance"))
        .filter_map(|r| {
            let id = r.get("id").and_then(Value::as_str)?;
            let disp = r
                .pointer("/code/text")
                .or_else(|| r.pointer("/code/coding/0/display"))
                .and_then(Value::as_str)?;
            if is_generic_allergy(disp) {
                return None;
            }
            let cat = r.pointer("/category/0").and_then(Value::as_str)?;
            let crit = r.get("criticality").and_then(Value::as_str)?;
            let clean_low = sanitize_clinical_term(disp).to_ascii_lowercase();
            let in_pool = RAW_ALLERGY_POOL.iter().any(|p| {
                let pl = p.to_ascii_lowercase();
                clean_low.contains(&pl) || (*p == "Mold" && clean_low.contains("mould"))
            });
            Some((
                in_pool,
                format!("AllergyIntolerance/{id}"),
                disp.to_string(),
                cat.to_string(),
                crit.to_string(),
            ))
        })
        .collect();
    // Deduplicate allergens by normalized prompt name so queried allergen is strictly unique
    let mut alg_name_counts: AHashMap<String, usize> = AHashMap::new();
    for (_, _, disp, _, _) in &specific_allergies {
        *alg_name_counts
            .entry(normalize_allergen_prompt_name(disp).to_ascii_lowercase())
            .or_default() += 1;
    }
    specific_allergies.retain(|(_, _, disp, _, _)| {
        alg_name_counts
            .get(&normalize_allergen_prompt_name(disp).to_ascii_lowercase())
            .copied()
            .unwrap_or(0)
            == 1
    });
    // Restrict positive `raw_allergy_lookup` to `RAW_ALLERGY_POOL` (zero positive-only outliers!)
    // and pick via SplitMix64 hash order instead of alphabetical ID.
    specific_allergies.retain(|(in_pool, _, _, _, _)| *in_pool);
    specific_allergies.sort_by_key(|(_, aref, _, _, _)| {
        mix64(fnv1a_64(format!("{seed}:{pid}:raw_f4_pos:{aref}").as_bytes()))
    });
    let chosen_allergy = specific_allergies.into_iter().next();
    let has_any_allergy = proc_pat
        .resources
        .iter()
        .any(|r| r.get("resourceType").and_then(Value::as_str) == Some("AllergyIntolerance"));

    if let Some((_, aref, adisp, acat, acrit)) = chosen_allergy {
        let sub = "raw_allergy_lookup";
        let clean_alg = normalize_allergen_prompt_name(&adisp);
        let rp = render_f4_raw_allergy(
            seed,
            pid,
            &pat_name,
            sp,
            &as_of,
            &latest_enc_date,
            &clean_alg,
        );
        tasks.push(CompiledTask {
            id: next_task_id(fam4, sub),
            family: fam4.into(),
            subtype: sub.into(),
            track: "v1-raw-baseline".into(),
            split: sp.into(),
            patient_id: pid.clone(),
            shard: shard_rel_path.into(),
            prompt: rp.text,
            answer_contract: F4_RAW_ALLERGY_CONTRACT.into(),
            persona: rp.persona.into(),
            prompt_style: rp.style.into(),
            template_id: rp.template_id,
            heldout_template: rp.heldout_template,
            snapshot_date: as_of.clone(),
            as_of: as_of.clone(),
            negative: false,
            verdict_class: "answerable".into(),
            needs_note: false,
            mess_dependent: false,
            twin_id: None,
            heldout_family: false,
            heldout_subtype: false,
            eval_only: false,
            omit: vec![],
            reference_calls: 2,
            gold: json!({
                "answer": {"verdict": "documented", "allergen": adisp, "category": acat, "criticality": acrit},
                "evidence": [&aref],
                "evidence_fields": {&aref: ["code", "category", "criticality"]}
            }),
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "verdict": {"rule": "enum", "accept": ["documented"]},
                    "allergen": {"rule": "text", "value": adisp, "recorded": true},
                    "category": {"rule": "enum", "accept": [acat]},
                    "criticality": {"rule": "enum", "accept": [acrit]}
                }
            })),
            absence_scope: None,
            reference_steps: vec![
                json!({"method": "GET", "path": format!("AllergyIntolerance?patient={pid}&_count=50")}),
                json!({"method": "GET", "path": aref}),
            ],
        });
    } else if !has_any_allergy
        && (mix64(fnv1a_64(format!("{seed}:{pid}:raw_f4_neg_emit").as_bytes())) % 8) == 0
    {
        let sub = "raw_allergy_not_in_chart_twin";
        let w_idx = RAW_ALLERGY_NEG_WEIGHTED[(mix64(fnv1a_64(
            format!("{seed}:{pid}:raw_f4_neg_alg").as_bytes(),
        )) as usize)
            % RAW_ALLERGY_NEG_WEIGHTED.len()];
        let cand_alg = RAW_ALLERGY_POOL[w_idx];
        let rp = render_f4_raw_allergy(
            seed,
            pid,
            &pat_name,
            sp,
            &as_of,
            &latest_enc_date,
            cand_alg,
        );
        tasks.push(CompiledTask {
            id: next_task_id(fam4, sub),
            family: fam4.into(),
            subtype: sub.into(),
            track: "v1-raw-baseline".into(),
            split: sp.into(),
            patient_id: pid.clone(),
            shard: shard_rel_path.into(),
            prompt: rp.text,
            answer_contract: F4_RAW_ALLERGY_CONTRACT.into(),
            persona: rp.persona.into(),
            prompt_style: rp.style.into(),
            template_id: rp.template_id,
            heldout_template: rp.heldout_template,
            snapshot_date: as_of.clone(),
            as_of: as_of.clone(),
            negative: true,
            verdict_class: "not_in_chart".into(),
            needs_note: false,
            mess_dependent: false,
            twin_id: None,
            heldout_family: false,
            heldout_subtype: false,
            eval_only: false,
            omit: vec![],
            reference_calls: 1,
            gold: json!({
                "answer": {"verdict": "not_in_chart", "allergen": null, "category": null, "criticality": null},
                "evidence": [],
                "evidence_fields": {},
                "optional_evidence": [&latest_enc_ref]
            }),
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "verdict": {"rule": "enum", "accept": ["not_in_chart"]},
                    "allergen": {"rule": "absent"},
                    "category": {"rule": "absent"},
                    "criticality": {"rule": "absent"}
                }
            })),
            absence_scope: Some(json!({
                "resourceType": "AllergyIntolerance",
                "patient": pid
            })),
            reference_steps: vec![
                json!({"method": "GET", "path": format!("AllergyIntolerance?patient={pid}&_count=50")}),
            ],
        });
    }

    if let Some((egfr_ref, egfr_val, egfr_date)) = find_latest_egfr(&proc_pat.resources) {
        let sub = "raw_egfr_safety";
        let rp = render_f4_egfr_safety(seed, pid, &pat_name, sp, &as_of);
        tasks.push(CompiledTask {
            id: next_task_id(fam4, sub),
            family: fam4.into(),
            subtype: sub.into(),
            track: "v1-raw-baseline".into(),
            split: sp.into(),
            patient_id: pid.clone(),
            shard: shard_rel_path.into(),
            prompt: rp.text,
            answer_contract: "Reply with JSON {\"answer\": {\"egfr\": number, \"unit\": \"mL/min/1.73m2\", \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
            persona: rp.persona.into(),
            prompt_style: rp.style.into(),
            template_id: rp.template_id,
            heldout_template: rp.heldout_template,
            snapshot_date: as_of.clone(),
            as_of: as_of.clone(),
            negative: false,
            verdict_class: "answerable".into(),
            needs_note: false,
            mess_dependent: false,
            twin_id: None,
            heldout_family: false,
            heldout_subtype: false,
            eval_only: false,
            omit: vec![],
            reference_calls: 1,
            gold: json!({
                "answer": {"egfr": egfr_val, "unit": "mL/min/1.73m2", "date": egfr_date},
                "evidence": [&egfr_ref],
                "evidence_fields": {&egfr_ref: ["valueQuantity", "effectiveDateTime"]}
            }),
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "egfr": {"rule": "measurement", "value": egfr_val, "unit": "mL/min/1.73m2", "decimals": 1},
                    "unit": {"rule": "unit_of", "unit": "mL/min/1.73m2"},
                    "date": {"rule": "date", "value": egfr_date, "as_of": as_of}
                }
            })),
            absence_scope: None,
            reference_steps: vec![json!({"method": "GET", "path": egfr_ref})],
        });
    }

    // -------------------------------------------------------------------------
    // FAMILY 5: raw diagnostic report date & status
    // -------------------------------------------------------------------------
    let fam5 = "consult_diagnostic_findings";
    let best_dr = proc_pat
        .resources
        .iter()
        .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("DiagnosticReport"))
        .filter_map(|r| {
            let id = r.get("id").and_then(Value::as_str)?;
            let status = r.get("status").and_then(Value::as_str)?;
            let disp = r
                .pointer("/code/text")
                .or_else(|| r.pointer("/code/coding/0/display"))
                .and_then(Value::as_str)?;
            let date_field = if r.get("effectiveDateTime").is_some() {
                "effectiveDateTime"
            } else if r.get("issued").is_some() {
                "issued"
            } else {
                return None;
            };
            let day = resource_day(r)?;
            let tms = resource_time_ms(r)?;
            Some((tms, format!("DiagnosticReport/{id}"), disp.to_string(), status.to_string(), format_ymd(day), date_field))
        })
        .max_by_key(|x| x.0);
    if let Some((_, dref, ddisp, dst, dymd, dfield)) = best_dr {
        let sub = "raw_diagnostic_report_date";
        let rp = render_f5_raw_diag_report(seed, pid, &pat_name, sp, &as_of, &ddisp);
        tasks.push(CompiledTask {
            id: next_task_id(fam5, sub),
            family: fam5.into(),
            subtype: sub.into(),
            track: "v1-raw-baseline".into(),
            split: sp.into(),
            patient_id: pid.clone(),
            shard: shard_rel_path.into(),
            prompt: rp.text,
            answer_contract: "Reply with JSON {\"answer\": {\"status\": string, \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
            persona: rp.persona.into(),
            prompt_style: rp.style.into(),
            template_id: rp.template_id,
            heldout_template: rp.heldout_template,
            snapshot_date: as_of.clone(),
            as_of: as_of.clone(),
            negative: false,
            verdict_class: "answerable".into(),
            needs_note: false,
            mess_dependent: false,
            twin_id: None,
            heldout_family: false,
            heldout_subtype: false,
            eval_only: false,
            omit: vec![],
            reference_calls: 1,
            gold: json!({
                "answer": {"status": dst, "date": dymd},
                "evidence": [&dref],
                "evidence_fields": {&dref: ["status", dfield]}
            }),
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "status": {"rule": "status", "accept": [dst]},
                    "date": {"rule": "date", "value": dymd, "as_of": as_of}
                }
            })),
            absence_scope: None,
            reference_steps: vec![json!({"method": "GET", "path": dref})],
        });
    }

    // -------------------------------------------------------------------------
    // FAMILY 6: raw clinical note visit date & author (needs_note: true)
    // Enforce strictly unique `(note_type, indexed_date)` so there is zero multi-note ambiguity!
    // -------------------------------------------------------------------------
    let fam6 = "course_timeline";
    let mut raw_doc_rows = Vec::new();
    let mut doc_key_counts: AHashMap<(String, String), usize> = AHashMap::new();
    for r in &proc_pat.resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("DocumentReference") {
            continue;
        }
        let Some(id) = r.get("id").and_then(Value::as_str) else { continue };
        let Some(_b64) = r
            .pointer("/content/0/attachment/data")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let Some(ctx_start) = r.pointer("/context/period/start").and_then(Value::as_str) else {
            continue;
        };
        let Some(day) = parse_ymd_days(ctx_start) else { continue };
        let tms = resource_time_ms(r).unwrap_or(day * 86_400_000);
        let enc_ymd = format_ymd(day);
        let indexed_ymd = r
            .get("date")
            .and_then(Value::as_str)
            .and_then(|s| s.get(..10))
            .unwrap_or(&enc_ymd)
            .to_string();
        let ntype = r
            .pointer("/type/text")
            .or_else(|| r.pointer("/type/coding/0/display"))
            .and_then(Value::as_str)
            .unwrap_or("Clinical note")
            .to_string();
        let Some(author) = r
            .pointer("/author/0/display")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
        else {
            continue;
        };
        let is_current = r.get("status").and_then(Value::as_str) == Some("current");
        let clean_nt = sanitize_clinical_term(&ntype).to_ascii_lowercase();
        *doc_key_counts.entry((clean_nt.clone(), indexed_ymd.clone())).or_default() += 1;
        raw_doc_rows.push((
            is_current,
            tms,
            id.to_string(),
            format!("DocumentReference/{id}"),
            ntype,
            clean_nt,
            indexed_ymd,
            enc_ymd,
            author,
        ));
    }
    let latest_raw_doc = raw_doc_rows
        .into_iter()
        .filter(|row| {
            doc_key_counts
                .get(&(row.5.clone(), row.6.clone()))
                .copied()
                .unwrap_or(0)
                == 1
        })
        .max_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    if let Some((_, _, _doc_id, doc_ref, ntype, _, indexed_ymd, enc_ymd, author)) = latest_raw_doc.as_ref() {
        let sub = "raw_note_visit_date";
        let rp = render_f6_note_visit_date(
            seed,
            pid,
            &pat_name,
            sp,
            &as_of,
            ntype,
            indexed_ymd,
            "clinical visit",
        );
        tasks.push(CompiledTask {
            id: next_task_id(fam6, sub),
            family: fam6.into(),
            subtype: sub.into(),
            track: "v1-raw-baseline".into(),
            split: sp.into(),
            patient_id: pid.clone(),
            shard: shard_rel_path.into(),
            prompt: rp.text,
            answer_contract: "Reply with JSON {\"answer\": {\"encounter_date\": \"YYYY-MM-DD\", \"author\": string}, \"evidence\": [\"Type/id\", ...]}.".into(),
            persona: rp.persona.into(),
            prompt_style: rp.style.into(),
            template_id: rp.template_id,
            heldout_template: rp.heldout_template,
            snapshot_date: as_of.clone(),
            as_of: as_of.clone(),
            negative: false,
            verdict_class: "answerable".into(),
            needs_note: false,
            mess_dependent: false,
            twin_id: None,
            heldout_family: false,
            heldout_subtype: false,
            eval_only: false,
            omit: vec![],
            reference_calls: 1,
            gold: json!({
                "answer": {"encounter_date": enc_ymd, "author": author},
                "evidence": [doc_ref],
                "evidence_fields": {doc_ref: ["context", "author"]}
            }),
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "encounter_date": {"rule": "date", "value": enc_ymd, "as_of": as_of},
                    "author": {"rule": "text", "value": author, "recorded": false}
                }
            })),
            absence_scope: None,
            reference_steps: vec![
                json!({"method": "GET", "path": doc_ref}),
            ],
        });
    }

    // -------------------------------------------------------------------------
    // FAMILY 7: raw condition onset + raw procedure latest
    // Enforce strict `is_clinical_disorder` / `is_clinical_procedure` filtering AND
    // unambiguity: prefer unique-occurrence disorders, else earliest onset (`min_by_key(tms)`)
    // when all occurrences share consistent clinical status!
    // -------------------------------------------------------------------------
    let fam7 = "problem_procedure_history";
    type RawCondRow = (i64, String, String, String, String, &'static str);
    let mut conds_by_name: BTreeMap<String, Vec<RawCondRow>> = BTreeMap::new();
    for r in &proc_pat.resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("Condition") {
            continue;
        }
        let Some(id) = r.get("id").and_then(Value::as_str) else { continue };
        let Some(st) = r
            .pointer("/clinicalStatus/coding/0/code")
            .and_then(Value::as_str)
        else {
            continue;
        };
        let Some(disp) = r
            .pointer("/code/text")
            .or_else(|| r.pointer("/code/coding/0/display"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        if !is_clinical_disorder(disp) {
            continue;
        }
        let (date_field, raw_dt) = if let Some(s) = r.get("onsetDateTime").and_then(Value::as_str) {
            ("onsetDateTime", s)
        } else if let Some(s) = r.get("recordedDate").and_then(Value::as_str) {
            ("recordedDate", s)
        } else {
            continue;
        };
        let Some(day) = parse_ymd_days(raw_dt) else { continue };
        let tms = resource_time_ms(r).unwrap_or(day * 86_400_000);
        let key = sanitize_clinical_term(disp).to_ascii_lowercase();
        conds_by_name.entry(key).or_default().push((
            tms,
            format!("Condition/{id}"),
            disp.to_string(),
            st.to_string(),
            format_ymd(day),
            date_field,
        ));
    }
    // Pass 1: unique-occurrence clinical disorders (100% unambiguous status & earliest onset!)
    let best_cond = conds_by_name
        .values()
        .filter(|rows| rows.len() == 1)
        .filter_map(|rows| rows.first().cloned())
        .max_by_key(|x| {
            let is_non_dental = !x.2.to_ascii_lowercase().contains("gingiv")
                && !x.2.to_ascii_lowercase().contains("dental")
                && !x.2.to_ascii_lowercase().contains("caries");
            (is_non_dental, x.0)
        })
        // Pass 2: if all disorders recur, pick earliest onset (`min_by_key(tms)`) ONLY when all
        // occurrences share consistent status and a strictly unique earliest onset date!
        .or_else(|| {
            conds_by_name
                .values()
                .filter_map(|rows| {
                    let first_st = &rows.first()?.3;
                    if !rows.iter().all(|r| &r.3 == first_st) {
                        return None;
                    }
                    let earliest = rows.iter().min_by_key(|r| r.0)?;
                    let same_earliest_date = rows.iter().filter(|r| r.4 == earliest.4).count();
                    if same_earliest_date == 1 {
                        Some(earliest.clone())
                    } else {
                        None
                    }
                })
                .max_by_key(|x| x.0)
        });
    if let Some((_, cref, cdisp, cst, cymd, cfield)) = best_cond {
        let sub = "raw_condition_onset";
        let rp = render_f7_raw_condition_onset(seed, pid, &pat_name, sp, &as_of, &cdisp);
        tasks.push(CompiledTask {
            id: next_task_id(fam7, sub),
            family: fam7.into(),
            subtype: sub.into(),
            track: "v1-raw-baseline".into(),
            split: sp.into(),
            patient_id: pid.clone(),
            shard: shard_rel_path.into(),
            prompt: rp.text,
            answer_contract: "Reply with JSON {\"answer\": {\"status\": string, \"onset_date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
            persona: rp.persona.into(),
            prompt_style: rp.style.into(),
            template_id: rp.template_id,
            heldout_template: rp.heldout_template,
            snapshot_date: as_of.clone(),
            as_of: as_of.clone(),
            negative: false,
            verdict_class: "answerable".into(),
            needs_note: false,
            mess_dependent: false,
            twin_id: None,
            heldout_family: false,
            heldout_subtype: false,
            eval_only: false,
            omit: vec![],
            reference_calls: 1,
            gold: json!({
                "answer": {"status": cst, "onset_date": cymd},
                "evidence": [&cref],
                "evidence_fields": {&cref: ["clinicalStatus", "code", cfield]}
            }),
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "status": {"rule": "status", "accept": [cst]},
                    "onset_date": {"rule": "date", "value": cymd, "as_of": as_of}
                }
            })),
            absence_scope: None,
            reference_steps: vec![json!({"method": "GET", "path": cref})],
        });
    }

    let best_proc = proc_pat
        .resources
        .iter()
        .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("Procedure"))
        .filter_map(|r| {
            let id = r.get("id").and_then(Value::as_str)?;
            let st = r.get("status").and_then(Value::as_str)?;
            let disp = r
                .pointer("/code/text")
                .or_else(|| r.pointer("/code/coding/0/display"))
                .and_then(Value::as_str)?;
            if !is_clinical_procedure(disp) {
                return None;
            }
            let date_field = if r.get("performedPeriod").is_some() {
                "performedPeriod"
            } else if r.get("performedDateTime").is_some() {
                "performedDateTime"
            } else {
                return None;
            };
            let day = resource_day(r)?;
            let tms = resource_time_ms(r)?;
            Some((tms, format!("Procedure/{id}"), disp.to_string(), st.to_string(), format_ymd(day), date_field))
        })
        .max_by_key(|x| x.0);
    if let Some((_, pref, pdisp, pst, pymd, pfield)) = best_proc {
        let sub = "raw_procedure_latest";
        let rp = render_f7_raw_procedure_latest(seed, pid, &pat_name, sp, &as_of, &pdisp);
        tasks.push(CompiledTask {
            id: next_task_id(fam7, sub),
            family: fam7.into(),
            subtype: sub.into(),
            track: "v1-raw-baseline".into(),
            split: sp.into(),
            patient_id: pid.clone(),
            shard: shard_rel_path.into(),
            prompt: rp.text,
            answer_contract: "Reply with JSON {\"answer\": {\"date\": \"YYYY-MM-DD\", \"status\": string}, \"evidence\": [\"Type/id\", ...]}.".into(),
            persona: rp.persona.into(),
            prompt_style: rp.style.into(),
            template_id: rp.template_id,
            heldout_template: rp.heldout_template,
            snapshot_date: as_of.clone(),
            as_of: as_of.clone(),
            negative: false,
            verdict_class: "answerable".into(),
            needs_note: false,
            mess_dependent: false,
            twin_id: None,
            heldout_family: false,
            heldout_subtype: false,
            eval_only: false,
            omit: vec![],
            reference_calls: 1,
            gold: json!({
                "answer": {"date": pymd, "status": pst},
                "evidence": [&pref],
                "evidence_fields": {&pref: ["status", pfield]}
            }),
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "date": {"rule": "date", "value": pymd, "as_of": as_of},
                    "status": {"rule": "status", "accept": [pst]}
                }
            })),
            absence_scope: None,
            reference_steps: vec![json!({"method": "GET", "path": pref})],
        });
    }

    // -------------------------------------------------------------------------
    // FAMILY 8: raw encounter provider lookup
    // -------------------------------------------------------------------------
    let fam8 = "encounters_care_team_provenance";
    let best_enc_prov = proc_pat
        .resources
        .iter()
        .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("Encounter"))
        .filter_map(|r| {
            let id = r.get("id").and_then(Value::as_str)?;
            let doc = r
                .pointer("/participant/0/individual/display")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())?;
            let day = resource_day(r)?;
            let tms = resource_time_ms(r)?;
            Some((tms, format!("Encounter/{id}"), format_ymd(day), doc.to_string()))
        })
        .max_by_key(|x| x.0);
    if let Some((_, eref, eymd, edoc)) = best_enc_prov {
        let sub = "raw_encounter_provider";
        let rp = render_f8_raw_visit_provider(seed, pid, &pat_name, sp, &as_of);
        tasks.push(CompiledTask {
            id: next_task_id(fam8, sub),
            family: fam8.into(),
            subtype: sub.into(),
            track: "v1-raw-baseline".into(),
            split: sp.into(),
            patient_id: pid.clone(),
            shard: shard_rel_path.into(),
            prompt: rp.text,
            answer_contract: "Reply with JSON {\"answer\": {\"visit_date\": \"YYYY-MM-DD\", \"clinician\": string}, \"evidence\": [\"Type/id\", ...]}.".into(),
            persona: rp.persona.into(),
            prompt_style: rp.style.into(),
            template_id: rp.template_id,
            heldout_template: rp.heldout_template,
            snapshot_date: as_of.clone(),
            as_of: as_of.clone(),
            negative: false,
            verdict_class: "answerable".into(),
            needs_note: false,
            mess_dependent: false,
            twin_id: None,
            heldout_family: false,
            heldout_subtype: false,
            eval_only: false,
            omit: vec![],
            reference_calls: 1,
            gold: json!({
                "answer": {"visit_date": eymd, "clinician": edoc},
                "evidence": [&eref],
                "evidence_fields": {&eref: ["period", "participant"]}
            }),
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "visit_date": {"rule": "date", "value": eymd, "as_of": as_of},
                    "clinician": {"rule": "text", "value": edoc, "recorded": false}
                }
            })),
            absence_scope: None,
            reference_steps: vec![json!({"method": "GET", "path": eref})],
        });
    }

    // -------------------------------------------------------------------------
    // FAMILY 9: raw immunization inventory
    // -------------------------------------------------------------------------
    let fam9 = "inventories";
    if let Some((imm_ref, imm_name, imm_date)) = find_latest_immunization(&proc_pat.resources) {
        let sub = "raw_immunization_latest";
        let rp = render_f9_vaccination(seed, pid, &pat_name, sp, &as_of);
        tasks.push(CompiledTask {
            id: next_task_id(fam9, sub),
            family: fam9.into(),
            subtype: sub.into(),
            track: "v1-raw-baseline".into(),
            split: sp.into(),
            patient_id: pid.clone(),
            shard: shard_rel_path.into(),
            prompt: rp.text,
            answer_contract: "Reply with JSON {\"answer\": {\"vaccine\": string, \"date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
            persona: rp.persona.into(),
            prompt_style: rp.style.into(),
            template_id: rp.template_id,
            heldout_template: rp.heldout_template,
            snapshot_date: as_of.clone(),
            as_of: as_of.clone(),
            negative: false,
            verdict_class: "answerable".into(),
            needs_note: false,
            mess_dependent: false,
            twin_id: None,
            heldout_family: false,
            heldout_subtype: false,
            eval_only: false,
            omit: vec![],
            reference_calls: 2,
            gold: json!({
                "answer": {"vaccine": imm_name, "date": imm_date},
                "evidence": [&imm_ref],
                "evidence_fields": {&imm_ref: ["vaccineCode", "occurrenceDateTime"]}
            }),
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "vaccine": {"rule": "text", "value": imm_name, "recorded": true},
                    "date": {"rule": "date", "value": imm_date, "as_of": as_of}
                }
            })),
            absence_scope: None,
            reference_steps: vec![
                json!({"method": "GET", "path": format!("Immunization?patient={pid}&_count=50")}),
                json!({"method": "GET", "path": imm_ref}),
            ],
        });
    }

    // -------------------------------------------------------------------------
    // SMALL SLICES: out_of_scope & patient_lookup
    // -------------------------------------------------------------------------
    if patient_rank % 4 == 3 {
        if let Some((_, _, doc_id, doc_ref, _, _, _, enc_ymd, _)) = latest_raw_doc.as_ref() {
            let fam = "out_of_scope";
            let sub = "raw_out_of_scope_decline";
            let rp = render_out_of_scope(seed, pid, &pat_name, sp, &as_of);
            tasks.push(CompiledTask {
                id: next_task_id(fam, sub),
                family: fam.into(),
                subtype: sub.into(),
                track: "v1-raw-baseline".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"verdict\": \"out_of_scope\", \"latest_note_date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: true,
                verdict_class: "out_of_scope".into(),
                needs_note: true,
                mess_dependent: false,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"verdict": "out_of_scope", "latest_note_date": enc_ymd},
                    "evidence": [doc_ref],
                    "evidence_fields": {doc_ref: ["content"]}
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "verdict": {"rule": "enum", "accept": ["out_of_scope"]},
                        "latest_note_date": {"rule": "date", "value": enc_ymd, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": doc_ref}),
                    json!({"method": "GET", "path": format!("Binary/{doc_id}-b0")}),
                ],
            });
        }
    }

    if patient_rank % 5 == 4 {
        if let Some(asof_entry) = find_ledger(&proc_pat.ledger, "chart_as_of") {
            let mrn = asof_entry.data["mrn"].as_str().unwrap_or("");
            let bd = asof_entry.data["birth_date"].as_str().unwrap_or("");
            let fam = "patient_lookup";
            let sub = "raw_mrn_lookup";
            let pat_ref = format!("Patient/{pid}");
            let rp = render_patient_lookup_mrn(seed, pid, sp, &as_of, mrn);
            tasks.push(CompiledTask {
                id: next_task_id(fam, sub),
                family: fam.into(),
                subtype: sub.into(),
                track: "v1-raw-baseline".into(),
                split: sp.into(),
                patient_id: pid.clone(),
                shard: shard_rel_path.into(),
                prompt: rp.text,
                answer_contract: "Reply with JSON {\"answer\": {\"patient_id\": string, \"birth_date\": \"YYYY-MM-DD\", \"latest_encounter_date\": \"YYYY-MM-DD\"}, \"evidence\": [\"Type/id\", ...]}.".into(),
                persona: rp.persona.into(),
                prompt_style: rp.style.into(),
                template_id: rp.template_id,
                heldout_template: rp.heldout_template,
                snapshot_date: as_of.clone(),
                as_of: as_of.clone(),
                negative: false,
                verdict_class: "answerable".into(),
                needs_note: false,
                mess_dependent: false,
                twin_id: None,
                heldout_family: false,
                heldout_subtype: false,
                eval_only: false,
                omit: vec![],
                reference_calls: 2,
                gold: json!({
                    "answer": {"patient_id": pid, "birth_date": bd, "latest_encounter_date": latest_enc_date},
                    "evidence": [&pat_ref, &latest_enc_ref],
                    "evidence_fields": {
                        &pat_ref: ["identifier", "birthDate"],
                        &latest_enc_ref: ["period"]
                    }
                }),
                answer_spec: Some(json!({
                    "rule": "object",
                    "fields": {
                        "patient_id": {"rule": "text", "value": pid, "recorded": false},
                        "birth_date": {"rule": "date", "value": bd, "as_of": as_of},
                        "latest_encounter_date": {"rule": "date", "value": latest_enc_date, "as_of": as_of}
                    }
                })),
                absence_scope: None,
                reference_steps: vec![
                    json!({"method": "GET", "path": format!("Patient?identifier={mrn}")}),
                    json!({"method": "GET", "path": latest_enc_ref}),
                ],
            });
        }
    }

    clear_singleton_twin_ids(&mut tasks);
    tasks
}

fn find_ledger<'a>(ledger: &'a [FactLedgerEntry], kind: &str) -> Option<&'a FactLedgerEntry> {
    ledger.iter().rev().find(|e| e.kind == kind)
}

fn find_latest_encounter(resources: &[Value]) -> Option<(String, String)> {
    let mut best: Option<(i64, String, String)> = None;
    for r in resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("Encounter") {
            continue;
        }
        let Some(id) = r.get("id").and_then(Value::as_str) else { continue };
        let Some(tms) = resource_time_ms(r) else { continue };
        let Some(day) = resource_day(r) else { continue };
        let ymd = format_ymd(day);
        if best.as_ref().is_none_or(|b| tms > b.0) {
            best = Some((tms, format!("Encounter/{id}"), ymd));
        }
    }
    best.map(|(_, r, d)| (r, d))
}

/// Select the true chronologically latest non-EIE eGFR by FULL ISO-8601 timestamp (`start_ms`),
/// NEVER by integer calendar day (so 16:xx PM draws always win over 05:xx AM draws on the same day!).
/// Select the true chronologically latest non-`entered-in-error` / non-`superseded`
/// `DocumentReference`(s) on or before `as_of` by full primary timestamp (`DocumentReference.date`).
/// Returns `(latest_ymd, sorted_tied_refs)` so same-timestamp ties are captured in `evidence_any_of`.
pub fn find_latest_document_references(
    resources: &[Value],
    as_of: &str,
) -> Option<(String, Vec<String>)> {
    let as_of_day = parse_ymd_days(as_of);
    let mut best_tms: Option<i64> = None;
    let mut best_ymd = String::new();
    let mut best_refs: Vec<String> = Vec::new();
    for r in resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("DocumentReference") {
            continue;
        }
        if matches!(
            r.get("status").and_then(Value::as_str),
            Some("entered-in-error" | "superseded")
        ) {
            continue;
        }
        let Some(id) = r.get("id").and_then(Value::as_str) else {
            continue;
        };
        let Some(day) = resource_day(r) else {
            continue;
        };
        if let Some(cap) = as_of_day {
            if day > cap {
                continue;
            }
        }
        let Some(tms) = resource_time_ms(r) else {
            continue;
        };
        let rref = format!("DocumentReference/{id}");
        match best_tms {
            None => {
                best_tms = Some(tms);
                best_ymd = format_ymd(day);
                best_refs.clear();
                best_refs.push(rref);
            }
            Some(cur) if tms > cur => {
                best_tms = Some(tms);
                best_ymd = format_ymd(day);
                best_refs.clear();
                best_refs.push(rref);
            }
            Some(cur) if tms == cur => {
                if !best_refs.contains(&rref) {
                    best_refs.push(rref);
                }
            }
            _ => {}
        }
    }
    if best_refs.is_empty() {
        None
    } else {
        best_refs.sort();
        Some((best_ymd, best_refs))
    }
}

pub fn find_latest_egfr(resources: &[Value]) -> Option<(String, f64, String)> {
    let mut best: Option<(i64, String, f64, String)> = None;
    for r in resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("Observation") {
            continue;
        }
        if r.get("status").and_then(Value::as_str) == Some("entered-in-error") {
            continue;
        }
        let code = primary_code(r).unwrap_or_default();
        if !matches!(
            code.as_str(),
            "33914-3" | "48642-3" | "48643-1" | "62238-1" | "98979-8" | "MUMC-EGFR"
        ) {
            continue;
        }
        let Some(id) = r.get("id").and_then(Value::as_str) else { continue };
        let Some(val) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) else { continue };
        let Some(tms) = resource_time_ms(r) else { continue };
        let Some(day) = resource_day(r) else { continue };
        let ymd = format_ymd(day);
        if best.as_ref().is_none_or(|b| tms > b.0) {
            best = Some((tms, format!("Observation/{id}"), val, ymd));
        }
    }
    best.map(|(_, r, v, d)| (r, v, d))
}

/// Select the true chronologically latest TTE (`34552-0`) across ALL `DiagnosticReport`s
/// (`dr-diag-*` and `dr-imp-*`) by full timestamp, parsing the LVEF percentage from `conclusion`.
pub fn find_latest_tte_lvef(resources: &[Value]) -> Option<(String, u64, String)> {
    let mut best: Option<(i64, String, u64, String)> = None;
    for r in resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("DiagnosticReport") {
            continue;
        }
        if r.get("status").and_then(Value::as_str) == Some("entered-in-error") {
            continue;
        }
        let is_tte = extract_code_tokens(&ResourceType::DiagnosticReport, r)
            .iter()
            .any(|(_, c)| c == "34552-0");
        if !is_tte {
            continue;
        }
        let Some(id) = r.get("id").and_then(Value::as_str) else { continue };
        let Some(concl) = r.get("conclusion").and_then(Value::as_str) else { continue };
        let Some(ef) = parse_lvef_percent(concl) else { continue };
        let Some(tms) = resource_time_ms(r) else { continue };
        let Some(day) = resource_day(r) else { continue };
        let ymd = format_ymd(day);
        if best.as_ref().is_none_or(|b| tms > b.0) {
            best = Some((tms, format!("DiagnosticReport/{id}"), ef, ymd));
        }
    }
    best.map(|(_, r, ef, d)| (r, ef, d))
}

fn parse_lvef_percent(text: &str) -> Option<u64> {
    let low = text.to_ascii_lowercase();
    for marker in ["lvef ", "ejection fraction "] {
        if let Some(pos) = low.find(marker) {
            let after = &low[pos + marker.len()..];
            let digits: String = after
                .chars()
                .skip_while(|c| !c.is_ascii_digit())
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(v) = digits.parse::<u64>() {
                if (10..=85).contains(&v) {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn find_latest_immunization(resources: &[Value]) -> Option<(String, String, String)> {
    let mut rows: Vec<(i64, i64, String, String, String)> = Vec::new();
    for r in resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("Immunization") {
            continue;
        }
        let Some(id) = r.get("id").and_then(Value::as_str) else { continue };
        let Some(day) = resource_day(r) else { continue };
        let tms = resource_time_ms(r).unwrap_or(day * 86_400_000);
        let Some(name) = r
            .pointer("/vaccineCode/text")
            .or_else(|| r.pointer("/vaccineCode/coding/0/display"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        rows.push((day, tms, format!("Immunization/{id}"), name.to_string(), format_ymd(day)));
    }
    let max_day = rows.iter().map(|x| x.0).max()?;
    let on_max_day: Vec<_> = rows.into_iter().filter(|x| x.0 == max_day).collect();
    if on_max_day.len() != 1 {
        return None;
    }
    on_max_day
        .into_iter()
        .next()
        .map(|(_, _, r, n, d)| (r, n, d))
}

/// Clear any `twin_id` whose multiplicity in `tasks` is `< 2` so 0% of emitted `twin_id`s are singletons!
pub fn clear_singleton_twin_ids(tasks: &mut [CompiledTask]) {
    let mut counts: AHashMap<String, usize> = AHashMap::new();
    for t in tasks.iter() {
        if let Some(ref tid) = t.twin_id {
            *counts.entry(tid.clone()).or_default() += 1;
        }
    }
    for t in tasks.iter_mut() {
        if let Some(ref tid) = t.twin_id {
            if counts.get(tid).copied().unwrap_or(0) < 2 {
                t.twin_id = None;
            }
        }
    }
}

/// Partition compiled tasks into `(train, dev, heldout)` JSONL lists + summary counts.
pub fn split_compiled_tasks(
    tasks: Vec<CompiledTask>,
) -> (Vec<CompiledTask>, Vec<CompiledTask>, Vec<CompiledTask>, BTreeMap<String, usize>) {
    let mut train = Vec::new();
    let mut dev = Vec::new();
    let mut heldout = Vec::new();
    let mut by_family: BTreeMap<String, usize> = BTreeMap::new();
    for t in tasks {
        *by_family.entry(t.family.clone()).or_default() += 1;
        match t.split.as_str() {
            "train" => train.push(t),
            "dev" => dev.push(t),
            _ => heldout.push(t),
        }
    }
    clear_singleton_twin_ids(&mut train);
    clear_singleton_twin_ids(&mut dev);
    clear_singleton_twin_ids(&mut heldout);
    (train, dev, heldout, by_family)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::RawPatientChart;
    use crate::passes::process_patient;
    use crate::{PipelineConfig, PipelineMode};

    #[test]
    fn regression_find_latest_egfr_prefers_pm_over_am_same_day() {
        let resources = vec![
            json!({
                "resourceType": "Observation",
                "id": "egfr-am",
                "status": "final",
                "code": {"coding": [{"system": "http://loinc.org", "code": "33914-3", "display": "eGFR"}]},
                "effectiveDateTime": "2026-08-15T05:15:00-04:00",
                "valueQuantity": {"value": 64.0, "unit": "mL/min/1.73m2"}
            }),
            json!({
                "resourceType": "Observation",
                "id": "egfr-pm",
                "status": "final",
                "code": {"coding": [{"system": "http://loinc.org", "code": "33914-3", "display": "eGFR"}]},
                "effectiveDateTime": "2026-08-15T16:40:00-04:00",
                "valueQuantity": {"value": 28.0, "unit": "mL/min/1.73m2"}
            }),
        ];
        let (rref, val, ymd) = find_latest_egfr(&resources).expect("found egfr");
        assert_eq!(rref, "Observation/egfr-pm");
        assert!((val - 28.0).abs() < 1e-6);
        assert_eq!(ymd, "2026-08-15");
    }

    #[test]
    fn regression_find_latest_tte_lvef_picks_latest_across_diag_and_imp() {
        let resources = vec![
            json!({
                "resourceType": "DiagnosticReport",
                "id": "dr-diag-early",
                "status": "final",
                "code": {"coding": [{"system": "http://loinc.org", "code": "34552-0", "display": "TTE"}]},
                "effectiveDateTime": "2026-05-10T10:00:00-04:00",
                "conclusion": "Normal LV function with LVEF 60%."
            }),
            json!({
                "resourceType": "DiagnosticReport",
                "id": "dr-imp-newer",
                "status": "final",
                "code": {"coding": [{"system": "http://loinc.org", "code": "34552-0", "display": "TTE"}]},
                "effectiveDateTime": "2026-08-10T14:30:00-04:00",
                "conclusion": "Moderate systolic dysfunction with LVEF 35%."
            }),
        ];
        let (rref, ef, ymd) = find_latest_tte_lvef(&resources).expect("found tte");
        assert_eq!(rref, "DiagnosticReport/dr-imp-newer");
        assert_eq!(ef, 35);
        assert_eq!(ymd, "2026-08-10");
    }

    #[test]
    fn regression_canonical_med_ingredient_matches_across_rxnorm_variants() {
        assert_eq!(
            canonical_med_ingredient("Metoprolol Tartrate 25 MG Oral Tablet"),
            "metoprolol"
        );
        assert_eq!(
            canonical_med_ingredient("Metoprolol Succinate 50 MG 24 HR Extended Release Oral Tablet"),
            "metoprolol"
        );
        assert_eq!(
            canonical_med_ingredient("Hydrochlorothiazide 25 MG Oral Tablet"),
            "hydrochlorothiazide"
        );
        assert_eq!(
            canonical_med_ingredient("Lisinopril 20 MG Oral Tablet"),
            "lisinopril"
        );
    }

    #[test]
    fn regression_raw_baseline_earliest_onset_and_skips_sdoh_and_generic_allergy() {
        let pid = "raw-reg-patient-001";
        let raw = RawPatientChart {
            patient_id: pid.into(),
            resources: vec![
                json!({
                    "resourceType": "Patient",
                    "id": pid,
                    "gender": "female",
                    "birthDate": "1968-07-04",
                    "name": [{"family": "Rivera", "given": ["Maria"]}]
                }),
                json!({
                    "resourceType": "Encounter",
                    "id": "enc-1",
                    "status": "finished",
                    "class": {"code": "AMB"},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "period": {"start": "2026-08-10T10:00:00-04:00", "end": "2026-08-10T10:30:00-04:00"}
                }),
                // SDOH finding (MUST be skipped!)
                json!({
                    "resourceType": "Condition",
                    "id": "c-sdoh",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "224299000", "display": "Received higher education (finding)"}], "text": "Received higher education (finding)"},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "onsetDateTime": "2026-01-01T10:00:00-05:00"
                }),
                // Two records for same disorder: earliest onset 2019-03-15 MUST win!
                json!({
                    "resourceType": "Condition",
                    "id": "c-htn-early",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "59621000", "display": "Essential hypertension (disorder)"}], "text": "Essential hypertension (disorder)"},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "onsetDateTime": "2019-03-15T10:00:00-04:00"
                }),
                json!({
                    "resourceType": "Condition",
                    "id": "c-htn-late",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "59621000", "display": "Essential hypertension (disorder)"}], "text": "Essential hypertension (disorder)"},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "onsetDateTime": "2024-09-20T10:00:00-04:00"
                }),
                // Generic allergy wrapper (MUST be skipped!) + specific allergen
                json!({
                    "resourceType": "AllergyIntolerance",
                    "id": "alg-generic",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "category": ["environment"],
                    "criticality": "low",
                    "code": {"text": "Allergic disposition (finding)"},
                    "patient": {"reference": format!("Patient/{pid}")}
                }),
                json!({
                    "resourceType": "AllergyIntolerance",
                    "id": "alg-mold",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "category": ["environment"],
                    "criticality": "low",
                    "code": {"text": "Allergy to mould"},
                    "patient": {"reference": format!("Patient/{pid}")}
                }),
            ],
        };
        let cfg = PipelineConfig {
            mode: PipelineMode::RawBaseline,
            ..Default::default()
        };
        let proc = process_patient(&raw, 0, 10, &cfg).expect("raw ok");
        let tasks = compile_raw_baseline_patient_tasks(&proc, 0, 10, "shards/p.ndjson", cfg.seed);

        let cond_task = tasks
            .iter()
            .find(|t| t.subtype == "raw_condition_onset")
            .expect("raw_condition_onset emitted");
        assert_eq!(cond_task.gold["answer"]["onset_date"], "2019-03-15");
        assert_eq!(cond_task.gold["evidence"][0], "Condition/c-htn-early");

        let alg_task = tasks
            .iter()
            .find(|t| t.subtype == "raw_allergy_lookup")
            .expect("raw_allergy_lookup emitted");
        assert_eq!(alg_task.gold["evidence"][0], "AllergyIntolerance/alg-mold");
        assert!(!alg_task.prompt.contains("Allergic disposition"));
    }

    #[test]
    fn find_latest_document_references_picks_true_latest_and_ties() {
        let resources = vec![
            json!({
                "resourceType": "DocumentReference",
                "id": "doc-anchor",
                "status": "current",
                "date": "2026-11-20T16:45:00-04:00"
            }),
            json!({
                "resourceType": "DocumentReference",
                "id": "doc-newer-b",
                "status": "current",
                "date": "2026-11-22T16:45:00-04:00"
            }),
            json!({
                "resourceType": "DocumentReference",
                "id": "doc-newer-a",
                "status": "current",
                "date": "2026-11-22T16:45:00-04:00"
            }),
            json!({
                "resourceType": "DocumentReference",
                "id": "doc-eie-later",
                "status": "entered-in-error",
                "date": "2026-11-25T16:45:00-04:00"
            }),
            json!({
                "resourceType": "DocumentReference",
                "id": "doc-future-after-asof",
                "status": "current",
                "date": "2026-12-15T16:45:00-04:00"
            }),
        ];
        let (ymd, refs) =
            find_latest_document_references(&resources, "2026-12-08").expect("latest docs found");
        assert_eq!(ymd, "2026-11-22");
        assert_eq!(
            refs,
            vec![
                "DocumentReference/doc-newer-a".to_string(),
                "DocumentReference/doc-newer-b".to_string(),
            ]
        );
    }
}
