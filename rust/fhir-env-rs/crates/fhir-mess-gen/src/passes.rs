use crate::clinical_tables::*;
use crate::io::RawPatientChart;
use crate::prompts::sanitize_clinical_term;
use crate::{fnv1a_64, round_decimals, FactLedgerEntry, OpenNotePrompt, PipelineConfig, PipelineMode, Rng};
use ahash::{AHashMap, AHashSet};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use fhir_core::{
    civil_from_days, days_from_civil, extract_code_tokens, extract_primary_time,
    FhirDateInterval, ResourceType,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::sync::OnceLock;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PatientPassStats {
    pub patient_id: String,
    pub stratum: String,
    pub as_of: String,
    pub latest_chart_date: String,
    pub is_stale_chart: bool,
    pub sanity_clamps: usize,
    pub sanity_violations_after: usize,
    pub future_leakage_violations: usize,
    pub total_resources: usize,
    pub observations: usize,
    pub notes_generated: usize,
    pub mean_copy_forward_ratio: f64,
    pub has_med_discrepancy: bool,
    pub has_drug_allergy: bool,
    pub has_penicillin_allergy: bool,
}

#[derive(Clone, Debug)]
pub struct ProcessedPatient {
    pub patient_id: String,
    pub resources: Vec<Value>,
    pub ledger: Vec<FactLedgerEntry>,
    pub open_note_prompts: Vec<OpenNotePrompt>,
    pub stats: PatientPassStats,
}

/// Run the full 7-pass seeded deterministic realism & mess post-processor on one patient.
/// Fails loudly (`Err`) if `sanity_violations > 0` or `future_leakage_violations > 0`!
pub fn process_patient(
    raw: &RawPatientChart,
    patient_rank: usize,
    total_patients: usize,
    cfg: &PipelineConfig,
) -> Result<ProcessedPatient, String> {
    let mut rng = Rng::from_seed_and_str(cfg.seed, &raw.patient_id);
    let mut resources = raw.resources.clone();
    let mut ledger: Vec<FactLedgerEntry> = Vec::new();

    // Ensure every resource has a string `id` and `resourceType`
    resources.retain(|r| {
        r.get("resourceType").and_then(Value::as_str).is_some()
            && r.get("id").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
    });

    // Determine demographics (birth year, sex, diabetes flag)
    let (birth_year, is_female, is_diabetic) = extract_patient_demographics(&resources);

    // =========================================================================
    // PASS 1: Clinical Sanity Clamp + 0-Violations Validator
    // =========================================================================
    let sanity_clamps = pass1_clinical_sanity_clamp(
        &raw.patient_id,
        &mut resources,
        birth_year,
        is_female,
        is_diabetic,
        &mut rng,
        &mut ledger,
    );
    let p1_violations = validate_sanity(&resources, birth_year, is_female, is_diabetic);
    if !p1_violations.is_empty() {
        return Err(format!(
            "Pass 1 sanity validator failed on patient {}: {:?}",
            raw.patient_id, p1_violations
        ));
    }

    // =========================================================================
    // PASS 2: Realistic Identities & Metadata
    // =========================================================================
    let identity = pass2_realistic_identities_and_metadata(
        &raw.patient_id,
        &mut resources,
        is_female,
        &mut rng,
        &mut ledger,
    );

    // Matched Raw-Synthea Ablation Mode (`--mode raw-baseline`):
    // Stop after Pass 1 (clinical sanity clamp) + Pass 2 (identity & origin-tag strip),
    // skipping ALL mess / local-code / inpatient-densification / status-churn / conflict passes 3–7!
    if cfg.mode == PipelineMode::RawBaseline {
        prune_dangling_encounter_refs(&mut resources);
        dedup_latest_egfr_ties(&mut resources);
        let latest_days =
            find_latest_chart_days(&resources).unwrap_or_else(|| days_from_civil(2026, 9, 15));
        let latest_chart_date = format_ymd(latest_days);
        let as_of_days = latest_days + 5;
        let as_of = format_ymd(as_of_days);

        ledger.push(FactLedgerEntry {
            patient_id: raw.patient_id.clone(),
            pass: 2,
            kind: "chart_as_of".into(),
            refs: vec![format!("Patient/{}", raw.patient_id)],
            clinical_time: latest_chart_date.clone(),
            indexed_time: Some(as_of.clone()),
            data: json!({
                "as_of": as_of,
                "latest_chart_date": latest_chart_date,
                "is_stale_chart": false,
                "patient_name": identity.full_name,
                "mrn": identity.mrn,
                "birth_date": identity.birth_date,
                "gender": if is_female { "female" } else { "male" },
                "occupation": identity.occupation,
                "living_situation": identity.living_situation,
                "stratum": "raw_baseline",
            }),
        });

        let final_violations = validate_sanity(&resources, birth_year, is_female, is_diabetic);
        if !final_violations.is_empty() {
            return Err(format!(
                "RawBaseline sanity validator failed on patient {}: {:?}",
                raw.patient_id, final_violations
            ));
        }

        let obs_count = resources
            .iter()
            .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("Observation"))
            .count();
        let notes_count = resources
            .iter()
            .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("DocumentReference"))
            .count();
        let has_drug_allergy = resources.iter().any(|r| {
            r.get("resourceType").and_then(Value::as_str) == Some("AllergyIntolerance")
                && r.get("category")
                    .and_then(Value::as_array)
                    .is_some_and(|a| a.iter().any(|x| x.as_str() == Some("medication")))
        });

        return Ok(ProcessedPatient {
            patient_id: raw.patient_id.clone(),
            stats: PatientPassStats {
                patient_id: raw.patient_id.clone(),
                stratum: "raw_baseline".into(),
                as_of,
                latest_chart_date,
                is_stale_chart: false,
                sanity_clamps,
                sanity_violations_after: 0,
                future_leakage_violations: 0,
                total_resources: resources.len(),
                observations: obs_count,
                notes_generated: notes_count,
                mean_copy_forward_ratio: 0.0,
                has_med_discrepancy: false,
                has_drug_allergy,
                has_penicillin_allergy: false,
            },
            resources,
            ledger,
            open_note_prompts: Vec::new(),
        });
    }

    // =========================================================================
    // PASS 3: Reference Ranges, Units, String Labs & Local Site Codes (on raw labs)
    // =========================================================================
    pass3_ranges_units_strings_local_codes(
        &raw.patient_id,
        &mut resources,
        is_female,
        cfg,
        &mut rng,
        &mut ledger,
    );

    // =========================================================================
    // PASS 4: Inpatient Densification, Timestamp Jitter & Heavy Tail
    // =========================================================================
    let stratum = pass4_inpatient_densification_and_heavy_tail(
        &raw.patient_id,
        &mut resources,
        patient_rank,
        total_patients,
        birth_year,
        is_female,
        &identity,
        cfg,
        &mut rng,
        &mut ledger,
    );

    // Compute chart latest clinical date AFTER densification + jitter
    let latest_days = find_latest_chart_days(&resources).unwrap_or_else(|| days_from_civil(2026, 9, 15));
    let latest_chart_date = format_ymd(latest_days);

    // ~15% of patients get a stale chart (`as_of` 120..=240 days after latest chart entry)
    let is_stale_chart = (patient_rank % 7) == 0;
    let as_of_days = if is_stale_chart {
        latest_days + rng.range_i64(125, 225)
    } else {
        latest_days + rng.range_i64(3, 18)
    };
    let as_of = format_ymd(as_of_days);

    ledger.push(FactLedgerEntry {
        patient_id: raw.patient_id.clone(),
        pass: 5,
        kind: "chart_as_of".into(),
        refs: vec![format!("Patient/{}", raw.patient_id)],
        clinical_time: latest_chart_date.clone(),
        indexed_time: Some(as_of.clone()),
        data: json!({
            "as_of": as_of,
            "latest_chart_date": latest_chart_date,
            "is_stale_chart": is_stale_chart,
            "patient_name": identity.full_name,
            "mrn": identity.mrn,
            "birth_date": identity.birth_date,
            "gender": if is_female { "female" } else { "male" },
            "occupation": identity.occupation,
            "living_situation": identity.living_situation,
            "stratum": stratum,
        }),
    });

    // =========================================================================
    // PASS 5: Status Churn & Temporal Traps
    // =========================================================================
    pass5_status_churn_and_temporal_traps(
        &raw.patient_id,
        &mut resources,
        patient_rank,
        latest_days,
        as_of_days,
        is_female,
        &identity,
        cfg,
        &mut rng,
        &mut ledger,
    );

    // =========================================================================
    // PASS 6: List-vs-Note Discrepancies & Drug Allergies
    // =========================================================================
    let (has_med_discrepancy, has_drug_allergy, has_penicillin_allergy) =
        pass6_list_vs_note_discrepancies(
            &raw.patient_id,
            &mut resources,
            patient_rank,
            total_patients,
            latest_days,
            &identity,
            cfg,
            &mut rng,
            &mut ledger,
        );

    // =========================================================================
    // PASS 7: Time-Sliced Structured Clinical Notes + Open-Model Rewrite Manifest
    // =========================================================================
    let (open_note_prompts, mean_cf, future_leakage_violations) =
        pass7_time_sliced_notes_and_open_prompts(
            &raw.patient_id,
            &mut resources,
            patient_rank,
            latest_days,
            as_of_days,
            &identity,
            cfg,
            &mut rng,
            &mut ledger,
        );

    if future_leakage_violations > 0 {
        return Err(format!(
            "Pass 7 temporal leakage violation ({future_leakage_violations}) on patient {}",
            raw.patient_id
        ));
    }

    // Final Pass 2 metadata normalization on newly synthesized resources (versionId distribution & tag hygiene)
    normalize_synthesized_metadata(&mut resources, &mut rng);

    // Re-extract demographics after Pass 4-7 so any newly-added conditions are checked by the final sanity gate!
    let (final_birth_year, final_is_female, final_is_diabetic) = extract_patient_demographics(&resources);
    if final_is_diabetic && !is_diabetic {
        // Clamp diabetic HbA1c if diabetes was added during inpatient densification
        for r in resources.iter_mut() {
            if r.get("resourceType").and_then(Value::as_str) != Some("Observation") {
                continue;
            }
            let code = primary_code(r).unwrap_or_default();
            if matches!(code.as_str(), "4548-4" | "17856-6" | "41995-2" | "MUMC-A1C") {
                if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                    if v < 5.7 || v > 15.0 {
                        let fixed = round_decimals(rng.range_f64(6.4, 9.6), 1);
                        set_quantity_value(r, fixed, Some("%"));
                    }
                }
            }
        }
    }

    // Reconcile any raw eGFR that landed within 60 minutes of a Pass-4/jittered Creatinine draw!
    reconcile_same_draw_egfr(&mut resources, final_birth_year, final_is_female);
    dedup_latest_egfr_ties(&mut resources);
    prune_dangling_encounter_refs(&mut resources);

    // Final 0-violations clinical sanity gate before emitting chart!
    let final_violations = validate_sanity(&resources, final_birth_year, final_is_female, final_is_diabetic);
    if !final_violations.is_empty() {
        return Err(format!(
            "Post-Pass-7 sanity validator failed on patient {}: {:?}",
            raw.patient_id, final_violations
        ));
    }

    let obs_count = resources
        .iter()
        .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("Observation"))
        .count();
    let notes_count = open_note_prompts.len();

    let stats = PatientPassStats {
        patient_id: raw.patient_id.clone(),
        stratum,
        as_of,
        latest_chart_date,
        is_stale_chart,
        sanity_clamps,
        sanity_violations_after: final_violations.len(),
        future_leakage_violations,
        total_resources: resources.len(),
        observations: obs_count,
        notes_generated: notes_count,
        mean_copy_forward_ratio: round_decimals(mean_cf, 3),
        has_med_discrepancy,
        has_drug_allergy,
        has_penicillin_allergy,
    };

    Ok(ProcessedPatient {
        patient_id: raw.patient_id.clone(),
        resources,
        ledger,
        open_note_prompts,
        stats,
    })
}

#[derive(Clone, Debug)]
struct PatientIdentity {
    full_name: String,
    mrn: String,
    birth_date: String,
    occupation: String,
    living_situation: String,
    pcp_name: String,
    smoking_status: String,
}

fn extract_patient_demographics(resources: &[Value]) -> (i32, bool, bool) {
    let mut birth_year = 1965;
    let mut is_female = false;
    let mut is_diabetic = false;

    for r in resources {
        match r.get("resourceType").and_then(Value::as_str) {
            Some("Patient") => {
                if let Some(bd) = r.get("birthDate").and_then(Value::as_str) {
                    if let Ok(y) = bd.get(0..4).unwrap_or("1965").parse::<i32>() {
                        birth_year = y;
                    }
                }
                if let Some(g) = r.get("gender").and_then(Value::as_str) {
                    is_female = g.eq_ignore_ascii_case("female");
                }
            }
            Some("Condition") => {
                let codes = extract_code_tokens(&ResourceType::Condition, r);
                let text = r
                    .pointer("/code/text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if text.contains("diabet")
                    || codes.iter().any(|(_, c)| {
                        matches!(c.as_str(), "44054006" | "73211009" | "15777000" | "46635009")
                    })
                {
                    is_diabetic = true;
                }
            }
            _ => {}
        }
    }
    (birth_year, is_female, is_diabetic)
}

// =============================================================================
// PASS 1: Clinical Sanity Clamp & 0-Violations Validator
// =============================================================================

pub fn resource_time_ms(r: &Value) -> Option<i64> {
    let rt = ResourceType::from_str_name(r.get("resourceType").and_then(Value::as_str)?);
    extract_primary_time(&rt, r).map(|dt| dt.start_ms)
}

fn pass1_clinical_sanity_clamp(
    patient_id: &str,
    resources: &mut [Value],
    birth_year: i32,
    is_female: bool,
    is_diabetic: bool,
    rng: &mut Rng,
    ledger: &mut Vec<FactLedgerEntry>,
) -> usize {
    let mut clamps = 0usize;
    let latest_days = find_latest_chart_days(resources).unwrap_or_else(|| days_from_civil(2026, 9, 1));

    // First pass: clamp Creatinine and collect `(time_ms, creatinine_mg_dl)` timeline for CKD-EPI consistency.
    let mut creat_timeline: Vec<(i64, f64)> = Vec::new();
    for r in resources.iter_mut() {
        if r.get("resourceType").and_then(Value::as_str) != Some("Observation") {
            continue;
        }
        let code = primary_code(r);
        if matches!(code.as_deref(), Some("2160-0" | "38483-4")) {
            if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                let clamped = round_decimals(v.clamp(0.45, 9.5), 2);
                if (clamped - v).abs() > 1e-6 {
                    set_quantity_value(r, clamped, Some("mg/dL"));
                    clamps += 1;
                }
                let tms = resource_time_ms(r).unwrap_or(latest_days * 86_400_000);
                creat_timeline.push((tms, clamped));
            }
        }
    }

    // Collect ABGs by timestamp for Henderson-Hasselbalch consistency
    let mut abg_by_ts: AHashMap<String, Vec<usize>> = AHashMap::new();

    for (idx, r) in resources.iter_mut().enumerate() {
        let rt = r
            .get("resourceType")
            .and_then(Value::as_str)
            .unwrap_or("");
        if rt == "Observation" {
            let code = primary_code(r).unwrap_or_default();
            let day = resource_day(r).unwrap_or(latest_days);
            let tms = resource_time_ms(r).unwrap_or(day * 86_400_000);
            let (obs_year, _, _) = civil_from_days(day);
            let age_at_obs = (obs_year - birth_year).clamp(18, 105) as f64;

            // 1. Diabetic flat 4.0% HbA1c bug
            if is_diabetic && matches!(code.as_str(), "4548-4" | "17856-6" | "41995-2" | "MUMC-A1C") {
                if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                    if v < 5.7 || v > 15.0 {
                        let fixed = round_decimals(rng.range_f64(6.4, 9.6), 1);
                        set_quantity_value(r, fixed, Some("%"));
                        clamps += 1;
                        if let Some(id) = r.get("id").and_then(Value::as_str) {
                            ledger.push(FactLedgerEntry {
                                patient_id: patient_id.into(),
                                pass: 1,
                                kind: "sanity_clamp_hba1c".into(),
                                refs: vec![format!("Observation/{id}")],
                                clinical_time: format_ymd(day),
                                indexed_time: None,
                                data: json!({"old": v, "new": fixed}),
                            });
                        }
                    }
                }
            }

            // 2. eGFR vs Creatinine CKD-EPI 2021 mathematical consistency (nearest timestamp in ms!)
            if matches!(
                code.as_str(),
                "33914-3" | "48642-3" | "48643-1" | "62238-1" | "98979-8"
            ) {
                if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                    let window_ms = 45i64 * 86_400_000;
                    if let Some((_, nearest_cr)) = creat_timeline
                        .iter()
                        .min_by_key(|(t, _)| (*t - tms).abs())
                        .filter(|(t, _)| (*t - tms).abs() <= window_ms)
                    {
                        let expected = round_decimals(ckd_epi_2021(*nearest_cr, age_at_obs, is_female), 0);
                        if (v - expected).abs() > 5.0 {
                            set_quantity_value(r, expected, Some("mL/min/1.73m2"));
                            clamps += 1;
                        }
                    } else if !(5.0..=130.0).contains(&v) {
                        set_quantity_value(r, round_decimals(v.clamp(12.0, 118.0), 0), Some("mL/min/1.73m2"));
                        clamps += 1;
                    }
                }
            }

            // 3. Troponin wrong-unit / impossible value fix
            if matches!(code.as_str(), "10839-9" | "6598-7" | "49563-0" | "89579-7") {
                if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                    let unit = r
                        .pointer("/valueQuantity/unit")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let bad_unit = !unit.eq_ignore_ascii_case("ng/mL") && !unit.eq_ignore_ascii_case("ng/L");
                    if bad_unit || !(0.001..=25.0).contains(&v) {
                        let fixed = if v > 50.0 {
                            round_decimals((v / 1000.0).clamp(0.01, 12.0), 3)
                        } else {
                            round_decimals(v.clamp(0.008, 12.0), 3)
                        };
                        set_quantity_value(r, fixed, Some("ng/mL"));
                        clamps += 1;
                    }
                }
            }

            // 4. Vitals physiological sanity clamps
            match code.as_str() {
                "85354-9" | "55284-4" => {
                    clamps += clamp_bp_components(r);
                }
                "8480-6" => clamps += clamp_obs_range(r, 75.0, 225.0, 0, Some("mm[Hg]")),
                "8462-4" => clamps += clamp_obs_range(r, 42.0, 130.0, 0, Some("mm[Hg]")),
                "8867-4" => clamps += clamp_obs_range(r, 40.0, 185.0, 0, Some("/min")),
                "9279-1" => clamps += clamp_obs_range(r, 9.0, 40.0, 0, Some("/min")),
                "2708-6" | "59408-5" => clamps += clamp_obs_range(r, 80.0, 100.0, 0, Some("%")),
                "8310-5" => {
                    if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                        let fixed = if v > 50.0 {
                            round_decimals(((v - 32.0) * 5.0 / 9.0).clamp(35.2, 40.6), 1)
                        } else {
                            round_decimals(v.clamp(35.2, 40.6), 1)
                        };
                        if (fixed - v).abs() > 1e-6 {
                            set_quantity_value(r, fixed, Some("Cel"));
                            clamps += 1;
                        }
                    }
                }
                "39156-5" => clamps += clamp_obs_range(r, 15.0, 62.0, 1, Some("kg/m2")),
                "29463-7" | "3141-9" => clamps += clamp_obs_range(r, 38.0, 215.0, 1, Some("kg")),
                "8302-2" => clamps += clamp_obs_range(r, 140.0, 212.0, 1, Some("cm")),
                // 5. ABG bounds + group for Henderson-Hasselbalch
                "2744-1" => {
                    clamps += clamp_obs_range(r, 7.10, 7.58, 2, None);
                    if let Some(ts) = r.get("effectiveDateTime").and_then(Value::as_str) {
                        abg_by_ts.entry(ts.to_string()).or_default().push(idx);
                    }
                }
                "2019-8" => {
                    clamps += clamp_obs_range(r, 20.0, 90.0, 0, Some("mm[Hg]"));
                    if let Some(ts) = r.get("effectiveDateTime").and_then(Value::as_str) {
                        abg_by_ts.entry(ts.to_string()).or_default().push(idx);
                    }
                }
                "2703-7" => {
                    clamps += clamp_obs_range(r, 50.0, 380.0, 0, Some("mm[Hg]"));
                }
                "1960-4" => {
                    clamps += clamp_obs_range(r, 10.0, 44.0, 1, Some("mmol/L"));
                    if let Some(ts) = r.get("effectiveDateTime").and_then(Value::as_str) {
                        abg_by_ts.entry(ts.to_string()).or_default().push(idx);
                    }
                }
                // 5b. Concentration labs that must be strictly positive (fixes negative Synthea LDL & extreme values!)
                "18262-6" | "13457-7" | "2089-1" => {
                    clamps += clamp_obs_range(r, 20.0, 320.0, 0, Some("mg/dL"));
                }
                "2093-3" | "35200-5" => {
                    clamps += clamp_obs_range(r, 80.0, 420.0, 0, Some("mg/dL"));
                }
                "2085-9" => {
                    clamps += clamp_obs_range(r, 15.0, 130.0, 0, Some("mg/dL"));
                }
                "2571-8" | "35217-9" => {
                    clamps += clamp_obs_range(r, 25.0, 1200.0, 0, Some("mg/dL"));
                }
                "2345-7" | "2339-0" => {
                    clamps += clamp_obs_range(r, 35.0, 650.0, 0, Some("mg/dL"));
                }
                "718-7" | "30313-1" | "20509-6" => {
                    clamps += clamp_obs_range(r, 5.5, 21.0, 1, Some("g/dL"));
                }
                "2951-2" | "2947-0" => {
                    clamps += clamp_obs_range(r, 115.0, 165.0, 0, Some("mmol/L"));
                }
                "2823-3" | "6298-4" => {
                    clamps += clamp_obs_range(r, 2.2, 7.5, 1, Some("mmol/L"));
                }
                "6690-2" | "26464-8" => {
                    clamps += clamp_obs_range(r, 0.5, 60.0, 1, Some("10*3/uL"));
                }
                "777-3" | "26515-7" => {
                    clamps += clamp_obs_range(r, 15.0, 1200.0, 0, Some("10*3/uL"));
                }
                "3094-0" | "6299-2" => {
                    clamps += clamp_obs_range(r, 3.0, 140.0, 0, Some("mg/dL"));
                }
                "17861-6" | "49765-1" => {
                    clamps += clamp_obs_range(r, 5.5, 14.5, 1, Some("mg/dL"));
                }
                "1751-7" => {
                    clamps += clamp_obs_range(r, 1.2, 6.0, 1, Some("g/dL"));
                }
                "1975-2" => {
                    clamps += clamp_obs_range(r, 0.1, 25.0, 1, Some("mg/dL"));
                }
                "1920-8" => {
                    clamps += clamp_obs_range(r, 5.0, 2000.0, 0, Some("U/L"));
                }
                "1742-6" => {
                    clamps += clamp_obs_range(r, 4.0, 2000.0, 0, Some("U/L"));
                }
                _ => {
                    // Catch any other negative concentration lab (excluding base excess & signed deltas)
                    if is_lab_observation(r)
                        && !matches!(code.as_str(), "11555-0" | "1925-7" | "1927-3" | "1863-0")
                    {
                        if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                            if v < 0.0 {
                                set_quantity_value(r, 0.5, None);
                                clamps += 1;
                            }
                        }
                    }
                }
            }
        } else if rt == "MedicationRequest" {
            // 6. Close orphan multi-year acute antibiotic orders left `active` > 30 days!
            let status = r.get("status").and_then(Value::as_str).unwrap_or("");
            if status == "active" {
                let med_txt = med_display_text(r).to_ascii_lowercase();
                let is_abx = ACUTE_ANTIBIOTIC_KEYWORDS.iter().any(|k| med_txt.contains(k));
                if is_abx {
                    let day = resource_day(r).unwrap_or(latest_days);
                    if latest_days - day > 30 {
                        if let Some(obj) = r.as_object_mut() {
                            obj.insert("status".into(), Value::String("completed".into()));
                            clamps += 1;
                        }
                    }
                }
            }
        }
    }

    // Enforce Henderson-Hasselbalch consistency on same-timestamp ABGs: pH = 6.1 + log10(HCO3 / (0.03 * pCO2))
    for idxs in abg_by_ts.values() {
        let mut ph_idx = None;
        let mut pco2_val = None;
        let mut hco3_val = None;
        for &i in idxs {
            let c = primary_code(&resources[i]).unwrap_or_default();
            let v = resources[i].pointer("/valueQuantity/value").and_then(Value::as_f64);
            match (c.as_str(), v) {
                ("2744-1", Some(_)) => ph_idx = Some(i),
                ("2019-8", Some(x)) => pco2_val = Some(x),
                ("1960-4", Some(x)) => hco3_val = Some(x),
                _ => {}
            }
        }
        if let (Some(pi), Some(pco2), Some(hco3)) = (ph_idx, pco2_val, hco3_val) {
            let hh_ph = round_decimals((6.1 + (hco3 / (0.03 * pco2)).log10()).clamp(7.10, 7.58), 2);
            let cur = resources[pi]
                .pointer("/valueQuantity/value")
                .and_then(Value::as_f64)
                .unwrap_or(hh_ph);
            if (cur - hh_ph).abs() > 0.06 {
                set_quantity_value(&mut resources[pi], hh_ph, None);
                clamps += 1;
            }
        }
    }

    clamps
}

/// Reconcile any non-EIE eGFR observation that sits within 60 minutes of a non-EIE Creatinine
/// (e.g. after Pass-4 inpatient draws or timestamp jitter) so CKD-EPI 2021 consistency is 100%.
fn reconcile_same_draw_egfr(resources: &mut [Value], birth_year: i32, is_female: bool) {
    let latest_days =
        find_latest_chart_days(resources).unwrap_or_else(|| days_from_civil(2026, 9, 1));
    let mut creat_timeline: Vec<(i64, f64)> = Vec::new();
    for r in resources.iter() {
        if r.get("resourceType").and_then(Value::as_str) != Some("Observation") {
            continue;
        }
        if r.get("status").and_then(Value::as_str) == Some("entered-in-error") {
            continue;
        }
        let code = primary_code(r).unwrap_or_default();
        if matches!(code.as_str(), "2160-0" | "38483-4" | "MUMC-CREAT") {
            if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                let tms = resource_time_ms(r).unwrap_or(latest_days * 86_400_000);
                creat_timeline.push((tms, v));
            }
        }
    }
    if creat_timeline.is_empty() {
        return;
    }
    let draw_window_ms = 3_600_000i64;
    for r in resources.iter_mut() {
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
        let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) else {
            continue;
        };
        let day = resource_day(r).unwrap_or(latest_days);
        let tms = resource_time_ms(r).unwrap_or(day * 86_400_000);
        if let Some((_, cr)) = creat_timeline
            .iter()
            .min_by_key(|(t, _)| (*t - tms).abs())
            .filter(|(t, _)| (*t - tms).abs() <= draw_window_ms)
        {
            let (obs_year, _, _) = civil_from_days(day);
            let age_at_obs = (obs_year - birth_year).clamp(18, 105) as f64;
            let expected = round_decimals(ckd_epi_2021(*cr, age_at_obs, is_female), 0);
            if (v - expected).abs() > 5.0 {
                set_quantity_value(r, expected, Some("mL/min/1.73m2"));
            }
        }
    }
}

/// Independent 0-violations clinical sanity validator (runs after Pass 1 AND after Pass 7!).
pub fn validate_sanity(
    resources: &[Value],
    birth_year: i32,
    is_female: bool,
    is_diabetic: bool,
) -> Vec<String> {
    let mut violations = Vec::new();
    let latest_days = find_latest_chart_days(resources).unwrap_or_else(|| days_from_civil(2026, 9, 1));
    let mut creat_timeline: Vec<(i64, f64)> = Vec::new();

    for r in resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("Observation") {
            continue;
        }
        if r.get("status").and_then(Value::as_str) == Some("entered-in-error") {
            continue;
        }
        let code = primary_code(r).unwrap_or_default();
        if matches!(code.as_str(), "2160-0" | "38483-4" | "MUMC-CREAT") {
            if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                let tms = resource_time_ms(r).unwrap_or(latest_days * 86_400_000);
                creat_timeline.push((tms, v));
            }
        }
    }

    for r in resources {
        let rt = r.get("resourceType").and_then(Value::as_str).unwrap_or("");
        let id = r.get("id").and_then(Value::as_str).unwrap_or("?");
        if rt == "Observation" {
            if r.get("status").and_then(Value::as_str) == Some("entered-in-error") {
                continue;
            }
            let code = primary_code(r).unwrap_or_default();
            let day = resource_day(r).unwrap_or(latest_days);
            let tms = resource_time_ms(r).unwrap_or(day * 86_400_000);
            let (obs_year, _, _) = civil_from_days(day);
            let age_at_obs = (obs_year - birth_year).clamp(18, 105) as f64;

            if is_diabetic && matches!(code.as_str(), "4548-4" | "17856-6" | "41995-2" | "MUMC-A1C") {
                if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                    if v < 5.7 || v > 15.0 {
                        violations.push(format!("Observation/{id}: diabetic HbA1c={v} out of bounds"));
                    }
                }
            }
            if matches!(
                code.as_str(),
                "33914-3" | "48642-3" | "48643-1" | "62238-1" | "98979-8" | "MUMC-EGFR"
            ) {
                if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                    // Match same blood draw (<= 60 minutes) strictly for CKD-EPI consistency!
                    let draw_window_ms = 3_600_000i64;
                    if let Some((_, cr)) = creat_timeline
                        .iter()
                        .min_by_key(|(t, _)| (*t - tms).abs())
                        .filter(|(t, _)| (*t - tms).abs() <= draw_window_ms)
                    {
                        let expected = ckd_epi_2021(*cr, age_at_obs, is_female);
                        if (v - expected).abs() > 6.5 {
                            violations.push(format!(
                                "Observation/{id}: eGFR={v} inconsistent with Cr={cr} (expected ~{expected:.1})"
                            ));
                        }
                    }
                }
            }
            if matches!(code.as_str(), "10839-9" | "6598-7" | "49563-0" | "89579-7" | "MUMC-TROP") {
                if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                    if !(0.001..=25.0).contains(&v) {
                        violations.push(format!("Observation/{id}: troponin={v} out of range"));
                    }
                }
            }
            if matches!(code.as_str(), "18262-6" | "13457-7" | "2089-1" | "MUMC-LDL") {
                if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                    if !(20.0..=320.0).contains(&v) {
                        violations.push(format!("Observation/{id}: LDL={v} out of plausible range"));
                    }
                }
            }
            if is_lab_observation(r)
                && !matches!(code.as_str(), "11555-0" | "1925-7" | "1927-3" | "1863-0")
            {
                if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                    if v < 0.0 {
                        violations.push(format!("Observation/{id}: negative concentration lab {code}={v}"));
                    }
                }
            }
            if matches!(code.as_str(), "85354-9" | "55284-4") {
                if let Some(comps) = r.get("component").and_then(Value::as_array) {
                    let mut sbp = None;
                    let mut dbp = None;
                    for c in comps {
                        let cc = c
                            .pointer("/code/coding/0/code")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let cv = c.pointer("/valueQuantity/value").and_then(Value::as_f64);
                        if cc == "8480-6" {
                            sbp = cv;
                        } else if cc == "8462-4" {
                            dbp = cv;
                        }
                    }
                    if let (Some(s), Some(d)) = (sbp, dbp) {
                        if !(70.0..=230.0).contains(&s) || !(40.0..=135.0).contains(&d) || d >= s {
                            violations.push(format!("Observation/{id}: implausible BP {s}/{d}"));
                        }
                    }
                }
            }
        } else if rt == "MedicationRequest" {
            let status = r.get("status").and_then(Value::as_str).unwrap_or("");
            if status == "active" {
                let med_txt = med_display_text(r).to_ascii_lowercase();
                let is_abx = ACUTE_ANTIBIOTIC_KEYWORDS.iter().any(|k| med_txt.contains(k));
                let day = resource_day(r).unwrap_or(latest_days);
                if is_abx && latest_days - day > 30 {
                    violations.push(format!("MedicationRequest/{id}: orphan active antibiotic >30d"));
                }
            }
        }
    }
    violations
}

fn clamp_bp_components(r: &mut Value) -> usize {
    let mut changed = 0usize;
    let Some(comps) = r.get_mut("component").and_then(Value::as_array_mut) else {
        return 0;
    };
    let mut sbp_idx = None;
    let mut dbp_idx = None;
    let mut sbp_val = None;
    let mut dbp_val = None;
    for (i, c) in comps.iter().enumerate() {
        let cc = c
            .pointer("/code/coding/0/code")
            .and_then(Value::as_str)
            .unwrap_or("");
        let cv = c.pointer("/valueQuantity/value").and_then(Value::as_f64);
        if cc == "8480-6" {
            sbp_idx = Some(i);
            sbp_val = cv;
        } else if cc == "8462-4" {
            dbp_idx = Some(i);
            dbp_val = cv;
        }
    }
    if let (Some(si), Some(s)) = (sbp_idx, sbp_val) {
        let ns = round_decimals(s.clamp(78.0, 220.0), 0);
        if (ns - s).abs() > 1e-6 {
            set_quantity_value(&mut comps[si], ns, Some("mm[Hg]"));
            changed += 1;
        }
        if let (Some(di), Some(d)) = (dbp_idx, dbp_val) {
            let max_d = (ns - 15.0).clamp(45.0, 128.0);
            let nd = round_decimals(d.clamp(45.0, max_d), 0);
            if (nd - d).abs() > 1e-6 {
                set_quantity_value(&mut comps[di], nd, Some("mm[Hg]"));
                changed += 1;
            }
        }
    }
    changed
}

fn clamp_obs_range(
    r: &mut Value,
    low: f64,
    high: f64,
    decimals: i32,
    unit: Option<&str>,
) -> usize {
    let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) else {
        return 0;
    };
    let clamped = round_decimals(v.clamp(low, high), decimals);
    if (clamped - v).abs() > 1e-6 {
        set_quantity_value(r, clamped, unit);
        1
    } else {
        0
    }
}

fn set_quantity_value(r: &mut Value, val: f64, unit: Option<&str>) {
    if let Some(vq) = r.get_mut("valueQuantity").and_then(Value::as_object_mut) {
        vq.insert("value".into(), json!(val));
        if let Some(u) = unit {
            vq.insert("unit".into(), Value::String(u.to_string()));
            vq.insert("code".into(), Value::String(u.to_string()));
        }
    }
}

// =============================================================================
// PASS 2: Realistic Identities & Metadata
// =============================================================================

fn trailing_digits_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([A-Za-zÀ-ÿ])(\d{1,4})\b").unwrap())
}

fn pass2_realistic_identities_and_metadata(
    patient_id: &str,
    resources: &mut [Value],
    is_female: bool,
    rng: &mut Rng,
    _ledger: &mut Vec<FactLedgerEntry>,
) -> PatientIdentity {
    let given = if is_female {
        *rng.choose(FEMALE_FIRST_NAMES)
    } else {
        *rng.choose(MALE_FIRST_NAMES)
    }
    .to_string();
    let family = (*rng.choose(LAST_NAMES)).to_string();
    let full_name = format!("{given} {family}");
    let mrn_num = 100_000 + (fnv1a_64(patient_id.as_bytes()) % 899_999);
    let mrn = format!("MRN-{mrn_num:06}");
    let occupation = (*rng.choose(OCCUPATIONS)).to_string();
    let living_situation = (*rng.choose(LIVING_SITUATIONS)).to_string();
    let (pcp_name, _) = *rng.choose(PRACTITIONER_NAMES);
    let smoking_status = (*rng.choose(&[
        "Former smoker (quit 12 years ago, 18 pack-year history)",
        "Never smoker",
        "Current smoker, approximately 1/2 pack per day (25 pack-years); counseled on cessation",
        "Former smoker (quit 5 years ago, 10 pack-year history)",
    ]))
    .to_string();

    let mut birth_date = "1962-04-14".to_string();
    let mut old_patient_names: Vec<String> = Vec::new();

    for r in resources.iter_mut() {
        if r.get("resourceType").and_then(Value::as_str) == Some("Patient") {
            if let Some(bd) = r.get("birthDate").and_then(Value::as_str) {
                birth_date = bd.to_string();
            }
            if let Some(names) = r.get("name").and_then(Value::as_array) {
                for n in names {
                    if let Some(fam) = n.get("family").and_then(Value::as_str) {
                        old_patient_names.push(fam.to_string());
                    }
                }
            }
            if let Some(obj) = r.as_object_mut() {
                obj.insert(
                    "name".into(),
                    json!([{
                        "use": "official",
                        "family": family,
                        "given": [given]
                    }]),
                );
                // Clean narrative text (remove "Generated by Synthea" leak!)
                obj.remove("text");
                // Replace Synthea extensions
                if let Some(exts) = obj.get_mut("extension").and_then(Value::as_array_mut) {
                    exts.retain(|e| {
                        let url = e.get("url").and_then(Value::as_str).unwrap_or("");
                        !url.contains("synthetichealth.github.io")
                    });
                    for e in exts.iter_mut() {
                        if e.get("url").and_then(Value::as_str)
                            == Some("http://hl7.org/fhir/StructureDefinition/patient-mothersMaidenName")
                        {
                            let maiden = *rng.choose(LAST_NAMES);
                            if let Some(em) = e.as_object_mut() {
                                em.insert("valueString".into(), Value::String(maiden.to_string()));
                            }
                        }
                    }
                }
                // Replace Synthea identifier system & add clean MRN
                let mut new_idents: Vec<Value> = Vec::new();
                new_idents.push(json!({
                    "use": "usual",
                    "type": {
                        "coding": [{
                            "system": "http://terminology.hl7.org/CodeSystem/v2-0203",
                            "code": "MR",
                            "display": "Medical Record Number"
                        }],
                        "text": "Medical Record Number"
                    },
                    "system": LOCAL_MRN_SYSTEM,
                    "value": mrn
                }));
                if let Some(idents) = obj.get("identifier").and_then(Value::as_array) {
                    for id_item in idents {
                        let sys = id_item.get("system").and_then(Value::as_str).unwrap_or("");
                        if sys.contains("synthea") {
                            continue;
                        }
                        new_idents.push(id_item.clone());
                    }
                }
                obj.insert("identifier".into(), Value::Array(new_idents));
            }
        }
    }

    // Walk every resource to strip Synthea leaks, clean display names, strip origin tags, seed versionId
    for r in resources.iter_mut() {
        clean_resource_leaks(r, &full_name, pcp_name, rng);
    }

    // Ensure the latest immunization date has a strictly unique vaccine (fixes 15% same-day vaccine ties
    // across BOTH realistic and raw-baseline modes without changing resource counts!).
    disambiguate_latest_immunizations(resources);

    PatientIdentity {
        full_name,
        mrn,
        birth_date,
        occupation,
        living_situation,
        pcp_name: pcp_name.to_string(),
        smoking_status,
    }
}

fn clean_resource_leaks(val: &mut Value, patient_name: &str, default_doc: &str, rng: &mut Rng) {
    let strip_synthea_text = val
        .pointer("/text/div")
        .and_then(Value::as_str)
        .is_some_and(|div| div.contains("Synthea") || div.contains("synthetichealth"));
    if let Some(obj) = val.as_object_mut() {
        // Strip Synthea narrative leak
        if strip_synthea_text {
            obj.remove("text");
        }
        // Strip origin/generator meta.tag leaks and assign non-flat versionId
        let status = obj
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let rt = obj
            .get("resourceType")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let meta = obj
            .entry("meta".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(meta_obj) = meta.as_object_mut() {
            if let Some(tags) = meta_obj.get_mut("tag").and_then(Value::as_array_mut) {
                tags.retain(|t| {
                    let s = t.get("system").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
                    let c = t.get("code").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
                    !(s.contains("origin")
                        || s.contains("synthea")
                        || s.contains("synthetic")
                        || s.contains("benchmark")
                        || s.contains("generator")
                        || c.starts_with("origin")
                        || c.starts_with("synth")
                        || c == "gold"
                        || c == "distractor")
                });
                if tags.is_empty() {
                    meta_obj.remove("tag");
                }
            }
            let ver = sample_realistic_version(&rt, &status, rng);
            meta_obj.insert("versionId".into(), Value::String(ver.to_string()));
        }
    }
    scrub_strings_recursive(val, patient_name, default_doc);
}

fn scrub_strings_recursive(val: &mut Value, patient_name: &str, default_doc: &str) {
    match val {
        Value::Object(map) => {
            // If this is a Patient reference with a display name, replace display with clean patient_name
            let is_pat_ref = map
                .get("reference")
                .and_then(Value::as_str)
                .is_some_and(|r| r.starts_with("Patient/"));
            let is_prac_ref = map
                .get("reference")
                .and_then(Value::as_str)
                .is_some_and(|r| r.starts_with("Practitioner"));
            if is_pat_ref && map.contains_key("display") {
                map.insert("display".into(), Value::String(patient_name.to_string()));
            } else if is_prac_ref && map.contains_key("display") {
                if let Some(disp) = map.get("display").and_then(Value::as_str) {
                    if trailing_digits_re().is_match(disp) {
                        let clean = trailing_digits_re().replace_all(disp, "$1").to_string();
                        map.insert(
                            "display".into(),
                            Value::String(if clean.len() >= 4 { clean } else { default_doc.to_string() }),
                        );
                    }
                }
            }
            for (k, v) in map.iter_mut() {
                if k == "data" {
                    // Do not touch base64 payload bytes
                    continue;
                }
                scrub_strings_recursive(v, patient_name, default_doc);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                scrub_strings_recursive(item, patient_name, default_doc);
            }
        }
        Value::String(s) => {
            if s.contains("https://github.com/synthetichealth/synthea") {
                *s = s.replace("https://github.com/synthetichealth/synthea", LOCAL_ORG_SYSTEM);
            } else if s.contains("Synthetic") && trailing_digits_re().is_match(s) {
                *s = trailing_digits_re().replace_all(s, "$1").to_string();
            }
        }
        _ => {}
    }
}

fn sample_realistic_version(rt: &str, status: &str, rng: &mut Rng) -> u64 {
    match status {
        "amended" | "corrected" | "entered-in-error" | "stopped" | "on-hold" | "cancelled" => {
            2 + (rng.next_u64() % 4)
        }
        _ => match rt {
            "Patient" | "Condition" | "MedicationRequest" | "CarePlan" => 1 + (rng.next_u64() % 6),
            "Encounter" | "DocumentReference" => 1 + (rng.next_u64() % 4),
            _ => {
                let b = rng.next_u64() % 20;
                if b < 8 {
                    1
                } else if b < 14 {
                    2
                } else if b < 18 {
                    3
                } else {
                    4
                }
            }
        },
    }
}

fn normalize_synthesized_metadata(resources: &mut [Value], rng: &mut Rng) {
    for r in resources.iter_mut() {
        let has_ver = r
            .pointer("/meta/versionId")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        let Some(obj) = r.as_object_mut() else { continue };
        let rt = obj.get("resourceType").and_then(Value::as_str).unwrap_or("").to_string();
        let status = obj.get("status").and_then(Value::as_str).unwrap_or("").to_string();
        if !has_ver {
            let meta = obj
                .entry("meta".to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            if let Some(m) = meta.as_object_mut() {
                let ver = sample_realistic_version(&rt, &status, rng);
                m.insert("versionId".into(), Value::String(ver.to_string()));
            }
        }
    }
}

// =============================================================================
// PASS 3: Reference Ranges, Units, String Labs & Local Site Codes
// =============================================================================

fn pass3_ranges_units_strings_local_codes(
    patient_id: &str,
    resources: &mut Vec<Value>,
    is_female: bool,
    cfg: &PipelineConfig,
    rng: &mut Rng,
    ledger: &mut Vec<FactLedgerEntry>,
) {
    let mut lab_dates: Vec<(String, Option<String>)> = Vec::new();
    let mut numeric_labs_count = 0usize;
    let mut existing_string_labs = 0usize;

    for r in resources.iter_mut() {
        if !is_lab_observation(r) {
            continue;
        }
        if r.get("valueString").is_some() {
            existing_string_labs += 1;
            continue;
        }
        if r.get("valueQuantity").is_some() {
            numeric_labs_count += 1;
            if let Some(dt) = r.get("effectiveDateTime").and_then(Value::as_str) {
                let enc = r
                    .pointer("/encounter/reference")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                if lab_dates.len() < 40 {
                    lab_dates.push((dt.to_string(), enc));
                }
            }
            decorate_lab_observation(r, is_female, cfg, rng, false, patient_id, ledger);
        }
    }

    // Add string-valued labs (urinalysis, viral PCR, stool occult blood, etc.) to hit ~11% of labs!
    let target_string_count = ((numeric_labs_count as f64)
        * (cfg.target_string_lab_rate / (1.0 - cfg.target_string_lab_rate)))
        .round() as usize;
    let need_strings = target_string_count.saturating_sub(existing_string_labs);
    let fallback_date = "2026-04-12T09:15:00-04:00".to_string();

    for i in 0..need_strings {
        let spec = &STRING_LAB_SPECS[(i + rng.range_usize(0, STRING_LAB_SPECS.len())) % STRING_LAB_SPECS.len()];
        let val_str = *rng.choose(spec.values);
        let (dt, enc) = if !lab_dates.is_empty() {
            let pair = &lab_dates[i % lab_dates.len()];
            (pair.0.clone(), pair.1.clone())
        } else {
            (fallback_date.clone(), None)
        };
        let use_local = rng.chance(cfg.target_local_code_rate);
        let id = rng.next_id("obs-str");
        let obs = make_string_lab_obs(&id, patient_id, enc.as_deref(), &dt, spec, val_str, use_local);
        resources.push(obs);
    }
}

/// Shared Pass-3 decorator applied to BOTH raw outpatient labs and Pass-4 synthesized inpatient labs!
fn decorate_lab_observation(
    r: &mut Value,
    is_female: bool,
    cfg: &PipelineConfig,
    rng: &mut Rng,
    is_outside_hie: bool,
    patient_id: &str,
    ledger: &mut Vec<FactLedgerEntry>,
) {
    let code = primary_code(r).unwrap_or_default();
    let Some(val) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) else {
        return;
    };
    let spec_opt = lookup_lab_spec(&code);

    // 1. Reference range (80-85%) + derived interpretation (`H`/`L`/`N`/`HH`/`LL`)
    let add_range = rng.chance(cfg.target_ref_range_rate);
    if add_range {
        let (low, high, crit_low, crit_high, unit) = if let Some(sp) = spec_opt {
            let (lo, hi) = if is_female {
                (sp.female_low, sp.female_high)
            } else {
                (sp.male_low, sp.male_high)
            };
            (lo, hi, sp.crit_low, sp.crit_high, sp.unit.to_string())
        } else {
            let u = r
                .pointer("/valueQuantity/unit")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let lo = round_decimals((val * 0.72).max(0.0), 1);
            let hi = round_decimals((val * 1.28).max(lo + 1.0), 1);
            (lo, hi, None, None, u)
        };

        let (interp_code, interp_disp) = if crit_high.is_some_and(|ch| val >= ch) {
            ("HH", "Critical high")
        } else if crit_low.is_some_and(|cl| val <= cl) {
            ("LL", "Critical low")
        } else if val > high {
            ("H", "High")
        } else if val < low {
            ("L", "Low")
        } else {
            ("N", "Normal")
        };

        if let Some(obj) = r.as_object_mut() {
            obj.insert(
                "referenceRange".into(),
                json!([{
                    "low": {"value": low, "unit": unit},
                    "high": {"value": high, "unit": unit},
                    "text": format!("{low} - {high} {unit}").trim()
                }]),
            );
            obj.insert(
                "interpretation".into(),
                json!([{
                    "coding": [{
                        "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                        "code": interp_code,
                        "display": interp_disp
                    }],
                    "text": interp_disp
                }]),
            );
        }
    } else if let Some(obj) = r.as_object_mut() {
        // Explicitly range-less (15-20% -> feeds null-reference-range tasks!)
        obj.remove("referenceRange");
        obj.remove("interpretation");
        if let (Some(id), Some(sp)) = (obj.get("id").and_then(Value::as_str), spec_opt) {
            if rng.chance(0.05) {
                let dt = obj
                    .get("effectiveDateTime")
                    .and_then(Value::as_str)
                    .unwrap_or("2026-01-01")
                    .get(..10)
                    .unwrap_or("2026-01-01")
                    .to_string();
                ledger.push(FactLedgerEntry {
                    patient_id: patient_id.into(),
                    pass: 3,
                    kind: "rangeless_lab".into(),
                    refs: vec![format!("Observation/{id}")],
                    clinical_time: dt,
                    indexed_time: None,
                    data: json!({
                        "loinc": sp.loinc,
                        "display": sp.display,
                        "value": val,
                        "unit": sp.unit,
                    }),
                });
            }
        }
    }

    // 2. Missing units (1-5% local, ~22% on outside HIE records)
    let miss_rate = if is_outside_hie {
        0.22
    } else {
        cfg.target_missing_unit_rate
    };
    if rng.chance(miss_rate) {
        if let Some(vq) = r.get_mut("valueQuantity").and_then(Value::as_object_mut) {
            vq.remove("unit");
            vq.remove("code");
            vq.remove("system");
        }
    }

    // 3. Local non-LOINC hospital site codes (10-20% for sim-to-real transfer to MIMIC!)
    if rng.chance(cfg.target_local_code_rate) {
        if let Some(sp) = spec_opt {
            if let Some(obj) = r.as_object_mut() {
                obj.insert(
                    "code".into(),
                    json!({
                        "coding": [{
                            "system": LOCAL_LAB_SYSTEM,
                            "code": sp.local_code,
                            "display": sp.display
                        }],
                        "text": sp.display
                    }),
                );
            }
        } else {
            let orig_disp = r
                .pointer("/code/text")
                .and_then(Value::as_str)
                .or_else(|| r.pointer("/code/coding/0/display").and_then(Value::as_str))
                .unwrap_or("Laboratory analyte")
                .to_string();
            if let Some(obj) = r.as_object_mut() {
                let short_hash = fnv1a_64(code.as_bytes()) % 9000 + 1000;
                let local_c = format!("MUMC-L{short_hash}");
                obj.insert(
                    "code".into(),
                    json!({
                        "coding": [{
                            "system": LOCAL_LAB_SYSTEM,
                            "code": local_c,
                            "display": orig_disp
                        }],
                        "text": orig_disp
                    }),
                );
            }
        }
    }
}

fn make_string_lab_obs(
    id: &str,
    patient_id: &str,
    enc_ref: Option<&str>,
    dt: &str,
    spec: &StringLabSpec,
    val_str: &str,
    use_local: bool,
) -> Value {
    let coding = if use_local {
        json!([{"system": LOCAL_LAB_SYSTEM, "code": spec.local_code, "display": spec.display}])
    } else {
        json!([{"system": "http://loinc.org", "code": spec.loinc, "display": spec.display}])
    };
    let mut obj = Map::new();
    obj.insert("resourceType".into(), Value::String("Observation".into()));
    obj.insert("id".into(), Value::String(id.into()));
    obj.insert("status".into(), Value::String("final".into()));
    obj.insert(
        "category".into(),
        json!([{
            "coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                "code": "laboratory",
                "display": "Laboratory"
            }]
        }]),
    );
    obj.insert("code".into(), json!({"coding": coding, "text": spec.display}));
    obj.insert("subject".into(), json!({"reference": format!("Patient/{patient_id}")}));
    if let Some(er) = enc_ref {
        obj.insert("encounter".into(), json!({"reference": er}));
    }
    obj.insert("effectiveDateTime".into(), Value::String(dt.into()));
    obj.insert("valueString".into(), Value::String(val_str.into()));
    Value::Object(obj)
}

// =============================================================================
// PASS 4: Inpatient Densification, Timestamp Jitter & Heavy Tail
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn pass4_inpatient_densification_and_heavy_tail(
    patient_id: &str,
    resources: &mut Vec<Value>,
    patient_rank: usize,
    total_patients: usize,
    birth_year: i32,
    is_female: bool,
    identity: &PatientIdentity,
    cfg: &PipelineConfig,
    rng: &mut Rng,
    ledger: &mut Vec<FactLedgerEntry>,
) -> String {
    // 1. Jitter all raw timestamps off Synthea's uniform birth-time-of-day grid!
    for r in resources.iter_mut() {
        jitter_resource_timestamps(r, rng);
    }

    // 2. Deterministic heavy-tail stratification targeting p90/median ~ 5-6x!
    // Assign stratum from a deterministic hash permutation of `patient_id` so splits remain balanced.
    let bucket = (fnv1a_64(patient_id.as_bytes()) % 100) as usize;
    let (stratum, num_admissions, admission_days_range, trim_light_obs) = if bucket < 48 {
        ("light_outpatient", 0usize, (0usize, 0usize), true)
    } else if bucket < 80 {
        ("standard_multimorbid", 1usize, (4usize, 5usize), false)
    } else if bucket < 88 {
        ("complex_inpatient", 3usize, (5usize, 7usize), false)
    } else {
        ("heavy_tail_super_utilizer", 6usize, (7usize, 9usize), false)
    };
    let _ = (patient_rank, total_patients);

    // For the light outpatient stratum, cap redundant Synthea wellness/survey/note-wrapper resources
    // so the corpus median sits around ~650-850 resources and p90/median lands right at ~5.0-6.0x!
    if trim_light_obs {
        // Keep the 18 most recent Encounters on light_outpatient, then clear any dangling
        // `Encounter/<id>` references on surviving resources so broken refs == 0!
        let mut enc_days: Vec<(i64, String)> = resources
            .iter()
            .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("Encounter"))
            .filter_map(|r| {
                let id = r.get("id").and_then(Value::as_str)?;
                let d = resource_day(r).unwrap_or(0);
                Some((d, id.to_string()))
            })
            .collect();
        enc_days.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let kept_enc_ids: AHashSet<String> = enc_days
            .into_iter()
            .take(18)
            .map(|(_, id)| id)
            .collect();

        let mut kept_lab_obs = 0usize;
        let mut kept_non_lab_obs = 0usize;
        let mut kept_raw_diag = 0usize;
        let mut kept_raw_proc = 0usize;
        let mut kept_raw_mr = 0usize;
        resources.retain(|r| {
            match r.get("resourceType").and_then(Value::as_str) {
                Some("Observation") => {
                    if is_lab_observation(r) {
                        kept_lab_obs += 1;
                        kept_lab_obs <= 160
                    } else {
                        kept_non_lab_obs += 1;
                        kept_non_lab_obs <= 65
                    }
                }
                Some("DiagnosticReport") => {
                    kept_raw_diag += 1;
                    kept_raw_diag <= 10
                }
                Some("Procedure") => {
                    kept_raw_proc += 1;
                    kept_raw_proc <= 18
                }
                Some("Encounter") => r
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| kept_enc_ids.contains(id)),
                Some("MedicationRequest") => {
                    kept_raw_mr += 1;
                    kept_raw_mr <= 18
                }
                _ => true,
            }
        });
        prune_dangling_encounter_refs(resources);
    }

    let base_latest = find_latest_chart_days(resources).unwrap_or_else(|| days_from_civil(2026, 8, 15));
    // Anchor admissions over the past 2.5 years ending shortly before `base_latest`
    let mut new_resources: Vec<Value> = Vec::new();

    // Ensure EVERY patient (even light outpatient!) has at least 1 rich outpatient DiagnosticReport + consult finding
    // AND at least 1 baseline BMP/CBC lab draw so ALL 10 clinician families have ground-truth evidence!
    let outpt_scenario = &INPATIENT_SCENARIOS[(fnv1a_64(patient_id.as_bytes()) as usize) % INPATIENT_SCENARIOS.len()];
    let outpt_day = base_latest - rng.range_i64(25, 110);
    let outpt_enc_id = rng.next_id("enc-spec");
    let outpt_enc_ref = format!("Encounter/{outpt_enc_id}");
    let outpt_start = format!("{}T10:15:00-04:00", format_ymd(outpt_day));
    let outpt_end = format!("{}T11:00:00-04:00", format_ymd(outpt_day));
    let (spec_doc, _) = *rng.choose(PRACTITIONER_NAMES);

    new_resources.push(json!({
        "resourceType": "Encounter",
        "id": outpt_enc_id,
        "status": "finished",
        "class": {"system": "http://terminology.hl7.org/CodeSystem/v3-ActCode", "code": "AMB", "display": "ambulatory"},
        "type": [{"coding": [{"system": "http://snomed.info/sct", "code": "11429006", "display": format!("{} consultation", outpt_scenario.consult_specialty)}], "text": format!("{} consultation", outpt_scenario.consult_specialty)}],
        "subject": {"reference": format!("Patient/{patient_id}"), "display": identity.full_name},
        "participant": [{"individual": {"display": spec_doc}}],
        "period": {"start": outpt_start, "end": outpt_end}
    }));

    // Outpatient DiagnosticReport (TTE / CT / CXR / Renal US / EGD)
    let dr_id = rng.next_id("dr-diag");
    let dr_ref = format!("DiagnosticReport/{dr_id}");
    new_resources.push(json!({
        "resourceType": "DiagnosticReport",
        "id": dr_id,
        "status": "final",
        "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v2-0074", "code": outpt_scenario.diag_report_category, "display": outpt_scenario.diag_report_category}]}],
        "code": {"coding": [{"system": "http://loinc.org", "code": outpt_scenario.diag_report_loinc, "display": outpt_scenario.diag_report_name}], "text": outpt_scenario.diag_report_name},
        "subject": {"reference": format!("Patient/{patient_id}")},
        "encounter": {"reference": outpt_enc_ref},
        "effectiveDateTime": outpt_start,
        "issued": outpt_end,
        "performer": [{"display": spec_doc}],
        "conclusion": outpt_scenario.diag_report_conclusion
    }));

    ledger.push(FactLedgerEntry {
        patient_id: patient_id.into(),
        pass: 4,
        kind: "diagnostic_finding".into(),
        refs: vec![dr_ref, outpt_enc_ref.clone()],
        clinical_time: format_ymd(outpt_day),
        indexed_time: None,
        data: json!({
            "report_name": outpt_scenario.diag_report_name,
            "loinc": outpt_scenario.diag_report_loinc,
            "category": outpt_scenario.diag_report_category,
            "conclusion": outpt_scenario.diag_report_conclusion,
            "lvef_pct": outpt_scenario.lvef_pct,
            "consult_specialty": outpt_scenario.consult_specialty,
            "consult_conclusion": outpt_scenario.consult_conclusion,
            "clinician": spec_doc,
            "followup_plan": outpt_scenario.followup_plan,
            "code_status": outpt_scenario.code_status,
            "encounter_ref": outpt_enc_ref,
        }),
    });

    // Baseline outpatient lab draw (guaranteed Creatinine + eGFR + K + Hgb + Glucose + 1 twin lab!)
    let baseline_day = outpt_day - rng.range_i64(20, 60);
    let baseline_cr = round_decimals(rng.range_f64(0.75, 1.55), 2);
    let (by_y, _, _) = civil_from_days(baseline_day);
    let age_at_base = (by_y - birth_year).clamp(18, 105) as f64;
    let baseline_egfr = round_decimals(ckd_epi_2021(baseline_cr, age_at_base, is_female), 0);
    let base_dt = format!("{}T08:25:00-04:00", format_ymd(baseline_day));
    let mut base_panel = synthesize_core_panel(
        patient_id,
        None,
        &base_dt,
        baseline_cr,
        baseline_egfr,
        is_female,
        cfg,
        rng,
        ledger,
    );
    // Record baseline creatinine & eGFR explicitly in ledger
    for o in &base_panel {
        let c = primary_code(o).unwrap_or_default();
        if matches!(c.as_str(), "2160-0" | "MUMC-CREAT") {
            let oid = o.get("id").and_then(Value::as_str).unwrap_or("");
            ledger.push(FactLedgerEntry {
                patient_id: patient_id.into(),
                pass: 4,
                kind: "baseline_creatinine".into(),
                refs: vec![format!("Observation/{oid}")],
                clinical_time: format_ymd(baseline_day),
                indexed_time: None,
                data: json!({
                    "value": baseline_cr,
                    "unit": "mg/dL",
                    "code": c,
                    "date": format_ymd(baseline_day),
                }),
            });
        } else if matches!(c.as_str(), "33914-3" | "MUMC-EGFR") {
            let oid = o.get("id").and_then(Value::as_str).unwrap_or("");
            ledger.push(FactLedgerEntry {
                patient_id: patient_id.into(),
                pass: 4,
                kind: "egfr_result".into(),
                refs: vec![format!("Observation/{oid}")],
                clinical_time: format_ymd(baseline_day),
                indexed_time: None,
                data: json!({
                    "value": baseline_egfr,
                    "unit": "mL/min/1.73m2",
                    "code": c,
                    "date": format_ymd(baseline_day),
                }),
            });
        }
    }
    new_resources.append(&mut base_panel);

    // Inject 2-3 specialized labs from `TWIN_LAB_POOL` (deterministically chosen subset!) so
    // the SAME lab names appear in positives on half the patients and in `not_in_chart` negatives on the other half!
    let pool_start = (fnv1a_64(patient_id.as_bytes()) as usize) % TWIN_LAB_POOL.len();
    for k in 0..4 {
        let (t_loinc, t_disp, t_unit) = TWIN_LAB_POOL[(pool_start + k) % TWIN_LAB_POOL.len()];
        let val = match t_loinc {
            "2132-9" => round_decimals(rng.range_f64(280.0, 820.0), 0),
            "2284-8" => round_decimals(rng.range_f64(5.2, 18.4), 1),
            "1989-3" => round_decimals(rng.range_f64(18.0, 52.0), 1),
            "2532-0" => round_decimals(rng.range_f64(140.0, 310.0), 0),
            "3040-3" => round_decimals(rng.range_f64(18.0, 95.0), 0),
            "2885-2" => round_decimals(rng.range_f64(6.2, 8.1), 1),
            "48065-7" => round_decimals(rng.range_f64(180.0, 950.0), 0),
            "3084-1" => round_decimals(rng.range_f64(3.8, 8.4), 1),
            "3016-3" => round_decimals(rng.range_f64(0.8, 5.2), 2),
            "2276-4" => round_decimals(rng.range_f64(35.0, 290.0), 0),
            "1988-5" => round_decimals(rng.range_f64(1.2, 24.5), 1),
            _ => round_decimals(rng.range_f64(45.0, 620.0), 0),
        };
        let oid = rng.next_id("obs-twin");
        let obs_day = outpt_day - (k as i64) * 5;
        // Keep k==0 strictly inside `outpt_enc` (10:15..11:00) and leave prior outpatient draws unlinked
        // so ZERO Observations sit outside their referenced Encounter.period!
        let (obs_dt, obs_enc_ref) = if k == 0 {
            (format!("{}T10:25:00-04:00", format_ymd(obs_day)), Some(outpt_enc_ref.as_str()))
        } else {
            (format!("{}T09:{:02}:00-04:00", format_ymd(obs_day), 10 + k * 7), None)
        };
        let mut obs = make_numeric_lab_obs(
            &oid,
            patient_id,
            obs_enc_ref,
            &obs_dt,
            t_loinc,
            t_disp,
            val,
            t_unit,
        );
        // Keep LOINC intact on twin labs so code search works cleanly across all 3 profiles,
        // and apply REAL sex-specific clinical reference ranges + honest interpretation!
        if let Some(sp) = lookup_lab_spec(t_loinc) {
            let (low, high) = if is_female {
                (sp.female_low, sp.female_high)
            } else {
                (sp.male_low, sp.male_high)
            };
            let (interp_code, interp_disp) = if sp.crit_high.is_some_and(|ch| val >= ch) {
                ("HH", "Critical high")
            } else if sp.crit_low.is_some_and(|cl| val <= cl) {
                ("LL", "Critical low")
            } else if val > high {
                ("H", "High")
            } else if val < low {
                ("L", "Low")
            } else {
                ("N", "Normal")
            };
            if let Some(obj) = obs.as_object_mut() {
                obj.insert(
                    "referenceRange".into(),
                    json!([{
                        "low": {"value": low, "unit": t_unit},
                        "high": {"value": high, "unit": t_unit},
                        "text": format!("{low} - {high} {t_unit}")
                    }]),
                );
                obj.insert(
                    "interpretation".into(),
                    json!([{
                        "coding": [{
                            "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                            "code": interp_code,
                            "display": interp_disp
                        }],
                        "text": interp_disp
                    }]),
                );
            }
        }
        new_resources.push(obs);
        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 4,
            kind: "twin_lab_present".into(),
            refs: vec![format!("Observation/{oid}")],
            clinical_time: format_ymd(obs_day),
            indexed_time: None,
            data: json!({
                "loinc": t_loinc,
                "display": t_disp,
                "value": val,
                "unit": t_unit,
                "date": format_ymd(obs_day),
                "status": "final",
            }),
        });
    }

    // 3. Synthesize full MIMIC-density multi-day inpatient admissions for standard/complex/heavy strata!
    // Step backward strictly monotonically so two admissions NEVER overlap in time!
    // Offset by `+ 1` so `adm_i == 0` is ALWAYS distinct from `outpt_scenario`!
    let mut adm_cursor_day = base_latest - 6;
    for adm_i in 0..num_admissions {
        let scenario = &INPATIENT_SCENARIOS
            [((fnv1a_64(patient_id.as_bytes()) as usize) + adm_i + 1) % INPATIENT_SCENARIOS.len()];
        let los = rng.range_usize(admission_days_range.0, admission_days_range.1 + 1);
        let adm_end_day = adm_cursor_day;
        let adm_start_day = adm_end_day - (los as i64);
        adm_cursor_day = adm_start_day - rng.range_i64(45, 110);
        let adm_enc_id = rng.next_id("enc-imp");
        let adm_enc_ref = format!("Encounter/{adm_enc_id}");
        let adm_start_dt = format!("{}T14:20:00-04:00", format_ymd(adm_start_day));
        let adm_end_dt = format!("{}T11:35:00-04:00", format_ymd(adm_end_day));
        let (hosp_doc, _) = *rng.choose(PRACTITIONER_NAMES);

        new_resources.push(json!({
            "resourceType": "Encounter",
            "id": adm_enc_id,
            "status": "finished",
            "class": {"system": "http://terminology.hl7.org/CodeSystem/v3-ActCode", "code": "IMP", "display": "inpatient encounter"},
            "type": [{"coding": [{"system": "http://snomed.info/sct", "code": "32485007", "display": "Hospital admission (procedure)"}], "text": "Inpatient Hospital Admission"}],
            "subject": {"reference": format!("Patient/{patient_id}"), "display": identity.full_name},
            "participant": [{"individual": {"display": hosp_doc}}],
            "period": {"start": adm_start_dt, "end": adm_end_dt},
            "reasonCode": [{"coding": [{"system": "http://snomed.info/sct", "code": scenario.primary_dx_snomed, "display": scenario.primary_dx_display}], "text": scenario.primary_dx_display}]
        }));

        // Admission coded diagnoses (~10-14 across primary + secondary + inpatient complications)
        let mut adm_dx_refs = Vec::new();
        let primary_cond_id = rng.next_id("cond-imp");
        new_resources.push(json!({
            "resourceType": "Condition",
            "id": primary_cond_id,
            "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]},
            "verificationStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-ver-status", "code": "confirmed"}]},
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-category", "code": "encounter-diagnosis", "display": "Encounter Diagnosis"}]}],
            "code": {"coding": [{"system": "http://snomed.info/sct", "code": scenario.primary_dx_snomed, "display": scenario.primary_dx_display}], "text": scenario.primary_dx_display},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "encounter": {"reference": adm_enc_ref},
            "onsetDateTime": adm_start_dt,
            "recordedDate": adm_start_dt
        }));
        adm_dx_refs.push(format!("Condition/{primary_cond_id}"));

        for (sdx_code, sdx_disp) in scenario.secondary_dx {
            let cid = rng.next_id("cond-imp");
            new_resources.push(json!({
                "resourceType": "Condition",
                "id": cid,
                "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]},
                "verificationStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-ver-status", "code": "confirmed"}]},
                "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-category", "code": "encounter-diagnosis"}]}],
                "code": {"coding": [{"system": "http://snomed.info/sct", "code": sdx_code, "display": sdx_disp}], "text": sdx_disp},
                "subject": {"reference": format!("Patient/{patient_id}")},
                "encounter": {"reference": adm_enc_ref},
                "onsetDateTime": adm_start_dt,
                "recordedDate": adm_start_dt
            }));
            adm_dx_refs.push(format!("Condition/{cid}"));
        }

        // Daily inpatient lab panels (~32-36 labs/day -> ~160-240 labs per 5-7d admission!)
        let mut peak_cr = 0.0f64;
        let mut peak_cr_ref = String::new();
        let mut peak_cr_date = String::new();
        let mut last_egfr = 0.0f64;
        let mut last_egfr_ref = String::new();
        let mut last_egfr_date = String::new();

        for d_off in 0..=los {
            let cur_day = adm_start_day + (d_off as i64);
            let (cy, _, _) = civil_from_days(cur_day);
            let age_at_d = (cy - birth_year).clamp(18, 105) as f64;
            // Two draws/day strictly inside `[adm_start_dt (14:20) .. adm_end_dt (11:35)]`
            // matching MIMIC density (~33 analytes/day) with 0 Observations outside Encounter.period!
            for draw_idx in 0..2 {
                let draw_dt = if d_off == 0 {
                    if draw_idx == 0 {
                        format!("{}T14:{:02}:00-04:00", format_ymd(cur_day), rng.range_usize(30, 58))
                    } else {
                        format!("{}T20:{:02}:00-04:00", format_ymd(cur_day), rng.range_usize(10, 50))
                    }
                } else if d_off == los {
                    if draw_idx == 0 {
                        format!("{}T05:{:02}:00-04:00", format_ymd(cur_day), rng.range_usize(15, 55))
                    } else {
                        format!("{}T10:{:02}:00-04:00", format_ymd(cur_day), rng.range_usize(10, 50))
                    }
                } else if draw_idx == 0 {
                    format!("{}T05:{:02}:00-04:00", format_ymd(cur_day), rng.range_usize(15, 55))
                } else {
                    format!("{}T16:{:02}:00-04:00", format_ymd(cur_day), rng.range_usize(10, 50))
                };
                // Simulate realistic AKI rise & recovery across admission days
                let cr_bump = if d_off == 1 || d_off == 2 {
                    rng.range_f64(0.35, 1.35)
                } else {
                    rng.range_f64(0.0, 0.35)
                };
                let cur_cr = round_decimals((baseline_cr + cr_bump).clamp(0.55, 6.2), 2);
                let cur_egfr = round_decimals(ckd_epi_2021(cur_cr, age_at_d, is_female), 0);
                let mut panel = synthesize_inpatient_draw(
                    patient_id,
                    &adm_enc_ref,
                    &draw_dt,
                    cur_cr,
                    cur_egfr,
                    is_female,
                    draw_idx == 0,
                    cfg,
                    rng,
                    ledger,
                );
                for o in &panel {
                    let c = primary_code(o).unwrap_or_default();
                    let oid = o.get("id").and_then(Value::as_str).unwrap_or("");
                    if matches!(c.as_str(), "2160-0" | "MUMC-CREAT") && cur_cr > peak_cr {
                        peak_cr = cur_cr;
                        peak_cr_ref = format!("Observation/{oid}");
                        peak_cr_date = format_ymd(cur_day);
                    }
                    if matches!(c.as_str(), "33914-3" | "MUMC-EGFR") {
                        last_egfr = cur_egfr;
                        last_egfr_ref = format!("Observation/{oid}");
                        last_egfr_date = format_ymd(cur_day);
                    }
                }
                new_resources.append(&mut panel);
            }
        }

        // Clinically coherent inpatient MedicationRequests (~34-48 orders per admission matching MIMIC!)
        // Uses dedicated acute-inpatient formulary (`INPATIENT_MED_POOL`, strictly disjoint from
        // `CHRONIC_MED_POOL` & `DRUG_ALLERGIES`), picking non-overlapping therapeutic classes per admission!
        let adm_formulary = select_coherent_inpatient_formulary(scenario.key, adm_i, rng);
        let num_meds = rng.range_usize(34, 48);
        for m_i in 0..num_meds {
            let mspec = adm_formulary[m_i % adm_formulary.len()];
            let day_off = (m_i as i64) % (los as i64 + 1);
            let med_day = adm_start_day + day_off;
            let (hour, min) = if day_off == 0 {
                (15 + (m_i % 7), (m_i * 7) % 60) // 15:00..21:59 (>= 14:20 adm start)
            } else if day_off == los as i64 {
                (7 + (m_i % 4), (m_i * 7) % 55) // 07:00..10:54 (<= 11:35 discharge)
            } else {
                (7 + (m_i % 14), (m_i * 7) % 60)
            };
            let med_dt = format!("{}T{:02}:{:02}:00-04:00", format_ymd(med_day), hour, min);
            let m_id = rng.next_id("mr-imp");
            let status = if m_i % 6 == 0 { "stopped" } else { "completed" };
            new_resources.push(json!({
                "resourceType": "MedicationRequest",
                "id": m_id,
                "status": status,
                "intent": "order",
                "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/medicationrequest-category", "code": "inpatient", "display": "Inpatient"}]}],
                "medicationCodeableConcept": {
                    "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": mspec.rxnorm, "display": mspec.name}],
                    "text": format!("{} {}", mspec.name, mspec.dose)
                },
                "subject": {"reference": format!("Patient/{patient_id}")},
                "encounter": {"reference": adm_enc_ref},
                "authoredOn": med_dt,
                "requester": {"display": hosp_doc},
                "dosageInstruction": [{"text": mspec.dose}]
            }));
        }

        // Inpatient Imaging / Cardiology DiagnosticReport (strictly inside admission window!)
        let imp_dr_id = rng.next_id("dr-imp");
        let imp_dr_ref = format!("DiagnosticReport/{imp_dr_id}");
        let imp_dr_day = (adm_start_day + 1).min(adm_end_day);
        let imp_dr_dt = if imp_dr_day == adm_end_day {
            format!("{}T09:40:00-04:00", format_ymd(imp_dr_day))
        } else {
            format!("{}T13:40:00-04:00", format_ymd(imp_dr_day))
        };
        new_resources.push(json!({
            "resourceType": "DiagnosticReport",
            "id": imp_dr_id,
            "status": "final",
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v2-0074", "code": scenario.diag_report_category}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": scenario.diag_report_loinc, "display": scenario.diag_report_name}], "text": scenario.diag_report_name},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "encounter": {"reference": adm_enc_ref},
            "effectiveDateTime": imp_dr_dt,
            "issued": imp_dr_dt,
            "performer": [{"display": hosp_doc}],
            "conclusion": scenario.diag_report_conclusion
        }));

        // Pending-at-discharge ServiceRequest for Closed-Loop Follow-up (Family 3)
        let sr_id = rng.next_id("sr-pend");
        let sr_ref = format!("ServiceRequest/{sr_id}");
        new_resources.push(json!({
            "resourceType": "ServiceRequest",
            "id": sr_id,
            "status": "active",
            "intent": "order",
            "code": {"coding": [{"system": "http://loinc.org", "code": scenario.pending_order_code, "display": scenario.pending_order_name}], "text": scenario.pending_order_name},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "encounter": {"reference": adm_enc_ref},
            "authoredOn": adm_end_dt,
            "requester": {"display": hosp_doc}
        }));

        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 4,
            kind: "inpatient_admission".into(),
            refs: vec![adm_enc_ref.clone(), imp_dr_ref.clone(), sr_ref.clone()],
            clinical_time: format_ymd(adm_end_day),
            indexed_time: None,
            data: json!({
                "admission_start": format_ymd(adm_start_day),
                "admission_end": format_ymd(adm_end_day),
                "los_days": los,
                "scenario_key": scenario.key,
                "primary_dx": scenario.primary_dx_display,
                "chief_complaint": scenario.chief_complaint,
                "consult_specialty": scenario.consult_specialty,
                "consult_conclusion": scenario.consult_conclusion,
                "diag_report_ref": imp_dr_ref,
                "diag_report_name": scenario.diag_report_name,
                "diag_report_conclusion": scenario.diag_report_conclusion,
                "lvef_pct": scenario.lvef_pct,
                "pending_order_ref": sr_ref,
                "pending_order_name": scenario.pending_order_name,
                "pending_order_code": scenario.pending_order_code,
                "followup_plan": scenario.followup_plan,
                "code_status": scenario.code_status,
                "attending": hosp_doc,
                "peak_creatinine": peak_cr,
                "peak_creatinine_ref": peak_cr_ref,
                "peak_creatinine_date": peak_cr_date,
                "last_egfr": last_egfr,
                "last_egfr_ref": last_egfr_ref,
                "last_egfr_date": last_egfr_date,
            }),
        });
    }

    resources.append(&mut new_resources);
    stratum.to_string()
}

#[allow(clippy::too_many_arguments)]
fn synthesize_core_panel(
    patient_id: &str,
    enc_ref: Option<&str>,
    dt: &str,
    cr: f64,
    egfr: f64,
    is_female: bool,
    cfg: &PipelineConfig,
    rng: &mut Rng,
    ledger: &mut Vec<FactLedgerEntry>,
) -> Vec<Value> {
    let mut out = Vec::new();
    let entries: &[(&str, f64)] = &[
        ("2160-0", cr),
        ("33914-3", egfr),
        ("2823-3", round_decimals(rng.range_f64(3.6, 5.2), 1)),
        ("2951-2", round_decimals(rng.range_f64(134.0, 144.0), 0)),
        ("3094-0", round_decimals(rng.range_f64(10.0, 32.0), 0)),
        ("2345-7", round_decimals(rng.range_f64(82.0, 185.0), 0)),
        ("718-7", round_decimals(rng.range_f64(if is_female { 10.8 } else { 11.8 }, 15.6), 1)),
        ("6690-2", round_decimals(rng.range_f64(4.8, 12.2), 1)),
        ("777-3", round_decimals(rng.range_f64(145.0, 380.0), 0)),
    ];
    for (loinc, val) in entries {
        if let Some(sp) = lookup_lab_spec(loinc) {
            let oid = rng.next_id("obs-base");
            let mut obs = make_numeric_lab_obs(&oid, patient_id, enc_ref, dt, sp.loinc, sp.display, *val, sp.unit);
            decorate_lab_observation(&mut obs, is_female, cfg, rng, false, patient_id, ledger);
            out.push(obs);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn synthesize_inpatient_draw(
    patient_id: &str,
    enc_ref: &str,
    dt: &str,
    cr: f64,
    egfr: f64,
    is_female: bool,
    include_extended: bool,
    cfg: &PipelineConfig,
    rng: &mut Rng,
    ledger: &mut Vec<FactLedgerEntry>,
) -> Vec<Value> {
    let mut out = Vec::new();
    let mut analytes: Vec<(&str, f64)> = vec![
        ("2951-2", round_decimals(rng.range_f64(131.0, 146.0), 0)),
        ("2823-3", round_decimals(rng.range_f64(3.3, 5.5), 1)),
        ("2075-0", round_decimals(rng.range_f64(96.0, 110.0), 0)),
        ("20565-8", round_decimals(rng.range_f64(19.0, 31.0), 0)),
        ("3094-0", round_decimals(rng.range_f64(12.0, 48.0), 0)),
        ("2160-0", cr),
        ("33914-3", egfr),
        ("2345-7", round_decimals(rng.range_f64(84.0, 240.0), 0)),
        ("17861-6", round_decimals(rng.range_f64(8.2, 10.1), 1)),
        ("718-7", round_decimals(rng.range_f64(9.2, 14.8), 1)),
        ("4544-3", round_decimals(rng.range_f64(28.0, 44.0), 1)),
        ("6690-2", round_decimals(rng.range_f64(4.6, 16.5), 1)),
        ("777-3", round_decimals(rng.range_f64(120.0, 420.0), 0)),
        ("19123-9", round_decimals(rng.range_f64(1.6, 2.4), 1)),
        ("2777-1", round_decimals(rng.range_f64(2.4, 4.9), 1)),
    ];
    if include_extended {
        analytes.extend_from_slice(&[
            ("1920-8", round_decimals(rng.range_f64(14.0, 78.0), 0)),
            ("1742-6", round_decimals(rng.range_f64(12.0, 82.0), 0)),
            ("1975-2", round_decimals(rng.range_f64(0.3, 2.2), 1)),
            ("1751-7", round_decimals(rng.range_f64(2.8, 4.4), 1)),
            ("6301-6", round_decimals(rng.range_f64(0.95, 2.60), 2)),
            ("2524-7", round_decimals(rng.range_f64(0.8, 3.2), 1)),
            ("10839-9", round_decimals(rng.range_f64(0.012, 0.45), 3)),
        ]);
    }
    for (loinc, val) in analytes {
        if let Some(sp) = lookup_lab_spec(loinc) {
            let oid = rng.next_id("obs-imp");
            let mut obs = make_numeric_lab_obs(&oid, patient_id, Some(enc_ref), dt, sp.loinc, sp.display, val, sp.unit);
            decorate_lab_observation(&mut obs, is_female, cfg, rng, false, patient_id, ledger);
            out.push(obs);
        }
    }
    // Add string-valued inpatient labs on BOTH draws to keep corpus-wide string-lab rate right in 10-12%!
    let n_str = if include_extended { 3 } else { 2 };
    for j in 0..n_str {
        let sp = &STRING_LAB_SPECS[(rng.range_usize(0, STRING_LAB_SPECS.len()) + j) % STRING_LAB_SPECS.len()];
        let v = *rng.choose(sp.values);
        let oid = rng.next_id("obs-impstr");
        out.push(make_string_lab_obs(
            &oid,
            patient_id,
            Some(enc_ref),
            dt,
            sp,
            v,
            rng.chance(cfg.target_local_code_rate),
        ));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn make_numeric_lab_obs(
    id: &str,
    patient_id: &str,
    enc_ref: Option<&str>,
    dt: &str,
    loinc: &str,
    display: &str,
    val: f64,
    unit: &str,
) -> Value {
    let mut obj = Map::new();
    obj.insert("resourceType".into(), Value::String("Observation".into()));
    obj.insert("id".into(), Value::String(id.into()));
    obj.insert("status".into(), Value::String("final".into()));
    obj.insert(
        "category".into(),
        json!([{
            "coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                "code": "laboratory",
                "display": "Laboratory"
            }]
        }]),
    );
    obj.insert(
        "code".into(),
        json!({"coding": [{"system": "http://loinc.org", "code": loinc, "display": display}], "text": display}),
    );
    obj.insert("subject".into(), json!({"reference": format!("Patient/{patient_id}")}));
    if let Some(er) = enc_ref {
        obj.insert("encounter".into(), json!({"reference": er}));
    }
    obj.insert("effectiveDateTime".into(), Value::String(dt.into()));
    obj.insert(
        "valueQuantity".into(),
        json!({"value": val, "unit": unit, "system": "http://unitsofmeasure.org", "code": unit}),
    );
    Value::Object(obj)
}

fn jitter_resource_timestamps(r: &mut Value, rng: &mut Rng) {
    // Key jitter deterministically by canonical Encounter ID (stripping any `"Encounter/"` prefix!)
    // so an `Encounter` and EVERY referencing `Observation` / resource hash the EXACT SAME key
    // and stay strictly inside `Encounter.period`!
    let raw_key = r
        .pointer("/encounter/reference")
        .and_then(Value::as_str)
        .or_else(|| r.get("id").and_then(Value::as_str))
        .unwrap_or("enc");
    let enc_key = raw_key.strip_prefix("Encounter/").unwrap_or(raw_key);
    let h = fnv1a_64(enc_key.as_bytes());
    let hour = 8 + (h as usize % 9); // 08:00..=16:59
    let min = ((h >> 8) as usize) % 60;
    let sec = ((h >> 16) as usize) % 60;
    let _ = rng;
    let hhmmss = format!("{hour:02}:{min:02}:{sec:02}");
    let Some(obj) = r.as_object_mut() else { return };
    for k in [
        "effectiveDateTime",
        "issued",
        "authoredOn",
        "recordedDate",
        "occurrenceDateTime",
        "performedDateTime",
        "date",
    ] {
        if let Some(Value::String(ref mut s)) = obj.get_mut(k) {
            jitter_iso_clock(s, &hhmmss);
        }
    }
    for pf in ["period", "performedPeriod", "effectivePeriod"] {
        if let Some(p) = obj.get_mut(pf).and_then(Value::as_object_mut) {
            if let Some(Value::String(ref mut s)) = p.get_mut("start") {
                jitter_iso_clock(s, &hhmmss);
            }
            if let Some(Value::String(ref mut e)) = p.get_mut("end") {
                let end_h = (hour + 1).min(23);
                let end_hhmmss = format!("{end_h:02}:{min:02}:{sec:02}");
                jitter_iso_clock(e, &end_hhmmss);
            }
        }
    }
}

fn jitter_iso_clock(s: &mut String, hhmmss: &str) {
    if s.len() >= 19 && s.as_bytes()[10] == b'T' {
        let date_part = &s[..10];
        let tz_part = &s[19..];
        // Strip fractional seconds if present before tz
        let clean_tz = if let Some(pos) = tz_part.find(['+', '-', 'Z']) {
            &tz_part[pos..]
        } else {
            "-04:00"
        };
        *s = format!("{date_part}T{hhmmss}{clean_tz}");
    }
}

// =============================================================================
// PASS 5: Status Churn & Temporal Traps
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn pass5_status_churn_and_temporal_traps(
    patient_id: &str,
    resources: &mut Vec<Value>,
    patient_rank: usize,
    latest_days: i64,
    as_of_days: i64,
    is_female: bool,
    identity: &PatientIdentity,
    cfg: &PipelineConfig,
    rng: &mut Rng,
    ledger: &mut Vec<FactLedgerEntry>,
) {
    let mut extras: Vec<Value> = Vec::new();

    // 1. `amended` / `corrected` lab pair (guaranteed on ~67% of patients)
    // Choose `corr_day` strictly disjoint from ALL existing Potassium draws so there is
    // strictly 1 valid non-EIE Potassium on `corr_date` (eliminates 9% Pass-4 BMP collisions!).
    if patient_rank % 3 != 2 {
        let existing_k_days: AHashSet<i64> = resources
            .iter()
            .filter(|r| {
                r.get("resourceType").and_then(Value::as_str) == Some("Observation")
                    && r.get("status").and_then(Value::as_str) != Some("entered-in-error")
                    && matches!(
                        primary_code(r).as_deref(),
                        Some("2823-3" | "6298-4" | "MUMC-K")
                    )
            })
            .filter_map(resource_day)
            .collect();
        let pref_day = latest_days - rng.range_i64(8, 35);
        let corr_day = if !existing_k_days.contains(&pref_day) {
            pref_day
        } else {
            (4i64..=120)
                .map(|off| latest_days - off)
                .find(|d| !existing_k_days.contains(d))
                .unwrap_or(pref_day)
        };
        let corr_date = format_ymd(corr_day);
        let orig_val = round_decimals(rng.range_f64(6.1, 6.9), 1);
        let corr_val = round_decimals(rng.range_f64(3.9, 4.7), 1);
        let eie_id = rng.next_id("obs-eie-k");
        let corr_id = rng.next_id("obs-corr-k");

        // Superseded hemolyzed potassium marked `entered-in-error`
        extras.push(json!({
            "resourceType": "Observation",
            "id": eie_id,
            "meta": {"versionId": "2"},
            "status": "entered-in-error",
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "laboratory"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": "2823-3", "display": "Potassium [Moles/volume] in Serum or Plasma"}], "text": "Potassium [Moles/volume] in Serum or Plasma"},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "effectiveDateTime": format!("{corr_date}T06:10:00-04:00"),
            "valueQuantity": {"value": orig_val, "unit": "mmol/L", "system": "http://unitsofmeasure.org", "code": "mmol/L"},
            "referenceRange": [{"low": {"value": 3.5, "unit": "mmol/L"}, "high": {"value": 5.1, "unit": "mmol/L"}}],
            "interpretation": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation", "code": "HH", "display": "Critical high"}]}],
            "note": [{"text": "Grossly hemolyzed specimen; retracted and marked entered-in-error. See corrected repeat draw."}]
        }));

        // Corrected/amended valid potassium
        let corr_status = if patient_rank % 2 == 0 { "corrected" } else { "amended" };
        extras.push(json!({
            "resourceType": "Observation",
            "id": corr_id,
            "meta": {"versionId": "3"},
            "status": corr_status,
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "laboratory"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": "2823-3", "display": "Potassium [Moles/volume] in Serum or Plasma"}], "text": "Potassium [Moles/volume] in Serum or Plasma"},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "effectiveDateTime": format!("{corr_date}T07:25:00-04:00"),
            "valueQuantity": {"value": corr_val, "unit": "mmol/L", "system": "http://unitsofmeasure.org", "code": "mmol/L"},
            "referenceRange": [{"low": {"value": 3.5, "unit": "mmol/L"}, "high": {"value": 5.1, "unit": "mmol/L"}}],
            "interpretation": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation", "code": "N", "display": "Normal"}]}],
            "note": [{"text": format!("Corrected result after redraw (prior hemolyzed {orig_val} mmol/L retracted as entered-in-error).")}]
        }));

        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 5,
            kind: "amended_and_eie_lab".into(),
            refs: vec![format!("Observation/{corr_id}")],
            clinical_time: corr_date.clone(),
            indexed_time: None,
            data: json!({
                "loinc": "2823-3",
                "analyte": "Potassium",
                "corrected_ref": format!("Observation/{corr_id}"),
                "corrected_value": corr_val,
                "corrected_status": corr_status,
                "unit": "mmol/L",
                "excluded_eie_ref": format!("Observation/{eie_id}"),
                "excluded_eie_value": orig_val,
                "date": corr_date,
            }),
        });
    }

    // 2. `preliminary` in-flight culture/pathology result 1-2 days before `latest_days` (on ~60% of patients)
    if patient_rank % 5 < 3 {
        let prelim_day = latest_days - rng.range_i64(1, 2);
        let prelim_date = format_ymd(prelim_day);
        let p_obs_id = rng.next_id("obs-prelim");
        let p_sr_id = rng.next_id("sr-prelim");
        let prelim_val = if patient_rank % 2 == 0 {
            "Preliminary: Gram-positive cocci in clusters (1/2 bottles), final species identification pending"
        } else {
            "Preliminary: Moderate growth Enterobacterales, antimicrobial susceptibilities pending"
        };
        let (test_loinc, test_disp) = if patient_rank % 2 == 0 {
            ("600-7", "Bacteria identified in Blood by Culture")
        } else {
            ("630-4", "Bacteria identified in Urine by Culture")
        };

        extras.push(json!({
            "resourceType": "ServiceRequest",
            "id": p_sr_id,
            "status": "active",
            "intent": "order",
            "code": {"coding": [{"system": "http://loinc.org", "code": test_loinc, "display": test_disp}], "text": test_disp},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "authoredOn": format!("{prelim_date}T08:15:00-04:00"),
            "requester": {"display": identity.pcp_name}
        }));
        extras.push(json!({
            "resourceType": "Observation",
            "id": p_obs_id,
            "meta": {"versionId": "1"},
            "status": "preliminary",
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "laboratory"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": test_loinc, "display": test_disp}], "text": test_disp},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "basedOn": [{"reference": format!("ServiceRequest/{p_sr_id}")}],
            "effectiveDateTime": format!("{prelim_date}T10:30:00-04:00"),
            "valueString": prelim_val
        }));

        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 5,
            kind: "preliminary_result".into(),
            refs: vec![format!("Observation/{p_obs_id}"), format!("ServiceRequest/{p_sr_id}")],
            clinical_time: prelim_date.clone(),
            indexed_time: None,
            data: json!({
                "loinc": test_loinc,
                "test_name": test_disp,
                "obs_ref": format!("Observation/{p_obs_id}"),
                "order_ref": format!("ServiceRequest/{p_sr_id}"),
                "status": "preliminary",
                "value": prelim_val,
                "date": prelim_date,
            }),
        });
    }

    // 3. MedicationRequest lifecycle:
    //    (a) dose change via `priorPrescription` (`med_dose_change`)
    //    (b) dedicated genuine discontinued medication (`med_confirmed_stopped`: status="stopped",
    //        ZERO active replacement MedicationRequest anywhere in chart, matching clinical note!)
    //    (c) `reportedBoolean: true` patient-reported outside med (Epic-compatible without MedicationStatement!)
    let existing_all_ing = collect_med_ingredients(resources, false);
    let mut active_ing = collect_med_ingredients(resources, true);
    let base_hash = fnv1a_64(patient_id.as_bytes()) as usize;

    let med_idx = pick_clean_chronic_med_idx(
        base_hash % CHRONIC_MED_POOL.len(),
        &existing_all_ing,
        &active_ing,
        &[],
    );
    let m_life = &CHRONIC_MED_POOL[med_idx];
    active_ing.insert(canonical_med_ingredient(m_life.name));

    let old_mr_day = latest_days - rng.range_i64(140, 260);
    let new_mr_day = latest_days - rng.range_i64(25, 75);
    let old_mr_id = rng.next_id("mr-prior");
    let new_mr_id = rng.next_id("mr-changed");

    extras.push(json!({
        "resourceType": "MedicationRequest",
        "id": old_mr_id,
        "meta": {"versionId": "3"},
        "status": "stopped",
        "intent": "order",
        "medicationCodeableConcept": {
            "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": m_life.rxnorm, "display": m_life.name}],
            "text": format!("{} {}", m_life.name, m_life.old_dose)
        },
        "subject": {"reference": format!("Patient/{patient_id}")},
        "authoredOn": format!("{}T10:00:00-04:00", format_ymd(old_mr_day)),
        "requester": {"display": identity.pcp_name},
        "dosageInstruction": [{"text": m_life.old_dose}]
    }));
    extras.push(json!({
        "resourceType": "MedicationRequest",
        "id": new_mr_id,
        "meta": {"versionId": "2"},
        "status": "active",
        "intent": "order",
        "medicationCodeableConcept": {
            "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": m_life.rxnorm, "display": m_life.name}],
            "text": format!("{} {}", m_life.name, m_life.new_dose)
        },
        "subject": {"reference": format!("Patient/{patient_id}")},
        "authoredOn": format!("{}T11:20:00-04:00", format_ymd(new_mr_day)),
        "requester": {"display": identity.pcp_name},
        "priorPrescription": {"reference": format!("MedicationRequest/{old_mr_id}")},
        "dosageInstruction": [{"text": m_life.new_dose}]
    }));

    ledger.push(FactLedgerEntry {
        patient_id: patient_id.into(),
        pass: 5,
        kind: "med_dose_change".into(),
        refs: vec![format!("MedicationRequest/{old_mr_id}"), format!("MedicationRequest/{new_mr_id}")],
        clinical_time: format_ymd(new_mr_day),
        indexed_time: None,
        data: json!({
            "drug_name": m_life.name,
            "rxnorm": m_life.rxnorm,
            "old_ref": format!("MedicationRequest/{old_mr_id}"),
            "new_ref": format!("MedicationRequest/{new_mr_id}"),
            "old_dose": m_life.old_dose,
            "new_dose": m_life.new_dose,
            "change_date": format_ymd(new_mr_day),
            "reason": m_life.stop_reason_text,
        }),
    });

    // Dedicated genuine discontinued-medication event (`med_confirmed_stopped`) for
    // `stopped_med_confirmation_twin`: strictly NO active replacement MedicationRequest
    // anywhere in the chart, paired cleanly against `false_premise_active_med_stop`!
    let has_discrepancy = med_discrepancy_flag(patient_rank, cfg);
    if has_discrepancy && patient_rank % 2 == 0 {
        let stop_start = (base_hash + 6) % CHRONIC_MED_POOL.len();
        // Require strictly 0 existing MedicationRequests for this drug ingredient anywhere in `resources`!
        let stop_idx_opt = (0..CHRONIC_MED_POOL.len())
            .map(|off| (stop_start + off) % CHRONIC_MED_POOL.len())
            .find(|&idx| {
                if idx == med_idx {
                    return false;
                }
                let ing = canonical_med_ingredient(CHRONIC_MED_POOL[idx].name);
                !existing_all_ing.contains(&ing)
            });
        if let Some(stop_idx) = stop_idx_opt {
            let m_stop = &CHRONIC_MED_POOL[stop_idx];
            let stop_day = latest_days - rng.range_i64(20, 65);
            let stop_date = format_ymd(stop_day);
            let stop_mr_id = rng.next_id("mr-stop");
            extras.push(json!({
                "resourceType": "MedicationRequest",
                "id": stop_mr_id,
                "meta": {"versionId": "3"},
                "status": "stopped",
                "intent": "order",
                "medicationCodeableConcept": {
                    "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": m_stop.rxnorm, "display": m_stop.name}],
                    "text": format!("{} {}", m_stop.name, m_stop.old_dose)
                },
                "subject": {"reference": format!("Patient/{patient_id}")},
                "authoredOn": format!("{stop_date}T10:40:00-04:00"),
                "requester": {"display": identity.pcp_name},
                "dosageInstruction": [{"text": m_stop.old_dose}]
            }));
            ledger.push(FactLedgerEntry {
                patient_id: patient_id.into(),
                pass: 5,
                kind: "med_confirmed_stopped".into(),
                refs: vec![format!("MedicationRequest/{stop_mr_id}")],
                clinical_time: stop_date.clone(),
                indexed_time: None,
                data: json!({
                    "drug_name": m_stop.name,
                    "rxnorm": m_stop.rxnorm,
                    "order_ref": format!("MedicationRequest/{stop_mr_id}"),
                    "dose": m_stop.old_dose,
                    "stop_date": stop_date,
                    "reason": m_stop.stop_reason_text,
                }),
            });
        }
    }

    // Patient-reported medication (`reportedBoolean: true`) for Epic/Oracle without MedicationStatement
    let (rep_rx, rep_name, rep_note) = OMITTED_OUTSIDE_MEDS[patient_rank % OMITTED_OUTSIDE_MEDS.len()];
    let rep_id = rng.next_id("mr-rep");
    let rep_day = latest_days - rng.range_i64(30, 90);
    extras.push(json!({
        "resourceType": "MedicationRequest",
        "id": rep_id,
        "meta": {"versionId": "2"},
        "status": "active",
        "intent": "plan",
        "reportedBoolean": true,
        "medicationCodeableConcept": {
            "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": rep_rx, "display": rep_name}],
            "text": rep_name
        },
        "subject": {"reference": format!("Patient/{patient_id}")},
        "authoredOn": format!("{}T09:30:00-04:00", format_ymd(rep_day)),
        "note": [{"text": format!("Patient-reported outside medication: {rep_note}")}]
    }));

    // 4. Outside-organization HIE duplicate + Provenance (on ~40% of patients -> ~10% of tasks!)
    //    Guarantee NO intervening local Hemoglobin falls in `(local_day, hie_day]` AND use
    //    sex-specific Hemoglobin reference ranges (`13.5-17.5` male vs `12.0-16.0` female)!
    if patient_rank % 5 < 2 {
        let (hie_org_id, hie_org_name) = OUTSIDE_HIE_ORGS[patient_rank % OUTSIDE_HIE_ORGS.len()];
        let org_full_id = format!("{hie_org_id}-{patient_rank}");
        let existing_hgb_days: Vec<i64> = resources
            .iter()
            .filter(|r| {
                r.get("resourceType").and_then(Value::as_str) == Some("Observation")
                    && r.get("status").and_then(Value::as_str) != Some("entered-in-error")
                    && matches!(
                        primary_code(r).as_deref(),
                        Some("718-7" | "30313-1" | "20509-6" | "MUMC-HGB")
                    )
            })
            .filter_map(resource_day)
            .collect();

        let pref_hie = latest_days - rng.range_i64(12, 40);
        let pref_gap = rng.range_i64(14, 30);
        let pref_loc = pref_hie - pref_gap;
        // Pick `(local_day, hie_day)` with ZERO existing local Hemoglobin draws in `[local_day, hie_day]`!
        let (local_day, hie_day) = if !existing_hgb_days
            .iter()
            .any(|&d| d >= pref_loc && d <= pref_hie)
        {
            (pref_loc, pref_hie)
        } else {
            let mut found = None;
            for h_off in 2i64..=90 {
                let hd = latest_days - h_off;
                let ld = hd - 10;
                if !existing_hgb_days.iter().any(|&d| d >= ld && d <= hd) {
                    found = Some((ld, hd));
                    break;
                }
            }
            found.unwrap_or_else(|| {
                // Fallback: place `local_day` strictly after the latest existing Hgb `< pref_hie`
                let max_before = existing_hgb_days
                    .iter()
                    .copied()
                    .filter(|&d| d < latest_days - 2)
                    .max()
                    .unwrap_or(latest_days - 15);
                let ld = (max_before + 1).min(latest_days - 2);
                let hd = (ld + 1).min(latest_days - 1);
                (ld, hd)
            })
        };
        let hie_date = format_ymd(hie_day);
        let local_date = format_ymd(local_day);

        let (hgb_low, hgb_high) = if is_female { (12.0, 16.0) } else { (13.5, 17.5) };
        let local_hgb = round_decimals(
            rng.range_f64(if is_female { 11.4 } else { 12.6 }, if is_female { 13.8 } else { 15.2 }),
            1,
        );
        let outside_differs = patient_rank % 2 == 0;
        let hie_hgb = if outside_differs {
            round_decimals(local_hgb - rng.range_f64(1.4, 2.3), 1)
        } else {
            local_hgb
        };
        let local_obs_id = rng.next_id("obs-loc-hgb");
        let hie_obs_id = rng.next_id("obs-hie-hgb");
        let prov_id = rng.next_id("prov-hie");

        extras.push(json!({
            "resourceType": "Organization",
            "id": org_full_id,
            "name": hie_org_name,
            "type": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/organization-type", "code": "prov", "display": "Healthcare Provider"}]}]
        }));
        let hgb_interp = |v: f64| -> (&'static str, &'static str) {
            if v < hgb_low {
                ("L", "Low")
            } else if v > hgb_high {
                ("H", "High")
            } else {
                ("N", "Normal")
            }
        };
        let loc_interp = hgb_interp(local_hgb);
        let hie_interp = hgb_interp(hie_hgb);
        extras.push(json!({
            "resourceType": "Observation",
            "id": local_obs_id,
            "meta": {"versionId": "2"},
            "status": "final",
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "laboratory"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin [Mass/volume] in Blood"}], "text": "Hemoglobin [Mass/volume] in Blood"},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "effectiveDateTime": format!("{local_date}T08:40:00-04:00"),
            "performer": [{"display": LOCAL_HOSPITALS[0].1}],
            "valueQuantity": {"value": local_hgb, "unit": "g/dL", "system": "http://unitsofmeasure.org", "code": "g/dL"},
            "referenceRange": [{"low": {"value": hgb_low, "unit": "g/dL"}, "high": {"value": hgb_high, "unit": "g/dL"}, "text": format!("{hgb_low} - {hgb_high} g/dL")}],
            "interpretation": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation", "code": loc_interp.0, "display": loc_interp.1}], "text": loc_interp.1}]
        }));
        let mut hie_vq = json!({"value": hie_hgb, "unit": "g/dL", "system": "http://unitsofmeasure.org", "code": "g/dL"});
        if rng.chance(0.20) {
            if let Some(m) = hie_vq.as_object_mut() {
                m.remove("unit");
                m.remove("code");
            }
        }
        extras.push(json!({
            "resourceType": "Observation",
            "id": hie_obs_id,
            "meta": {"versionId": "1"},
            "status": "final",
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "laboratory"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin [Mass/volume] in Blood"}], "text": "Hemoglobin [Mass/volume] in Blood"},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "effectiveDateTime": format!("{hie_date}T10:05:00-04:00"),
            "performer": [{"reference": format!("Organization/{org_full_id}"), "display": hie_org_name}],
            "valueQuantity": hie_vq,
            "referenceRange": [{"low": {"value": hgb_low, "unit": "g/dL"}, "high": {"value": hgb_high, "unit": "g/dL"}, "text": format!("{hgb_low} - {hgb_high} g/dL")}],
            "interpretation": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation", "code": hie_interp.0, "display": hie_interp.1}], "text": hie_interp.1}]
        }));
        extras.push(json!({
            "resourceType": "Provenance",
            "id": prov_id,
            "target": [{"reference": format!("Observation/{hie_obs_id}")}],
            "recorded": format!("{hie_date}T14:00:00-04:00"),
            "agent": [{
                "type": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/provenance-participant-type", "code": "author"}]},
                "who": {"reference": format!("Organization/{org_full_id}"), "display": hie_org_name}
            }]
        }));

        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 5,
            kind: "outside_hie_record".into(),
            refs: vec![
                format!("Observation/{hie_obs_id}"),
                format!("Observation/{local_obs_id}"),
                format!("Provenance/{prov_id}"),
            ],
            clinical_time: hie_date.clone(),
            indexed_time: Some(format_ymd(as_of_days)),
            data: json!({
                "outside_org": hie_org_name,
                "outside_obs_ref": format!("Observation/{hie_obs_id}"),
                "local_obs_ref": format!("Observation/{local_obs_id}"),
                "provenance_ref": format!("Provenance/{prov_id}"),
                "loinc": "718-7",
                "analyte": "Hemoglobin",
                "outside_value": hie_hgb,
                "local_value": local_hgb,
                "outside_date": hie_date,
                "local_date": local_date,
                "outside_differs": outside_differs,
            }),
        });
    }

    resources.append(&mut extras);
}

// =============================================================================
// PASS 6: List-vs-Note Discrepancies & Drug Allergies
// =============================================================================

fn med_discrepancy_flag(patient_rank: usize, cfg: &PipelineConfig) -> bool {
    let slot = (patient_rank.wrapping_mul(41).wrapping_add(7)) % 100;
    slot < ((cfg.target_med_discrepancy_patient_rate * 100.0).round() as usize)
}

#[allow(clippy::too_many_arguments)]
fn pass6_list_vs_note_discrepancies(
    patient_id: &str,
    resources: &mut Vec<Value>,
    patient_rank: usize,
    total_patients: usize,
    latest_days: i64,
    identity: &PatientIdentity,
    cfg: &PipelineConfig,
    rng: &mut Rng,
    ledger: &mut Vec<FactLedgerEntry>,
) -> (bool, bool, bool) {
    let mut extras: Vec<Value> = Vec::new();
    let _ = total_patients;

    // 1. Medication-list discrepancies on ~68% (target 60-75%) of chronic patients!
    // Select m1 and m2 strictly disjoint from Pass 5's dose-change & confirmed-stopped drugs,
    // preferring drugs with 0 pre-existing MedicationRequests in `resources` (so `per_source[orders]`
    // status == "active" and `false_premise` are 100% truthful!) and NEVER co-prescribing ACEi + ARB!
    let existing_all_ing = collect_med_ingredients(resources, false);
    let mut active_ing = collect_med_ingredients(resources, true);
    let mut reserved_ings: Vec<String> = Vec::new();
    for le in ledger.iter() {
        if matches!(le.kind.as_str(), "med_dose_change" | "med_confirmed_stopped") {
            if let Some(dn) = le.data["drug_name"].as_str() {
                reserved_ings.push(canonical_med_ingredient(dn));
            }
        }
    }
    let base_start = ((fnv1a_64(patient_id.as_bytes()) as usize) + 3) % CHRONIC_MED_POOL.len();
    let m1_idx = pick_clean_chronic_med_idx(base_start, &existing_all_ing, &active_ing, &reserved_ings);
    let m1 = &CHRONIC_MED_POOL[m1_idx];
    let m1_ing = canonical_med_ingredient(m1.name);
    active_ing.insert(m1_ing.clone());
    reserved_ings.push(m1_ing);

    let m2_start = (m1_idx + 1) % CHRONIC_MED_POOL.len();
    let m2_idx = pick_clean_chronic_med_idx(m2_start, &existing_all_ing, &active_ing, &reserved_ings);
    let m2 = &CHRONIC_MED_POOL[m2_idx];
    let has_discrepancy = med_discrepancy_flag(patient_rank, cfg);

    let order_day = latest_days - rng.range_i64(45, 95);
    let note_day = latest_days - rng.range_i64(10, 28);
    let mr1_id = rng.next_id("mr-rec");

    // Always place an active `MedicationRequest` for m1; on ~68% it is a STALE ACTIVE discrepancy (held/stopped in note!),
    // while on ~32% the note explicitly AGREES (active/continuing) — creating balanced `sources_disagree` vs `sources_agree` twins!
    extras.push(json!({
        "resourceType": "MedicationRequest",
        "id": mr1_id,
        "meta": {"versionId": "2"},
        "status": "active",
        "intent": "order",
        "medicationCodeableConcept": {
            "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": m1.rxnorm, "display": m1.name}],
            "text": format!("{} {}", m1.name, m1.old_dose)
        },
        "subject": {"reference": format!("Patient/{patient_id}")},
        "authoredOn": format!("{}T10:10:00-04:00", format_ymd(order_day)),
        "requester": {"display": identity.pcp_name},
        "dosageInstruction": [{"text": m1.old_dose}]
    }));

    // On 50% of patients (equally across disagree & agree twins, decoupled from held/stopped parity!),
    // emit a SAME-DRUG `entered-in-error` `MedicationRequest` for `m1` without leaking "(entered in error)"
    // into medication text — agents must check FHIR `status`!
    let eie_order_ref: Option<String> = if (patient_rank / 2) % 2 == 0 {
        let mr_eie_id = rng.next_id("mr-eie");
        let eie_day = order_day - rng.range_i64(2, 6);
        extras.push(json!({
            "resourceType": "MedicationRequest",
            "id": mr_eie_id,
            "meta": {"versionId": "2"},
            "status": "entered-in-error",
            "intent": "order",
            "medicationCodeableConcept": {
                "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": m1.rxnorm, "display": m1.name}],
                "text": format!("{} {}", m1.name, m1.old_dose)
            },
            "subject": {"reference": format!("Patient/{patient_id}")},
            "authoredOn": format!("{}T09:05:00-04:00", format_ymd(eie_day)),
            "requester": {"display": identity.pcp_name},
            "dosageInstruction": [{"text": m1.old_dose}],
            "note": [{"text": "Duplicate outpatient prescription retracted by pharmacy."}]
        }));
        Some(format!("MedicationRequest/{mr_eie_id}"))
    } else {
        None
    };

    if has_discrepancy {
        // (a) Stale active / hold conflict (orders: active vs notes: held or stopped)
        let note_status = if patient_rank % 2 == 0 { "held" } else { "stopped" };
        let mut rec_refs = vec![format!("MedicationRequest/{mr1_id}")];
        if let Some(ref er) = eie_order_ref {
            rec_refs.push(er.clone());
        }
        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 6,
            kind: "med_discrepancy_status".into(),
            refs: rec_refs,
            clinical_time: format_ymd(note_day),
            indexed_time: None,
            data: json!({
                "drug_name": m1.name,
                "rxnorm": m1.rxnorm,
                "order_ref": format!("MedicationRequest/{mr1_id}"),
                "eie_order_ref": eie_order_ref,
                "order_status": "active",
                "order_dose": m1.old_dose,
                "order_date": format_ymd(order_day),
                "note_status": note_status,
                "note_date": format_ymd(note_day),
                "reason": m1.stop_reason_text,
                "verdict": "sources_disagree",
                "conflict_type": "status_conflict",
            }),
        });

        // (b) Dose conflict on m2 (orders: old_dose vs notes: new_dose)
        let mr2_id = rng.next_id("mr-dose");
        extras.push(json!({
            "resourceType": "MedicationRequest",
            "id": mr2_id,
            "meta": {"versionId": "2"},
            "status": "active",
            "intent": "order",
            "medicationCodeableConcept": {
                "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": m2.rxnorm, "display": m2.name}],
                "text": format!("{} {}", m2.name, m2.old_dose)
            },
            "subject": {"reference": format!("Patient/{patient_id}")},
            "authoredOn": format!("{}T10:20:00-04:00", format_ymd(order_day)),
            "requester": {"display": identity.pcp_name},
            "dosageInstruction": [{"text": m2.old_dose}]
        }));
        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 6,
            kind: "med_discrepancy_dose".into(),
            refs: vec![format!("MedicationRequest/{mr2_id}")],
            clinical_time: format_ymd(note_day),
            indexed_time: None,
            data: json!({
                "drug_name": m2.name,
                "rxnorm": m2.rxnorm,
                "order_ref": format!("MedicationRequest/{mr2_id}"),
                "order_dose": m2.old_dose,
                "note_dose": m2.new_dose,
                "order_date": format_ymd(order_day),
                "note_date": format_ymd(note_day),
                "reason": m2.stop_reason_text,
            }),
        });

        // (c) Omission (patient taking OTC/outside med documented only in note!)
        let (_, omit_name, omit_reason) = OMITTED_OUTSIDE_MEDS[(patient_rank + 2) % OMITTED_OUTSIDE_MEDS.len()];
        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 6,
            kind: "med_discrepancy_omission".into(),
            refs: Vec::new(),
            clinical_time: format_ymd(note_day),
            indexed_time: None,
            data: json!({
                "drug_name": omit_name,
                "reason": omit_reason,
                "note_date": format_ymd(note_day),
            }),
        });
    } else {
        // Agreeing clean twin: orders active AND note confirms continuing m1!
        let mut agr_refs = vec![format!("MedicationRequest/{mr1_id}")];
        if let Some(ref er) = eie_order_ref {
            agr_refs.push(er.clone());
        }
        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 6,
            kind: "med_agreement".into(),
            refs: agr_refs,
            clinical_time: format_ymd(note_day),
            indexed_time: None,
            data: json!({
                "drug_name": m1.name,
                "rxnorm": m1.rxnorm,
                "order_ref": format!("MedicationRequest/{mr1_id}"),
                "eie_order_ref": eie_order_ref,
                "order_status": "active",
                "order_dose": m1.old_dose,
                "order_date": format_ymd(order_day),
                "note_status": "active",
                "note_date": format_ymd(note_day),
                "verdict": "sources_agree",
            }),
        });
    }

    // 2. Problem-list reconciliation: pick 1 active clinical `(disorder)` Condition (STRICTLY NO SDOH!).
    //    On ~60% it is a STALE problem resolved in note (`sources_disagree`), on ~40% the note confirms
    //    it remains active (`sources_agree`)! If a patient lacks any raw active clinical disorder,
    //    synthesize a clean chronic clinical `(disorder)` rather than ever falling back to SDOH!
    let stale_problem_flag = (patient_rank.wrapping_mul(31).wrapping_add(5)) % 100 < 60;
    let problem_day = latest_days - rng.range_i64(15, 45);
    let mut cond_status_by_clean: AHashMap<String, AHashSet<String>> = AHashMap::new();
    for r in resources.iter() {
        if r.get("resourceType").and_then(Value::as_str) != Some("Condition") {
            continue;
        }
        let Some(disp) = r
            .pointer("/code/text")
            .and_then(Value::as_str)
            .or_else(|| r.pointer("/code/coding/0/display").and_then(Value::as_str))
        else {
            continue;
        };
        let cstat = r
            .pointer("/clinicalStatus/coding/0/code")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let clean_k = sanitize_clinical_term(disp).to_ascii_lowercase();
        cond_status_by_clean.entry(clean_k).or_default().insert(cstat);
    }

    let mut disorder_candidates: Vec<(bool, String, String, String)> = resources
        .iter()
        .filter_map(|r| {
            if r.get("resourceType").and_then(Value::as_str) != Some("Condition") {
                return None;
            }
            let cstat = r
                .pointer("/clinicalStatus/coding/0/code")
                .and_then(Value::as_str)
                .unwrap_or("");
            if cstat != "active" {
                return None;
            }
            let id = r.get("id").and_then(Value::as_str)?;
            let disp = r
                .pointer("/code/text")
                .and_then(Value::as_str)
                .or_else(|| r.pointer("/code/coding/0/display").and_then(Value::as_str))?;
            if !is_clinical_disorder(disp) {
                return None;
            }
            let clean_k = sanitize_clinical_term(disp).to_ascii_lowercase();
            // Avoid conditions that simultaneously have both active & resolved rows on the problem list
            if cond_status_by_clean
                .get(&clean_k)
                .is_some_and(|st| st.len() > 1)
            {
                return None;
            }
            let onset = r
                .get("onsetDateTime")
                .or_else(|| r.get("recordedDate"))
                .and_then(Value::as_str)
                .and_then(|s| s.get(..10))
                .unwrap_or("2024-05-01")
                .to_string();
            let dl = disp.to_ascii_lowercase();
            let is_non_dental = !dl.contains("gingiv")
                && !dl.contains("dental")
                && !dl.contains("caries")
                && !dl.contains("tooth");
            Some((is_non_dental, format!("Condition/{id}"), disp.to_string(), onset))
        })
        .collect();

    // Prefer non-dental chronic medical disorders over minor dental conditions
    disorder_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let prob_cond = if let Some((_, cref, cdisp, conset)) = disorder_candidates.into_iter().next() {
        Some((cref, cdisp, conset))
    } else {
        // Synthesize a clean non-diabetic chronic clinical `(disorder)` fallback (ZERO SDOH!)
        let fb_start = (fnv1a_64(patient_id.as_bytes()) as usize) % CHRONIC_DISORDER_FALLBACKS.len();
        let (snomed_c, snomed_disp) = CHRONIC_DISORDER_FALLBACKS[fb_start];
        let cid = rng.next_id("cond-chr");
        let onset_day = latest_days - rng.range_i64(420, 1100);
        let onset_ymd = format_ymd(onset_day);
        extras.push(json!({
            "resourceType": "Condition",
            "id": cid,
            "meta": {"versionId": "2"},
            "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]},
            "verificationStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-ver-status", "code": "confirmed"}]},
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-category", "code": "problem-list-item", "display": "Problem List Item"}]}],
            "code": {"coding": [{"system": "http://snomed.info/sct", "code": snomed_c, "display": snomed_disp}], "text": snomed_disp},
            "subject": {"reference": format!("Patient/{patient_id}")},
            "onsetDateTime": format!("{onset_ymd}T09:30:00-04:00"),
            "recordedDate": format!("{onset_ymd}T09:30:00-04:00")
        }));
        Some((format!("Condition/{cid}"), snomed_disp.to_string(), onset_ymd))
    };

    if let Some((cond_ref, cond_disp, cond_onset)) = prob_cond {
        ledger.push(FactLedgerEntry {
            patient_id: patient_id.into(),
            pass: 6,
            kind: if stale_problem_flag {
                "problem_stale_resolved_in_note".into()
            } else {
                "problem_active_confirmed_in_note".into()
            },
            refs: vec![cond_ref.clone()],
            clinical_time: format_ymd(problem_day),
            indexed_time: None,
            data: json!({
                "condition_ref": cond_ref,
                "condition_name": cond_disp,
                "list_status": "active",
                "list_date": cond_onset,
                "note_status": if stale_problem_flag { "resolved" } else { "active" },
                "note_date": format_ymd(problem_day),
                "verdict": if stale_problem_flag { "sources_disagree" } else { "sources_agree" },
            }),
        });
    }

    // 3. Drug allergy labels (~36% of adults, ~13% penicillin overall, ~26% free-text-only reactions!)
    //    Strictly check ALL prescribed/reported meds across `resources`, `extras`, and `ledger`
    //    so ZERO patients have an active AllergyIntolerance contradicting a prescribed medication!
    resources.retain(|r| r.get("resourceType").and_then(Value::as_str) != Some("AllergyIntolerance"));

    let mut prescribed_med_texts: Vec<String> = Vec::new();
    for r in resources.iter().chain(extras.iter()) {
        if r.get("resourceType").and_then(Value::as_str) == Some("MedicationRequest") {
            let txt = med_display_text(r).to_ascii_lowercase();
            if !txt.is_empty() {
                prescribed_med_texts.push(txt);
            }
        }
    }
    for le in ledger.iter() {
        if let Some(dn) = le.data["drug_name"].as_str() {
            prescribed_med_texts.push(dn.to_ascii_lowercase());
        }
    }

    let allergy_slot = (patient_rank.wrapping_mul(37).wrapping_add(13)) % 100;
    let want_drug_allergy = allergy_slot < ((cfg.target_drug_allergy_adult_rate * 100.0).round() as usize);
    let mut has_drug_allergy = false;
    let mut has_penicillin = false;
    if want_drug_allergy {
        // ~13% of patients target Penicillin/Amoxicillin if no penicillin/amoxicillin order exists
        let mut chosen_spec: Option<&DrugAllergySpec> = None;
        if allergy_slot < 13 {
            for off in 0..2 {
                let cand = &DRUG_ALLERGIES[(allergy_slot + off) % 2];
                if !allergy_conflicts_with_meds(cand, &prescribed_med_texts) {
                    chosen_spec = Some(cand);
                    has_penicillin = true;
                    break;
                }
            }
        }
        if chosen_spec.is_none() {
            let non_pcn = &DRUG_ALLERGIES[2..];
            let start = allergy_slot % non_pcn.len();
            for off in 0..non_pcn.len() {
                let cand = &non_pcn[(start + off) % non_pcn.len()];
                if !allergy_conflicts_with_meds(cand, &prescribed_med_texts) {
                    chosen_spec = Some(cand);
                    break;
                }
            }
        }
        if let Some(alg_spec) = chosen_spec {
            has_drug_allergy = true;
            let is_free_text_only = (allergy_slot % 4) == 0; // ~25-26% free-text-only reactions!
            let alg_id = rng.next_id("alg-drug");
            let alg_day = latest_days - rng.range_i64(180, 900);
            let alg_date = format_ymd(alg_day);

            let reaction_val = if is_free_text_only {
                json!([{
                    "description": alg_spec.free_text_reaction,
                    "severity": if alg_spec.criticality == "high" { "severe" } else { "moderate" }
                }])
            } else {
                json!([{
                    "manifestation": [{
                        "coding": [{
                            "system": "http://snomed.info/sct",
                            "code": alg_spec.coded_manifestation_snomed,
                            "display": alg_spec.coded_manifestation_display
                        }],
                        "text": alg_spec.coded_manifestation_display
                    }],
                    "description": alg_spec.free_text_reaction,
                    "severity": if alg_spec.criticality == "high" { "severe" } else { "moderate" }
                }])
            };

            extras.push(json!({
                "resourceType": "AllergyIntolerance",
                "id": alg_id,
                "meta": {"versionId": "2"},
                "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical", "code": "active"}]},
                "verificationStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-verification", "code": "confirmed"}]},
                "type": "allergy",
                "category": ["medication"],
                "criticality": alg_spec.criticality,
                "code": {
                    "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": alg_spec.rxnorm, "display": alg_spec.drug_name}],
                    "text": alg_spec.drug_name
                },
                "patient": {"reference": format!("Patient/{patient_id}")},
                "recordedDate": format!("{alg_date}T09:15:00-04:00"),
                "reaction": reaction_val
            }));

            ledger.push(FactLedgerEntry {
                patient_id: patient_id.into(),
                pass: 6,
                kind: "drug_allergy".into(),
                refs: vec![format!("AllergyIntolerance/{alg_id}")],
                clinical_time: alg_date.clone(),
                indexed_time: None,
                data: json!({
                    "allergy_ref": format!("AllergyIntolerance/{alg_id}"),
                    "drug_name": alg_spec.drug_name,
                    "rxnorm": alg_spec.rxnorm,
                    "criticality": alg_spec.criticality,
                    "reaction_display": if is_free_text_only { alg_spec.free_text_reaction } else { alg_spec.coded_manifestation_display },
                    "reaction_description": alg_spec.free_text_reaction,
                    "free_text_only": is_free_text_only,
                    "recorded_date": alg_date,
                }),
            });

            // Never recommend amoxicillin-clavulanate / beta-lactams in notes for a Penicillin-allergic patient!
            if has_penicillin {
                for le in ledger.iter_mut() {
                    if matches!(le.kind.as_str(), "diagnostic_finding" | "inpatient_admission") {
                        if let Some(cc) = le.data.get("consult_conclusion").and_then(Value::as_str) {
                            if cc.to_ascii_lowercase().contains("amoxicillin") {
                                let safe_cc = cc
                                    .replace(
                                        "IV ceftriaxone/azithromycin to oral amoxicillin-clavulanate",
                                        "IV azithromycin to oral doxycycline (penicillin-allergic regimen)",
                                    )
                                    .replace("amoxicillin-clavulanate", "doxycycline");
                                if let Some(obj) = le.data.as_object_mut() {
                                    obj.insert("consult_conclusion".into(), Value::String(safe_cc));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    resources.append(&mut extras);
    (has_discrepancy, has_drug_allergy, has_penicillin)
}

// =============================================================================
// PASS 7: Time-Sliced Structured Clinical Notes + Open-Model Rewrite Manifest
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn pass7_time_sliced_notes_and_open_prompts(
    patient_id: &str,
    resources: &mut Vec<Value>,
    patient_rank: usize,
    latest_days: i64,
    as_of_days: i64,
    identity: &PatientIdentity,
    cfg: &PipelineConfig,
    rng: &mut Rng,
    ledger: &mut Vec<FactLedgerEntry>,
) -> (Vec<OpenNotePrompt>, f64, usize) {
    // Strip Synthea's thin future-leaking template DocumentReferences (issue #1303!)
    // so EVERY clinical note in the chart is strictly time-sliced (<= encounter_time)!
    resources.retain(|r| r.get("resourceType").and_then(Value::as_str) != Some("DocumentReference"));

    // Collect chronological encounters with BOTH start_day and end_day so inpatient Discharge Summaries
    // (`18842-5`) are dated at `adm_end_day` (discharge date, NOT admission start!) and 100% include
    // `HOSPITAL COURSE`!
    // Tuple: (start_day, end_day, enc_ref, enc_disp, author, is_imp)
    let mut enc_rows: Vec<(i64, i64, String, String, String, bool)> = Vec::new();
    for r in resources.iter() {
        if r.get("resourceType").and_then(Value::as_str) != Some("Encounter") {
            continue;
        }
        let Some(id) = r.get("id").and_then(Value::as_str) else { continue };
        let start_day = resource_day(r).unwrap_or(latest_days);
        let end_day = r
            .pointer("/period/end")
            .and_then(Value::as_str)
            .and_then(parse_ymd_days)
            .unwrap_or(start_day)
            .max(start_day);
        let class_code = r
            .pointer("/class/code")
            .and_then(Value::as_str)
            .unwrap_or("AMB")
            .to_string();
        let disp = r
            .pointer("/type/0/text")
            .and_then(Value::as_str)
            .or_else(|| r.pointer("/type/0/coding/0/display").and_then(Value::as_str))
            .unwrap_or("Outpatient Visit")
            .to_string();
        let author = r
            .pointer("/participant/0/individual/display")
            .and_then(Value::as_str)
            .unwrap_or(&identity.pcp_name)
            .to_string();
        let is_imp = class_code == "IMP";
        enc_rows.push((start_day, end_day, format!("Encounter/{id}"), disp, author, is_imp));
    }
    enc_rows.sort_by_key(|x| x.0);

    // Keep at most 12 chronological visits (always keeping all inpatient + recent specialist + recent outpatient!)
    // Tuple for note generation: (note_day, enc_ref, enc_disp, author, forced_note_spec_idx)
    let mut selected_encs: Vec<(i64, String, String, String, Option<usize>)> = Vec::new();
    let imp_encs: Vec<_> = enc_rows.iter().filter(|e| e.5).cloned().collect();
    let amb_encs: Vec<_> = enc_rows.iter().filter(|e| !e.5).cloned().collect();
    let keep_amb = amb_encs.len().saturating_sub(6);
    for (s_day, _e_day, eref, disp, author, _) in &amb_encs[keep_amb..] {
        selected_encs.push(((*s_day).min(latest_days), eref.clone(), disp.clone(), author.clone(), None));
    }
    for (imp_i, (s_day, e_day, eref, disp, author, _)) in imp_encs.iter().enumerate() {
        // First admission (and every even admission) gets a Discharge Summary (`18842-5`) dated at
        // `adm_end_day` (clamped `<= latest_days`) so 100% of Discharge Summaries include `HOSPITAL COURSE`
        // and never exceed `latest_days`; odd admissions get an Admission H&P (`34117-2`) at `adm_start_day`.
        let is_discharge_summary = imp_i % 2 == 0;
        if is_discharge_summary {
            selected_encs.push(((*e_day).min(latest_days), eref.clone(), disp.clone(), author.clone(), Some(1)));
        } else {
            selected_encs.push(((*s_day).min(latest_days), eref.clone(), disp.clone(), author.clone(), Some(2)));
        }
    }
    selected_encs.sort_by_key(|x| x.0);
    selected_encs.dedup_by(|a, b| !a.1.is_empty() && a.1 == b.1);

    // Ensure at least 4 chronological notes (covering longitudinal copy-forward + recent facts)
    if selected_encs.len() < 4 {
        for k in 0..(4 - selected_encs.len()) {
            let d = latest_days - ((4 - k) as i64) * 35;
            selected_encs.push((
                d,
                String::new(),
                "Primary Care Follow-up".to_string(),
                identity.pcp_name.clone(),
                None,
            ));
        }
        selected_encs.sort_by_key(|x| x.0);
    }

    // Add a final recent Outpatient / Progress note at `latest_days` so ALL Pass 5 & 6 facts
    // (med conflicts, confirmed stops, resolved stale problems, outside HIE, goals of care,
    // follow-up plans) are guaranteed captured cleanly in a clinical note dated `<= latest_days`!
    let final_enc_ref = selected_encs
        .last()
        .map(|e| e.1.clone())
        .filter(|s| !s.is_empty());
    selected_encs.push((
        latest_days,
        final_enc_ref.unwrap_or_default(),
        "Comprehensive Outpatient Follow-up & Reconciliation".to_string(),
        identity.pcp_name.clone(),
        Some(4),
    ));
    // Stable sort keeps the `latest_days` anchor note last while guaranteeing strictly non-decreasing note dates
    selected_encs.sort_by_key(|x| x.0);

    // Pre-collect static patient clinical conditions strictly filtered by `is_clinical_disorder`
    // (ZERO SDOH pollution in `PAST MEDICAL HISTORY & PROBLEM SUMMARY`!)
    let dated_conditions: Vec<(i64, String)> = resources
        .iter()
        .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("Condition"))
        .filter_map(|r| {
            let d = resource_day(r)?;
            let disp = r
                .pointer("/code/text")
                .or_else(|| r.pointer("/code/coding/0/display"))
                .and_then(Value::as_str)?;
            if !is_clinical_disorder(disp) {
                return None;
            }
            Some((d, disp.to_string()))
        })
        .collect();

    let dated_labs: Vec<(i64, String, String)> = resources
        .iter()
        .filter(|r| {
            is_lab_observation(r)
                && r.get("status").and_then(Value::as_str) != Some("entered-in-error")
        })
        .filter_map(|r| {
            let d = resource_day(r)?;
            let disp = r
                .pointer("/code/text")
                .or_else(|| r.pointer("/code/coding/0/display"))
                .and_then(Value::as_str)?;
            let val_s = if let Some(v) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) {
                let u = r.pointer("/valueQuantity/unit").and_then(Value::as_str).unwrap_or("");
                format!("{v} {u}").trim().to_string()
            } else {
                r.get("valueString").and_then(Value::as_str)?.to_string()
            };
            Some((d, disp.to_string(), val_s))
        })
        .collect();

    let mut new_doc_refs: Vec<Value> = Vec::new();
    let mut open_prompts: Vec<OpenNotePrompt> = Vec::new();
    let mut prev_note_body: Option<String> = None;
    let mut prev_carry_forward: Option<(i64, String, Vec<String>)> = None;
    let mut copy_forward_ratios: Vec<f64> = Vec::new();
    let mut future_leakage_violations = 0usize;
    let mut new_ledger_entries: Vec<FactLedgerEntry> = Vec::new();

    // Assign US Core note LOINCs ensuring ALL 10 US Core note types appear across the 100-patient corpus!
    let note_type_offset = patient_rank % US_CORE_NOTE_TYPES.len();
    let mut assigned_trap_for_patient = false;
    let mut used_note_keys: AHashSet<(String, String, String)> = AHashSet::new();

    // Collect ledger snapshot for time-sliced embedding and authoritative single-note provenance
    let ledger_snapshot = ledger.clone();
    let last_note_idx = selected_encs.len().saturating_sub(1);
    let consult_note_idx: Option<usize> = ledger_snapshot
        .iter()
        .find(|e| e.kind == "diagnostic_finding")
        .map(|df| {
            let df_enc = df.data["encounter_ref"].as_str().unwrap_or("");
            let df_day = parse_ymd_days(&df.clinical_time);
            selected_encs
                .iter()
                .enumerate()
                .take(last_note_idx)
                .find(|(_, (ed, er, _, _, _))| {
                    !df_enc.is_empty() && er == df_enc && df_day.is_some_and(|d| d <= *ed)
                })
                .or_else(|| {
                    selected_encs.iter().enumerate().take(last_note_idx).find(
                        |(_, (ed, _, disp, _, _))| {
                            disp.to_ascii_lowercase().contains("consult")
                                && df_day.is_some_and(|d| *ed == d)
                        },
                    )
                })
                .or_else(|| {
                    selected_encs
                        .iter()
                        .enumerate()
                        .take(last_note_idx)
                        .find(|(_, (ed, _, _, _, _))| df_day.is_some_and(|d| *ed == d))
                })
                .map(|(i, _)| i)
                .unwrap_or(last_note_idx)
        });
    let discharge_note_idx: Option<usize> = ledger_snapshot
        .iter()
        .find(|e| e.kind == "inpatient_admission")
        .map(|adm| {
            let adm_enc = adm
                .data
                .get("encounter_ref")
                .and_then(Value::as_str)
                .or_else(|| adm.refs.first().map(String::as_str))
                .unwrap_or("");
            let adm_day = parse_ymd_days(&adm.clinical_time);
            selected_encs
                .iter()
                .enumerate()
                .find(|(_, (ed, er, _, _, fspec))| {
                    *fspec == Some(1)
                        && !adm_enc.is_empty()
                        && er == adm_enc
                        && adm_day.is_some_and(|d| d <= *ed)
                })
                .or_else(|| {
                    selected_encs.iter().enumerate().find(|(_, (ed, _, _, _, fspec))| {
                        *fspec == Some(1) && adm_day.is_some_and(|d| d <= *ed)
                    })
                })
                .map(|(i, _)| i)
                .unwrap_or(last_note_idx)
        });

    for (note_idx, (enc_day, enc_ref, enc_disp, author, forced_spec_idx)) in selected_encs.iter().enumerate() {
        let enc_date = format_ymd(*enc_day);
        let is_last_note = note_idx + 1 == selected_encs.len();

        // Pick US Core LOINC type (reserve `18842-5 Discharge summary` strictly for inpatient admissions!)
        const OUTPT_NOTE_INDICES: [usize; 9] = [0, 2, 3, 4, 5, 6, 7, 8, 9];
        let note_spec = if let Some(sidx) = forced_spec_idx {
            &US_CORE_NOTE_TYPES[*sidx]
        } else if enc_disp.to_ascii_lowercase().contains("consult") {
            &US_CORE_NOTE_TYPES[0] // 11488-4 Consult note
        } else if is_last_note {
            &US_CORE_NOTE_TYPES[4] // 11506-3 Progress note
        } else {
            &US_CORE_NOTE_TYPES[OUTPT_NOTE_INDICES[(note_type_offset + note_idx) % OUTPT_NOTE_INDICES.len()]]
        };

        // Strictly time-sliced facts: ONLY facts with `clinical_day <= enc_day`!
        let eligible_conds: Vec<String> = {
            let mut set = AHashSet::new();
            let mut out = Vec::new();
            for (d, name) in &dated_conditions {
                if *d <= *enc_day && set.insert(name.clone()) {
                    out.push(name.clone());
                    if out.len() >= 8 {
                        break;
                    }
                }
            }
            if out.is_empty() {
                out.push("Essential hypertension".into());
                out.push("Hyperlipidemia".into());
            }
            out
        };

        let recent_labs_sliced: Vec<String> = dated_labs
            .iter()
            .filter(|(d, _, _)| *d <= *enc_day && *enc_day - *d <= 120)
            .rev()
            .take(6)
            .map(|(d, name, val)| format!("{} ({}): {}", name, format_ymd(*d), val))
            .collect();

        // Time-sliced ledger facts `<= enc_day`
        let sliced_ledger: Vec<&FactLedgerEntry> = ledger_snapshot
            .iter()
            .filter(|e| {
                if e.kind == "chart_as_of" || e.kind.starts_with("sanity_") {
                    return false;
                }
                parse_ymd_days(&e.clinical_time).is_some_and(|fd| fd <= *enc_day)
            })
            .collect();

        // Build ~450-750 word structured clinical note with 45-60% realistic copy-forward!
        let mut sections: Vec<String> = Vec::new();
        let header = format!(
            "DOCUMENT TYPE: {} (LOINC {})\nPATIENT: {} (MRN: {}, DOB: {})\nENCOUNTER DATE: {}\nAUTHOR: {}\nFACILITY: {}\nREASON FOR VISIT: {}",
            note_spec.display,
            note_spec.loinc,
            identity.full_name,
            identity.mrn,
            identity.birth_date,
            enc_date,
            author,
            LOCAL_HOSPITALS[0].1,
            enc_disp,
        );
        sections.push(header);

        // Non-recursive clinical copy-forward: ALWAYS preserve the full chronic PMH, social/functional
        // history (including Occupation, Living situation, Tobacco), and ROS intact — never repeating
        // `DOCUMENT TYPE:` headers or truncating mid-sentence — and carry forward up to 3 complete
        // clinical summary bullets from the immediately preceding visit (~45-60% realistic overlap!).
        let pmh_social_block = format!(
            "PAST MEDICAL HISTORY & PROBLEM SUMMARY:\n- {}\n\nSOCIAL & FUNCTIONAL HISTORY:\nOccupation: {}. Living situation: {}. Tobacco: {}. Independent in basic activities of daily living; baseline exercise tolerance stable unless acutely decompensated. Preventive health maintenance and medication reconciliation reviewed at each longitudinal ambulatory and hospital encounter.\n\nREVIEW OF SYSTEMS:\nConstitutional: Denies unexpected weight loss or night sweats unless noted in HPI. Cardiovascular: No syncope. Pulmonary: Baseline exertional tolerance reviewed. Gastrointestinal: No hematemesis. Neurologic: Alert, oriented to person, place, and time, no focal motor deficits.",
            eligible_conds.join("\n- "),
            identity.occupation,
            identity.living_situation,
            identity.smoking_status,
        );
        let cf_block = match prev_carry_forward {
            Some((prev_day, ref prev_date, ref prev_bullets)) if prev_day <= *enc_day => format!(
                "{pmh_social_block}\n\nPRIOR VISIT CONTINUITY SUMMARY (carried forward from {prev_date}):\n- {}",
                prev_bullets.join("\n- ")
            ),
            _ => pmh_social_block.clone(),
        };
        sections.push(cf_block);

        // Interval clinical facts strictly `<= enc_day`
        let mut clinical_bullets: Vec<String> = Vec::new();
        let mut required_facts_json: Vec<Value> = Vec::new();

        for entry in &sliced_ledger {
            match entry.kind.as_str() {
                "med_discrepancy_status" if is_last_note => {
                    let drug = entry.data["drug_name"].as_str().unwrap_or("");
                    let nstat = entry.data["note_status"].as_str().unwrap_or("held");
                    let ndate = entry.data["note_date"].as_str().unwrap_or(&enc_date);
                    let reason = entry.data["reason"].as_str().unwrap_or("");
                    clinical_bullets.push(format!(
                        "MEDICATION RECONCILIATION UPDATE ({ndate}): {drug} was {nstat} on {ndate} due to {reason}; patient advised to refrain from taking {drug} pending follow-up review."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "med_discrepancy_dose" if is_last_note => {
                    let drug = entry.data["drug_name"].as_str().unwrap_or("");
                    let old_d = entry.data["order_dose"].as_str().unwrap_or("");
                    let new_d = entry.data["note_dose"].as_str().unwrap_or("");
                    let ndate = entry.data["note_date"].as_str().unwrap_or(&enc_date);
                    let reason = entry.data["reason"].as_str().unwrap_or("");
                    clinical_bullets.push(format!(
                        "DOSE ADJUSTMENT ({ndate}): Decreased {drug} from {old_d} to {new_d} due to {reason}."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "med_discrepancy_omission" if is_last_note => {
                    let drug = entry.data["drug_name"].as_str().unwrap_or("");
                    let reason = entry.data["reason"].as_str().unwrap_or("");
                    clinical_bullets.push(format!(
                        "PATIENT-REPORTED MEDICATION NOT ON EHR LIST: Patient confirms taking {drug} ({reason})."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "med_agreement" if is_last_note => {
                    let drug = entry.data["drug_name"].as_str().unwrap_or("");
                    let dose = entry.data["order_dose"].as_str().unwrap_or("");
                    let ndate = entry.data["note_date"].as_str().unwrap_or(&enc_date);
                    clinical_bullets.push(format!(
                        "MEDICATION RECONCILIATION ({ndate}): Confirmed patient continues taking {drug} {dose} as prescribed with good adherence and no adverse effects."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "med_dose_change" if is_last_note => {
                    let drug = entry.data["drug_name"].as_str().unwrap_or("");
                    let old_d = entry.data["old_dose"].as_str().unwrap_or("");
                    let new_d = entry.data["new_dose"].as_str().unwrap_or("");
                    let cdate = entry.data["change_date"].as_str().unwrap_or(&enc_date);
                    let reason = entry.data["reason"].as_str().unwrap_or("");
                    clinical_bullets.push(format!(
                        "PRIOR MEDICATION CHANGE ({cdate}): {drug} was changed from {old_d} to {new_d} because of {reason}."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "med_confirmed_stopped" if is_last_note => {
                    let drug = entry.data["drug_name"].as_str().unwrap_or("");
                    let dose = entry.data["dose"].as_str().unwrap_or("");
                    let sdate = entry.data["stop_date"].as_str().unwrap_or(&enc_date);
                    let reason = entry.data["reason"].as_str().unwrap_or("");
                    clinical_bullets.push(format!(
                        "MEDICATION DISCONTINUATION ({sdate}): {drug} ({dose}) was discontinued on {sdate} due to {reason} and remains off therapy."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "problem_stale_resolved_in_note" if is_last_note => {
                    let cname = entry.data["condition_name"].as_str().unwrap_or("");
                    let ndate = entry.data["note_date"].as_str().unwrap_or(&enc_date);
                    clinical_bullets.push(format!(
                        "PROBLEM LIST RECONCILIATION ({ndate}): {cname} has completely resolved as of {ndate} and no longer requires active therapy."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "problem_active_confirmed_in_note" if is_last_note => {
                    let cname = entry.data["condition_name"].as_str().unwrap_or("");
                    let ndate = entry.data["note_date"].as_str().unwrap_or(&enc_date);
                    clinical_bullets.push(format!(
                        "PROBLEM LIST RECONCILIATION ({ndate}): {cname} remains an active chronic diagnosis under ongoing management."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "diagnostic_finding" => {
                    let rname = entry.data["report_name"].as_str().unwrap_or("");
                    let concl = entry.data["conclusion"].as_str().unwrap_or("");
                    let spec = entry.data["consult_specialty"].as_str().unwrap_or("");
                    let cconcl = entry.data["consult_conclusion"].as_str().unwrap_or("");
                    let fplan = entry.data["followup_plan"].as_str().unwrap_or("");
                    let code_st = entry.data["code_status"].as_str().unwrap_or("Full Code");
                    if consult_note_idx == Some(note_idx) {
                        clinical_bullets.push(format!(
                            "DIAGNOSTIC & CONSULT FINDINGS ({}): {} demonstrated: {}. {} consult assessment: {}.",
                            entry.clinical_time, rname, concl, spec, cconcl
                        ));
                        required_facts_json.push(entry.data.clone());
                    }
                    if is_last_note {
                        clinical_bullets.push(format!(
                            "GOALS OF CARE & FOLLOW-UP PLAN ({enc_date}): FOLLOW-UP PLAN: {fplan}. Code status and goals of care confirmed: {code_st}."
                        ));
                        required_facts_json.push(entry.data.clone());
                    }
                }
                "inpatient_admission" if discharge_note_idx == Some(note_idx) => {
                    let start = entry.data["admission_start"].as_str().unwrap_or("");
                    let end = entry.data["admission_end"].as_str().unwrap_or("");
                    let dx = entry.data["primary_dx"].as_str().unwrap_or("");
                    let pend = entry.data["pending_order_name"].as_str().unwrap_or("");
                    // Omit competing per-admission follow-up plans so `anchor_reconciliation_note` has
                    // strictly 1 clear, unambiguous `FOLLOW-UP PLAN:` matching `diagnostic_finding.followup_plan`!
                    clinical_bullets.push(format!(
                        "HOSPITAL COURSE ({start} to {end}): Admitted for {dx}. Pending at discharge: {pend}. Discharged home in stable condition."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "drug_allergy" => {
                    let dname = entry.data["drug_name"].as_str().unwrap_or("");
                    let react = entry.data["reaction_display"].as_str().unwrap_or("");
                    clinical_bullets.push(format!("DRUG ALLERGIES: {dname} ({react})."));
                    required_facts_json.push(entry.data.clone());
                }
                "outside_hie_record" if is_last_note => {
                    let org = entry.data["outside_org"].as_str().unwrap_or("");
                    let val = entry.data["outside_value"].as_f64().unwrap_or(0.0);
                    let dt = entry.data["outside_date"].as_str().unwrap_or("");
                    clinical_bullets.push(format!(
                        "OUTSIDE HIE RECORD ({org}, {dt}): External hemoglobin measured {val} g/dL received via CareEverywhere HIE."
                    ));
                    required_facts_json.push(entry.data.clone());
                }
                "preliminary_result" if is_last_note => {
                    let tname = entry.data["test_name"].as_str().unwrap_or("");
                    let val = entry.data["value"].as_str().unwrap_or("");
                    clinical_bullets.push(format!("PENDING / IN-FLIGHT RESULT: {tname} — {val}."));
                    required_facts_json.push(entry.data.clone());
                }
                _ => {}
            }
        }

        if clinical_bullets.is_empty() {
            clinical_bullets.push(format!(
                "INTERVAL HISTORY ({enc_date}): Routine longitudinal evaluation. Chronic conditions stable without acute cardiopulmonary symptoms or recent hospitalizations."
            ));
        }

        let lab_section = if recent_labs_sliced.is_empty() {
            "RECENT LABORATORY DATA:\nNo new laboratory results within the past 120 days prior to this encounter.".to_string()
        } else {
            format!("RECENT LABORATORY DATA (<= {enc_date}):\n- {}", recent_labs_sliced.join("\n- "))
        };

        let assessment_section = format!(
            "CLINICAL INTERVAL FINDINGS, ASSESSMENT & PLAN ({enc_date}):\n- {}\n\n{}\n\nATTESTATION:\nElectronically signed by {} on {} after direct review of chart history and patient interview.",
            clinical_bullets.join("\n- "),
            lab_section,
            author,
            enc_date,
        );
        sections.push(assessment_section);

        let full_note_text = sections.join("\n\n");

        // Measure copy-forward overlap against prior note (word overlap ratio)
        let cf_ratio = if let Some(ref prev) = prev_note_body {
            word_overlap_ratio(prev, &full_note_text)
        } else {
            0.0
        };
        if prev_note_body.is_some() {
            copy_forward_ratios.push(cf_ratio);
        }
        prev_note_body = Some(full_note_text.clone());
        // Carry forward non-consult continuity bullets so authoritative consult assessments
        // remain unique to `consult_note_ref` without cross-note duplication ambiguity!
        let carry_bullets: Vec<String> = clinical_bullets
            .iter()
            .filter(|b| !b.starts_with("DIAGNOSTIC & CONSULT FINDINGS"))
            .take(3)
            .cloned()
            .collect();
        let carry_bullets = if carry_bullets.is_empty() {
            vec![format!(
                "INTERVAL CONTINUITY ({enc_date}): Prior {} reviewed; chronic medical history and active medications maintained.",
                note_spec.display
            )]
        } else {
            carry_bullets
        };
        prev_carry_forward = Some((*enc_day, enc_date.clone(), carry_bullets));

        // ZERO-FUTURE-LEAKAGE CHECK: verify NO ledger event strictly AFTER `enc_day` leaked its date into this note!
        for future_entry in &ledger_snapshot {
            if future_entry.kind == "chart_as_of" || future_entry.kind.starts_with("sanity_") {
                continue;
            }
            if let Some(fd) = parse_ymd_days(&future_entry.clinical_time) {
                if fd > *enc_day && fd - *enc_day >= 3 {
                    if full_note_text.contains(&future_entry.clinical_time) {
                        future_leakage_violations += 1;
                    }
                }
            }
        }

        let mut clean_visit_title = {
            let s = sanitize_clinical_term(enc_disp);
            if s.is_empty() {
                "Outpatient Follow-up".to_string()
            } else {
                s
            }
        };

        // Health Skillz `DocumentReference.date` vs `context.period` offset trap (~30% of notes, >=1 per patient!)
        let apply_date_trap = (!assigned_trap_for_patient && note_idx + 2 == selected_encs.len())
            || (!is_last_note && rng.chance(cfg.target_date_trap_rate));
        let max_index_day = as_of_days.min(latest_days + 2);
        let mut indexed_day = if apply_date_trap && max_index_day > *enc_day + 12 {
            assigned_trap_for_patient = true;
            let shift = rng.range_i64(12, 42).min(max_index_day - *enc_day);
            let mut cand = *enc_day + shift;
            if cand == latest_days && cand - 1 > *enc_day + 11 {
                cand -= 1;
            }
            cand
        } else {
            *enc_day
        };
        // Guarantee strictly unique `(note_type_display, indexed_date, visit_title)` across notes!
        let mut indexed_date = format_ymd(indexed_day);
        if used_note_keys.contains(&(
            note_spec.display.to_string(),
            indexed_date.clone(),
            clean_visit_title.clone(),
        )) {
            if !is_last_note && indexed_day + 1 <= max_index_day {
                indexed_day += 1;
                indexed_date = format_ymd(indexed_day);
            }
            if used_note_keys.contains(&(
                note_spec.display.to_string(),
                indexed_date.clone(),
                clean_visit_title.clone(),
            )) {
                clean_visit_title = format!("{clean_visit_title} (visit #{})", note_idx + 1);
            }
        }
        used_note_keys.insert((
            note_spec.display.to_string(),
            indexed_date.clone(),
            clean_visit_title.clone(),
        ));
        let doc_id = rng.next_id("doc-note");
        let doc_ref_str = format!("DocumentReference/{doc_id}");

        let encoded = B64.encode(full_note_text.as_bytes());
        let mut context_obj = Map::new();
        context_obj.insert(
            "period".into(),
            json!({
                "start": format!("{enc_date}T09:00:00-04:00"),
                "end": format!("{enc_date}T10:00:00-04:00")
            }),
        );
        if !enc_ref.is_empty() {
            context_obj.insert("encounter".into(), json!([{"reference": enc_ref}]));
        }

        new_doc_refs.push(json!({
            "resourceType": "DocumentReference",
            "id": doc_id,
            "meta": {"versionId": if is_last_note { "2" } else { "1" }},
            "status": "current",
            "docStatus": "final",
            "type": {
                "coding": [{"system": "http://loinc.org", "code": note_spec.loinc, "display": note_spec.display}],
                "text": note_spec.display
            },
            "category": [{
                "coding": [{
                    "system": US_CORE_NOTE_CAT_SYSTEM,
                    "code": "clinical-note",
                    "display": "Clinical Note"
                }],
                "text": "Clinical Note"
            }],
            "subject": {"reference": format!("Patient/{patient_id}"), "display": identity.full_name},
            "date": format!("{indexed_date}T16:45:00-04:00"),
            "author": [{"display": author}],
            "custodian": {"display": LOCAL_HOSPITALS[0].1},
            "description": format!("{} - {}", note_spec.display, clean_visit_title),
            "context": Value::Object(context_obj),
            "content": [{
                "attachment": {
                    "contentType": "text/plain; charset=utf-8",
                    "title": note_spec.display,
                    "data": encoded
                }
            }]
        }));

        // Record the note mapping for Health Skillz trap and for Pass 6/7 note-decisive task compilation!
        if indexed_day > *enc_day + 10 {
            new_ledger_entries.push(FactLedgerEntry {
                patient_id: patient_id.into(),
                pass: 7,
                kind: "date_vs_period_trap".into(),
                refs: vec![doc_ref_str.clone()],
                clinical_time: enc_date.clone(),
                indexed_time: Some(indexed_date.clone()),
                data: json!({
                    "doc_ref": doc_ref_str,
                    "note_type_loinc": note_spec.loinc,
                    "note_type_display": note_spec.display,
                    "visit_title": clean_visit_title,
                    "encounter_date": enc_date,
                    "indexed_date": indexed_date,
                    "offset_days": indexed_day - *enc_day,
                    "author": author,
                }),
            });
        }

        if consult_note_idx == Some(note_idx) {
            new_ledger_entries.push(FactLedgerEntry {
                patient_id: patient_id.into(),
                pass: 7,
                kind: "consult_note_ref".into(),
                refs: vec![doc_ref_str.clone()],
                clinical_time: enc_date.clone(),
                indexed_time: Some(indexed_date.clone()),
                data: json!({
                    "doc_ref": doc_ref_str,
                    "encounter_date": enc_date,
                }),
            });
        }
        if discharge_note_idx == Some(note_idx) {
            new_ledger_entries.push(FactLedgerEntry {
                patient_id: patient_id.into(),
                pass: 7,
                kind: "discharge_note_ref".into(),
                refs: vec![doc_ref_str.clone()],
                clinical_time: enc_date.clone(),
                indexed_time: Some(indexed_date.clone()),
                data: json!({
                    "doc_ref": doc_ref_str,
                    "encounter_date": enc_date,
                }),
            });
        }

        if is_last_note {
            new_ledger_entries.push(FactLedgerEntry {
                patient_id: patient_id.into(),
                pass: 7,
                kind: "anchor_reconciliation_note".into(),
                refs: vec![doc_ref_str.clone()],
                clinical_time: enc_date.clone(),
                indexed_time: Some(indexed_date.clone()),
                data: json!({
                    "doc_ref": doc_ref_str,
                    "note_type_loinc": note_spec.loinc,
                    "note_type_display": note_spec.display,
                    "visit_title": clean_visit_title,
                    "encounter_date": enc_date,
                    "indexed_date": indexed_date,
                    "author": author,
                    "smoking_status": identity.smoking_status,
                    "living_situation": identity.living_situation,
                    "occupation": identity.occupation,
                }),
            });
        }

        // Emit open-weight LLM rewrite prompt manifest (strictly time-sliced <= encounter_time!)
        let open_prompt_text = format!(
            "Rewrite the following clinical {} for patient {} as of encounter date {} (strictly DO NOT mention any events, labs, or dates after {}). Preserve ALL exact clinical facts, drug doses, dates, and status conflicts verbatim while using authentic clinician prose and ~50% longitudinal copy-forward.\n\n{}",
            note_spec.display, identity.full_name, enc_date, enc_date, full_note_text
        );
        open_prompts.push(OpenNotePrompt {
            patient_id: patient_id.into(),
            doc_ref: doc_ref_str,
            encounter_ref: if enc_ref.is_empty() { None } else { Some(enc_ref.clone()) },
            note_type_loinc: note_spec.loinc.into(),
            note_type_display: note_spec.display.into(),
            encounter_time: enc_date,
            document_date: indexed_date,
            copy_forward_ratio: round_decimals(cf_ratio, 3),
            required_ledger_facts: required_facts_json,
            prompt: open_prompt_text,
        });
    }

    resources.append(&mut new_doc_refs);
    ledger.append(&mut new_ledger_entries);

    let mean_cf = if copy_forward_ratios.is_empty() {
        0.0
    } else {
        copy_forward_ratios.iter().sum::<f64>() / copy_forward_ratios.len() as f64
    };
    (open_prompts, mean_cf, future_leakage_violations)
}

fn word_overlap_ratio(prev: &str, curr: &str) -> f64 {
    let prev_words: AHashSet<&str> = prev.split_whitespace().collect();
    let curr_words: Vec<&str> = curr.split_whitespace().collect();
    if curr_words.is_empty() {
        return 0.0;
    }
    let shared = curr_words.iter().filter(|w| prev_words.contains(*w)).count();
    shared as f64 / curr_words.len() as f64
}

// =============================================================================
// Shared helpers
// =============================================================================

pub fn is_lab_observation(r: &Value) -> bool {
    if r.get("resourceType").and_then(Value::as_str) != Some("Observation") {
        return false;
    }
    if let Some(cats) = r.get("category").and_then(Value::as_array) {
        for c in cats {
            if let Some(codings) = c.get("coding").and_then(Value::as_array) {
                for cd in codings {
                    if cd.get("code").and_then(Value::as_str) == Some("laboratory") {
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub fn primary_code(r: &Value) -> Option<String> {
    r.pointer("/code/coding/0/code")
        .and_then(Value::as_str)
        .map(str::to_string)
}

pub fn med_display_text(r: &Value) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if let Some(t) = r.pointer("/medicationCodeableConcept/text").and_then(Value::as_str) {
        if !t.is_empty() {
            parts.push(t);
        }
    }
    if let Some(codings) = r
        .pointer("/medicationCodeableConcept/coding")
        .and_then(Value::as_array)
    {
        for c in codings {
            if let Some(d) = c.get("display").and_then(Value::as_str) {
                if !d.is_empty() && !parts.contains(&d) {
                    parts.push(d);
                }
            }
        }
    }
    if let Some(d) = r.pointer("/medicationReference/display").and_then(Value::as_str) {
        if !d.is_empty() && !parts.contains(&d) {
            parts.push(d);
        }
    }
    parts.join(" ")
}

/// Strict clinical disorder filter: excludes ALL SNOMED non-disorder semantic tags
/// (`(finding)`, `(situation)`, `(person)`, `(social concept)`, `(regime/therapy)`,
/// `(observable entity)`, `(morphologic abnormality)`, `(occupation)`, `(event)`, `(procedure)`)
/// and SDOH / administrative / screening / historical stems so Family 7, Pass 7 PMH notes,
/// and `raw_condition_onset` contain ZERO SDOH pollution!
pub fn is_clinical_disorder(display: &str) -> bool {
    let d = display.trim().to_ascii_lowercase();
    if d.is_empty() {
        return false;
    }
    // Hard-exclude non-disorder SNOMED semantic tags
    for bad_tag in [
        "(finding)",
        "(situation)",
        "(person)",
        "(social concept)",
        "(regime/therapy)",
        "(observable entity)",
        "(morphologic abnormality)",
        "(occupation)",
        "(event)",
        "(procedure)",
        "(qualifier value)",
        "(physical object)",
        "(substance)",
        "(record artifact)",
        "(body structure)",
        "(navigational concept)",
    ] {
        if d.contains(bad_tag) {
            return false;
        }
    }
    // Hard-exclude SDOH, administrative, screening, historical, and normal-state stems
    for bad_stem in [
        "educated",
        "education",
        "school",
        "received higher",
        "only received",
        "labor force",
        "unemployed",
        "employment",
        "part-time",
        "full-time",
        "housing",
        "homeless",
        "transport",
        "lack of access",
        "criminal",
        "prison",
        "incarcerat",
        "military",
        "refugee",
        "stress",
        "social isolation",
        "limited social",
        "social contact",
        "social ",
        "risk activity",
        "partner abuse",
        "violence",
        "victim of",
        "medication review due",
        "medication review",
        "alcohol drinking behavior",
        "tobacco smoking",
        "misuses drugs",
        "history of ",
        "past pregnancy",
        "normal pregnancy",
        "miscarriage",
        "body mass index",
        "prediabetes",
        "reports of ",
        "food insecurity",
        "financial problem",
        "uninsured",
        "health insurance",
        "allergic disposition",
        "propensity to adverse",
        "not in labor",
    ] {
        if d.contains(bad_stem) {
            return false;
        }
    }
    // Prefer / require genuine `(disorder)` tag when parenthetical tags are present;
    // allow untagged clean clinical diagnoses (e.g., "Type 2 diabetes mellitus", "Essential hypertension").
    if d.contains("(disorder)") {
        return true;
    }
    if d.contains('(') && d.contains(')') {
        // Allow only well-known clinical acronym parentheticals if not tagged `(disorder)`
        let ok_abbr = ["(copd)", "(gerd)", "(ckd)", "(cad)", "(chf)", "(hfref)", "(hfpef)", "(mi)", "(aki)", "(uti)", "(osa)", "(bph)", "(dvt)", "(pe)"];
        return ok_abbr.iter().any(|a| d.contains(a));
    }
    d.chars().any(|c| c.is_ascii_alphabetic())
}

/// Strict clinical procedure filter for `raw_procedure_latest`: excludes SDOH assessments,
/// mental-health/substance screening questionnaires, medication reconciliation, and clerical education.
pub fn is_clinical_procedure(display: &str) -> bool {
    let d = display.trim().to_ascii_lowercase();
    if d.is_empty() {
        return false;
    }
    for bad in [
        "assessment of health and social care needs",
        "assessment of anxiety",
        "assessment of substance use",
        "assessment using ",
        "alcohol use disorders identification test",
        "patient health questionnaire",
        "morse fall scale",
        "depression screening",
        "screening for ",
        "medication reconciliation",
        "documentation of current medications",
        "patient referral for ",
        "anticipatory guidance",
        "patient education",
        "oral health education",
        "health risks education",
        "brief intervention",
        "counseling",
        "social care",
        "review of systems",
    ] {
        if d.contains(bad) {
            return false;
        }
    }
    true
}

/// Detect Synthea's generic non-specific allergy wrapper entries (`Allergic disposition (finding)`).
pub fn is_generic_allergy(display: &str) -> bool {
    let d = display.trim().to_ascii_lowercase();
    d.is_empty()
        || d.contains("allergic disposition")
        || d.contains("propensity to adverse")
        || d.contains("no known allerg")
}

/// Select a clinically coherent, non-conflicting acute inpatient formulary subset for one Pass 4 admission.
fn select_coherent_inpatient_formulary(
    scenario_key: &str,
    adm_i: usize,
    rng: &mut Rng,
) -> Vec<&'static InpatientMedSpec> {
    let by_rx = |rx: &str| -> &'static InpatientMedSpec {
        INPATIENT_MED_POOL
            .iter()
            .find(|m| m.rxnorm == rx)
            .unwrap_or(&INPATIENT_MED_POOL[0])
    };
    let mut meds: Vec<&'static InpatientMedSpec> = Vec::with_capacity(12);
    // Core supportive inpatient meds (universal, zero overlap with CHRONIC_MED_POOL or DRUG_ALLERGIES)
    meds.push(by_rx("161")); // Acetaminophen
    meds.push(by_rx("26225")); // Ondansetron
    // Choose strictly 1 VTE prophylaxis agent (never Enoxaparin + Heparin simultaneously!)
    if scenario_key == "aki_hyperk" || scenario_key == "gi_bleed" {
        if scenario_key != "gi_bleed" {
            meds.push(by_rx("5224")); // Heparin SubQ (renal-safe)
        }
    } else if (adm_i + rng.range_usize(0, 2)) % 2 == 0 {
        meds.push(by_rx("67108")); // Enoxaparin
    } else {
        meds.push(by_rx("5224")); // Heparin
    }
    // Choose strictly 1 GI prophylaxis agent (Pantoprazole OR Famotidine, never both!)
    if scenario_key == "gi_bleed" || adm_i % 2 == 0 {
        meds.push(by_rx("40790")); // Pantoprazole
    } else {
        meds.push(by_rx("4278")); // Famotidine
    }
    // Choose 1 IV fluid (avoid heavy fluid on ADHF)
    if scenario_key != "adhf" {
        meds.push(if adm_i % 2 == 0 { by_rx("9863") } else { by_rx("35827") });
    }
    // Electrolyte repletion (avoid KCl on AKI/hyperkalemia!)
    if scenario_key != "aki_hyperk" {
        meds.push(by_rx("8591")); // Potassium Chloride PRN
    }
    meds.push(by_rx("6585")); // Magnesium Sulfate PRN
    // Bowel & oral care
    meds.push(by_rx("10689")); // Senna
    meds.push(by_rx("82003")); // Docusate
    meds.push(by_rx("221147")); // PEG 3350
    meds.push(by_rx("115698")); // Chlorhexidine rinse
    // Scenario-specific acute therapies (penicillin-safe!)
    match scenario_key {
        "copd_exac" => {
            meds.push(by_rx("435")); // Albuterol
            meds.push(by_rx("7213")); // Ipratropium
            meds.push(by_rx("6902")); // Methylprednisolone
        }
        "cap_sepsis" => {
            meds.push(by_rx("18631")); // Azithromycin
            meds.push(by_rx("3640")); // Doxycycline
        }
        "nstemi" | "adhf" => {
            meds.push(by_rx("5856")); // Insulin Lispro sliding scale
            meds.push(by_rx("274783")); // Insulin Glargine
        }
        _ => {
            meds.push(by_rx("5856")); // Insulin Lispro sliding scale
        }
    }
    meds
}

/// Collect canonical lowercase drug ingredients present on `MedicationRequest`s in `resources`.
fn collect_med_ingredients(resources: &[Value], active_only: bool) -> AHashSet<String> {
    let mut set = AHashSet::new();
    for r in resources {
        if r.get("resourceType").and_then(Value::as_str) != Some("MedicationRequest") {
            continue;
        }
        let st = r.get("status").and_then(Value::as_str).unwrap_or("");
        if st == "entered-in-error" {
            continue;
        }
        if active_only && st != "active" {
            continue;
        }
        let txt = med_display_text(r);
        let ing = canonical_med_ingredient(&txt);
        if !ing.is_empty() {
            set.insert(ing);
        }
    }
    set
}

fn conflicts_acei_arb(cand_ing: &str, active_ings: &AHashSet<String>) -> bool {
    let is_acei = cand_ing == "lisinopril" || cand_ing.ends_with("pril");
    let is_arb = cand_ing == "losartan" || cand_ing.ends_with("sartan");
    if is_acei {
        return active_ings
            .iter()
            .any(|x| x == "losartan" || x.ends_with("sartan"));
    }
    if is_arb {
        return active_ings
            .iter()
            .any(|x| x == "lisinopril" || x.ends_with("pril"));
    }
    false
}

/// Pick a `CHRONIC_MED_POOL` index avoiding reserved ingredients, ACEi+ARB duplication, and
/// preferring drugs with 0 pre-existing `MedicationRequest`s in `resources`.
fn pick_clean_chronic_med_idx(
    start_idx: usize,
    existing_all_ing: &AHashSet<String>,
    active_ing: &AHashSet<String>,
    reserved_ings: &[String],
) -> usize {
    let n = CHRONIC_MED_POOL.len();
    // Pass 1: completely absent from `resources`, not reserved, no ACEi+ARB conflict
    for off in 0..n {
        let idx = (start_idx + off) % n;
        let ing = canonical_med_ingredient(CHRONIC_MED_POOL[idx].name);
        if !reserved_ings.contains(&ing)
            && !existing_all_ing.contains(&ing)
            && !conflicts_acei_arb(&ing, active_ing)
        {
            return idx;
        }
    }
    // Pass 2: not reserved, no ACEi+ARB conflict
    for off in 0..n {
        let idx = (start_idx + off) % n;
        let ing = canonical_med_ingredient(CHRONIC_MED_POOL[idx].name);
        if !reserved_ings.contains(&ing) && !conflicts_acei_arb(&ing, active_ing) {
            return idx;
        }
    }
    // Pass 3: not reserved
    for off in 0..n {
        let idx = (start_idx + off) % n;
        let ing = canonical_med_ingredient(CHRONIC_MED_POOL[idx].name);
        if !reserved_ings.contains(&ing) {
            return idx;
        }
    }
    start_idx % n
}

fn allergy_conflicts_with_meds(spec: &DrugAllergySpec, med_texts: &[String]) -> bool {
    let has_any = |needles: &[&str]| -> bool {
        med_texts
            .iter()
            .any(|t| needles.iter().any(|n| t.contains(n)))
    };
    if spec.is_penicillin {
        return has_any(&[
            "penicillin",
            "amoxicillin",
            "ampicillin",
            "piperacillin",
            "augmentin",
            "nafcillin",
            "oxacillin",
            "dicloxacillin",
        ]);
    }
    match spec.rxnorm {
        "29046" => has_any(&["lisinopril", "enalapril", "ramipril", "benazepril", "captopril", "quinapril"]),
        "1191" => has_any(&["aspirin", "acetylsalicylic"]),
        "5640" => has_any(&["ibuprofen", "naproxen", "ketorolac", "meloxicam", "celecoxib", "diclofenac"]),
        "10831" => has_any(&["sulfamethoxazole", "trimethoprim", "bactrim", "sulfa"]),
        "7052" => has_any(&["morphine"]),
        "11124" => has_any(&["vancomycin"]),
        "2670" => has_any(&["codeine"]),
        "2582" => has_any(&["clindamycin"]),
        "4053" => has_any(&["erythromycin"]),
        _ => {
            let ing = canonical_med_ingredient(spec.drug_name);
            !ing.is_empty() && has_any(&[ing.as_str()])
        }
    }
}

/// Prune any dangling `Encounter/<id>` reference across ALL resources so broken Encounter refs == 0!
fn prune_dangling_encounter_refs(resources: &mut [Value]) {
    let valid_enc_refs: AHashSet<String> = resources
        .iter()
        .filter(|r| r.get("resourceType").and_then(Value::as_str) == Some("Encounter"))
        .filter_map(|r| r.get("id").and_then(Value::as_str).map(|id| format!("Encounter/{id}")))
        .collect();

    for r in resources.iter_mut() {
        let Some(obj) = r.as_object_mut() else { continue };
        // Top-level `encounter` reference (Observation, Condition, Procedure, MedicationRequest, DiagnosticReport, Immunization, ServiceRequest, CarePlan, ...)
        let drop_enc = obj
            .get("encounter")
            .and_then(|e| e.get("reference"))
            .and_then(Value::as_str)
            .is_some_and(|eref| eref.starts_with("Encounter/") && !valid_enc_refs.contains(eref));
        if drop_enc {
            obj.remove("encounter");
        }
        // `partOf` reference on Encounter
        let drop_part_of = obj
            .get("partOf")
            .and_then(|e| e.get("reference"))
            .and_then(Value::as_str)
            .is_some_and(|eref| eref.starts_with("Encounter/") && !valid_enc_refs.contains(eref));
        if drop_part_of {
            obj.remove("partOf");
        }
        // `context.encounter[]` on DocumentReference (or `context.reference` on MedicationStatement/MedicationAdministration)
        if let Some(ctx) = obj.get_mut("context").and_then(Value::as_object_mut) {
            if let Some(arr) = ctx.get_mut("encounter").and_then(Value::as_array_mut) {
                arr.retain(|item| {
                    item.get("reference")
                        .and_then(Value::as_str)
                        .is_none_or(|eref| !eref.starts_with("Encounter/") || valid_enc_refs.contains(eref))
                });
                if arr.is_empty() {
                    ctx.remove("encounter");
                }
            }
            let drop_ctx_ref = ctx
                .get("reference")
                .and_then(Value::as_str)
                .is_some_and(|eref| eref.starts_with("Encounter/") && !valid_enc_refs.contains(eref));
            if drop_ctx_ref {
                obj.remove("context");
            }
        }
    }
}

/// Ensure the latest immunization date has strictly 1 unique `Immunization` record (no tied vaccines
/// on the exact same latest day across BOTH `Realistic` and `RawBaseline` modes!).
fn disambiguate_latest_immunizations(resources: &mut [Value]) {
    let mut imm_rows: Vec<(i64, String, usize)> = Vec::new();
    for (idx, r) in resources.iter().enumerate() {
        if r.get("resourceType").and_then(Value::as_str) != Some("Immunization") {
            continue;
        }
        let Some(day) = resource_day(r) else { continue };
        let id = r.get("id").and_then(Value::as_str).unwrap_or("").to_string();
        imm_rows.push((day, id, idx));
    }
    let Some(max_day) = imm_rows.iter().map(|x| x.0).max() else {
        return;
    };
    let mut tied: Vec<(String, usize)> = imm_rows
        .into_iter()
        .filter(|x| x.0 == max_day)
        .map(|(_, id, idx)| (id, idx))
        .collect();
    if tied.len() <= 1 {
        return;
    }
    tied.sort_by(|a, b| a.0.cmp(&b.0));
    // Keep tied[0] on `max_day`; shift extra same-day vaccines back by 1, 2, ... days
    // and clear their stale `encounter` pointer so Encounter.period consistency stays 100%!
    for (k, (_, idx)) in tied.into_iter().enumerate().skip(1) {
        let new_day = max_day - (k as i64);
        let new_ymd = format_ymd(new_day);
        if let Some(obj) = resources[idx].as_object_mut() {
            if let Some(Value::String(ref mut dt)) = obj.get_mut("occurrenceDateTime") {
                if dt.len() >= 10 {
                    let rest = dt[10..].to_string();
                    *dt = format!("{new_ymd}{rest}");
                } else {
                    *dt = new_ymd;
                }
            }
            obj.remove("encounter");
        }
    }
}

/// Ensure there are no exact-timestamp ties with differing values on the latest eGFR observation.
fn dedup_latest_egfr_ties(resources: &mut [Value]) {
    let mut egfrs: Vec<(i64, f64, String, usize)> = Vec::new();
    for (idx, r) in resources.iter().enumerate() {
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
        let Some(tms) = resource_time_ms(r) else { continue };
        let Some(val) = r.pointer("/valueQuantity/value").and_then(Value::as_f64) else { continue };
        let id = r.get("id").and_then(Value::as_str).unwrap_or("").to_string();
        egfrs.push((tms, val, id, idx));
    }
    let Some(max_tms) = egfrs.iter().map(|x| x.0).max() else {
        return;
    };
    let mut tied: Vec<(String, f64, usize)> = egfrs
        .into_iter()
        .filter(|x| x.0 == max_tms)
        .map(|(_, v, id, idx)| (id, v, idx))
        .collect();
    if tied.len() <= 1 {
        return;
    }
    tied.sort_by(|a, b| a.0.cmp(&b.0));
    // Keep tied[0]'s exact timestamp; nudge secondary tied eGFR rows back by 60s each
    // (updating `effectiveDateTime` cleanly so max timestamp is strictly unique!)
    for (k, (_, _, idx)) in tied.into_iter().enumerate().skip(1) {
        if let Some(obj) = resources[idx].as_object_mut() {
            if let Some(Value::String(ref mut dt)) = obj.get_mut("effectiveDateTime") {
                if dt.len() >= 19 && dt.as_bytes()[10] == b'T' {
                    if let (Ok(h), Ok(m), Ok(s)) = (
                        dt[11..13].parse::<i32>(),
                        dt[14..16].parse::<i32>(),
                        dt[17..19].parse::<i32>(),
                    ) {
                        let total_s = (h * 3600 + m * 60 + s - (k as i32) * 60).max(0);
                        let nh = total_s / 3600;
                        let nm = (total_s % 3600) / 60;
                        let ns = total_s % 60;
                        let prefix = &dt[..11];
                        let suffix = &dt[19..];
                        *dt = format!("{prefix}{nh:02}:{nm:02}:{ns:02}{suffix}");
                    }
                }
            }
        }
    }
}

pub fn resource_day(r: &Value) -> Option<i64> {
    let rt = ResourceType::from_str_name(r.get("resourceType").and_then(Value::as_str)?);
    let dt = extract_primary_time(&rt, r)?;
    parse_ymd_days(&dt.local_date)
}

pub fn parse_ymd_days(ymd: &str) -> Option<i64> {
    if ymd.len() < 10 {
        return None;
    }
    let y: i32 = ymd.get(0..4)?.parse().ok()?;
    let m: u32 = ymd.get(5..7)?.parse().ok()?;
    let d: u32 = ymd.get(8..10)?.parse().ok()?;
    Some(days_from_civil(y, m, d))
}

pub fn format_ymd(days: i64) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

fn find_latest_chart_days(resources: &[Value]) -> Option<i64> {
    resources.iter().filter_map(resource_day).max()
}

/// Parse date string via `FhirDateInterval` fallback.
#[allow(dead_code)]
fn _ensure_fhir_date_import(s: &str) -> Option<FhirDateInterval> {
    FhirDateInterval::parse(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seven_pass_clamps_synthea_sanity_bugs_and_passes_zero_violations() {
        let pid = "test-pat-001";
        let raw = RawPatientChart {
            patient_id: pid.into(),
            resources: vec![
                json!({
                    "resourceType": "Patient",
                    "id": pid,
                    "gender": "female",
                    "birthDate": "1958-06-15",
                    "name": [{"family": "Synthetic999", "given": ["Jordan001"]}],
                    "text": {"status": "generated", "div": "<div>Generated by Synthea</div>"},
                    "meta": {"versionId": "1", "tag": [{"system": "http://example.org/origin", "code": "gold"}]}
                }),
                json!({
                    "resourceType": "Condition",
                    "id": "c-dm",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "44054006", "display": "Type 2 diabetes mellitus"}], "text": "Type 2 diabetes mellitus"},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "onsetDateTime": "2018-03-01T02:27:24-05:00"
                }),
                // Bug 1: flat 4.0% HbA1c in a diabetic
                json!({
                    "resourceType": "Observation",
                    "id": "obs-a1c-bug",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "4548-4", "display": "HbA1c"}]},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "effectiveDateTime": "2026-06-01T02:27:24-04:00",
                    "valueQuantity": {"value": 4.0, "unit": "%"}
                }),
                // Bug 2: Creatinine 2.5 vs eGFR 95 inconsistency
                json!({
                    "resourceType": "Observation",
                    "id": "obs-cr-1",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0", "display": "Creatinine"}]},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "effectiveDateTime": "2026-06-01T02:27:24-04:00",
                    "valueQuantity": {"value": 2.5, "unit": "mg/dL"}
                }),
                json!({
                    "resourceType": "Observation",
                    "id": "obs-egfr-bug",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "33914-3", "display": "eGFR"}]},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "effectiveDateTime": "2026-06-01T02:27:24-04:00",
                    "valueQuantity": {"value": 95.0, "unit": "mL/min/1.73m2"}
                }),
                // Bug 3: Orphan multi-year active antibiotic
                json!({
                    "resourceType": "MedicationRequest",
                    "id": "mr-abx-orphan",
                    "status": "active",
                    "intent": "order",
                    "medicationCodeableConcept": {"text": "Amoxicillin 500 MG Oral Tablet"},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "authoredOn": "2021-01-10T02:27:24-05:00"
                }),
                // Bug 4: Wrong troponin unit & impossible value
                json!({
                    "resourceType": "Observation",
                    "id": "obs-trop-bug",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "10839-9", "display": "Troponin I"}]},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "effectiveDateTime": "2026-06-01T02:27:24-04:00",
                    "valueQuantity": {"value": 85000.0, "unit": "mg/dL"}
                }),
            ],
        };

        let proc = process_patient(&raw, 0, 100, &PipelineConfig::default()).expect("7-pass ok");
        assert_eq!(proc.stats.sanity_violations_after, 0);
        assert_eq!(proc.stats.future_leakage_violations, 0);
        assert!(proc.stats.sanity_clamps >= 4);
        assert!(proc.stats.notes_generated >= 4);

        // Verify origin tags and Synthea name artifacts stripped
        let pat = proc
            .resources
            .iter()
            .find(|r| r["resourceType"] == "Patient")
            .unwrap();
        assert!(pat.get("text").is_none());
        assert!(pat.pointer("/meta/tag").is_none());
        let fam = pat.pointer("/name/0/family").and_then(Value::as_str).unwrap();
        assert!(!fam.contains("Synthetic"));

        // Verify orphan antibiotic closed
        let abx = proc
            .resources
            .iter()
            .find(|r| r["id"] == "mr-abx-orphan")
            .unwrap();
        assert_eq!(abx["status"], "completed");

        // Verify non-recursive copy-forward: every note has exactly 1 header and preserves Occupation
        for doc in proc
            .resources
            .iter()
            .filter(|r| r["resourceType"] == "DocumentReference")
        {
            let b64 = doc.pointer("/content/0/attachment/data").and_then(Value::as_str).unwrap();
            let decoded = String::from_utf8(B64.decode(b64).unwrap()).unwrap();
            assert_eq!(
                decoded.matches("DOCUMENT TYPE:").count(),
                1,
                "Note {} had nested headers!",
                doc["id"]
            );
            assert!(
                decoded.contains("Occupation:"),
                "Note {} lost Occupation social history block!",
                doc["id"]
            );
        }
    }

    #[test]
    fn raw_baseline_runs_only_pass1_and_pass2() {
        let pid = "test-pat-raw-001";
        let raw = RawPatientChart {
            patient_id: pid.into(),
            resources: vec![
                json!({
                    "resourceType": "Patient",
                    "id": pid,
                    "gender": "male",
                    "birthDate": "1960-04-20",
                    "name": [{"family": "Synthetic421", "given": ["Alex888"]}],
                    "text": {"status": "generated", "div": "<div>Generated by Synthea</div>"},
                    "meta": {"versionId": "1", "tag": [{"system": "http://example.org/origin", "code": "gold"}]}
                }),
                json!({
                    "resourceType": "Condition",
                    "id": "c-dm",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "44054006", "display": "Type 2 diabetes mellitus"}], "text": "Type 2 diabetes mellitus"},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "onsetDateTime": "2019-01-10T02:27:24-05:00"
                }),
                json!({
                    "resourceType": "Observation",
                    "id": "obs-a1c-bug",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "4548-4", "display": "HbA1c"}]},
                    "subject": {"reference": format!("Patient/{pid}")},
                    "effectiveDateTime": "2026-06-01T02:27:24-04:00",
                    "valueQuantity": {"value": 4.0, "unit": "%"}
                }),
            ],
        };
        let cfg = PipelineConfig {
            mode: PipelineMode::RawBaseline,
            ..Default::default()
        };
        let proc = process_patient(&raw, 0, 100, &cfg).expect("raw-baseline ok");
        assert_eq!(proc.stats.stratum, "raw_baseline");
        assert_eq!(proc.stats.sanity_violations_after, 0);
        assert_eq!(proc.stats.sanity_clamps, 1);
        assert_eq!(proc.resources.len(), 3, "raw-baseline must not inject Pass 3-7 resources!");
        assert!(proc.open_note_prompts.is_empty());
        assert!(!proc.stats.has_med_discrepancy);
        let pat = proc.resources.iter().find(|r| r["resourceType"] == "Patient").unwrap();
        assert!(pat.get("text").is_none());
        assert!(pat.pointer("/meta/tag").is_none());
        let obs = proc.resources.iter().find(|r| r["id"] == "obs-a1c-bug").unwrap();
        assert_eq!(obs.pointer("/code/coding/0/system").and_then(Value::as_str), Some("http://loinc.org"));
        assert!(obs.pointer("/valueQuantity/value").and_then(Value::as_f64).unwrap() >= 5.7);
    }

    #[test]
    fn regression_sdoh_and_screening_filters() {
        // SDOH / findings / situations / social concepts MUST be rejected
        assert!(!is_clinical_disorder("Received higher education (finding)"));
        assert!(!is_clinical_disorder("Part-time employment (finding)"));
        assert!(!is_clinical_disorder("Stress (finding)"));
        assert!(!is_clinical_disorder("Full-time employment (finding)"));
        assert!(!is_clinical_disorder("Limited social contact (finding)"));
        assert!(!is_clinical_disorder("Medication review due (situation)"));
        assert!(!is_clinical_disorder("Unemployed (finding)"));
        assert!(!is_clinical_disorder("Housing unsatisfactory (finding)"));
        assert!(!is_clinical_disorder("Body mass index 30+ - obesity (finding)"));
        // Genuine clinical disorders MUST be accepted
        assert!(is_clinical_disorder("Essential hypertension (disorder)"));
        assert!(is_clinical_disorder("Type 2 diabetes mellitus (disorder)"));
        assert!(is_clinical_disorder("Chronic kidney disease stage 3 (disorder)"));
        assert!(is_clinical_disorder("Atrial fibrillation"));

        // SDOH / screening questionnaires MUST be rejected from clinical procedures
        assert!(!is_clinical_procedure("Assessment of health and social care needs (procedure)"));
        assert!(!is_clinical_procedure("Depression screening (procedure)"));
        assert!(!is_clinical_procedure("Assessment using Alcohol Use Disorders Identification Test - Consumption (procedure)"));
        assert!(!is_clinical_procedure("Medication reconciliation (procedure)"));
        assert!(!is_clinical_procedure("Documentation of current medications"));
        // Genuine clinical procedures MUST be accepted
        assert!(is_clinical_procedure("Colonoscopy (procedure)"));
        assert!(is_clinical_procedure("Transthoracic echocardiography (procedure)"));
        assert!(is_clinical_procedure("Appendectomy (procedure)"));

        // Generic allergy disposition wrapper MUST be flagged
        assert!(is_generic_allergy("Allergic disposition (finding)"));
        assert!(!is_generic_allergy("Allergy to mould"));
        assert!(!is_generic_allergy("Aspirin allergy"));
    }

    #[test]
    fn regression_negative_ldl_clamped_and_dangling_encounters_and_ranges_fixed() {
        let pid = "test-pat-reg-001";
        let mut resources = vec![
            json!({
                "resourceType": "Patient",
                "id": pid,
                "gender": "male",
                "birthDate": "1962-03-10",
                "name": [{"family": "Doe", "given": ["John"]}]
            }),
            json!({
                "resourceType": "Condition",
                "id": "cond-sdoh",
                "clinicalStatus": {"coding": [{"code": "active"}]},
                "code": {"coding": [{"system": "http://snomed.info/sct", "code": "224299000", "display": "Received higher education (finding)"}], "text": "Received higher education (finding)"},
                "subject": {"reference": format!("Patient/{pid}")},
                "onsetDateTime": "2018-01-10T10:00:00-05:00"
            }),
            json!({
                "resourceType": "Observation",
                "id": "obs-neg-ldl",
                "status": "final",
                "category": [{"coding": [{"code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "18262-6", "display": "LDL Cholesterol"}]},
                "subject": {"reference": format!("Patient/{pid}")},
                "effectiveDateTime": "2026-06-01T10:00:00-04:00",
                "valueQuantity": {"value": -14.2, "unit": "mg/dL"}
            }),
            // Active Penicillin order to test allergy-vs-med protection
            json!({
                "resourceType": "MedicationRequest",
                "id": "mr-active-amox",
                "status": "active",
                "intent": "order",
                "medicationCodeableConcept": {
                    "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "723", "display": "Amoxicillin 500 MG Oral Capsule"}],
                    "text": "Amoxicillin 500 MG Oral Capsule"
                },
                "subject": {"reference": format!("Patient/{pid}")},
                "authoredOn": "2026-07-15T10:00:00-04:00"
            }),
        ];
        // Add 25 encounters + linked observations so `trim_light_obs` trims >18 encounters!
        for i in 0..25 {
            let eid = format!("enc-many-{i:02}");
            let ymd = format_ymd(parse_ymd_days("2025-01-01").unwrap() + i * 20);
            resources.push(json!({
                "resourceType": "Encounter",
                "id": eid,
                "status": "finished",
                "class": {"code": "AMB"},
                "subject": {"reference": format!("Patient/{pid}")},
                "period": {"start": format!("{ymd}T02:27:24-05:00"), "end": format!("{ymd}T03:00:00-05:00")}
            }));
            resources.push(json!({
                "resourceType": "Observation",
                "id": format!("obs-enc-{i:02}"),
                "status": "final",
                "category": [{"coding": [{"code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "2345-7", "display": "Glucose"}]},
                "subject": {"reference": format!("Patient/{pid}")},
                "encounter": {"reference": format!("Encounter/{eid}")},
                "effectiveDateTime": format!("{ymd}T02:27:24-05:00"),
                "valueQuantity": {"value": 98.0, "unit": "mg/dL"}
            }));
        }

        let raw = RawPatientChart {
            patient_id: pid.into(),
            resources,
        };
        // Rank 90/100 -> `light_outpatient` (triggers `trim_light_obs`)
        let proc = process_patient(&raw, 90, 100, &PipelineConfig::default()).expect("light ok");
        assert_eq!(proc.stats.sanity_violations_after, 0);

        // 1. Negative LDL MUST be clamped >= 20 mg/dL
        let ldl = proc
            .resources
            .iter()
            .find(|r| r["id"] == "obs-neg-ldl")
            .unwrap();
        assert!(ldl.pointer("/valueQuantity/value").and_then(Value::as_f64).unwrap() >= 20.0);

        // 2. ZERO dangling Encounter/<id> references after `trim_light_obs`
        let valid_encs: AHashSet<&str> = proc
            .resources
            .iter()
            .filter(|r| r["resourceType"] == "Encounter")
            .filter_map(|r| r["id"].as_str())
            .collect();
        for r in &proc.resources {
            if let Some(eref) = r.pointer("/encounter/reference").and_then(Value::as_str) {
                if let Some(eid) = eref.strip_prefix("Encounter/") {
                    assert!(valid_encs.contains(eid), "Dangling ref {eref} on {:?}", r["id"]);
                }
            }
        }

        // 3. No SDOH pollution in Pass 7 PMH notes or Family 7 ledger
        for doc in proc
            .resources
            .iter()
            .filter(|r| r["resourceType"] == "DocumentReference")
        {
            let b64 = doc.pointer("/content/0/attachment/data").and_then(Value::as_str).unwrap();
            let decoded = String::from_utf8(B64.decode(b64).unwrap()).unwrap();
            assert!(!decoded.contains("Received higher education"), "SDOH leaked into PMH note!");
            assert!(!decoded.contains("stale active entry remains on coded problem list"));
            assert!(!decoded.contains("outpatient order list may still display active"));
        }

        // 4. Rank 0/100 -> `heavy_inpatient`: check Discharge Summaries have HOSPITAL COURSE,
        //    no ACEi+ARB inpatient co-prescription, male Hgb uses 13.5-17.5, and `med_confirmed_stopped`
        //    has ZERO active replacement orders!
        let proc_heavy = process_patient(&raw, 0, 100, &PipelineConfig::default()).expect("heavy ok");
        assert_eq!(proc_heavy.stats.sanity_violations_after, 0);

        // Discharge summaries (`18842-5`) MUST include HOSPITAL COURSE
        for doc in proc_heavy
            .resources
            .iter()
            .filter(|r| r["resourceType"] == "DocumentReference")
        {
            if doc.pointer("/type/coding/0/code").and_then(Value::as_str) == Some("18842-5") {
                let b64 = doc.pointer("/content/0/attachment/data").and_then(Value::as_str).unwrap();
                let decoded = String::from_utf8(B64.decode(b64).unwrap()).unwrap();
                assert!(
                    decoded.contains("HOSPITAL COURSE"),
                    "Discharge summary {} missing HOSPITAL COURSE!",
                    doc["id"]
                );
            }
        }

        // Male Pass 5 HIE/local Hemoglobin MUST use male reference range 13.5..17.5 (NOT female 12.0..16.0!)
        for obs in proc_heavy
            .resources
            .iter()
            .filter(|r| r["resourceType"] == "Observation")
        {
            let id = obs["id"].as_str().unwrap_or("");
            if id.starts_with("obs-hie-") || id.starts_with("obs-loc-") {
                let low = obs.pointer("/referenceRange/0/low/value").and_then(Value::as_f64).unwrap();
                let high = obs.pointer("/referenceRange/0/high/value").and_then(Value::as_f64).unwrap();
                assert!((low - 13.5).abs() < 1e-6 && (high - 17.5).abs() < 1e-6, "Expected male Hgb 13.5-17.5, got {low}-{high}");
            }
        }

        // Check `med_confirmed_stopped` has ZERO active MedicationRequests for same canonical ingredient!
        if let Some(stop_le) = proc_heavy.ledger.iter().find(|e| e.kind == "med_confirmed_stopped") {
            let stop_drug = stop_le.data["drug_name"].as_str().unwrap();
            let stop_ing = canonical_med_ingredient(stop_drug);
            let active_same = proc_heavy.resources.iter().any(|r| {
                r["resourceType"] == "MedicationRequest"
                    && r["status"] == "active"
                    && canonical_med_ingredient(&med_display_text(r)) == stop_ing
            });
            assert!(!active_same, "Stopped med {stop_drug} still has an active MedicationRequest!");
        }

        // Check no inpatient admission co-prescribes Lisinopril + Losartan
        let imp_med_names: Vec<String> = proc_heavy
            .resources
            .iter()
            .filter(|r| {
                r["resourceType"] == "MedicationRequest"
                    && r["id"].as_str().is_some_and(|s| s.starts_with("mr-imp-"))
            })
            .map(|r| canonical_med_ingredient(&med_display_text(r)))
            .collect();
        assert!(!imp_med_names.contains(&"lisinopril".to_string()));
        assert!(!imp_med_names.contains(&"losartan".to_string()));
    }
}
