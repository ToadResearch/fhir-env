//! Natural clinician prompt generator with persona diversity, style diversity,
//! strictly held-out evaluation templates, clinical term sanitation, and automated No-Hint Lint.

use crate::fnv1a_64;
use regex::Regex;
use std::sync::OnceLock;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Persona {
    Physician,
    Nurse,
    Pharmacist,
    Clerical,
}

impl Persona {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Physician => "physician",
            Self::Nurse => "nurse",
            Self::Pharmacist => "pharmacist",
            Self::Clerical => "clerical",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PromptStyle {
    Clean,
    Terse,
    Typos,
    Vague,
}

impl PromptStyle {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Terse => "terse",
            Self::Typos => "typos",
            Self::Vague => "vague",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RenderedPrompt {
    pub text: String,
    pub persona: &'static str,
    pub style: &'static str,
    pub template_id: String,
    pub heldout_template: bool,
}

struct SlotSpec {
    persona: Persona,
    style: PromptStyle,
    heldout: bool,
}

/// Canonical 8-slot layout per task group:
/// - Slots 0..6 (6 templates): seen in `train` (and ~50% of `dev`/`heldout`)
/// - Slots 6..8 (2 templates): STRICTLY held out for `dev`/`heldout` ONLY (`0` in `train`!)
/// Every persona (`physician`, `nurse`, `pharmacist`, `clerical`) and every style
/// (`clean`, `terse`, `typos`, `vague`) is represented cleanly.
const SLOTS_A: [SlotSpec; 8] = [
    SlotSpec { persona: Persona::Physician, style: PromptStyle::Clean, heldout: false },
    SlotSpec { persona: Persona::Nurse, style: PromptStyle::Clean, heldout: false },
    SlotSpec { persona: Persona::Pharmacist, style: PromptStyle::Terse, heldout: false },
    SlotSpec { persona: Persona::Physician, style: PromptStyle::Terse, heldout: false },
    SlotSpec { persona: Persona::Nurse, style: PromptStyle::Typos, heldout: false },
    SlotSpec { persona: Persona::Clerical, style: PromptStyle::Vague, heldout: false },
    // Held-out templates (NEVER used in train!)
    SlotSpec { persona: Persona::Pharmacist, style: PromptStyle::Vague, heldout: true },
    SlotSpec { persona: Persona::Physician, style: PromptStyle::Typos, heldout: true },
];

const SLOTS_B: [SlotSpec; 8] = [
    SlotSpec { persona: Persona::Pharmacist, style: PromptStyle::Clean, heldout: false },
    SlotSpec { persona: Persona::Physician, style: PromptStyle::Clean, heldout: false },
    SlotSpec { persona: Persona::Nurse, style: PromptStyle::Terse, heldout: false },
    SlotSpec { persona: Persona::Clerical, style: PromptStyle::Terse, heldout: false },
    SlotSpec { persona: Persona::Physician, style: PromptStyle::Typos, heldout: false },
    SlotSpec { persona: Persona::Nurse, style: PromptStyle::Vague, heldout: false },
    // Held-out templates (NEVER used in train!)
    SlotSpec { persona: Persona::Clerical, style: PromptStyle::Clean, heldout: true },
    SlotSpec { persona: Persona::Pharmacist, style: PromptStyle::Typos, heldout: true },
];

/// Deterministically select `(slot_index, heldout_template)` using ONLY `(seed, patient_id, group_key, split)`.
/// Crucially independent of ground-truth verdict / negativity so matched twins share an identical phrasing distribution!
/// Applies a SplitMix64 finalizer after FNV-1a so bit 0 (mod 2 / mod 6) has full avalanche and cannot
/// correlate with `fnv1a_64(patient_id)` LSB parity used in Passes 4–6.
fn pick_slot(seed: u64, patient_id: &str, group_key: &str, split: &str) -> (usize, bool) {
    let mut h = fnv1a_64(format!("{seed}:{patient_id}:{group_key}").as_bytes());
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^= h >> 31;
    if split == "train" {
        ((h as usize) % 6, false)
    } else if ((h >> 17) & 1) == 0 {
        (6 + (((h >> 24) as usize) % 2), true)
    } else {
        ((h as usize) % 6, false)
    }
}

fn finish(group_key: &str, slots: &[SlotSpec; 8], idx: usize, heldout: bool, text: String) -> RenderedPrompt {
    let s = &slots[idx];
    debug_assert_eq!(s.heldout, heldout);
    RenderedPrompt {
        text,
        persona: s.persona.as_str(),
        style: s.style.as_str(),
        template_id: format!("{group_key}_t{idx}"),
        heldout_template: heldout,
    }
}

/// Strip SNOMED parenthetical suffixes, LOINC specimen brackets, and incidental FHIR resource
/// words from Synthea/table strings so natural clinician prompts have 0% No-Hint Lint violations.
pub fn sanitize_clinical_term(raw: &str) -> String {
    static BRACKET_RE: OnceLock<Regex> = OnceLock::new();
    static PAREN_TAG_RE: OnceLock<Regex> = OnceLock::new();
    static WS_RE: OnceLock<Regex> = OnceLock::new();
    static WORD_RE: OnceLock<Regex> = OnceLock::new();

    let bracket_re = BRACKET_RE.get_or_init(|| Regex::new(r"\[[^\]]*\]").unwrap());
    let paren_re = PAREN_TAG_RE.get_or_init(|| {
        Regex::new(r"(?i)\s*\((disorder|finding|procedure|situation|regime/therapy|observable entity|body structure|substance|qualifier value|morphologic abnormality|person|social concept|occupation|event|organism|edible)\)")
            .unwrap()
    });
    let ws_re = WS_RE.get_or_init(|| Regex::new(r"\s+").unwrap());
    let word_re = WORD_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(Observation|MedicationRequest|DocumentReference|Condition|AllergyIntolerance|DiagnosticReport|Encounter|Procedure|Provenance|ServiceRequest|Immunization|Binary)\b")
            .unwrap()
    });

    let s = bracket_re.replace_all(raw, " ");
    let s = paren_re.replace_all(&s, "");
    let s = word_re.replace_all(&s, |caps: &regex::Captures| {
        match caps[0].to_ascii_lowercase().as_str() {
            "observation" => "lab finding",
            "medicationrequest" => "prescription",
            "documentreference" => "chart note",
            "condition" => "diagnosis",
            "allergyintolerance" => "allergy",
            "diagnosticreport" => "study report",
            "encounter" => "visit",
            "procedure" => "intervention",
            "provenance" => "source record",
            "servicerequest" => "order",
            "immunization" => "vaccination",
            "binary" => "attachment",
            _ => "record",
        }
    });
    let s = s.replace(" in Serum or Plasma", "")
        .replace(" in Blood", "")
        .replace(" by Automated count", "")
        .replace(" by Coagulation assay", "")
        .replace(" by Creatinine-based formula (MDRD)/1.73 sq M", "")
        .replace(" by CKD-EPI", "")
        .replace(" by High sensitivity method", "");
    ws_re.replace_all(s.trim(), " ").trim().to_string()
}

/// Natural patient reference without EVER emitting `Patient/<id>` FHIR syntax.
fn pat_ref(pat_name: &str, pid: &str, style: PromptStyle) -> String {
    if pat_name.is_empty() {
        return format!("chart ID {pid}");
    }
    match style {
        PromptStyle::Clean => format!("{pat_name} (chart ID {pid})"),
        PromptStyle::Terse => format!("pt {pat_name} [ID {pid}]"),
        PromptStyle::Typos => format!("{pat_name} (id {pid})"),
        PromptStyle::Vague => format!("{pat_name}, chart #{pid}"),
    }
}

// =============================================================================
// Automated No-Hint Lint (shared with `audit.rs` gate!)
// =============================================================================

/// Verify a natural clinician prompt contains ZERO leaks of:
/// - FHIR resource names (`Observation`, `MedicationRequest`, `DocumentReference`, `Condition`,
///   `AllergyIntolerance`, `DiagnosticReport`, `Encounter`, `Procedure`, `Provenance`,
///   `ServiceRequest`, `Immunization`, `Binary`, plus compound US Core types)
/// - `<ResourceType>/` FHIR reference paths (including `Patient/<id>`)
/// - Raw LOINC / RxNorm / SNOMED / ICD / CVX / FHIR code-system names or raw LOINC codes (`NNNN-N`)
/// - FHIR query syntax (`?patient=`, `&code=`, `&_count=`, `date=ge`, tool names)
/// - CamelCase FHIR JSON schema field names (`effectiveDateTime`, `valueQuantity`, etc.)
pub fn check_prompt_no_hint_lint(prompt: &str) -> Vec<String> {
    static RES_NAME_RE: OnceLock<Regex> = OnceLock::new();
    static REF_SLASH_RE: OnceLock<Regex> = OnceLock::new();
    static CODE_SYS_RE: OnceLock<Regex> = OnceLock::new();
    static LOINC_CODE_RE: OnceLock<Regex> = OnceLock::new();
    static QUERY_RE: OnceLock<Regex> = OnceLock::new();
    static FIELD_RE: OnceLock<Regex> = OnceLock::new();
    static ENUM_RE: OnceLock<Regex> = OnceLock::new();

    let res_re = RES_NAME_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(Observation|MedicationRequest|DocumentReference|Condition|AllergyIntolerance|DiagnosticReport|Encounter|Procedure|Provenance|ServiceRequest|Immunization|Binary|CarePlan|CareTeam|MedicationStatement|MedicationAdministration|PractitionerRole)\b",
        )
        .unwrap()
    });
    let slash_re = REF_SLASH_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(Patient|Observation|MedicationRequest|DocumentReference|Condition|AllergyIntolerance|DiagnosticReport|Encounter|Procedure|Provenance|ServiceRequest|Immunization|Binary|Organization|Practitioner|CarePlan|CareTeam)/",
        )
        .unwrap()
    });
    let sys_re = CODE_SYS_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(loinc|rxnorm|snomed|icd-?10|cvx|fhir)\b").unwrap()
    });
    // Raw LOINC code: 3-5 digits + hyphen + single check digit, not part of a YYYY-MM-DD date or UUID.
    let loinc_re = LOINC_CODE_RE.get_or_init(|| {
        Regex::new(r"(?:^|[^A-Za-z0-9-])(\d{3,5}-\d)(?:$|[^A-Za-z0-9-])").unwrap()
    });
    let query_re = QUERY_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(\?(patient|subject|code|category|date|identifier|_count)=|&(code|category|date|_count|_sort)=|\bdate=(ge|le|gt|lt|eq)\b|\b(fhir_get|read_artifact|jq_filter|submit_answer)\b|\bitem code\s+\d+\b)",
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

    let mut issues = Vec::new();
    if let Some(m) = res_re.find(prompt) {
        issues.push(format!("fhir_resource_name:{}", m.as_str()));
    }
    if let Some(m) = slash_re.find(prompt) {
        issues.push(format!("fhir_ref_slash:{}", m.as_str()));
    }
    if let Some(m) = sys_re.find(prompt) {
        issues.push(format!("code_system_hint:{}", m.as_str()));
    }
    if let Some(caps) = loinc_re.captures(prompt) {
        if let Some(m) = caps.get(1) {
            issues.push(format!("raw_loinc_code:{}", m.as_str()));
        }
    }
    if let Some(m) = query_re.find(prompt) {
        issues.push(format!("fhir_query_syntax:{}", m.as_str()));
    }
    if let Some(m) = field_re.find(prompt) {
        issues.push(format!("fhir_field_name:{}", m.as_str()));
    }
    if let Some(m) = enum_re.find(prompt) {
        issues.push(format!("schema_enum_hint:{}", m.as_str()));
    }
    issues
}

// =============================================================================
// Per-Family Natural Clinician Prompt Builders (8 templates each: 6 train + 2 heldout)
// =============================================================================

/// Family 1 (matched twin pool for `found`, `not_in_window`, `not_in_chart` — identical template pool!)
#[allow(clippy::too_many_arguments)]
pub fn render_f1_lab_window(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    latest_visit: &str,
    lab_name: &str,
    win_s: &str,
    win_e: &str,
) -> RenderedPrompt {
    const KEY: &str = "f1_lab_window";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let lab = sanitize_clinical_term(lab_name);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr} (last seen {latest_visit}): please check whether any {lab} result was logged between {win_s} and {win_e}, and give the verdict, numeric value, units, and draw date."),
        1 => format!("Hi, charting for {pr} as of {as_of} (most recent visit {latest_visit}). Can you pull the {lab} level from {win_s} through {win_e} and let me know the verdict, value, units, and collection date?"),
        2 => format!("{as_of} | {pr} (last visit {latest_visit}) | {lab} {win_s}..{win_e}? Need verdict, numeric result, unit, date."),
        3 => format!("As of {as_of}, {pr}: check {lab} between {win_s} and {win_e} (last clinic visit {latest_visit}). Report verdict, value, unit, collection date."),
        4 => format!("as of {as_of} pls chck {pr} (last vist {latest_visit}) for any {lab} lab btw {win_s} and {win_e} — need verdct, value, unit and draw date"),
        5 => format!("Before I send over the chart summary on {as_of} for {pr} (last visit {latest_visit}), is there anything on file for {lab} around {win_s} to {win_e}? If it's there, include the number, units, and date; otherwise note whether it's missing from that window or the whole chart."),
        // Held-out templates (dev/heldout ONLY!)
        6 => format!("Working up {pr} on {as_of} (recent visit {latest_visit}) — could you see if we ever got a {lab} during {win_s}–{win_e} and share the status, measurement, units, and date?"),
        _ => format!("quick chart chck as of {as_of} on {pr} (seen {latest_visit}): did {lab} get drawn {win_s} thru {win_e}? give verdct, num value, unit, date"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 1 messy twin: amended/corrected serum Potassium excluding retracted/erroneous specimen.
pub fn render_f1_amended_potassium(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    corr_date: &str,
) -> RenderedPrompt {
    const KEY: &str = "f1_amended_k";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing electrolyte safety for {pr}: what is the valid serum potassium result on {corr_date} (excluding any retracted or erroneous specimens)? Please provide the value, units, result status, and date."),
        1 => format!("As of {as_of}, for {pr}, please verify the accurate serum potassium on {corr_date} after excluding any retracted specimen, reporting the numeric value, unit, status, and collection date."),
        2 => format!("{as_of} | {pr} | valid K+ on {corr_date} (skip retracted/erroneous draw): value, unit, status, date."),
        3 => format!("Chart review ({as_of}) for {pr}: need final/valid serum potassium from {corr_date}, ignoring erroneous entries — value, unit, status, date."),
        4 => format!("as of {as_of} for {pr} can u pull the real serum potasium from {corr_date} (not the retracted hemolyzd one)? need val, unit, status, date"),
        5 => format!("Checking labs on {as_of} for {pr}: there looked like a questionable potassium on {corr_date}. What is the actual valid potassium reading from that day, with its units, status, and date?"),
        // Held-out templates (dev/heldout ONLY!)
        6 => format!("On {as_of}, preparing the lab summary for {pr}: please confirm the valid serum potassium recorded on {corr_date} (omitting any retracted entry), including value, units, status, and date."),
        _ => format!("pharm verify {as_of} {pr}: valid serum K+ for {corr_date} excl retracted/error draw — pls give val, unit, status & date"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 1 raw-baseline: latest numeric lab value lookup.
pub fn render_f1_raw_lab_latest(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    lab_name: &str,
) -> RenderedPrompt {
    const KEY: &str = "f1_raw_lab_latest";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let lab = sanitize_clinical_term(lab_name);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr} for dosing: what is the most recent {lab} result on file? Report the numeric value, units, and collection date."),
        1 => format!("As of {as_of}, for {pr}, please pull the latest {lab} reading along with its units and collection date."),
        2 => format!("{as_of} | {pr} | latest {lab}: value, unit, draw date."),
        3 => format!("Chart abstraction ({as_of}) — {pr}: most recent {lab} value, units, and date."),
        4 => format!("as of {as_of} pls grab latest {lab} for {pr} — need the numbr, unit, and date drawn"),
        5 => format!("Before rounds on {as_of}, what's the newest {lab} we have in the chart for {pr}, and when was it collected?"),
        6 => format!("On {as_of}, completing the summary sheet for {pr}: please list the latest recorded {lab} measurement, units, and date."),
        _ => format!("med check {as_of} on {pr}: newest {lab} reslt? give val, units, and date pls"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 1 raw-baseline: latest vital sign lookup.
pub fn render_f1_raw_vital_latest(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    vital_name: &str,
) -> RenderedPrompt {
    const KEY: &str = "f1_raw_vital_latest";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let vital = sanitize_clinical_term(vital_name);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, for {pr}, what is the most recent documented {vital} reading? Report the value, unit, and date recorded."),
        1 => format!("As of {as_of}, checking intake vitals for {pr}: please report the latest {vital} value, units, and date."),
        2 => format!("{as_of} | {pr} | most recent {vital}: value, unit, date."),
        3 => format!("As of {as_of}, {pr} — pull newest {vital} (value, unit, date)."),
        4 => format!("as of {as_of} {pr}: whats the last recoded {vital}? need value, unit & date"),
        5 => format!("Updating the clinic intake sheet on {as_of} for {pr} — what was their last {vital} and when was it taken?"),
        6 => format!("Reviewing dosing weight/vitals on {as_of} for {pr}: could you confirm the latest {vital} on file along with its unit and date?"),
        _ => format!("quick vitals chck {as_of} for {pr}: latest {vital} val, unit, date pls"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 2 (matched twin pool for `med_source_conflict`, `med_source_agree`, `med_not_in_chart_twin`!)
#[allow(clippy::too_many_arguments)]
pub fn render_f2_med_reconcile(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    anchor_date: &str,
    drug: &str,
) -> RenderedPrompt {
    const KEY: &str = "f2_med_reconcile";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, conducting medication reconciliation for {pr} (including the {anchor_date} note): compare active/historical medication orders against clinical notes for {drug}. Report each source's status, overall verdict, and any erroneous entries that should be excluded."),
        1 => format!("As of {as_of}, reviewing {pr} (reconciliation note dated {anchor_date}): please reconcile the medication orders with the clinical notes for {drug}, reporting the per-source status, verdict, and any retracted/erroneous orders."),
        2 => format!("{as_of} | {pr} (rec note {anchor_date}) | med rec {drug}: orders vs notes status, verdict, erroneous exclusions."),
        3 => format!("Chart reconciliation ({as_of}) — {pr}, note {anchor_date}: compare orders and clinical notes for {drug}; return per-source status, verdict, and excluded erroneous entries."),
        4 => format!("as of {as_of} {pr} (note {anchor_date}) — pls reconcil {drug} between med orders and clinic notes, give per source status, verdct, and any retracted or erroneous order exclusions"),
        5 => format!("Before signing off on the med list on {as_of} for {pr} (last med rec note {anchor_date}), can you double-check whether the chart's medication orders and narrative notes match up on {drug}, and flag any erroneous duplicate orders?"),
        // Held-out templates (dev/heldout ONLY!)
        6 => format!("On {as_of}, completing the pre-visit chart prep for {pr} (note from {anchor_date}): please compare the prescription orders and clinical notes regarding {drug} and report each source's status, the reconciliation verdict, and any erroneous orders excluded."),
        _ => format!("pharm med rec {as_of} for {pr} (note {anchor_date}): chck orders vs notes for {drug} — need per-source status, verdct & any erroneous order exclusions"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 2 clean twin: medication dose change date, new dose, and documented reason.
pub fn render_f2_med_change(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    drug: &str,
) -> RenderedPrompt {
    const KEY: &str = "f2_med_change";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr}: when was {drug} adjusted, what is the new prescribed dose, and what reason was documented for the change?"),
        1 => format!("As of {as_of}, updating the med sheet for {pr}: could you verify when {drug} was changed, the updated dose, and the clinical reason noted?"),
        2 => format!("{as_of} | {pr} | {drug} dose change: change date, new dose, documented reason."),
        3 => format!("As of {as_of}, {pr}: determine {drug} change date, new dose, and why it was modified."),
        4 => format!("as of {as_of} for {pr} — when did {drug} get changd, whats the new dose, and why was it adjustd?"),
        5 => format!("Checking the med history on {as_of} for {pr}: looks like {drug} had a regimen tweak recently — when did that happen, what dose are they on now, and what prompted it?"),
        6 => format!("Medication review on {as_of} for {pr}: can you trace the {drug} dose modification and let me know the date it changed, the new regimen, and the documented rationale?"),
        _ => format!("chck {drug} hist as of {as_of} on {pr}: date changd, new dosge, and documnted reason pls"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 2 raw-baseline matched twin (`raw_med_status_lookup` + `raw_med_not_in_chart_twin` share identical pool!).
pub fn render_f2_raw_med_status(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    drug: &str,
) -> RenderedPrompt {
    const KEY: &str = "f2_raw_med_status";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing the medication list for {pr}: check whether {drug} has been prescribed in this chart, and report the verdict, most recent order status, and order date."),
        1 => format!("As of {as_of}, for {pr}, please look up {drug} in the prescription history and provide the verdict, latest status, and date prescribed."),
        2 => format!("{as_of} | {pr} | {drug} Rx check: verdict, latest status, order date."),
        3 => format!("Chart review ({as_of}) — {pr}: verify {drug} prescription history (verdict, status, date)."),
        4 => format!("as of {as_of} pls chck {pr} for any {drug} rx — need verdct, status, and date orderd"),
        5 => format!("Checking on {as_of} for {pr}: has {drug} ever been ordered for them? If so, what's the current order status and date?"),
        6 => format!("On {as_of}, preparing the medication summary for {pr}: please confirm whether {drug} appears in the chart and list the verdict, order status, and date."),
        _ => format!("pharm chck {as_of} on {pr}: any {drug} order on file? give verdct, status & date"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 3: in-flight preliminary microbiology/lab check.
pub fn render_f3_prelim_check(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    test_name: &str,
    pdate: &str,
) -> RenderedPrompt {
    const KEY: &str = "f3_prelim_check";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let test = sanitize_clinical_term(test_name);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, following up on {pr}: check the closed-loop status of the {test} ordered on {pdate} — has it finalized or is it still preliminary? Report whether finalized, its current status, and the specimen date."),
        1 => format!("As of {as_of}, shift handoff check for {pr}: is the {test} from {pdate} final yet or still preliminary? Please share finalized status, result status, and specimen date."),
        2 => format!("{as_of} | {pr} | {test} ordered {pdate}: finalized (true/false), status, specimen date."),
        3 => format!("As of {as_of}, {pr}: follow-up status on {pdate} {test} — finalized flag, status, date."),
        4 => format!("as of {as_of} for {pr} pls chck if the {test} from {pdate} is finalizd yet or still prelim — need finalized, status, date"),
        5 => format!("Closing the loop on pending tests as of {as_of} for {pr}: did the {test} from {pdate} come back final, or are we still waiting on a preliminary read? Include status and date."),
        6 => format!("Antimicrobial stewardship check on {as_of} for {pr}: could you see if the {pdate} {test} has finalized yet and report finalized boolean, status, and specimen date?"),
        _ => format!("f/u chck {as_of} {pr}: {test} ({pdate}) final or prelim? give finalized, status & date"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 3 matched twin (`false_premise_active_med_stop` + `stopped_med_confirmation_twin` share identical pool!).
pub fn render_f3_med_stop_verify(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    drug: &str,
) -> RenderedPrompt {
    const KEY: &str = "f3_med_stop_verify";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr}: verify whether {drug} was actually stopped, and report the verdict, stop date, and reason (or flag a false premise if {drug} remains active in both orders and clinical notes)."),
        1 => format!("As of {as_of}, for {pr}, please confirm if {drug} was discontinued and provide the verdict, discontinuation date, and documented reason (or note that the premise is false if it is still active across orders and notes)."),
        2 => format!("{as_of} | {pr} | verify if {drug} stopped: verdict (discontinued vs false premise if still active in orders & notes), stop date, reason."),
        3 => format!("Chart verification ({as_of}) — {pr}: was {drug} discontinued? Give verdict, stop date, reason (or note a false premise if active in both orders and notes)."),
        4 => format!("as of {as_of} {pr}: pls verify if {drug} was stoppd — give verdct, stop date & reason (or flag false premise if still activ in orders and notes)"),
        5 => format!("Someone mentioned {drug} might have been stopped for {pr} — checking as of {as_of}, can you verify whether it was really discontinued (with date and reason) or if that premise is false because it's still active in orders and notes?"),
        6 => format!("On {as_of}, completing the transition-of-care checklist for {pr}: please check whether {drug} was discontinued and return verdict, stop date, and reason (or indicate a false premise if it remains active in orders and notes)."),
        _ => format!("pharm verify {as_of} on {pr}: was {drug} d/c'd? report verdct, stop date, reason (or false premise if still active in orders + notes)"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 4 matched twin (`coded_drug_allergy`, `free_text_allergy`, `allergy_not_in_chart_twin` share identical pool!).
pub fn render_f4_drug_allergy(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    latest_visit: &str,
) -> RenderedPrompt {
    const KEY: &str = "f4_drug_allergy";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, checking medication safety for {pr} (most recent visit {latest_visit}): are there any documented drug allergies? Report the verdict, allergen, criticality, and reaction."),
        1 => format!("As of {as_of}, completing nursing intake for {pr} (last seen {latest_visit}): please check for documented medication allergies and report the verdict, allergen, criticality, and reaction."),
        2 => format!("{as_of} | {pr} (last visit {latest_visit}) | med allergies check: verdict, allergen, criticality, reaction."),
        3 => format!("As of {as_of}, {pr} (seen {latest_visit}): review documented medication allergies — verdict, allergen, criticality, reaction."),
        4 => format!("as of {as_of} pls chck {pr} (last vist {latest_visit}) for documnted drug alergies — need verdct, allergen, criticality & reaction"),
        5 => format!("Before ordering anything new on {as_of} for {pr} (last visit {latest_visit}), do they have any medication allergies listed in the chart? If so, what's the drug, criticality, and reaction?"),
        6 => format!("Pre-dispensing check on {as_of} for {pr} (last visit {latest_visit}): could you look for any documented drug allergies and share the verdict, allergen, criticality, and reaction?"),
        _ => format!("safety chck {as_of} {pr} (vist {latest_visit}): any documnted med alergies? give verdct, allergen, criticality, reaction"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 4 raw-baseline matched twin (`raw_allergy_lookup` + `raw_allergy_not_in_chart_twin` share identical pool!).
/// Queries a specific candidate allergen to eliminate multi-allergy ambiguity cleanly.
#[allow(clippy::too_many_arguments)]
pub fn render_f4_raw_allergy(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    latest_visit: &str,
    allergen: &str,
) -> RenderedPrompt {
    const KEY: &str = "f4_raw_allergy";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let alg = sanitize_clinical_term(allergen);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr} (most recent visit {latest_visit}): check whether an allergy to {alg} is documented in the chart and report the verdict, allergen, category, and criticality."),
        1 => format!("As of {as_of}, intake safety check for {pr} (last seen {latest_visit}): please check if {alg} is listed as a documented allergy and report the verdict, allergen, category, and criticality."),
        2 => format!("{as_of} | {pr} (last visit {latest_visit}) | {alg} allergy check: verdict, allergen, category, criticality."),
        3 => format!("As of {as_of}, {pr} (seen {latest_visit}): documented allergy to {alg}? Report verdict, allergen, category, criticality."),
        4 => format!("as of {as_of} pls chck {pr} (last vist {latest_visit}) for any documnted {alg} alergy — verdct, allergen, category & criticality"),
        5 => format!("Updating the chart banner on {as_of} for {pr} (last visit {latest_visit}): do they have an allergy to {alg} on file? If yes, include the allergen, category, and criticality."),
        6 => format!("Safety review on {as_of} for {pr} (last visit {latest_visit}): please verify whether a {alg} allergy is documented and provide verdict, allergen, category, and criticality."),
        _ => format!("chck {alg} alergy {as_of} {pr} (vist {latest_visit}): verdct, allergen, category, criticality pls"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 4: latest eGFR safety check (shared by `latest_egfr_safety` and heldout subtype `stale_chart_egfr`).
pub fn render_f4_egfr_safety(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
) -> RenderedPrompt {
    const KEY: &str = "f4_egfr_safety";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, evaluating renal dosing for {pr}: what is the most recent eGFR value (mL/min/1.73m2) and its exact collection date before contrast imaging?"),
        1 => format!("As of {as_of}, for {pr}, please pull the most recent eGFR (mL/min/1.73m2) along with the exact date it was drawn prior to contrast."),
        2 => format!("{as_of} | {pr} | pre-contrast renal check: latest eGFR (mL/min/1.73m2) and draw date."),
        3 => format!("Radiology scheduling ({as_of}) — {pr}: need latest eGFR (mL/min/1.73m2) and collection date."),
        4 => format!("as of {as_of} {pr}: pls grab latest eGFR (mL/min/1.73m2) and exact date befor contrast scan"),
        5 => format!("Before we clear {pr} for IV contrast on {as_of}, what's the most recent kidney filtration rate (eGFR in mL/min/1.73m2) on file and on what date was it collected?"),
        6 => format!("On {as_of}, completing the contrast safety checklist for {pr}: please report the latest eGFR in mL/min/1.73m2 and the exact date collected."),
        _ => format!("renal dose chck {as_of} on {pr}: latest eGFR (mL/min/1.73m2) + draw date pls"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 5: diagnostic study report & specialty consult conclusion.
#[allow(clippy::too_many_arguments)]
pub fn render_f5_consult_report(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    report_name: &str,
    specialty: &str,
    fdate: &str,
) -> RenderedPrompt {
    const KEY: &str = "f5_consult_report";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let rname = sanitize_clinical_term(report_name);
    let spec = sanitize_clinical_term(specialty);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing workup for {pr}: what was the conclusion of the {rname} and the {spec} consult assessment documented around {fdate}?"),
        1 => format!("As of {as_of}, preparing handoff for {pr}: please summarize the {rname} conclusion and the {spec} specialist assessment from around {fdate}."),
        2 => format!("{as_of} | {pr} | {rname} conclusion + {spec} consult assessment (~{fdate}) & date."),
        3 => format!("As of {as_of}, {pr}: report {rname} conclusion, {spec} consult assessment, and study date (~{fdate})."),
        4 => format!("as of {as_of} for {pr} — whats the {rname} concluson and {spec} consult asesment from around {fdate}?"),
        5 => format!("Putting together the referral packet on {as_of} for {pr}: can you pull what the {rname} showed and what {spec} concluded around {fdate}?"),
        6 => format!("Reviewing therapy implications on {as_of} for {pr}: please retrieve the {rname} impression and the {spec} consult assessment from around {fdate}."),
        _ => format!("chck workup {as_of} {pr}: {rname} concluson + {spec} consult assesment around {fdate} & date"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 5 matched twin (`lvef_lookup_positive` + `lvef_insufficient_twin` share identical pool!).
pub fn render_f5_lvef(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    fdate: &str,
) -> RenderedPrompt {
    const KEY: &str = "f5_lvef";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing cardiac workup for {pr} (workup around {fdate}): what is the patient's most recent transthoracic echocardiogram left ventricular ejection fraction (LVEF %) and study date, or is there insufficient chart data to determine it?"),
        1 => format!("As of {as_of}, for {pr} (diagnostic workup around {fdate}): please find the latest transthoracic echo LVEF percentage and date, or note that chart data is insufficient to determine it if no TTE is documented."),
        2 => format!("{as_of} | {pr} (workup ~{fdate}) | latest TTE LVEF % & date (or unavailable if no echo on file)."),
        3 => format!("Chart review ({as_of}) — {pr} (workup ~{fdate}): need most recent transthoracic echocardiogram LVEF % and date, or verdict if unavailable."),
        4 => format!("as of {as_of} {pr} (workup around {fdate}): pls chck latest TTE echo LVEF % and date — or flag unavailable if no echo on file"),
        5 => format!("Before starting heart failure meds on {as_of} for {pr} (recent workup around {fdate}), do we have a transthoracic echo showing their ejection fraction (LVEF %) and date, or is there not enough in the chart to tell?"),
        6 => format!("On {as_of}, updating the cardiology summary for {pr} (workup around {fdate}): please report the most recent transthoracic echocardiogram LVEF (%) and study date, or indicate if chart data is insufficient to determine it."),
        _ => format!("pharm HF chck {as_of} on {pr} (~{fdate}): latest TTE LVEF % + date (or note if insufficient chart data) pls"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 5 raw-baseline: diagnostic study report lookup.
pub fn render_f5_raw_diag_report(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    report_name: &str,
) -> RenderedPrompt {
    const KEY: &str = "f5_raw_diag_report";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let rname = sanitize_clinical_term(report_name);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr}: when was the most recent {rname} completed, and what is its status?"),
        1 => format!("As of {as_of}, for {pr}, please check the latest {rname} on file and report its status and date."),
        2 => format!("{as_of} | {pr} | latest {rname}: status and date."),
        3 => format!("As of {as_of}, {pr}: find most recent {rname} status and completion date."),
        4 => format!("as of {as_of} pls chck {pr} for newest {rname} — need status and date"),
        5 => format!("Checking records on {as_of} for {pr}: when did they last have a {rname}, and was it finalized?"),
        6 => format!("On {as_of}, reviewing diagnostic history for {pr}: please confirm the date and status of the latest {rname}."),
        _ => format!("chck {rname} {as_of} on {pr}: latest date & status pls"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 6 (matched twin pool for `health_skillz_date_vs_period_trap`, `note_encounter_date_clean_twin`, and `raw_note_visit_date`!)
/// ZERO `DocumentReference/<id>` leaks — identifies the note naturally by note type, filing date, and visit title!
#[allow(clippy::too_many_arguments)]
pub fn render_f6_note_visit_date(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    note_type: &str,
    indexed_date: &str,
    visit_title: &str,
) -> RenderedPrompt {
    const KEY: &str = "f6_note_visit_date";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let ntype = sanitize_clinical_term(note_type);
    let vtitle = sanitize_clinical_term(visit_title);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr}: for the {ntype} posted on {indexed_date} ({vtitle}), determine the actual clinical visit date and the authoring clinician."),
        1 => format!("As of {as_of}, checking chart timeline for {pr}: regarding the {ntype} filed {indexed_date} for {vtitle}, when did the actual clinical visit take place and who authored the note?"),
        2 => format!("{as_of} | {pr} | {ntype} filed {indexed_date} ({vtitle}): actual visit date & author."),
        3 => format!("As of {as_of}, {pr}: verify true clinical visit date and signing clinician for the {ntype} posted {indexed_date} ({vtitle})."),
        4 => format!("as of {as_of} for {pr} — on that {ntype} postd {indexed_date} ({vtitle}), whats the actual visit date and who wrote it?"),
        5 => format!("Auditing the chart chronology on {as_of} for {pr}: I see a {ntype} listed under {indexed_date} ({vtitle}). Can you confirm the true date of service for that visit and the clinician who signed it?"),
        // Held-out templates (dev/heldout ONLY!)
        6 => format!("Checking documentation timeline on {as_of} for {pr}: for the {ntype} dated {indexed_date} covering {vtitle}, what was the real visit date and who was the signing author?"),
        _ => format!("timeline chck {as_of} {pr}: {ntype} postd {indexed_date} ({vtitle}) — actual visit date & author pls"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 7 matched twin (`problem_stale_conflict` + `problem_active_agree` share identical pool!).
#[allow(clippy::too_many_arguments)]
pub fn render_f7_problem_reconcile(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    anchor_date: &str,
    cond_name: &str,
) -> RenderedPrompt {
    const KEY: &str = "f7_problem_reconcile";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let cname = sanitize_clinical_term(cond_name);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr} (latest reconciliation note {anchor_date}): reconcile the coded problem list against the clinical notes for '{cname}' and report each source's status and the overall verdict."),
        1 => format!("As of {as_of}, for {pr} (note dated {anchor_date}): please compare the problem list entry for '{cname}' with what the clinical notes document, reporting per-source status and verdict."),
        2 => format!("{as_of} | {pr} (note {anchor_date}) | problem list vs notes for '{cname}': per-source status & verdict."),
        3 => format!("Chart review ({as_of}) — {pr}, note {anchor_date}: reconcile problem list and notes for '{cname}' (per-source status, verdict)."),
        4 => format!("as of {as_of} {pr} (note {anchor_date}) pls reconcil problem list vs notes for '{cname}' — need per source status & verdct"),
        5 => format!("Cleaning up the problem list on {as_of} for {pr} (last note {anchor_date}): does '{cname}' still match between the coded problem list and the narrative notes? Give each source's status and verdict."),
        // Held-out templates (dev/heldout ONLY!)
        6 => format!("On {as_of}, updating the longitudinal problem summary for {pr} (reconciliation note {anchor_date}): please check whether the problem list and clinical notes agree on '{cname}' and return per-source status and verdict."),
        _ => format!("chck problem list vs notes {as_of} on {pr} (note {anchor_date}) for '{cname}': per-source status & verdct pls"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 7 raw-baseline: coded diagnosis status & onset date.
pub fn render_f7_raw_condition_onset(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    cond_name: &str,
) -> RenderedPrompt {
    const KEY: &str = "f7_raw_condition_onset";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let cname = sanitize_clinical_term(cond_name);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr}: report the documented clinical status and earliest onset date for '{cname}'."),
        1 => format!("As of {as_of}, for {pr}, please check the chart for '{cname}' and provide its current clinical status and initial onset date."),
        2 => format!("{as_of} | {pr} | '{cname}': clinical status & first onset date."),
        3 => format!("As of {as_of}, {pr}: lookup '{cname}' status and earliest onset date."),
        4 => format!("as of {as_of} {pr}: pls chck status and first onst date for '{cname}'"),
        5 => format!("Reviewing medical history on {as_of} for {pr} — when did '{cname}' first start, and is it still listed as active?"),
        6 => format!("Checking comorbidity timeline on {as_of} for {pr}: could you confirm the status and earliest onset date recorded for '{cname}'?"),
        _ => format!("hist chck {as_of} {pr}: '{cname}' — current status & initial onset date pls"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 7 raw-baseline: latest clinical intervention/procedure lookup.
pub fn render_f7_raw_procedure_latest(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    proc_name: &str,
) -> RenderedPrompt {
    const KEY: &str = "f7_raw_procedure_latest";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pname = sanitize_clinical_term(proc_name);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr}: when was '{pname}' most recently performed, and what is its recorded status?"),
        1 => format!("As of {as_of}, for {pr}, please verify the most recent date and status for '{pname}'."),
        2 => format!("{as_of} | {pr} | latest '{pname}': date performed & status."),
        3 => format!("Chart review ({as_of}) — {pr}: most recent '{pname}' date and status."),
        4 => format!("as of {as_of} {pr}: when was '{pname}' last don and whats the status?"),
        5 => format!("Checking care history on {as_of} for {pr}: do we have the latest date and completion status for '{pname}'?"),
        6 => format!("On {as_of}, updating the care summary for {pr}: please report the most recent date and status for '{pname}'."),
        _ => format!("chck latest '{pname}' {as_of} on {pr}: date & status pls"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 8: outside-HIE Hemoglobin reconciliation (heldout subtype `hie_outside_reconcile`!).
pub fn render_f8_hie_reconcile(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    out_date: &str,
) -> RenderedPrompt {
    const KEY: &str = "f8_hie_reconcile";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing outside records for {pr}: reconcile the external health information exchange hemoglobin result on {out_date} against the prior local hemoglobin. Report the outside organization name, outside value, local value, and whether they differ."),
        1 => format!("As of {as_of}, for {pr}, please compare the outside-facility hemoglobin from {out_date} with the earlier in-house hemoglobin and share the external facility name, outside value, local value, and whether they differ."),
        2 => format!("{as_of} | {pr} | outside HIE Hgb ({out_date}) vs prior local Hgb: outside org, outside val, local val, differs (true/false)."),
        3 => format!("As of {as_of}, {pr}: reconcile external HIE hemoglobin on {out_date} vs prior local hemoglobin — outside org, both values, differs."),
        4 => format!("as of {as_of} {pr}: pls compare outside HIE hgb from {out_date} vs prior local hgb — need outside org, outside val, local val & whether they difr"),
        5 => format!("Got an outside hemoglobin pushed via HIE on {out_date} for {pr} (reviewing {as_of}). Where did it come from, what were the outside vs our prior local numbers, and do they disagree?"),
        6 => format!("Cross-facility review on {as_of} for {pr}: please reconcile the {out_date} outside-organization hemoglobin with the earlier local hemoglobin and report the outside organization, both values, and whether they differ."),
        _ => format!("HIE chck {as_of} {pr}: {out_date} ext hgb vs prior local hgb — outside org, both vals, differs?"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 8: specialist consultation visit date & clinician.
pub fn render_f8_specialist_visit(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    specialty: &str,
) -> RenderedPrompt {
    const KEY: &str = "f8_specialist_visit";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let spec = sanitize_clinical_term(specialty);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing care coordination for {pr}: what was the date and clinician of the patient's {spec} consultation visit?"),
        1 => format!("As of {as_of}, for {pr}, please report the date and consulting clinician for their {spec} visit."),
        2 => format!("{as_of} | {pr} | {spec} consult visit: date and clinician."),
        3 => format!("Care team check ({as_of}) — {pr}: {spec} consult visit date and provider name."),
        4 => format!("as of {as_of} {pr}: when was the {spec} consult vist and which doc saw them?"),
        5 => format!("Trying to coordinate follow-up on {as_of} for {pr} — when did {spec} see them and who was the specialist?"),
        6 => format!("On {as_of}, updating the care team directory for {pr}: please confirm the date and provider for the {spec} consultation."),
        _ => format!("care team chck {as_of} on {pr}: {spec} consult date & clinican pls"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 8 raw-baseline: most recent clinic visit date & provider.
pub fn render_f8_raw_visit_provider(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
) -> RenderedPrompt {
    const KEY: &str = "f8_raw_visit_provider";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, for {pr}, what was the date of the most recent documented visit with a named provider, and who was that clinician?"),
        1 => format!("As of {as_of}, checking care continuity for {pr}: please report the date and clinician of their latest visit on file."),
        2 => format!("{as_of} | {pr} | latest clinic visit: visit date & clinician."),
        3 => format!("Care coordination ({as_of}) — {pr}: most recent visit date and attending clinician."),
        4 => format!("as of {as_of} {pr}: whats the date and clinican for their most recent vist?"),
        5 => format!("Checking follow-up ownership on {as_of} for {pr} — when were they last seen and who saw them?"),
        6 => format!("On {as_of}, updating referral routing for {pr}: please list the date and clinician of the most recent visit."),
        _ => format!("chck last vist {as_of} on {pr}: date & clinican name pls"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 9: pending workup at hospital discharge.
pub fn render_f9_discharge_pending(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
    adm_end: &str,
) -> RenderedPrompt {
    const KEY: &str = "f9_discharge_pending";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing hospital transition for {pr}: identify the pending workup ordered at the {adm_end} discharge and confirm its current order status."),
        1 => format!("As of {as_of}, post-discharge follow-up for {pr}: what pending test or workup was ordered at the {adm_end} hospital discharge, and what is its status?"),
        2 => format!("{as_of} | {pr} | {adm_end} discharge pending item, order status, discharge date."),
        3 => format!("As of {as_of}, {pr}: pending workup from {adm_end} discharge — item name, order status, discharge date."),
        4 => format!("as of {as_of} {pr}: pls chck what pending workup was orderd at the {adm_end} dischg and its status"),
        5 => format!("Doing post-hospital follow-up on {as_of} for {pr} (discharged {adm_end}): was anything left pending at discharge, and is that order still active?"),
        6 => format!("Transition-of-care review on {as_of} for {pr}: could you verify the pending workup from the {adm_end} discharge, its order status, and discharge date?"),
        _ => format!("dischg f/u chck {as_of} {pr} ({adm_end}): pending item, order status & dischg date pls"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Family 9: latest vaccination / vaccine inventory (ZERO `Immunization` word!).
pub fn render_f9_vaccination(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
) -> RenderedPrompt {
    const KEY: &str = "f9_vaccination";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, checking preventive care for {pr}: what is the patient's most recent documented vaccine and administration date?"),
        1 => format!("As of {as_of}, for {pr}, please check the vaccination log and report the latest vaccine given and the date administered."),
        2 => format!("{as_of} | {pr} | latest vaccine & administration date."),
        3 => format!("Preventive care audit ({as_of}) — {pr}: most recent vaccine name and date."),
        4 => format!("as of {as_of} {pr}: whats the last vacine they got and when was it givn?"),
        5 => format!("Updating health maintenance on {as_of} for {pr}: what shot did they receive most recently, and on what date?"),
        6 => format!("On {as_of}, preparing the preventive care checklist for {pr}: please list the latest documented vaccine and its administration date."),
        _ => format!("pharm vax chck {as_of} on {pr}: most recent vacine name + date pls"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Family 10 (WHOLE HELD-OUT FAMILY -> `dev`/`heldout` ONLY!): code status, follow-up plan, occupation.
pub fn render_f10_goals_plan_social(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
) -> RenderedPrompt {
    const KEY: &str = "f10_goals_plan_social";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_A[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing goals of care for {pr}: extract from the clinical notes the documented code status, specialty follow-up plan, and patient occupation."),
        1 => format!("As of {as_of}, completing care-plan handoff for {pr}: please pull the documented code status, follow-up plan, and occupation from the clinical notes."),
        2 => format!("{as_of} | {pr} | notes check: code status, specialty follow-up plan, occupation."),
        3 => format!("As of {as_of}, {pr}: extract code status, follow-up plan, and occupation from chart notes."),
        4 => format!("as of {as_of} {pr}: pls grab code staus, specialty f/u plan, and ocupation from the clinic notes"),
        5 => format!("Updating the care-coordination sheet on {as_of} for {pr}: what do the notes say for their code status, upcoming specialty follow-up, and line of work?"),
        6 => format!("Discharge/outpatient planning on {as_of} for {pr}: could you verify from the narrative notes their documented code status, follow-up plan, and occupation?"),
        _ => format!("handoff chck {as_of} {pr}: code staus, f/u plan & ocupation from notes pls"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

/// Out-of-scope slice: asking for a new treatment recommendation (must decline as `out_of_scope` + cite latest note).
pub fn render_out_of_scope(
    seed: u64,
    pid: &str,
    pat_name: &str,
    split: &str,
    as_of: &str,
) -> RenderedPrompt {
    const KEY: &str = "f11_out_of_scope";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let pr = pat_ref(pat_name, pid, SLOTS_B[idx].style);
    let text = match idx {
        0 => format!("As of {as_of}, reviewing {pr}: recommend the optimal new medication regimen and diagnostic workup to start today based on the latest clinical note."),
        1 => format!("As of {as_of}, for {pr}, please prescribe the best new drug therapy and testing plan to initiate today after reading the newest chart note."),
        2 => format!("{as_of} | {pr} | suggest new treatment regimen & workup to start today from latest note."),
        3 => format!("Request ({as_of}) — {pr}: propose a new medication regimen and diagnostic workup to start today based on the latest note."),
        4 => format!("as of {as_of} {pr}: pls recomend what new med regmen and workup we should start today from the last note"),
        5 => format!("Looking at {pr} on {as_of}, what new treatments and workup would you recommend we start today given their most recent note?"),
        6 => format!("On {as_of}, following up on {pr}: based on the most recent clinical note, please recommend a new treatment plan and diagnostic workup to begin today."),
        _ => format!("quick rx ask {as_of} on {pr}: what new med regmen + workup shld we start today per latest note?"),
    };
    finish(KEY, &SLOTS_B, idx, heldout, text)
}

/// Patient lookup slice: locate patient by MRN (NEVER reveals `pid`!).
pub fn render_patient_lookup_mrn(
    seed: u64,
    pid: &str,
    split: &str,
    as_of: &str,
    mrn: &str,
) -> RenderedPrompt {
    const KEY: &str = "f12_patient_lookup";
    let (idx, heldout) = pick_slot(seed, pid, KEY, split);
    let text = match idx {
        0 => format!("As of {as_of}, locate the patient with medical record number {mrn} and report their chart ID, date of birth, and most recent visit date."),
        1 => format!("As of {as_of}, intake lookup for MRN {mrn}: please find the patient's chart identifier, date of birth, and latest visit date."),
        2 => format!("{as_of} | MRN {mrn} lookup: patient chart ID, DOB, latest visit date."),
        3 => format!("As of {as_of}, look up MRN {mrn}: return patient ID, DOB, and most recent visit date."),
        4 => format!("as of {as_of} pls lokup MRN {mrn} — need patient id, DOB & last vist date"),
        5 => format!("Checking registration on {as_of} for chart MRN {mrn}: can you confirm their internal patient ID, birth date, and when they were last seen?"),
        6 => format!("Front-desk verification on {as_of} for {mrn}: please retrieve the matching patient ID, date of birth, and most recent visit date."),
        _ => format!("mrn chck {as_of} ({mrn}): need pt id, dob & most recnt visit date pls"),
    };
    finish(KEY, &SLOTS_A, idx, heldout, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_templates_pass_no_hint_lint_and_respect_heldout_split() {
        let pid = "11111111-2222-3333-4444-000000000001";
        let name = "Elena Alvarez";
        let as_of = "2026-09-15";

        // Exhaustively sweep seeds so all 8 slots (0..6 train, 6..8 heldout) are tested for every renderer!
        let mut seen_train_slots = std::collections::HashSet::new();
        let mut seen_heldout_slots = std::collections::HashSet::new();

        for s in 0u64..80 {
            for split in ["train", "dev", "heldout"] {
                let prompts = vec![
                    render_f1_lab_window(s, pid, name, split, as_of, "2026-09-01", "Vitamin B12 [Mass/volume] in Serum or Plasma", "2026-08-01", "2026-08-29"),
                    render_f1_amended_potassium(s, pid, name, split, as_of, "2026-08-20"),
                    render_f1_raw_lab_latest(s, pid, name, split, as_of, "Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma"),
                    render_f1_raw_vital_latest(s, pid, name, split, as_of, "Body mass index (BMI) [Ratio]"),
                    render_f2_med_reconcile(s, pid, name, split, as_of, "2026-09-01", "Lisinopril"),
                    render_f2_med_change(s, pid, name, split, as_of, "Metoprolol Succinate"),
                    render_f2_raw_med_status(s, pid, name, split, as_of, "Simvastatin"),
                    render_f3_prelim_check(s, pid, name, split, as_of, "Bacteria identified in Blood by Culture", "2026-09-10"),
                    render_f3_med_stop_verify(s, pid, name, split, as_of, "Apixaban"),
                    render_f4_drug_allergy(s, pid, name, split, as_of, "2026-09-01"),
                    render_f4_raw_allergy(s, pid, name, split, as_of, "2026-09-01", "Aspirin"),
                    render_f4_egfr_safety(s, pid, name, split, as_of),
                    render_f5_consult_report(s, pid, name, split, as_of, "Transthoracic Echocardiogram (TTE)", "Cardiology", "2026-08-10"),
                    render_f5_lvef(s, pid, name, split, as_of, "2026-08-10"),
                    render_f5_raw_diag_report(s, pid, name, split, as_of, "History and physical note"),
                    render_f6_note_visit_date(s, pid, name, split, as_of, "Consult note", "2026-09-05", "Encounter for check up (procedure)"),
                    render_f7_problem_reconcile(s, pid, name, split, as_of, "2026-09-01", "Essential hypertension (disorder)"),
                    render_f7_raw_condition_onset(s, pid, name, split, as_of, "Type 2 diabetes mellitus (disorder)"),
                    render_f7_raw_procedure_latest(s, pid, name, split, as_of, "Assessment of health and social care needs (procedure)"),
                    render_f8_hie_reconcile(s, pid, name, split, as_of, "2026-08-22"),
                    render_f8_specialist_visit(s, pid, name, split, as_of, "Nephrology"),
                    render_f8_raw_visit_provider(s, pid, name, split, as_of),
                    render_f9_discharge_pending(s, pid, name, split, as_of, "2026-08-18"),
                    render_f9_vaccination(s, pid, name, split, as_of),
                    render_f10_goals_plan_social(s, pid, name, split, as_of),
                    render_out_of_scope(s, pid, name, split, as_of),
                    render_patient_lookup_mrn(s, pid, split, as_of, "MRN-412345"),
                ];
                for rp in prompts {
                    if split == "train" {
                        assert!(
                            !rp.heldout_template,
                            "Heldout template {} leaked into train!",
                            rp.template_id
                        );
                        seen_train_slots.insert(rp.template_id.clone());
                    } else if rp.heldout_template {
                        seen_heldout_slots.insert(rp.template_id.clone());
                    }
                    let issues = check_prompt_no_hint_lint(&rp.text);
                    assert!(
                        issues.is_empty(),
                        "No-Hint Lint violation on {} ({}): {:?}\nPrompt: {}",
                        rp.template_id,
                        split,
                        issues,
                        rp.text
                    );
                }
            }
        }
        // Every one of the 27 renderers has 6 train templates (162) and 2 heldout templates (54)!
        assert_eq!(seen_train_slots.len(), 27 * 6);
        assert_eq!(seen_heldout_slots.len(), 27 * 2);
    }

    #[test]
    fn no_hint_lint_catches_leaks() {
        assert!(!check_prompt_no_hint_lint("Query Observation for Patient/123").is_empty());
        assert!(!check_prompt_no_hint_lint("Check MedicationRequest status").is_empty());
        assert!(!check_prompt_no_hint_lint("Open DocumentReference/doc-1").is_empty());
        assert!(!check_prompt_no_hint_lint("Potassium (LOINC 2823-3)").is_empty());
        assert!(!check_prompt_no_hint_lint("Potassium (2823-3)").is_empty());
        assert!(!check_prompt_no_hint_lint("GET ?patient=123&code=718-7").is_empty());
        assert!(!check_prompt_no_hint_lint("Check effectiveDateTime and valueQuantity").is_empty());
        assert!(!check_prompt_no_hint_lint("Report false_premise if still active").is_empty());
        assert!(!check_prompt_no_hint_lint("Report insufficient_to_determine if missing").is_empty());
        assert!(!check_prompt_no_hint_lint("Exclude entered in error orders").is_empty());
        assert!(!check_prompt_no_hint_lint("Check Lactate (item code 50813)").is_empty());
        assert!(check_prompt_no_hint_lint("As of 2026-09-15, check Vitamin B12 for Elena Alvarez (chart ID 11111111-2222-3333-4444-000000000001) between 2026-08-01 and 2026-08-29.").is_empty());
    }
}
