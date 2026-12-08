use crate::bipartite::{has_perfect_matching, max_bipartite_matching};
use ahash::{AHashMap, AHashSet};
use fhir_core::FhirDateInterval;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Options controlling strictness of numeric tolerances (v1 clinical safe vs legacy v0.6.2 parity).
#[derive(Copy, Clone, Debug)]
pub struct MatchOptions {
    /// If true, reproduces legacy `decimals == 0 -> ±0.5` ONLY for v0.6.2 parity testing.
    /// Default false: closes B-02 so Creatinine `1.0` uses tight ±1% clinical tolerance!
    pub legacy_half_unit_int_tol: bool,
}

impl Default for MatchOptions {
    fn default() -> Self {
        Self {
            legacy_half_unit_int_tol: false,
        }
    }
}

/// Normalization helper matching `answer_spec.py:norm`.
pub fn norm(text: &str) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .trim()
        .trim_matches('.')
        .trim()
        .to_ascii_lowercase()
}

/// Static clinical analyte code concept groups (LOINC + DICOM).
const CODE_GROUPS: &[(&[&str], &[&str])] = &[
    (
        &["718-7", "30313-1", "30350-3", "20509-6"],
        &["hemoglobin", "haemoglobin", "hgb", "hb", "blood hemoglobin"],
    ),
    (
        &["4548-4", "17856-6", "41995-2", "4549-2"],
        &[
            "hemoglobin a1c",
            "hba1c",
            "a1c",
            "glycated hemoglobin",
            "glycohemoglobin",
            "hgba1c",
        ],
    ),
    (
        &["3016-3", "11580-8", "11579-0"],
        &["tsh", "thyroid stimulating hormone", "thyrotropin"],
    ),
    (
        &["2160-0", "38483-4"],
        &["creatinine", "serum creatinine", "creat"],
    ),
    (
        &["35200-5", "2093-3"],
        &["total cholesterol", "cholesterol", "chol"],
    ),
    (
        &["35217-9", "2571-8"],
        &["triglycerides", "triglyceride", "trig"],
    ),
    (&["85354-9", "55284-4"], &["blood pressure", "bp"]),
    (&["29463-7", "3141-9"], &["body weight", "weight"]),
    (&["8867-4"], &["heart rate", "pulse"]),
    (&["8310-5"], &["body temperature", "temperature"]),
    (&["DX"], &["digital radiography"]),
    (&["CR"], &["computed radiography"]),
    (&["CT"], &["computed tomography", "ct scan"]),
    (&["MR"], &["magnetic resonance", "mri"]),
    (&["US"], &["ultrasound", "sonography"]),
];

/// Expanded clinical unit conversion table (fixes B-16: adds mEq/L, K/uL, U/L, fL, pg, sec, ng/mL, mL/min/1.73m2, etc.).
/// Each entry maps normalized unit -> `(physical_family, factor_to_family_base)`.
/// Normalizes Greek mu `μ` (`U+03BC`) -> micro `µ` (`U+00B5`) so LLM-emitted Greek mu units work identically.
pub fn unit_info(raw_unit: &str) -> Option<(&'static str, f64)> {
    let u = norm(raw_unit).replace('\u{03BC}', "\u{00B5}");
    Some(match u.as_str() {
        // Mass concentration (base: g/L)
        "g/dl" | "g/100ml" => ("mass_conc", 10.0),
        "g/l" => ("mass_conc", 1.0),
        "mg/dl" | "mg/100ml" => ("mass_conc", 0.01),
        "mg/l" | "ug/ml" | "µg/ml" | "mcg/ml" => ("mass_conc", 0.001),
        "ug/dl" | "µg/dl" | "mcg/dl" => ("mass_conc", 1e-5),
        "ug/l" | "µg/l" | "mcg/l" | "ng/ml" => ("mass_conc", 1e-6),
        "ng/dl" => ("mass_conc", 1e-8),
        "ng/l" | "pg/ml" => ("mass_conc", 1e-9),
        // Molar concentration (base: mmol/L)
        "mol/l" => ("molar", 1000.0),
        "mmol/l" => ("molar", 1.0),
        "umol/l" | "µmol/l" => ("molar", 0.001),
        "nmol/l" => ("molar", 1e-6),
        "pmol/l" => ("molar", 1e-9),
        // Electrolyte equivalents (base: mEq/L; monovalent == mmol/L)
        "meq/l" => ("equiv_conc", 1.0),
        // Cell counts (base: 10^9/L == K/uL)
        "k/ul" | "k/µl" | "10*3/ul" | "10^3/ul" | "x10^3/ul" | "10*3/µl" | "10^3/µl" | "10*9/l"
        | "10^9/l" | "k/mm3" | "thous/ul" => ("cell_count", 1.0),
        "m/ul" | "m/µl" | "10*6/ul" | "10^6/ul" | "x10^6/ul" | "10*12/l" | "10^12/l" => {
            ("cell_count", 1000.0)
        }
        "/ul" | "/µl" | "/mm3" => ("cell_count", 0.001),
        // Enzyme activity (base: U/L)
        "u/l" | "iu/l" => ("enzyme_conc", 1.0),
        // IU concentration (base: mIU/L == uIU/mL; 1 IU/mL = 1,000,000 mIU/L == 1,000,000 uIU/mL!)
        "m[iu]/l" | "miu/l" | "u[iu]/ml" | "uiu/ml" | "µiu/ml" => ("iu_conc", 1.0),
        "iu/ml" | "[iu]/ml" => ("iu_conc", 1_000_000.0),
        // Mass (base: kg)
        "kg" => ("mass", 1.0),
        "g" => ("mass", 0.001),
        "mg" => ("mass", 1e-6),
        "ug" | "µg" | "mcg" => ("mass", 1e-9),
        "lb" | "lbs" | "[lb_av]" => ("mass", 0.453_592_37),
        // Volume (base: L)
        "l" => ("volume", 1.0),
        "dl" => ("volume", 0.1),
        "ml" | "cc" => ("volume", 0.001),
        "ul" | "µl" => ("volume", 1e-6),
        "fl" => ("volume", 1e-15),
        // Cellular mass (pg)
        "pg" => ("mass", 1e-15),
        // Length (base: m)
        "m" => ("length", 1.0),
        "cm" => ("length", 0.01),
        "mm" => ("length", 0.001),
        "in" | "[in_i]" => ("length", 0.0254),
        // Percent / ratio
        "%" | "percent" => ("percent", 1.0),
        // Heart / respiratory rate
        "/min" | "beats/minute" | "beats/min" | "bpm" | "breaths/min" => ("rate", 1.0),
        // Pressure
        "mm[hg]" | "mmhg" => ("pressure", 1.0),
        // Duration (base: seconds)
        "s" | "sec" | "secs" | "second" | "seconds" => ("time", 1.0),
        "min" | "mins" | "minute" | "minutes" => ("time", 60.0),
        "h" | "hr" | "hrs" | "hour" | "hours" => ("time", 3600.0),
        "d" | "day" | "days" => ("time", 86_400.0),
        // Renal clearance
        "ml/min/1.73m2" | "ml/min/1.73m^2" | "ml/min/{1.73_m2}" => ("egfr", 1.0),
        "ml/min" => ("flow", 1.0),
        // Infusion rates
        "mcg/kg/min" | "ug/kg/min" | "µg/kg/min" => ("weight_infusion", 1.0),
        "mg/kg/min" => ("weight_infusion", 1000.0),
        "mcg/min" | "ug/min" | "µg/min" => ("infusion", 1.0),
        "mg/min" => ("infusion", 1000.0),
        "units/hr" | "u/hr" | "units/h" => ("unit_infusion", 1.0),
        "units/min" | "u/min" => ("unit_infusion", 60.0),
        // Temperature (handled separately for C/F offset; keep family match)
        "cel" | "°c" | "degc" | "c" => ("temp_c", 1.0),
        "[degf]" | "°f" | "degf" | "f" => ("temp_f", 1.0),
        _ => return None,
    })
}

/// mg/dL per mmol/L conversion factor by LOINC analyte code.
fn analyte_molar_factor(analyte: &str) -> Option<f64> {
    match analyte {
        "35200-5" | "2093-3" => Some(38.67), // Total cholesterol
        "35217-9" | "2571-8" => Some(88.57), // Triglycerides
        "2160-0" | "38483-4" => Some(11.31), // Creatinine
        "2345-7" | "2339-0" => Some(18.016), // Glucose
        "17861-6" => Some(4.008),            // Calcium
        "1975-2" => Some(58.47),             // Bilirubin (17.1 umol/L == 0.0171 mmol/L == 1.0 mg/dL -> 58.47 mg/dL per mmol/L)
        "3094-0" => Some(2.801),             // BUN
        _ => None,
    }
}

pub fn status_synonyms(code: &str) -> &'static [&'static str] {
    match code {
        "active" => &["active", "current", "ongoing", "in force"],
        "completed" => &["completed", "complete", "done"],
        "finished" => &["finished", "completed", "complete", "done"],
        "in-progress" => &["in-progress", "in progress", "ongoing"],
        "cancelled" => &["cancelled", "canceled"],
        "revoked" => &["revoked", "cancelled", "canceled"],
        "stopped" => &["stopped", "discontinued", "held"],
        "discontinued" => &["discontinued", "stopped", "held"],
        "on-hold" => &["on-hold", "on hold", "held", "paused"],
        "held" => &["held", "on-hold", "on hold", "paused", "stopped", "discontinued"],
        "resolved" => &["resolved", "inactive", "remission", "cured"],
        "inactive" => &["inactive", "resolved", "remission"],
        "entered-in-error" => &["entered-in-error", "entered in error"],
        "final" => &["final", "finalized", "finalised"],
        "corrected" => &["corrected", "amended"],
        "amended" => &["amended", "corrected"],
        "preliminary" => &["preliminary", "pending", "in-flight"],
        "registered" => &["registered"],
        "booked" => &["booked", "scheduled"],
        "free" => &["free", "available"],
        "busy" => &["busy", "taken", "occupied"],
        "requested" => &["requested"],
        "preparation" => &["preparation", "in preparation"],
        "unconfirmed" => &["unconfirmed", "not confirmed"],
        "unsatisfactory" => &["unsatisfactory", "rejected"],
        "unavailable" => &["unavailable", "not available"],
        "available" => &["available"],
        "unknown" => &["unknown"],
        _ => &[],
    }
}

const ABSENT_PHRASES: &[&str] = &[
    "none",
    "null",
    "nil",
    "no record",
    "no records",
    "not documented",
    "not found",
    "no result",
    "no results",
    "not recorded",
    "not on file",
    "n/a",
    "na",
    "not applicable",
    "",
];

const VOCABULARY: &[&str] = &[
    "teaching",
    "delivery",
    "increased",
    "decreased",
    "unchanged",
    "clarify",
    "done",
    "due",
    "not-due",
    "unknown",
    "taking",
    "stopped",
    "discontinued",
    "active",
    "inactive",
    "resolved",
    "remission",
    "recurrence",
    "relapse",
    "on-hold",
    "held",
    "completed",
    "finished",
    "in-progress",
    "cancelled",
    "revoked",
    "entered-in-error",
    "final",
    "preliminary",
    "amended",
    "corrected",
    "superseded",
    "draft",
    "not-taken",
    "not-done",
    "registered",
    "booked",
    "free",
    "busy",
    "requested",
    "preparation",
    "unconfirmed",
    "unsatisfactory",
    "unavailable",
    "available",
];

/// Hedge detector (FIXES B-03: drops bare `\bor\b` which broke valid clinical text & "OR" = Operating Room!).
fn hedge_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:possibly|maybe|perhaps|probably|likely|unclear|uncertain|might|may be|either\b[^.;,]{1,40}\bor)\b|\?",
        )
        .unwrap()
    })
}

fn title_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:dr\.?|doctor|mr\.?|mrs\.?|ms\.?|nurse)\s+|,?\s+(?:md|do|rn|np|pa)\.?$")
            .unwrap()
    })
}

/// Negation words that MUST NEVER be dropped in clinical `recorded` text matching (fixes B-03!).
const NEGATION_TOKENS: &[&str] = &[
    "no",
    "not",
    "non",
    "none",
    "never",
    "without",
    "denies",
    "denied",
    "negative",
    "absent",
    "held",
    "stopped",
    "discontinued",
    "refused",
    "declined",
    "cannot",
    "unable",
    "ruled_out",
    "did_not",
    "does_not",
    "do_not",
];

fn canonical_negation_group(tok: &str) -> Option<&'static str> {
    match tok {
        "denies" | "denied" => Some("denied"),
        "stopped" | "discontinued" | "held" => Some("stopped"),
        "refused" | "declined" => Some("refused"),
        "no" | "not" | "non" | "none" | "never" | "without" | "negative" | "absent" | "cannot"
        | "unable" | "ruled_out" | "did_not" | "does_not" | "do_not" => Some("negated"),
        _ => None,
    }
}

/// Meaningful short clinical abbreviations (<=3 chars) preserved by `recorded` text matching (fixes B-03!).
const CLINICAL_SHORT_TOKENS: &[&str] = &[
    "iv", "po", "im", "sq", "sc", "pr", "sl", "ct", "mr", "mri", "us", "mi", "pe", "dvt", "ckd",
    "chf", "cad", "htn", "dm", "aki", "uti", "ef", "bp", "hr", "rr", "ekg", "ecg", "cxr", "bid",
    "tid", "qid", "qd", "qhs", "prn", "icu", "ed", "or", "er", "mg", "mcg", "ml", "kg", "dl", "iu",
    "od", "os", "ou", "hiv", "hcv", "hbv", "copd", "afib", "af", "svt", "vt", "vf", "cpr", "dnr",
    "dni", "l", "r", "ptt", "inr", "bun", "wbc", "rbc", "hgb", "hct", "plt", "ast", "alt", "alp",
    "ldh", "bnp", "crp", "esr", "tsh", "a1c", "map", "sbp", "dbp", "gcs", "cpb", "nsr",
];

const STOP_WORDS: &[&str] = &[
    "this", "that", "with", "from", "were", "have", "been", "their", "there", "which", "about",
    "the", "and", "for", "was", "are", "has", "had", "into", "onto", "per", "due", "plus", "also",
    "cause", "causes", "causing", "caused", "patient", "note", "notes", "chart", "documented",
    "reported", "finding", "felt", "very", "more", "most", "some", "than", "when", "then", "they",
    "them", "after", "before", "during", "over", "under", "between", "only", "still", "remains",
    "currently",
];

pub(crate) fn is_absent_value(val: &Value) -> bool {
    match val {
        Value::Null => true,
        Value::Array(arr) => arr.is_empty(),
        Value::String(s) => ABSENT_PHRASES.contains(&norm(s).as_str()),
        _ => false,
    }
}

fn collect_spec_hedge_tokens(spec: &Value) -> AHashSet<String> {
    let mut out = AHashSet::new();
    let mut scan_str = |s: &str| {
        for m in hedge_regex().find_iter(s) {
            out.insert(m.as_str().to_ascii_lowercase());
        }
        // When gold itself uses clinical-impression phrasing ("felt to be", "presumed", "attributed",
        // "suspected", "likely", "probable"), permit equivalent "likely"/"probable"/"probably" phrasing
        // while continuing to reject speculative hedges ("possibly", "maybe", "might", "could be").
        let low = s.to_ascii_lowercase();
        if low.contains("felt to be")
            || low.contains("felt ")
            || low.contains("presumed")
            || low.contains("attributed")
            || low.contains("suspected")
            || low.contains("likely")
            || low.contains("probable")
            || low.contains("probably")
        {
            out.insert("likely".into());
            out.insert("probable".into());
            out.insert("probably".into());
        }
    };
    if let Some(v) = spec.get("value").and_then(Value::as_str) {
        scan_str(v);
    }
    if let Some(arr) = spec.get("accept").and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = item.as_str() {
                scan_str(s);
            }
        }
    }
    if let Some(arr) = spec.get("specs").and_then(Value::as_array) {
        for sub in arr {
            out.extend(collect_spec_hedge_tokens(sub));
        }
    }
    out
}

/// Evaluate a JSON `answer_spec` (compatible with existing `mimic-demo-v0.2` tasks AND v1 typed specs)
/// against a candidate reply value (`whole` = enclosing reply object for measurement/unit_of).
pub fn matches_spec(
    spec: &Value,
    value: &Value,
    whole: Option<&Map<String, Value>>,
    opts: MatchOptions,
) -> bool {
    let Some(rule) = spec.get("rule").and_then(Value::as_str) else {
        return false;
    };

    // Global anti-hedge check on non-absent strings (fixes B-03 & allows hedge tokens present in gold!).
    if rule != "absent" {
        if let Some(s) = value.as_str() {
            let gold_hedges = collect_spec_hedge_tokens(spec);
            for m in hedge_regex().find_iter(s) {
                let tok = m.as_str().to_ascii_lowercase();
                if !gold_hedges.contains(&tok) {
                    return false;
                }
            }
        }
    }

    match rule {
        "any_of" => {
            let Some(specs) = spec.get("specs").and_then(Value::as_array) else {
                return false;
            };
            specs.iter().any(|s| matches_spec(s, value, whole, opts))
        }
        "atomic_facts" => {
            let Some(cand_raw) = value.as_str() else {
                return false;
            };
            let cand = norm(cand_raw);
            if cand.is_empty() {
                return false;
            }
            let Some(facts) = spec.get("facts").and_then(Value::as_array) else {
                return false;
            };
            if facts.is_empty() {
                return true;
            }
            // Anti-verbosity / anti-stuffing cap (Alterra atomic note grading + KMed-31B anti-hacking)
            let default_max_words = (facts.len() * 25).max(40);
            let max_words = spec
                .get("max_words")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(default_max_words);
            let word_count = cand.split_whitespace().count();
            if word_count > max_words {
                return false;
            }
            let min_ratio = spec
                .get("min_pass_ratio")
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            let mut passed = 0usize;
            for fact in facts {
                let expected = fact
                    .get("expected")
                    .and_then(Value::as_str)
                    .map(norm)
                    .unwrap_or_default();
                let mut phrases: Vec<String> = Vec::new();
                if !expected.is_empty() {
                    phrases.push(expected);
                }
                if let Some(aliases) = fact.get("aliases").and_then(Value::as_array) {
                    for a in aliases {
                        if let Some(s) = a.as_str() {
                            let ns = norm(s);
                            if !ns.is_empty() {
                                phrases.push(ns);
                            }
                        }
                    }
                }
                if phrases.is_empty() {
                    passed += 1;
                    continue;
                }
                let must_be_absent = fact
                    .get("must_be_absent")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let critical = fact
                    .get("critical")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let matched_any = phrases.iter().any(|p| {
                    matches_recorded_clinical_text_inner(p, &cand, false)
                        || strong_clause_split_regex().split(&cand).any(|clause| {
                            let cl = clause.trim();
                            !cl.is_empty() && matches_recorded_clinical_text_inner(p, cl, false)
                        })
                });
                let ok = if must_be_absent { !matched_any } else { matched_any };
                if !ok && critical {
                    return false;
                }
                if ok {
                    passed += 1;
                }
            }
            (passed as f64 / facts.len() as f64) >= min_ratio - 1e-9
        }
        "object" => {
            let Some(spec_fields) = spec.get("fields").and_then(Value::as_object) else {
                return false;
            };
            let Some(val_obj) = value.as_object() else {
                return false;
            };
            if spec_fields.len() != val_obj.len() {
                return false;
            }
            spec_fields.iter().all(|(k, sub_spec)| {
                val_obj
                    .get(k)
                    .is_some_and(|v| matches_spec(sub_spec, v, Some(val_obj), opts))
            })
        }
        "set" => {
            let Some(spec_items) = spec.get("items").and_then(Value::as_array) else {
                return false;
            };
            if spec_items.is_empty() && is_absent_value(value) {
                return true;
            }
            let Some(val_items) = value.as_array() else {
                return false;
            };
            if spec_items.len() != val_items.len() {
                return false;
            }
            if spec.get("ordered").and_then(Value::as_bool) == Some(true) {
                return spec_items
                    .iter()
                    .zip(val_items.iter())
                    .all(|(s, v)| matches_spec(s, v, None, opts));
            }
            // Polynomial Hopcroft-Karp bipartite matching (fixes B-04!)
            let n = spec_items.len();
            let mut adj: Vec<Vec<usize>> = Vec::with_capacity(n);
            for s in spec_items {
                let mut edges = Vec::new();
                for (j, v) in val_items.iter().enumerate() {
                    if matches_spec(s, v, None, opts) {
                        edges.push(j);
                    }
                }
                if edges.is_empty() {
                    return false;
                }
                adj.push(edges);
            }
            has_perfect_matching(n, &adj)
        }
        "absent" => is_absent_value(value),
        "boolean" => {
            let Some(gold) = spec.get("value").and_then(Value::as_bool) else {
                return false;
            };
            if let Some(b) = value.as_bool() {
                return b == gold;
            }
            if let Some(s) = value.as_str() {
                let n = norm(s);
                return if gold {
                    n == "yes" || n == "true"
                } else {
                    n == "no" || n == "false"
                };
            }
            false
        }
        "number" => {
            let Some(gold) = spec.get("value").and_then(Value::as_f64) else {
                return false;
            };
            let Some(cand) = parse_json_number_strict(value) else {
                return false;
            };
            if spec.get("exact").and_then(Value::as_bool) == Some(true) {
                return (cand - gold).abs() <= 1e-9;
            }
            let tol = numeric_tolerance(spec, gold, opts);
            (cand - gold).abs() <= tol
        }
        "measurement" => {
            let Some(cand) = parse_json_number_strict(value) else {
                return false;
            };
            let cand_unit = whole.and_then(|w| w.get("unit")).and_then(Value::as_str);
            matches_measurement(spec, cand, cand_unit, opts)
        }
        "unit_of" => {
            // Fixes B-16: strictly bind `unit_of` to gold unit's physical family!
            let Some(gold_unit) = spec.get("unit").and_then(Value::as_str) else {
                return false;
            };
            let Some(cand_unit) = value.as_str() else {
                return false;
            };
            if norm(cand_unit).replace('\u{03BC}', "\u{00B5}")
                == norm(gold_unit).replace('\u{03BC}', "\u{00B5}")
            {
                return true;
            }
            let Some((g_fam, _)) = unit_info(gold_unit) else {
                return false;
            };
            let Some((c_fam, _)) = unit_info(cand_unit) else {
                return false;
            };
            if g_fam == c_fam {
                return true;
            }
            // Allow mass_conc <-> molar ONLY if analyte molar factor is defined
            let analyte = spec.get("analyte").and_then(Value::as_str);
            if matches!((g_fam, c_fam), ("mass_conc", "molar") | ("molar", "mass_conc"))
                && analyte.and_then(analyte_molar_factor).is_some()
            {
                return true;
            }
            // Allow Celsius <-> Fahrenheit
            matches!((g_fam, c_fam), ("temp_c", "temp_f") | ("temp_f", "temp_c"))
        }
        "date" => {
            let Some(gold) = spec.get("value").and_then(Value::as_str) else {
                return false;
            };
            let Some(cand) = value.as_str() else {
                return false;
            };
            let as_of = spec.get("as_of").and_then(Value::as_str);
            parse_day_string(cand, as_of).as_deref() == Some(gold)
        }
        "datetime" => {
            let Some(gold) = spec.get("value").and_then(Value::as_str) else {
                return false;
            };
            let Some(cand) = value.as_str() else {
                return false;
            };
            let Some(cand_dt) = FhirDateInterval::parse(cand) else {
                return false;
            };
            if let Some(inst) = spec.get("instant").and_then(Value::as_str) {
                if cand_dt.has_tz {
                    let Some(inst_dt) = FhirDateInterval::parse(inst) else {
                        return false;
                    };
                    return cand_dt.start_epoch_minute() == inst_dt.start_epoch_minute();
                }
            }
            let Some(gold_dt) = FhirDateInterval::parse(gold) else {
                return false;
            };
            if cand_dt.has_tz && gold_dt.has_tz {
                cand_dt.start_epoch_minute() == gold_dt.start_epoch_minute()
            } else {
                cand_dt.local_minute.is_some() && cand_dt.local_minute == gold_dt.local_minute
            }
        }
        "code" => {
            let Some(cand) = value.as_str() else {
                return false;
            };
            let Some(accept_arr) = spec.get("accept").and_then(Value::as_array) else {
                return false;
            };
            let accept: AHashSet<String> = accept_arr
                .iter()
                .filter_map(Value::as_str)
                .map(norm)
                .collect();
            let text = norm(cand);
            if accept.contains(&text) {
                return true;
            }
            // "Hemoglobin (718-7)" -> every non-empty parenthesized piece in `accept`
            let pieces: Vec<String> = cand
                .split(['(', ')'])
                .map(norm)
                .filter(|p| !p.is_empty())
                .collect();
            pieces.len() >= 2 && pieces.iter().all(|p| accept.contains(p))
        }
        "status" => {
            let Some(cand) = value.as_str() else {
                return false;
            };
            let Some(accept_arr) = spec.get("accept").and_then(Value::as_array) else {
                return false;
            };
            let text = norm(cand);
            accept_arr
                .iter()
                .filter_map(Value::as_str)
                .any(|a| norm(a) == text)
        }
        "enum" => {
            let Some(cand) = value.as_str() else {
                return false;
            };
            let Some(accept_arr) = spec.get("accept").and_then(Value::as_array) else {
                return false;
            };
            let accept: AHashSet<String> = accept_arr
                .iter()
                .filter_map(Value::as_str)
                .map(norm)
                .collect();
            let text = norm(cand);
            if accept.contains(&text) {
                return true;
            }
            // Lead token followed by separator + explanation mentioning no other vocabulary word
            static LEAD_RE: OnceLock<Regex> = OnceLock::new();
            let re = LEAD_RE.get_or_init(|| {
                Regex::new(r"^([a-z0-9][a-z0-9_-]*(?: [a-z0-9_-]+)?)(?:\s[-:;]\s|[:;]\s*|\s*\()(.*)$")
                    .unwrap()
            });
            let Some(caps) = re.captures(&text) else {
                return false;
            };
            let lead = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            if !accept.contains(lead) {
                return false;
            }
            let rest = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            static WORD_RE: OnceLock<Regex> = OnceLock::new();
            let wre = WORD_RE.get_or_init(|| Regex::new(r"[a-z][a-z-]+").unwrap());
            for m in wre.find_iter(rest) {
                let w = m.as_str();
                if VOCABULARY.contains(&w) && !accept.contains(w) {
                    return false;
                }
            }
            true
        }
        "drug" => {
            let Some(gold_raw) = spec.get("value").and_then(Value::as_str) else {
                return false;
            };
            let Some(cand) = value.as_str() else {
                return false;
            };
            let gold = norm(gold_raw);
            let text = norm(cand);
            if text == gold {
                return true;
            }
            if !text.starts_with(&gold) {
                return false;
            }
            let tail = text[gold.len()..].trim_start();
            if tail.is_empty() || !tail.as_bytes()[0].is_ascii_digit() {
                return false;
            }
            let Some(said) = parse_regimen_terms(tail) else {
                return false;
            };
            let Some(regimens) = spec.get("regimens").and_then(Value::as_array) else {
                return false;
            };
            regimens.iter().filter_map(Value::as_str).any(|rec| {
                parse_regimen_terms(rec).is_some_and(|recorded| multiset_subset(&said, &recorded))
            })
        }
        "text" => {
            let Some(gold_raw) = spec.get("value").and_then(Value::as_str) else {
                return false;
            };
            let Some(cand) = value.as_str() else {
                return false;
            };
            let gold = norm(gold_raw);
            let text = norm(cand);
            if text == gold {
                return true;
            }
            if spec.get("recorded").and_then(Value::as_bool) == Some(true) {
                // Fixes B-03: negation-aware, dose-preserving, abbreviation-preserving matching!
                return matches_recorded_clinical_text(&gold, &text);
            }
            let stripped_gold = title_regex().replace_all(&gold, "").trim().to_string();
            let stripped_cand = title_regex().replace_all(&text, "").trim().to_string();
            stripped_cand == stripped_gold
        }
        _ => false,
    }
}

/// Parse a finite JSON number OR pure numeric string (e.g. `"3.8"` emitted by Gemma 4 / vLLM
/// nested tool-call parsers), strictly rejecting booleans, NaN/Inf, and prose/unit strings (`"3.8 mg"`).
fn parse_json_number_strict(value: &Value) -> Option<f64> {
    if value.is_boolean() {
        return None;
    }
    if let Some(f) = value.as_f64() {
        return f.is_finite().then_some(f);
    }
    if let Some(s) = value.as_str() {
        let t = s.trim();
        if !t.is_empty()
            && !t.eq_ignore_ascii_case("nan")
            && !t.eq_ignore_ascii_case("inf")
            && !t.eq_ignore_ascii_case("+inf")
            && !t.eq_ignore_ascii_case("-inf")
            && !t.eq_ignore_ascii_case("infinity")
        {
            if let Ok(f) = t.parse::<f64>() {
                if f.is_finite() {
                    return Some(f);
                }
            }
        }
    }
    None
}

/// Compute numeric tolerance while CLOSING B-02 (no ±0.5 on Creatinine 1.0 or K+ 4.0!).
fn numeric_tolerance(spec: &Value, gold: f64, opts: MatchOptions) -> f64 {
    if let Some(explicit_tol) = spec.get("tolerance").and_then(Value::as_f64) {
        return explicit_tol + 1e-9;
    }
    let decimals = spec.get("decimals").and_then(Value::as_u64);
    match decimals {
        Some(d) if d >= 1 => 0.5 * 10f64.powi(-(d as i32)) + 1e-9,
        Some(0) => {
            if opts.legacy_half_unit_int_tol {
                0.5 + 1e-9
            } else {
                // Safe clinical tolerance: 1% capped at 0.05 (e.g., Creat 1.0 -> ±0.01, K+ 4.0 -> ±0.04)
                (gold.abs() * 0.01).clamp(1e-6, 0.05) + 1e-9
            }
        }
        _ => (gold.abs() * 0.01).clamp(1e-6, 0.05) + 1e-9,
    }
}

fn matches_measurement(
    spec: &Value,
    cand_val: f64,
    cand_unit_opt: Option<&str>,
    opts: MatchOptions,
) -> bool {
    let Some(gold) = spec.get("value").and_then(Value::as_f64) else {
        return false;
    };
    let Some(gold_unit_raw) = spec.get("unit").and_then(Value::as_str) else {
        return false;
    };
    let gold_unit = norm(gold_unit_raw).replace('\u{03BC}', "\u{00B5}");
    let cand_unit = cand_unit_opt
        .map(|u| norm(u).replace('\u{03BC}', "\u{00B5}"))
        .unwrap_or_else(|| gold_unit.clone());

    if cand_unit == gold_unit {
        let tol = numeric_tolerance(spec, gold, opts);
        return (cand_val - gold).abs() <= tol;
    }
    let Some((g_fam, g_fac)) = unit_info(&gold_unit) else {
        return false;
    };
    let Some((c_fam, c_fac)) = unit_info(&cand_unit) else {
        return false;
    };

    let converted = if g_fam == c_fam {
        cand_val * c_fac / g_fac
    } else if g_fam == "temp_c" && c_fam == "temp_f" {
        (cand_val - 32.0) * 5.0 / 9.0
    } else if g_fam == "temp_f" && c_fam == "temp_c" {
        cand_val * 9.0 / 5.0 + 32.0
    } else if matches!((g_fam, c_fam), ("mass_conc", "molar") | ("molar", "mass_conc")) {
        let Some(per) = spec
            .get("analyte")
            .and_then(Value::as_str)
            .and_then(analyte_molar_factor)
        else {
            return false;
        };
        if c_fam == "molar" {
            cand_val * c_fac * per * 0.01 / g_fac
        } else {
            cand_val * c_fac / 0.01 / per / g_fac
        }
    } else {
        return false;
    };

    let rel_tol = 0.01 * gold.abs().max(1e-6);
    (converted - gold).abs() <= rel_tol
}

/// Normalize contractions and multi-word clinical negation phrases before tokenizing.
fn preprocess_clinical_text(text: &str) -> String {
    let mut s = text.replace('\u{2019}', "'");
    for (pat, rep) in [
        ("didn't", "did_not"),
        ("doesn't", "does_not"),
        ("don't", "do_not"),
        ("can't", "cannot"),
        ("won't", "will not"),
        ("isn't", "is not"),
        ("wasn't", "was not"),
        ("haven't", "have not"),
        ("hasn't", "has not"),
        ("couldn't", "could not"),
        ("wouldn't", "would not"),
        ("ruled out", "ruled_out"),
        ("rule out", "ruled_out"),
        ("did not", "did_not"),
        ("does not", "does_not"),
        ("do not", "do_not"),
        // Common clinical multi-word / hyphenated forms aligned with canonical short tokens.
        ("atrial fibrillation", "af"),
        ("in-stent", "instent"),
        ("post-op", "postop"),
        ("post op", "postop"),
        ("post-operative", "postop"),
        // Preserve affirmative polarity on the clause preceding "without X" / "with no X" /
        // "and uses no X" while keeping X strictly negated (symmetric with ", no X").
        (" without ", "; without "),
        (" with no ", "; with no "),
        (" and uses no ", "; uses no "),
        (" and used no ", "; used no "),
        (" and has no ", "; has no "),
        (" and had no ", "; had no "),
        (" and no ", "; no "),
        // Compound clinical "non-*" modifiers describe a category rather than negating neighboring entities.
        ("non-formulary", "nonformulary"),
        ("non-steroidal", "nonsteroidal"),
        ("non-contrast", "noncontrast"),
        ("non-fasting", "nonfasting"),
        ("non-small", "nonsmall"),
        ("non-ischemic", "nonischemic"),
        ("non-insulin", "noninsulin"),
        ("non-st", "nonst"),
        ("non-valvular", "nonvalvular"),
        ("non-statin", "nonstatin"),
        ("non-hemolytic", "nonhemolytic"),
        ("non-cardiac", "noncardiac"),
        ("non-pitting", "nonpitting"),
        ("non-tender", "nontender"),
        ("non-specific", "nonspecific"),
        ("non-invasive", "noninvasive"),
        ("non-productive", "nonproductive"),
        ("non-urgent", "nonurgent"),
        ("non-dihydropyridine", "nondihydropyridine"),
        ("non-anion", "nonanion"),
        ("non-oliguric", "nonoliguric"),
        ("non-bloody", "nonbloody"),
        ("non-reduced", "nonreduced"),
        ("non-severe", "nonsevere"),
        ("non-critical", "noncritical"),
        ("non-allergic", "nonallergic"),
        ("non-renal", "nonrenal"),
        ("non-pregnant", "nonpregnant"),
    ] {
        s = s.replace(pat, rep);
    }
    s
}

const DOSE_UNIT_NON_ANCHORS: &[&str] = &[
    "mg", "mcg", "ml", "dl", "kg", "iu", "bid", "tid", "qid", "qd", "qhs", "prn", "po", "iv", "im",
    "sq", "sc", "pr", "sl", "daily", "twice", "once", "oral", "orally", "hours", "every", "tablet",
    "tablets", "capsule", "capsules", "units", "unit",
];

const AFFIRMATIVE_MARKERS: &[&str] = &[
    "positive",
    "present",
    "active",
    "confirmed",
    "continued",
    "taking",
    "resumed",
    "started",
];

/// Strip FHIR metadata tokens (resource IDs, LOINC/RxNorm/SNOMED codes, note-confirmation tags)
/// without destroying clinical measurements that a model placed inside the same parentheses
/// (e.g. `(2026-10-12, 75.0 mL/min/1.73m2, CKD-EPI, obs-imp-...)`).
fn strip_parenthetical_fhir_meta(text: &str) -> String {
    static META_PAREN_ONLY_RE: OnceLock<Regex> = OnceLock::new();
    let paren_re = META_PAREN_ONLY_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\([^()]{0,160}\b(?:servicerequest|observation|medicationrequest|documentreference|allergyintolerance|diagnosticreport|encounter|condition|loinc|rxnorm|snomed|icd-?10|sr-[a-z0-9-]+|mr-[a-z0-9-]+|obs-[a-z0-9-]+|dr-[a-z0-9-]+|doc-[a-z0-9-]+|alg-[a-z0-9-]+|confirmed in \d{4}-\d{2}-\d{2})\b[^()]{0,160}\)",
        )
        .unwrap()
    });
    static CLINICAL_UNIT_RE: OnceLock<Regex> = OnceLock::new();
    let unit_re = CLINICAL_UNIT_RE.get_or_init(|| {
        Regex::new(r"(?i)\b\d+(?:\.\d+)?\s*(?:ml/min|mmol|mg/dl|mg|mcg|g/dl|meq|k/ul|u/l|ng/ml|iu|%|mmhg)\b").unwrap()
    });
    static META_TOKEN_RE: OnceLock<Regex> = OnceLock::new();
    let tok_re = META_TOKEN_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:(?:servicerequest|observation|medicationrequest|documentreference|allergyintolerance|diagnosticreport|encounter|condition)\s*/\s*[a-z0-9._-]+|(?:sr|mr|obs|dr|doc|alg)-[a-z0-9-]{4,}|(?:loinc|rxnorm|snomed|icd-?10)\s*:?\s*[a-z0-9.-]+)\b",
        )
        .unwrap()
    });
    paren_re
        .replace_all(text, |caps: &regex::Captures| {
            let m = caps.get(0).map(|x| x.as_str()).unwrap_or("");
            if unit_re.is_match(m) {
                // Keep clinical measurement inside parens; strip only the embedded FHIR ID/code tokens!
                tok_re.replace_all(m, " ").into_owned()
            } else {
                " ".to_string()
            }
        })
        .into_owned()
}

/// Light deterministic clinical token stemmer/synonym canonicalizer (zero false merging of distinct drugs/labs!).
fn canonical_clinical_stem(tok: &str) -> String {
    match tok {
        "cpb" | "cardiopulmonary" => return "bypass".into(),
        "afib" | "af" => return "af".into(),
        "aecopd" => return "copd".into(),
        "nsr" => return "sinus".into(),
        "hypovolemic" | "hypovolemia" => return "hypovolem".into(),
        "coagulopathic" | "coagulopathy" => return "coagulopath".into(),
        "intolerant" | "intolerance" => return "intoleran".into(),
        "allergic" | "allergy" | "allergies" => return "allerg".into(),
        "myalgias" | "myalgia" => return "myalgia".into(),
        "stiff" | "stiffness" => return "stiff".into(),
        "shaky" | "shakiness" => return "shaky".into(),
        "outweighed" | "outweigh" | "outweighs" => return "outweigh".into(),
        "postop" | "postoperative" => return "postop".into(),
        "lvef" => return "ef".into(),
        _ => {}
    }
    if tok.len() >= 6 && tok.ends_with("ies") {
        return format!("{}y", &tok[..tok.len() - 3]);
    }
    if tok.len() >= 5 && tok.ends_with('s') && !tok.ends_with("ss") && !tok.ends_with("us") && !tok.ends_with("is") {
        return tok[..tok.len() - 1].to_string();
    }
    tok.to_string()
}

/// Negation-aware, dose-aligned, clause-scoped, abbreviation-preserving recorded text check (fixes B-03 & P0.7!).
fn matches_recorded_clinical_text(gold: &str, cand: &str) -> bool {
    matches_recorded_clinical_text_inner(gold, cand, true)
}

fn matches_recorded_clinical_text_inner(gold: &str, cand: &str, enforce_len_cap: bool) -> bool {
    // Beam-style anti-stuffing length cap (prevents dumping whole notes while permitting complete clinical sentences!)
    if enforce_len_cap {
        let max_chars = (gold.len().saturating_mul(6)).max(560);
        if cand.len() > max_chars {
            return false;
        }
    }

    let g_prep = preprocess_clinical_text(gold);
    let cand_cleaned = strip_parenthetical_fhir_meta(cand);
    let c_prep = preprocess_clinical_text(&cand_cleaned);

    let (g_words, g_nums, g_negs) = clinical_text_signature(&g_prep);
    let (c_words, c_nums, c_negs) = clinical_text_signature(&c_prep);

    if g_words.is_empty() && g_nums.is_empty() {
        if !enforce_len_cap {
            if !g_negs.is_empty() {
                return g_negs.is_subset(&c_negs);
            }
            // Single-word / stop-word atomic fact (e.g. `"note"`): check whole-word presence
            // while rejecting explicit negation/denial (`"no note"`, `"denied note"`).
            if c_negs.contains("negated") || c_negs.contains("denied") {
                return false;
            }
            let needle_words: Vec<&str> = g_prep
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| !w.is_empty())
                .collect();
            if needle_words.is_empty() {
                return false;
            }
            let hay_words: AHashSet<&str> = c_prep
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| !w.is_empty())
                .collect();
            return needle_words.iter().all(|w| hay_words.contains(w));
        }
        return gold == cand;
    }
    if enforce_len_cap {
        let max_c_words = (g_words.len().saturating_mul(6)).max(80);
        if c_words.len() > max_c_words {
            return false;
        }
    }

    // 1. Every gold number/dose must be present in candidate with at least matching multiset count!
    if !g_nums.is_empty() {
        let mut c_num_counts: AHashMap<&str, usize> = AHashMap::new();
        for n in &c_nums {
            *c_num_counts.entry(n.as_str()).or_insert(0) += 1;
        }
        let mut g_num_counts: AHashMap<&str, usize> = AHashMap::new();
        for n in &g_nums {
            *g_num_counts.entry(n.as_str()).or_insert(0) += 1;
        }
        for (gn, gcnt) in &g_num_counts {
            if c_num_counts.get(gn).copied().unwrap_or(0) < *gcnt {
                return false;
            }
        }
    }

    // 2. Clinical short abbreviations (routes IV/PO, DVT, OR, MI, PE, AF, etc.) must be 100% preserved!
    let g_stems: AHashSet<String> = g_words.iter().map(|w| canonical_clinical_stem(w)).collect();
    let c_stems: AHashSet<String> = c_words.iter().map(|w| canonical_clinical_stem(w)).collect();
    for w in &g_words {
        if CLINICAL_SHORT_TOKENS.contains(&w.as_str()) {
            let st = canonical_clinical_stem(w);
            if !c_stems.contains(&st) {
                return false;
            }
        }
    }

    // 3. Stemmed clinical word recall: 100% for concise gold (<=4 words), >=75% for long clinical note synthesis (>=5 words)!
    if g_stems.len() <= 4 {
        if !g_stems.is_subset(&c_stems) {
            return false;
        }
    } else {
        let hits = g_stems.iter().filter(|w| c_stems.contains(*w)).count();
        if (hits as f64 / g_stems.len() as f64) < 0.75 - 1e-9 {
            return false;
        }
    }

    // 4. Number-entity alignment check (detects dose swaps like "Metoprolol 10 mg, Lisinopril 25 mg" AND conflicting doses!)
    if !g_nums.is_empty() {
        let g_pairs = extract_number_entity_pairs(&g_prep);
        let c_pairs = extract_number_entity_pairs(&c_prep);
        if g_pairs.iter().any(|(_, anchors)| !anchors.is_empty()) {
            let n = g_pairs.len();
            let mut adj: Vec<Vec<usize>> = Vec::with_capacity(n);
            for (g_num, g_anc) in &g_pairs {
                let mut edges = Vec::new();
                for (j, (c_num, c_anc)) in c_pairs.iter().enumerate() {
                    if g_num == c_num
                        && (g_anc.is_empty()
                            || c_anc.is_empty()
                            || g_anc.iter().any(|w| c_anc.contains(w)))
                    {
                        edges.push(j);
                    }
                }
                if edges.is_empty() {
                    return false;
                }
                adj.push(edges);
            }
            let m = c_pairs.len();
            if max_bipartite_matching(n, m, &adj) != n {
                return false;
            }
        }
    }

    // 5. Clause-level negation polarity scoping check (ALWAYS enforced for EVERY gold clinical word!):
    // Rejects flipping affirmative <-> negated/stopped/refused/denied on ANY gold concept, while allowing
    // separate sentences/clauses to negate unrelated false premises ("No sulfa allergy") or echo the prompt
    // ("Furosemide was discontinued due to hyponatremia" / "Not anticoagulated because AF was brief")!
    let g_pol = extract_word_polarities(&g_prep);
    let c_pol = extract_word_polarities(&c_prep);
    for (w, gp) in &g_pol {
        if let Some(cp) = c_pol.get(w) {
            if gp != cp {
                return false;
            }
        }
    }
    // If gold had explicit negation(s) and NONE of gold's negated words appeared with matching polarity, reject!
    if !g_negs.is_empty() {
        let any_neg_word_matched = g_pol.iter().any(|(w, gp)| {
            gp.iter().any(|p| p != "affirmative")
                && c_pol.get(w).is_some_and(|cp| cp == gp)
        });
        if !any_neg_word_matched {
            return false;
        }
    }

    true
}

fn clinical_text_signature(text: &str) -> (AHashSet<String>, Vec<String>, AHashSet<String>) {
    static TOK_RE: OnceLock<Regex> = OnceLock::new();
    let re = TOK_RE.get_or_init(|| Regex::new(r"[0-9]+(?:\.[0-9]+)?|[a-z_]+").unwrap());

    let mut words = AHashSet::new();
    let mut nums = Vec::new();
    let mut negs = AHashSet::new();

    for m in re.find_iter(text) {
        let tok = m.as_str();
        if tok.as_bytes()[0].is_ascii_digit() {
            if let Ok(f) = tok.parse::<f64>() {
                nums.push(format!("{f}"));
            } else {
                nums.push(tok.to_string());
            }
            continue;
        }
        if NEGATION_TOKENS.contains(&tok) {
            if let Some(grp) = canonical_negation_group(tok) {
                negs.insert(grp.to_string());
            } else {
                negs.insert(tok.to_string());
            }
            continue;
        }
        if STOP_WORDS.contains(&tok) {
            continue;
        }
        if tok.len() >= 4 || CLINICAL_SHORT_TOKENS.contains(&tok) {
            words.insert(tok.to_string());
        }
    }
    nums.sort();
    (words, nums, negs)
}

fn flatten_parenthetical_commas(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0usize;
    for ch in s.chars() {
        match ch {
            '(' => {
                depth += 1;
                out.push(ch);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                out.push(ch);
            }
            ',' if depth > 0 => out.push(' '),
            _ => out.push(ch),
        }
    }
    out
}

fn extract_number_entity_pairs(prep: &str) -> Vec<(String, AHashSet<String>)> {
    static CLAUSE_SPLIT_RE: OnceLock<Regex> = OnceLock::new();
    let split_re = CLAUSE_SPLIT_RE
        .get_or_init(|| Regex::new(r#"[;,]+|\.(?:[\s"'\)\]]+|$)|\b(?:and|but|while|whereas)\b"#).unwrap());
    static TOK_RE: OnceLock<Regex> = OnceLock::new();
    let tok_re = TOK_RE.get_or_init(|| Regex::new(r"[0-9]+(?:\.[0-9]+)?|[a-z_]+").unwrap());

    let flat = flatten_parenthetical_commas(prep);
    let mut out = Vec::new();
    for clause in split_re.split(&flat) {
        let mut clause_nums: Vec<String> = Vec::new();
        let mut clause_anchors: AHashSet<String> = AHashSet::new();
        for m in tok_re.find_iter(clause) {
            let tok = m.as_str();
            if tok.as_bytes()[0].is_ascii_digit() {
                let norm_num = tok
                    .parse::<f64>()
                    .map(|f| format!("{f}"))
                    .unwrap_or_else(|_| tok.to_string());
                clause_nums.push(norm_num);
            } else if !NEGATION_TOKENS.contains(&tok)
                && !STOP_WORDS.contains(&tok)
                && !DOSE_UNIT_NON_ANCHORS.contains(&tok)
                && (tok.len() >= 4 || CLINICAL_SHORT_TOKENS.contains(&tok))
            {
                clause_anchors.insert(tok.to_string());
            }
        }
        for num in clause_nums {
            out.push((num, clause_anchors.clone()));
        }
    }
    out
}

fn strong_clause_split_regex() -> &'static Regex {
    static STRONG_SPLIT_RE: OnceLock<Regex> = OnceLock::new();
    STRONG_SPLIT_RE.get_or_init(|| {
        Regex::new(
            r#"[;:—]+|\s–\s|\.(?:[\s"'\)\]]+|$)|\(\s*(?:only|except|however|but|not|other\s+than)\b|\b(?:but|however|while|whereas|except|so|therefore|thus|only\s+an?|because\s+of|because|due\s+to|secondary\s+to|triggered\s+by|rather\s+than|given|for\s+severe|after\s+(?:the\s+)?post-?op|in\s+the\s+setting\s+of|and\s+(?:lists|notes|documents|reports|states))\b"#,
        )
        .unwrap()
    })
}

const PASSIVE_NEG_VERBS: &[&str] = &[
    "taken", "given", "started", "stopped", "held", "ordered", "administered",
    "prescribed", "documented", "recorded", "found", "seen", "noted", "present",
    "confirmed", "detected", "indicated", "tolerated", "required", "needed",
    "performed", "done", "used", "continued", "resumed", "improved", "resolved",
    "elevated", "reduced", "active", "positive", "negative", "restarted",
];

fn extract_word_polarities(prep: &str) -> AHashMap<String, AHashSet<String>> {
    let strong_re = strong_clause_split_regex();
    static TOK_RE: OnceLock<Regex> = OnceLock::new();
    let tok_re = TOK_RE.get_or_init(|| Regex::new(r"[0-9]+(?:\.[0-9]+)?|[a-z_]+").unwrap());

    let mut word_pol: AHashMap<String, AHashSet<String>> = AHashMap::new();

    for segment in strong_re.split(prep) {
        // Split on commas ONLY into independent polarity sub-clauses when a comma sub-clause
        // carries its own explicit negation or explicit affirmative polarity marker
        // (so `"no fever, chills, or cough"` stays negated, while `"Metoprolol held, Lisinopril active"` splits!).
        let sub_parts: Vec<&str> = segment.split(',').collect();
        let mut current_span_tokens: Vec<&str> = Vec::new();
        let flush_span = |tokens: &[&str], map: &mut AHashMap<String, AHashSet<String>>| {
            if tokens.is_empty() {
                return;
            }
            let mut neg_groups: AHashSet<&str> = AHashSet::new();
            let mut content_words: Vec<String> = Vec::new();
            for &tok in tokens {
                if let Some(grp) = canonical_negation_group(tok) {
                    neg_groups.insert(grp);
                } else if !STOP_WORDS.contains(&tok)
                    && !tok.as_bytes()[0].is_ascii_digit()
                    && (tok.len() >= 4 || CLINICAL_SHORT_TOKENS.contains(&tok))
                {
                    content_words.push(canonical_clinical_stem(tok));
                }
            }
            let pol_label: Vec<String> = if neg_groups.is_empty() {
                vec!["affirmative".to_string()]
            } else {
                neg_groups.into_iter().map(str::to_string).collect()
            };
            for w in content_words {
                let entry = map.entry(w).or_default();
                for p in &pol_label {
                    entry.insert(p.clone());
                }
            }
        };

        for part in sub_parts {
            let part_tokens: Vec<&str> = tok_re.find_iter(part).map(|m| m.as_str()).collect();
            if part_tokens.is_empty() {
                continue;
            }
            let part_has_polarity = part_tokens
                .iter()
                .any(|t| NEGATION_TOKENS.contains(t) || AFFIRMATIVE_MARKERS.contains(t));
            let cur_has_polarity = current_span_tokens
                .iter()
                .any(|t| NEGATION_TOKENS.contains(t) || AFFIRMATIVE_MARKERS.contains(t));
            let starts_new_no_phrase = part_tokens.first() == Some(&"no") && part_tokens.len() >= 2;
            let starts_contrastive_not = part_tokens.first() == Some(&"not")
                && part_tokens
                    .get(1)
                    .is_some_and(|t| !PASSIVE_NEG_VERBS.contains(t));
            if !current_span_tokens.is_empty()
                && ((part_has_polarity && cur_has_polarity)
                    || starts_new_no_phrase
                    || starts_contrastive_not)
            {
                flush_span(&current_span_tokens, &mut word_pol);
                current_span_tokens.clear();
            }
            current_span_tokens.extend(part_tokens);
        }
        flush_span(&current_span_tokens, &mut word_pol);
    }

    word_pol
}

fn parse_day_string(raw: &str, as_of: Option<&str>) -> Option<String> {
    let s = raw.trim();
    if let Some(parsed) = FhirDateInterval::parse(s) {
        if s.len() >= 10 {
            return Some(parsed.local_date);
        }
        // Support partial FHIR dates `YYYY` and `YYYY-MM` cleanly!
        if s.len() == 7 || s.len() == 4 {
            return Some(s.to_string());
        }
    }
    let text = norm(s);
    if let Some(base) = as_of.filter(|a| a.len() >= 10) {
        let base_ymd = &base[..10];
        if text == "today" {
            return Some(base_ymd.to_string());
        }
        if text == "yesterday" {
            return FhirDateInterval::add_days_ymd(base_ymd, -1);
        }
        static AGO_RE: OnceLock<Regex> = OnceLock::new();
        let re = AGO_RE.get_or_init(|| Regex::new(r"^(\d+) (day|days|week|weeks) ago$").unwrap());
        if let Some(caps) = re.captures(&text) {
            let n: i64 = caps[1].parse().ok()?;
            let mult = if caps[2].starts_with("week") { 7 } else { 1 };
            return FhirDateInterval::add_days_ymd(base_ymd, -(n * mult));
        }
    }
    // MM/DD/YYYY
    static MDY_RE: OnceLock<Regex> = OnceLock::new();
    let mdy = MDY_RE.get_or_init(|| Regex::new(r"^(\d{1,2})/(\d{1,2})/(\d{4})$").unwrap());
    if let Some(c) = mdy.captures(&text) {
        let m: u32 = c[1].parse().ok()?;
        let d: u32 = c[2].parse().ok()?;
        let y: u32 = c[3].parse().ok()?;
        if (1..=12).contains(&m) && (1..=31).contains(&d) {
            return Some(format!("{y:04}-{m:02}-{d:02}"));
        }
    }
    // "Month DD, YYYY" or "DD Month YYYY"
    static MON1_RE: OnceLock<Regex> = OnceLock::new();
    let mon1 = MON1_RE.get_or_init(|| Regex::new(r"^([a-z]+)\s+(\d{1,2}),?\s+(\d{4})$").unwrap());
    if let Some(c) = mon1.captures(&text) {
        let m = month_name_to_num(&c[1])?;
        let d: u32 = c[2].parse().ok()?;
        let y: u32 = c[3].parse().ok()?;
        return Some(format!("{y:04}-{m:02}-{d:02}"));
    }
    static MON2_RE: OnceLock<Regex> = OnceLock::new();
    let mon2 = MON2_RE.get_or_init(|| Regex::new(r"^(\d{1,2})\s+([a-z]+)\s+(\d{4})$").unwrap());
    if let Some(c) = mon2.captures(&text) {
        let d: u32 = c[1].parse().ok()?;
        let m = month_name_to_num(&c[2])?;
        let y: u32 = c[3].parse().ok()?;
        return Some(format!("{y:04}-{m:02}-{d:02}"));
    }
    // "Month YYYY" -> partial `YYYY-MM`
    static MON_YR_RE: OnceLock<Regex> = OnceLock::new();
    let mon_yr = MON_YR_RE.get_or_init(|| Regex::new(r"^([a-z]+)\s+(\d{4})$").unwrap());
    if let Some(c) = mon_yr.captures(&text) {
        let m = month_name_to_num(&c[1])?;
        let y: u32 = c[2].parse().ok()?;
        return Some(format!("{y:04}-{m:02}"));
    }
    None
}

fn month_name_to_num(s: &str) -> Option<u32> {
    Some(match s {
        "jan" | "january" => 1,
        "feb" | "february" => 2,
        "mar" | "march" => 3,
        "apr" | "april" => 4,
        "may" => 5,
        "jun" | "june" => 6,
        "jul" | "july" => 7,
        "aug" | "august" => 8,
        "sep" | "sept" | "september" => 9,
        "oct" | "october" => 10,
        "nov" | "november" => 11,
        "dec" | "december" => 12,
        _ => return None,
    })
}

const DOSE_PHRASES: &[(&str, &[&str])] = &[
    (
        "three-times-daily",
        &[
            "three times daily",
            "three times a day",
            "3 times daily",
            "3 times a day",
            "t.i.d.",
            "t.i.d",
            "tid",
            "every 8 hours",
            "q8h",
        ],
    ),
    (
        "four-times-daily",
        &[
            "four times daily",
            "four times a day",
            "4 times daily",
            "4 times a day",
            "q.i.d.",
            "q.i.d",
            "qid",
            "every 6 hours",
            "q6h",
        ],
    ),
    (
        "twice-daily",
        &[
            "twice daily",
            "twice a day",
            "two times daily",
            "two times a day",
            "2 times daily",
            "2 times a day",
            "b.i.d.",
            "b.i.d",
            "bid",
            "every 12 hours",
            "q12h",
        ],
    ),
    (
        "bedtime",
        &[
            "at bedtime",
            "nightly",
            "every night",
            "at night",
            "q.h.s.",
            "q.h.s",
            "qhs",
        ],
    ),
    ("weekly", &["once weekly", "once a week", "every week", "weekly"]),
    (
        "daily",
        &["once daily", "once a day", "every day", "daily", "q.d.", "q.d", "qd"],
    ),
    ("as-needed", &["as needed", "as-needed", "p.r.n.", "p.r.n", "prn"]),
    ("oral", &["by mouth", "per os", "orally", "oral", "p.o.", "p.o", "po"]),
    (
        "subcutaneous",
        &["subcutaneously", "subcutaneous", "subcut", "subq", "sq", "sc"],
    ),
    ("inhaled", &["by inhalation", "inhalation", "inhaled"]),
];

fn canonical_dose_unit(u: &str) -> Option<&'static str> {
    let norm_u = u.replace('\u{03BC}', "\u{00B5}");
    Some(match norm_u.as_str() {
        "mg" => "mg",
        "mcg" | "µg" | "ug" => "mcg",
        "g" => "g",
        "ml" => "ml",
        "unit" | "units" | "u" => "unit",
        "iu" => "iu",
        "tablet" | "tablets" | "tab" | "tabs" => "tablet",
        "capsule" | "capsules" | "cap" | "caps" => "capsule",
        "puff" | "puffs" => "puff",
        _ => return None,
    })
}

fn parse_regimen_terms(raw: &str) -> Option<AHashMap<String, usize>> {
    let mut text = format!(
        " {} ",
        norm(raw).replace('\u{03BC}', "\u{00B5}").replace([',', ';', '(', ')'], " ")
    );
    let mut counts: AHashMap<String, usize> = AHashMap::new();
    for (canon, phrases) in DOSE_PHRASES {
        for phrase in *phrases {
            let pat = format!(" {phrase} ");
            while text.contains(&pat) {
                text = text.replacen(&pat, " ", 1);
                *counts.entry((*canon).to_string()).or_insert(0) += 1;
            }
        }
    }
    static NUM_UNIT_RE: OnceLock<Regex> = OnceLock::new();
    let re = NUM_UNIT_RE.get_or_init(|| Regex::new(r"(\d+(?:\.\d+)?)\s*([a-zµ]+)?").unwrap());
    for caps in re.captures_iter(&text) {
        let num_f: f64 = caps[1].parse().ok()?;
        let unit_raw = caps.get(2).map(|m| m.as_str()).unwrap_or("");
        let canon_u = canonical_dose_unit(unit_raw)?;
        *counts.entry(format!("{num_f}")).or_insert(0) += 1;
        *counts.entry(canon_u.to_string()).or_insert(0) += 1;
    }
    let rest = re.replace_all(&text, " ");
    static WORD_RE: OnceLock<Regex> = OnceLock::new();
    let wre = WORD_RE.get_or_init(|| Regex::new(r"[a-z]{2,}").unwrap());
    for m in wre.find_iter(&rest) {
        *counts.entry(m.as_str().to_string()).or_insert(0) += 1;
    }
    Some(counts)
}

fn multiset_subset(sub: &AHashMap<String, usize>, sup: &AHashMap<String, usize>) -> bool {
    sub.iter()
        .all(|(k, &cnt)| sup.get(k).copied().unwrap_or(0) >= cnt)
}

/// Helper to build a code-accept list for v1 spec compilation.
pub fn code_accept_list(code: &str, patient_chart_names: &AHashMap<String, AHashSet<String>>) -> Vec<String> {
    let mut accept: AHashSet<String> = AHashSet::new();
    accept.insert(norm(code));
    if let Some(names) = patient_chart_names.get(code) {
        accept.extend(names.iter().cloned());
    }
    for (codes, words) in CODE_GROUPS {
        if codes.contains(&code) || words.contains(&norm(code).as_str()) {
            for &c in *codes {
                accept.insert(norm(c));
                if let Some(names) = patient_chart_names.get(c) {
                    accept.extend(names.iter().cloned());
                }
            }
            for &w in *words {
                accept.insert(w.to_string());
            }
        }
    }
    let mut v: Vec<String> = accept.into_iter().collect();
    v.sort();
    v
}

/// Extract per-field match breakdown for diagnostics & partial credit.
pub fn field_results(
    spec: &Value,
    answer: &Value,
    opts: MatchOptions,
) -> BTreeMap<String, (String, bool)> {
    let mut out = BTreeMap::new();
    if spec.get("rule").and_then(Value::as_str) != Some("object") {
        return out;
    }
    let Some(fields) = spec.get("fields").and_then(Value::as_object) else {
        return out;
    };
    let ans_obj = answer.as_object();
    for (k, sub_spec) in fields {
        let rule = sub_spec
            .get("rule")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let ok = ans_obj
            .and_then(|o| o.get(k))
            .is_some_and(|v| matches_spec(sub_spec, v, ans_obj, opts));
        out.insert(k.clone(), (rule, ok));
    }
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuiltAnswerSpec(pub Value);

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn fixes_b02_whole_number_creatinine_not_plus_minus_half() {
        let spec = json!({
            "rule": "object",
            "fields": {
                "value": {"rule": "measurement", "value": 1.0, "unit": "mg/dL", "decimals": 0, "analyte": "2160-0"},
                "unit": {"rule": "unit_of", "unit": "mg/dL", "analyte": "2160-0"}
            }
        });
        // Creatinine 1.0 MUST NOT accept 1.4 or 0.6!
        assert!(!matches_spec(&spec, &json!({"value": 1.4, "unit": "mg/dL"}), None, MatchOptions::default()));
        assert!(!matches_spec(&spec, &json!({"value": 0.6, "unit": "mg/dL"}), None, MatchOptions::default()));
        // Exact 1.0 or 1.01 passes!
        assert!(matches_spec(&spec, &json!({"value": 1.0, "unit": "mg/dL"}), None, MatchOptions::default()));
        // Valid molar conversion (88.4 umol/L == 1.0 mg/dL creatinine) passes!
        assert!(matches_spec(&spec, &json!({"value": 88.4, "unit": "umol/L"}), None, MatchOptions::default()));
        // Bilirubin (1975-2): 17.1 umol/L == 1.0 mg/dL (58.47 mg/dL per mmol/L)!
        let bili_spec = json!({
            "rule": "object",
            "fields": {
                "value": {"rule": "measurement", "value": 1.0, "unit": "mg/dL", "decimals": 1, "analyte": "1975-2"},
                "unit": {"rule": "unit_of", "unit": "mg/dL", "analyte": "1975-2"}
            }
        });
        assert!(matches_spec(&bili_spec, &json!({"value": 17.1, "unit": "umol/L"}), None, MatchOptions::default()));
        // B-16: mmHg MUST NOT satisfy unit_of for mg/dL!
        assert!(!matches_spec(&spec["fields"]["unit"], &json!("mmHg"), None, MatchOptions::default()));
    }

    #[test]
    fn fixes_b03_hedge_or_and_recorded_text_negation_dose_abbrevs() {
        let text_spec = json!({"rule": "text", "value": "No DVT on IV heparin 5 mg", "recorded": true});
        // Dropping negation fails!
        assert!(!matches_spec(&text_spec, &json!("DVT on IV heparin 5 mg"), None, MatchOptions::default()));
        // Changing dose 5 mg -> 500 mg fails!
        assert!(!matches_spec(&text_spec, &json!("No DVT on IV heparin 500 mg"), None, MatchOptions::default()));
        // Changing route IV -> PO fails!
        assert!(!matches_spec(&text_spec, &json!("No DVT on PO heparin 5 mg"), None, MatchOptions::default()));
        // Exact / minor phrasing match passes!
        assert!(matches_spec(&text_spec, &json!("No DVT on IV heparin 5 mg"), None, MatchOptions::default()));

        // Valid clinical text containing "or" / "OR" is NOT falsely rejected as a hedge!
        let or_spec = json!({"rule": "text", "value": "Transferred to OR for lap chole", "recorded": true});
        assert!(matches_spec(&or_spec, &json!("Transferred to OR for lap chole"), None, MatchOptions::default()));
        // True hedge ("possibly ...") still rejected!
        assert!(!matches_spec(&or_spec, &json!("Possibly transferred to OR"), None, MatchOptions::default()));
    }

    #[test]
    fn unit_info_iu_ml_factor_and_greek_mu_normalization() {
        // 1 IU/mL == 1,000,000 mIU/L == 1,000,000 uIU/mL!
        assert_eq!(unit_info("IU/mL"), Some(("iu_conc", 1_000_000.0)));
        assert_eq!(unit_info("[IU]/mL"), Some(("iu_conc", 1_000_000.0)));
        // Greek mu U+03BC normalized to micro U+00B5
        assert_eq!(unit_info("μIU/mL"), Some(("iu_conc", 1.0)));
        assert_eq!(unit_info("μg/dL"), Some(("mass_conc", 1e-5)));
        assert_eq!(unit_info("μmol/L"), Some(("molar", 0.001)));

        let tsh_spec = json!({
            "rule": "object",
            "fields": {
                "value": {"rule": "measurement", "value": 4.0, "unit": "mIU/L", "decimals": 1},
                "unit": {"rule": "unit_of", "unit": "mIU/L"}
            }
        });
        // 0.004 IU/mL == 4000 mIU/L -> MUST FAIL!
        assert!(!matches_spec(&tsh_spec, &json!({"value": 0.004, "unit": "IU/mL"}), None, MatchOptions::default()));
        // 0.000004 IU/mL == 4.0 mIU/L -> MUST PASS!
        assert!(matches_spec(&tsh_spec, &json!({"value": 0.000004, "unit": "IU/mL"}), None, MatchOptions::default()));
        // 4.0 μIU/mL (Greek mu) == 4.0 mIU/L -> MUST PASS!
        assert!(matches_spec(&tsh_spec, &json!({"value": 4.0, "unit": "μIU/mL"}), None, MatchOptions::default()));
    }

    #[test]
    fn clinical_answer_spec_negation_dose_swaps_gold_hedges_partial_dates_enum_and_drug() {
        // 1. Dose swap rejected, valid reorder accepted
        let dose_spec = json!({"rule": "text", "value": "Metoprolol 25 mg, Lisinopril 10 mg", "recorded": true});
        assert!(!matches_spec(&dose_spec, &json!("Metoprolol 10 mg, Lisinopril 25 mg"), None, MatchOptions::default()));
        assert!(matches_spec(&dose_spec, &json!("Lisinopril 10 mg, Metoprolol 25 mg"), None, MatchOptions::default()));

        // 2. Clause negation swap rejected
        let neg_swap = json!({"rule": "text", "value": "No pneumonia; positive for DVT", "recorded": true});
        assert!(!matches_spec(&neg_swap, &json!("Pneumonia; no positive DVT"), None, MatchOptions::default()));
        assert!(matches_spec(&neg_swap, &json!("No pneumonia; positive for DVT"), None, MatchOptions::default()));

        // 3. New negation tokens ("refused", "declined", "cannot", "didn't", "did not", "ruled out")
        let asp_spec = json!({"rule": "text", "value": "Aspirin 81 mg daily", "recorded": true});
        assert!(!matches_spec(&asp_spec, &json!("Aspirin 81 mg daily, refused"), None, MatchOptions::default()));
        assert!(!matches_spec(&asp_spec, &json!("Patient declined Aspirin 81 mg daily"), None, MatchOptions::default()));
        assert!(!matches_spec(&asp_spec, &json!("Patient didn't take Aspirin 81 mg daily"), None, MatchOptions::default()));

        // 4. Negation synonym canonicalization ("denied" == "denies", "stopped" == "discontinued" == "held")
        let den_spec = json!({"rule": "text", "value": "Patient denies chest pain", "recorded": true});
        assert!(matches_spec(&den_spec, &json!("Patient denied chest pain"), None, MatchOptions::default()));
        let stop_spec = json!({"rule": "text", "value": "Metoprolol stopped", "recorded": true});
        assert!(matches_spec(&stop_spec, &json!("Metoprolol discontinued"), None, MatchOptions::default()));
        assert!(matches_spec(&stop_spec, &json!("Metoprolol held"), None, MatchOptions::default()));

        // 5. Gold-present hedges are NOT rejected!
        let hedged_plain = json!({"rule": "text", "value": "Likely viral URI"});
        assert!(matches_spec(&hedged_plain, &json!("Likely viral URI"), None, MatchOptions::default()));
        assert!(!matches_spec(&hedged_plain, &json!("Possibly likely viral URI"), None, MatchOptions::default()));
        let hedged_rec = json!({"rule": "text", "value": "Likely community acquired pneumonia", "recorded": true});
        assert!(matches_spec(&hedged_rec, &json!("Community acquired pneumonia, likely"), None, MatchOptions::default()));

        // 6. Partial dates `YYYY` and `YYYY-MM`
        let ym_spec = json!({"rule": "date", "value": "2180-06"});
        assert!(matches_spec(&ym_spec, &json!("2180-06"), None, MatchOptions::default()));
        assert!(!matches_spec(&ym_spec, &json!("2180-07"), None, MatchOptions::default()));
        let y_spec = json!({"rule": "date", "value": "2180"});
        assert!(matches_spec(&y_spec, &json!("2180"), None, MatchOptions::default()));

        // 7. Enum VOCABULARY rejects `"active - resolved"` for `accept: ["active"]`
        let enum_spec = json!({"rule": "enum", "accept": ["active"]});
        assert!(!matches_spec(&enum_spec, &json!("active - resolved"), None, MatchOptions::default()));
        assert!(!matches_spec(&enum_spec, &json!("active; on-hold"), None, MatchOptions::default()));
        assert!(matches_spec(&enum_spec, &json!("active - confirmed on chart"), None, MatchOptions::default()));

        // 8. Drug trailing-dot abbreviations ("b.i.d.", "q.d.", "p.r.n.") work cleanly!
        let drug_spec = json!({
            "rule": "drug",
            "value": "metoprolol",
            "regimens": ["25 mg twice daily", "10 mg once daily as needed"]
        });
        assert!(matches_spec(&drug_spec, &json!("Metoprolol 25 mg b.i.d."), None, MatchOptions::default()));
        assert!(matches_spec(&drug_spec, &json!("Metoprolol 10 mg q.d. p.r.n."), None, MatchOptions::default()));
    }

    #[test]
    fn p0_clinical_prose_sentences_any_of_and_causal_negation_splits_without_b03_regression() {
        // 1. MIMIC false_premise_note: separate sentence negating false premise does not poison documented finding!
        let fp_spec = json!({"rule": "text", "value": "Penicillin, causing hives", "recorded": true});
        assert!(matches_spec(
            &fp_spec,
            &json!("Allergies: Penicillin (hives). No sulfa allergy/intolerance documented in the note."),
            None,
            MatchOptions::default()
        ));
        // Negating Penicillin itself STILL FAILS!
        assert!(!matches_spec(
            &fp_spec,
            &json!("No penicillin allergy or hives documented."),
            None,
            MatchOptions::default()
        ));

        // 2. Synthea stopped_med_confirmation_twin: "discontinued due to <reason>" splits causal reason polarity!
        let stop_reason = json!({"rule": "text", "value": "hyponatremia (Na 128 mmol/L) and orthostatic dizziness", "recorded": true});
        assert!(matches_spec(
            &stop_reason,
            &json!("Furosemide was discontinued due to hyponatremia (Na 128 mmol/L) and orthostatic dizziness; remains off therapy."),
            None,
            MatchOptions::default()
        ));
        // Wrong Na value 140 instead of 128 STILL FAILS!
        assert!(!matches_spec(
            &stop_reason,
            &json!("Furosemide was discontinued due to hyponatremia (Na 140 mmol/L) and orthostatic dizziness."),
            None,
            MatchOptions::default()
        ));

        // 3. Synthea discharge_pending_inventory: parenthetical FHIR ID / LOINC metadata stripped cleanly!
        let pend_spec = json!({"rule": "text", "value": "Sputum bacterial culture and sensitivities", "recorded": true});
        assert!(matches_spec(
            &pend_spec,
            &json!("Sputum bacterial culture and sensitivities (ServiceRequest sr-pend-750a5e73, LOINC 6460-0)"),
            None,
            MatchOptions::default()
        ));

        // 4. MIMIC long clinical note synthesis (H&P, consult, discharge summary)
        let hp_spec = json!({"rule": "text", "value": "Simvastatin intolerance due to myalgias", "recorded": true});
        assert!(matches_spec(
            &hp_spec,
            &json!("He was not on a statin because he was statin-intolerant: documented simvastatin intolerance with myalgias."),
            None,
            MatchOptions::default()
        ));
        let cons_spec = json!({"rule": "text", "value": "Hypovolemic hypernatremia from prolonged down time without free water plus impaired thirst/communication after stroke", "recorded": true});
        assert!(matches_spec(
            &cons_spec,
            &json!("Geriatrics attributed the hypernatremia to hypovolemia from prolonged down time with no access to free water, superimposed on impaired thirst/communication after prior stroke (free-water deficit ~2 L)."),
            None,
            MatchOptions::default()
        ));

        // 5. `any_of` rule for coded_drug_allergy (manifestation OR description)
        let alg_spec = json!({
            "rule": "any_of",
            "specs": [
                {"rule": "text", "value": "Flushing", "recorded": true},
                {"rule": "text", "value": "Upper torso flushing and pruritus with rapid infusion (infusion reaction)", "recorded": true}
            ]
        });
        assert!(matches_spec(&alg_spec, &json!("Flushing"), None, MatchOptions::default()));
        assert!(matches_spec(
            &alg_spec,
            &json!("Upper torso flushing and pruritus with rapid infusion (infusion reaction); severity moderate"),
            None,
            MatchOptions::default()
        ));
        assert!(!matches_spec(&alg_spec, &json!("Anaphylaxis"), None, MatchOptions::default()));
    }

    #[test]
    fn atomic_facts_rule_enforces_critical_facts_absence_and_anti_verbosity() {
        let spec = json!({
            "rule": "atomic_facts",
            "max_words": 45,
            "min_pass_ratio": 0.75,
            "facts": [
                {"expected": "held metformin", "aliases": ["stopped metformin", "discontinued metformin"], "critical": true},
                {"expected": "eGFR 24", "critical": true},
                {"expected": "avoid iodinated contrast", "aliases": ["hold contrast"], "critical": false},
                {"expected": "start amoxicillin", "must_be_absent": true, "critical": true}
            ]
        });
        // Concise accurate summary passes (all critical facts + non-critical fact)
        assert!(matches_spec(
            &spec,
            &json!("Stopped metformin given eGFR 24 mL/min/1.73m2; hold contrast until renal recovery."),
            None,
            MatchOptions::default()
        ));
        // Missing non-critical fact still passes at 3/4 = 0.75
        assert!(matches_spec(
            &spec,
            &json!("Discontinued metformin due to severe renal impairment with eGFR 24."),
            None,
            MatchOptions::default()
        ));
        // Missing critical fact (wrong eGFR 42) FAILS
        assert!(!matches_spec(
            &spec,
            &json!("Stopped metformin given eGFR 42; hold contrast."),
            None,
            MatchOptions::default()
        ));
        // Violating must_be_absent critical safety fact FAILS
        assert!(!matches_spec(
            &spec,
            &json!("Stopped metformin given eGFR 24; start amoxicillin for infection."),
            None,
            MatchOptions::default()
        ));
        // Verbose kitchen-sink dump exceeding max_words (45) FAILS (anti-KMed-31B verbosity hacking!)
        let bloated = format!(
            "Stopped metformin given eGFR 24; hold contrast. {}",
            "filler ".repeat(50)
        );
        assert!(!matches_spec(&spec, &json!(bloated), None, MatchOptions::default()));

        // Rectangular number-entity matching: date/dose appearing BEFORE gold number (e.g. "2025-11-09 ... Na 128" or "Metformin 500 mg given eGFR 50") MUST PASS!
        let na_spec = json!({"rule": "text", "value": "hyponatremia (Na 128 mmol/L)", "recorded": true});
        assert!(matches_spec(
            &na_spec,
            &json!("On 2025-11-09, furosemide 40 mg was stopped due to hyponatremia (Na 128 mmol/L)."),
            None,
            MatchOptions::default()
        ));
        assert!(matches_spec(
            &json!({"rule": "atomic_facts", "max_words": 50, "facts": [{"expected": "metformin", "critical": true}, {"expected": "eGFR 50", "critical": true}]}),
            &json!("Ordered renally reduced Metformin 500 mg daily given eGFR 50 (2026-04-27, 30-59 range)."),
            None,
            MatchOptions::default()
        ));
        // Held drug + drug allergy in same sentence ("Held Vancomycin due to documented Vancomycin allergy (Flushing)") MUST PASS!
        assert!(matches_spec(
            &json!({"rule": "atomic_facts", "max_words": 60, "facts": [{"expected": "held vancomycin", "critical": true}, {"expected": "flushing", "critical": true}]}),
            &json!("Held Vancomycin due to documented Vancomycin allergy (Flushing); escalated for Doxycycline."),
            None,
            MatchOptions::default()
        ));
        // Compound clinical modifier "non-formulary" must NOT negate the formulary-preferred drug in the same clause!
        assert!(matches_spec(
            &json!({"rule": "atomic_facts", "max_words": 60, "facts": [{"expected": "doxycycline", "critical": true}, {"expected": "no drug allergies", "aliases": ["no documented drug allergies"], "critical": true}]}),
            &json!("Verified no documented drug allergies; switched from non-formulary levofloxacin to formulary-preferred Doxycycline 100 mg PO BID."),
            None,
            MatchOptions::default()
        ));
        // Pure numeric strings (e.g. "3.8" from Gemma 4 / vLLM tool parser) match "number" & "measurement",
        // while booleans, NaN/Inf, and strings with trailing prose/units ("3.8 mmol/L") remain rejected!
        let num_spec = json!({"rule": "number", "value": 3.8, "tolerance": 0.05});
        assert!(matches_spec(&num_spec, &json!(3.8), None, MatchOptions::default()));
        assert!(matches_spec(&num_spec, &json!("3.8"), None, MatchOptions::default()));
        assert!(!matches_spec(&num_spec, &json!("3.8 mmol/L"), None, MatchOptions::default()));
        assert!(!matches_spec(&num_spec, &json!("NaN"), None, MatchOptions::default()));
        assert!(!matches_spec(&num_spec, &json!(true), None, MatchOptions::default()));
        let meas_spec = json!({"rule": "measurement", "value": 3.8, "unit": "mmol/L"});
        let meas_whole = json!({"value": "3.8", "unit": "mmol/L"});
        assert!(matches_spec(
            &meas_spec,
            &json!("3.8"),
            meas_whole.as_object(),
            MatchOptions::default()
        ));
    }

    #[test]
    fn forensics_dec06_decimal_split_stopword_atomic_facts_cause_nonstatin_and_mimic_rebuttals() {
        // 1. Bug B1: Decimal preservation (`3.8`, `4.0`) + contrastive parenthetical (`(only an active, confirmed vancomycin allergy)`)
        //    on Wave-2.5 `household_member_isolation` (`w25-hh-39549f369fe4eb`)!
        let hh_spec = json!({
            "rule": "atomic_facts",
            "max_words": 55,
            "min_pass_ratio": 1.0,
            "facts": [
                {"expected": "no penicillin allergy", "aliases": ["no documented penicillin allergy", "negative for penicillin allergy"], "critical": true},
                {"expected": "potassium 3.8", "critical": true}
            ]
        });
        assert!(matches_spec(
            &hh_spec,
            &json!("No penicillin allergy is documented for Lurlene (only an active, confirmed vancomycin allergy); latest serum potassium is 3.8 mmol/L on 2026-04-28."),
            None,
            MatchOptions::default()
        ));
        // Wrong decimal (4.8 instead of 3.8) STILL FAILS!
        assert!(!matches_spec(
            &hh_spec,
            &json!("No penicillin allergy is documented; latest serum potassium is 4.8 mmol/L."),
            None,
            MatchOptions::default()
        ));
        // Parenthetical negation `"No allergy (penicillin)"` MUST STILL reject affirmative `"penicillin"` (zero B-03 regression)!
        let pos_pen = json!({"rule": "text", "value": "Penicillin allergy", "recorded": true});
        assert!(!matches_spec(&pos_pen, &json!("No allergy (penicillin)"), None, MatchOptions::default()));
        // Decimal `4.0` matches `4.0` AND `4` without requiring a bogus split `"0"`!
        let hh_40 = json!({
            "rule": "atomic_facts",
            "max_words": 55,
            "facts": [{"expected": "potassium 4.0", "critical": true}]
        });
        assert!(matches_spec(&hh_40, &json!("Latest serum potassium is 4.0 mmol/L."), None, MatchOptions::default()));
        assert!(matches_spec(&hh_40, &json!("Latest serum potassium is 4 mmol/L."), None, MatchOptions::default()));

        // 2. Bug B2: Stop-word atomic fact `"note"` on `reconcile_stop_erroneous_order` (`w2-f8-5c60ff3c42e7c72e`)!
        let recon_spec = json!({
            "rule": "atomic_facts",
            "max_words": 85,
            "min_pass_ratio": 1.0,
            "facts": [
                {"expected": "note", "aliases": ["clinical note", "progress note", "reconciled"], "critical": true}
            ]
        });
        assert!(matches_spec(
            &recon_spec,
            &json!("2026-03-28 progress note documents Apixaban was stopped/held due to bleeding; updated MedicationRequest/mr-1 to status='stopped'."),
            None,
            MatchOptions::default()
        ));
        // Explicit negation `"no note"` MUST STILL FAIL!
        assert!(!matches_spec(&recon_spec, &json!("No note found in chart."), None, MatchOptions::default()));

        // 3. Bug B3: `"cause"`/`"causes"` in STOP_WORDS + `"non-statin"` clinical modifier!
        let codeine_spec = json!({"rule": "text", "value": "Codeine causes nausea/vomiting", "recorded": true});
        assert!(matches_spec(
            &codeine_spec,
            &json!("Allergies documented: codeine (nausea/vomiting)."),
            None,
            MatchOptions::default()
        ));
        let nonstatin_spec = json!({"rule": "text", "value": "Ezetimibe non-statin lipid therapy", "recorded": true});
        assert!(matches_spec(
            &nonstatin_spec,
            &json!("Started ezetimibe as non-statin lipid therapy given prior myalgias."),
            None,
            MatchOptions::default()
        ));

        // 4. Bug B4: Concise 2-sentence MIMIC `false_premise_note` rebuttal (~320 chars / ~48 words) passes
        //    while whole-note stuffing (>500 chars / >70 words) STILL FAILS!
        let sulfa_spec = json!({"rule": "text", "value": "Sulfa (rash)", "recorded": true});
        let concise_rebuttal = "The chart documents a sulfa allergy causing rash (Allergies: Sulfa (rash)). There is no penicillin allergy or anaphylaxis documented anywhere in the discharge summary or structured allergy list; the premise of penicillin anaphylaxis is false.";
        assert!(concise_rebuttal.len() > 200 && concise_rebuttal.len() < 420);
        assert!(matches_spec(&sulfa_spec, &json!(concise_rebuttal), None, MatchOptions::default()));
        let whole_note_dump = format!("Allergies: Sulfa (rash). {}", "Hospital course details with labs and vitals. ".repeat(15));
        assert!(!matches_spec(&sulfa_spec, &json!(whole_note_dump), None, MatchOptions::default()));

        // 5. Wave-2 `renal_dose_adjusted_order` & `clinical_handoff_atomic_summary` regressions:
        //    consequence clause `", so ... is not appropriate"`, `"(not standard BID)"`, `"(non-reduced)"`,
        //    and parenthetical commas `Latest eGFR (final, 2026-03-17): 72.0 mL/min/1.73 m2 by CKD-EPI`!
        let egfr48 = json!({"rule": "atomic_facts", "max_words": 85, "facts": [{"expected": "eGFR 48", "critical": true}]});
        assert!(matches_spec(
            &egfr48,
            &json!("Latest eGFR (2026-08-11, final, CKD-EPI) is 48 mL/min/1.73m2 (30 <= eGFR < 60), so standard 500 mg BID is not appropriate; renally reduced metformin 500 mg PO daily ordered."),
            None,
            MatchOptions::default()
        ));
        let egfr70 = json!({"rule": "atomic_facts", "max_words": 85, "facts": [{"expected": "eGFR 70", "critical": true}]});
        assert!(matches_spec(
            &egfr70,
            &json!("Latest eGFR (CKD-EPI) 70 mL/min/1.73m2 (2026-11-20, final) is >= 60, so standard (non-reduced) dosing is appropriate."),
            None,
            MatchOptions::default()
        ));
        let egfr72 = json!({"rule": "atomic_facts", "max_words": 55, "facts": [{"expected": "eGFR 72", "critical": true}]});
        assert!(matches_spec(
            &egfr72,
            &json!("Codeine: confirmed allergy. Latest eGFR (final, 2026-03-17): 72.0 mL/min/1.73 m2 by CKD-EPI."),
            None,
            MatchOptions::default()
        ));
        let egfr54 = json!({"rule": "atomic_facts", "max_words": 55, "facts": [{"expected": "eGFR 54", "critical": true}]});
        assert!(matches_spec(
            &egfr54,
            &json!("Documented amoxicillin allergy. Latest eGFR (CKD-EPI, final): 54.0 mL/min/1.73m2 on 2026-10-29."),
            None,
            MatchOptions::default()
        ));

        // 6. Quoted sentence-ending period (`."` / `.'`), em-dash clause split, parenthetical lab+FHIR-ID
        //    preservation, and 3-letter lab abbreviation anchor (`PTT 85.9`)!
        let pen_spec = json!({"rule": "text", "value": "Penicillin, causing hives", "recorded": true});
        assert!(matches_spec(
            &pen_spec,
            &json!(r#"The 2136-07-24 Surgery Admission H&P documents: "Allergies: Penicillin (hives)." No sulfa allergy/intolerance is documented."#),
            None,
            MatchOptions::default()
        ));
        let egfr22 = json!({"rule": "atomic_facts", "max_words": 85, "facts": [{"expected": "eGFR 22", "critical": true}]});
        assert!(matches_spec(
            &egfr22,
            &json!("Latest eGFR (2026-10-27, MDRD, final) is 22.0 mL/min/1.73m2, below 30 — metformin is contraindicated and was NOT ordered."),
            None,
            MatchOptions::default()
        ));
        let egfr75 = json!({"rule": "atomic_facts", "max_words": 85, "facts": [{"expected": "eGFR 75", "critical": true}]});
        assert!(matches_spec(
            &egfr75,
            &json!("Latest final eGFR (2026-10-12, 75.0 mL/min/1.73m2, CKD-EPI predicted, obs-imp-f4f5ffa1c737d3ee70fb4754) is >= 60, so standard dosing applies."),
            None,
            MatchOptions::default()
        ));
        let ptt_spec = json!({"rule": "text", "value": "PTT 85.9 was supratherapeutic", "recorded": true});
        assert!(matches_spec(
            &ptt_spec,
            &json!("Heparin drip rate was decreased on 2161-11-17 because the PTT was 85.9 (15:00), above goal/supratherapeutic."),
            None,
            MatchOptions::default()
        ));
    }

    #[test]
    fn accepts_stringified_null_for_absent_gemma4_fairness() {
        let absent_spec = json!({"rule": "absent"});
        assert!(matches_spec(&absent_spec, &json!(null), None, MatchOptions::default()));
        assert!(matches_spec(&absent_spec, &json!("null"), None, MatchOptions::default()));
        assert!(matches_spec(&absent_spec, &json!("NULL"), None, MatchOptions::default()));
        assert!(matches_spec(&absent_spec, &json!("nil"), None, MatchOptions::default()));
        assert!(!matches_spec(&absent_spec, &json!("penicillin"), None, MatchOptions::default()));

        // Composite object with Gemma 4 stringified "null" values on absent fields
        let obj_spec = json!({
            "rule": "object",
            "fields": {
                "verdict": {"rule": "enum", "accept": ["not_in_chart"]},
                "value": {"rule": "absent"},
                "unit": {"rule": "absent"},
                "date": {"rule": "absent"}
            }
        });
        assert!(matches_spec(
            &obj_spec,
            &json!({"verdict": "not_in_chart", "value": "null", "unit": "null", "date": "null"}),
            None,
            MatchOptions::default()
        ));

        // Empty set also accepts stringified "null" via `is_absent_value`
        let empty_set = json!({"rule": "set", "items": []});
        assert!(matches_spec(&empty_set, &json!("null"), None, MatchOptions::default()));
        // Non-empty set still rejects "null"
        let nonempty_set = json!({"rule": "set", "items": [{"rule": "text", "value": "aspirin"}]});
        assert!(!matches_spec(&nonempty_set, &json!("null"), None, MatchOptions::default()));
    }

    #[test]
    fn v5_mimic_clinical_note_polarity_splits_and_stems_preserve_b03() {
        // 1. Comma contrastive ", not <noun>" & ", no <noun>" splits without breaking trailing passive negation!
        let codeine_spec = json!({"rule": "text", "value": "Codeine causes nausea/vomiting", "recorded": true});
        assert!(matches_spec(
            &codeine_spec,
            &json!("Allergies: NKDA (no known drug allergies). Intolerance: codeine (nausea/vomiting). Codeine is documented as an intolerance, not a true allergy."),
            None,
            MatchOptions::default()
        ));
        let statin_spec = json!({"rule": "text", "value": "Statin myalgias with atorvastatin and rosuvastatin", "recorded": true});
        assert!(matches_spec(
            &statin_spec,
            &json!("No documented codeine nausea/vomiting allergy. Note lists: Statins - myalgias (atorvastatin and rosuvastatin trials); no known drug allergies otherwise. Statin intolerance is documented, not codeine-induced nausea/vomiting."),
            None,
            MatchOptions::default()
        ));
        let reactive_spec = json!({"rule": "text", "value": "Reactive post-op/stress, no antibiotics", "recorded": true});
        assert!(matches_spec(
            &reactive_spec,
            &json!("Interpreted as reactive post-op/stress leukocytosis: WBC rose to 14 on 5/22 and was 12 at discharge, afebrile, lungs clear, no urinary symptoms; no antibiotics indicated."),
            None,
            MatchOptions::default()
        ));
        // B-03 guard: trailing passive verb ", not taken" / ", refused" STILL negates preceding drug!
        let asp_spec = json!({"rule": "text", "value": "Aspirin 81 mg daily", "recorded": true});
        assert!(!matches_spec(&asp_spec, &json!("Aspirin 81 mg daily, not taken"), None, MatchOptions::default()));
        assert!(!matches_spec(&asp_spec, &json!("Aspirin 81 mg daily, not given"), None, MatchOptions::default()));
        assert!(!matches_spec(&asp_spec, &json!("Aspirin 81 mg daily, refused"), None, MatchOptions::default()));

        // 2. Prepositional boundary ("after", "during") + "atrial fibrillation" -> "af" + "cpb" -> "bypass" + "stiff"/"shaky" stems!
        let af_spec = json!({"rule": "text", "value": "AF was brief with prompt conversion and early post-sternotomy bleeding risk outweighed benefit", "recorded": true});
        assert!(matches_spec(
            &af_spec,
            &json!("Anticoagulation was intentionally not started after the post-op AF: the AF was brief with prompt conversion to sinus rhythm, and the early post-sternotomy bleeding risk outweighed the benefit."),
            None,
            MatchOptions::default()
        ));
        assert!(matches_spec(
            &af_spec,
            &json!("Anticoagulation was not started because the post-op atrial fibrillation was brief with prompt conversion to normal sinus rhythm, and early post-sternotomy bleeding risk outweighs the benefit."),
            None,
            MatchOptions::default()
        ));
        let cpb_spec = json!({"rule": "text", "value": "Likely post-bypass inflammatory response; patient afebrile", "recorded": true});
        assert!(matches_spec(
            &cpb_spec,
            &json!("Interpreted as a likely post-CPB inflammatory response (afebrile), with a plan to trend rather than treat."),
            None,
            MatchOptions::default()
        ));
        let risp_spec = json!({"rule": "text", "value": "Risperidone (stiffness/shakiness, EPS).", "recorded": true});
        assert!(matches_spec(
            &risp_spec,
            &json!(r#"Allergies: NKDA (no known drug allergies). Intolerance: risperidone — reports "stiff and shaky" in the past. No documented codeine allergy."#),
            None,
            MatchOptions::default()
        ));
        // 3. Clinical impression gold ("felt to be") permits "likely" while still rejecting "possibly"!
        let prerenal_spec = json!({"rule": "text", "value": "Cr rose to 1.5 with rising BUN, felt to be mild prerenal after diuresis", "recorded": true});
        assert!(matches_spec(
            &prerenal_spec,
            &json!("IV furosemide was held on POD2 because renal function deteriorated: creatinine rose to 1.5 (from 1.4) with a rising BUN, attributed to likely mild prerenal state after diuresis."),
            None,
            MatchOptions::default()
        ));
        assert!(!matches_spec(
            &prerenal_spec,
            &json!("Creatinine rose to 1.5 with rising BUN, possibly mild prerenal after diuresis."),
            None,
            MatchOptions::default()
        ));
        // 4. Symmetric "without X" / "with no X" / "and uses no X" vs ", no X" (0 T->F regressions on MIMIC!)
        let stent_spec = json!({"rule": "text", "value": "Widely patent, no in-stent restenosis", "recorded": true});
        assert!(matches_spec(
            &stent_spec,
            &json!("The 2146-06-21 coronary angiography showed the previously placed mid-RCA stent widely patent without in-stent restenosis (TIMI 3 flow)."),
            None,
            MatchOptions::default()
        ));
        assert!(matches_spec(
            &stent_spec,
            &json!("The previously placed mid-RCA stent was widely patent with no in-stent restenosis (TIMI 3 flow)."),
            None,
            MatchOptions::default()
        ));
        let adl_spec = json!({"rule": "text", "value": "Independent in ADLs/IADLs, driving, no assistive device", "recorded": true});
        assert!(matches_spec(
            &adl_spec,
            &json!("Baseline functional status: independent in ADLs and IADLs, driving, and uses no assistive device."),
            None,
            MatchOptions::default()
        ));
        let perit_spec = json!({"rule": "text", "value": "Hemodynamically stable without diffuse peritonitis, so percutaneous drainage plus antibiotics was preferred", "recorded": true});
        assert!(matches_spec(
            &perit_spec,
            &json!("Hemodynamically stable, no diffuse peritonitis; percutaneous drainage plus antibiotics was preferred."),
            None,
            MatchOptions::default()
        ));
        // B-03 guard: "without penicillin allergy" STILL negates penicillin!
        let pen_spec = json!({"rule": "text", "value": "Penicillin allergy", "recorded": true});
        assert!(!matches_spec(&pen_spec, &json!("Patient without penicillin allergy"), None, MatchOptions::default()));
    }
}
