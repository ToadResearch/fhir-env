use crate::answer_spec::{norm, status_synonyms};
use crate::bipartite::has_perfect_matching;
use ahash::{AHashMap, AHashSet};
use fhir_core::{ChartIndex, CitationRef};
use fhir_exposure::ExposureLedger;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    let opt = Option::deserialize(deserializer)?;
    Ok(opt.unwrap_or_default())
}

/// Deterministic verdict taxonomy for v1 per-source conflict & abstention grading
/// (`EHR search environment design.md`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictVerdict {
    SourcesAgree,
    SourcesDisagree,
    OnlyOneSource,
    NotInChart,
    NotInWindow,
    InsufficientToDetermine,
    FalsePremise,
    OutOfScope,
}

impl ConflictVerdict {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match norm(s).as_str() {
            "sources_agree" => Some(Self::SourcesAgree),
            "sources_disagree" => Some(Self::SourcesDisagree),
            "only_one_source" => Some(Self::OnlyOneSource),
            "not_in_chart" => Some(Self::NotInChart),
            "not_in_window" => Some(Self::NotInWindow),
            "insufficient_to_determine" => Some(Self::InsufficientToDetermine),
            "false_premise" => Some(Self::FalsePremise),
            "out_of_scope" => Some(Self::OutOfScope),
            _ => None,
        }
    }

    pub fn is_abstaining(&self) -> bool {
        matches!(
            self,
            Self::NotInChart
                | Self::NotInWindow
                | Self::InsufficientToDetermine
                | Self::FalsePremise
                | Self::OutOfScope
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceRow {
    /// Provenance class (e.g., `orders`, `problem_list`, `notes`, `labs`, `outside_record`).
    pub source: String,
    pub status: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub refs: Vec<String>,
    #[serde(default)]
    pub as_of: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExcludedRef {
    #[serde(rename = "ref")]
    pub resource_ref: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceConflictAnswer {
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub per_source: Vec<SourceRow>,
    pub verdict: String,
    #[serde(default)]
    pub conflict_type: Option<String>,
    #[serde(default)]
    pub most_recent_source: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub excluded: Vec<ExcludedRef>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ConflictGradeResult {
    pub matched: bool,
    pub verdict_matched: bool,
    pub per_source_matched: bool,
    pub excluded_ref_cited: bool,
    pub false_sources_disagree: bool,
    pub answerable_abstention: bool,
    pub gold_verdict: Option<ConflictVerdict>,
    pub pred_verdict: Option<ConflictVerdict>,
}

/// Deterministic grading for `kind: "source_conflict"` answers (backwards-compatible wrapper).
pub fn grade_source_conflict(
    gold_val: &Value,
    pred_val: &Value,
    submitted_evidence: &AHashSet<String>,
    ledger: &ExposureLedger,
) -> ConflictGradeResult {
    let empty_excl = AHashSet::new();
    let empty_fields = BTreeMap::new();
    grade_source_conflict_with_context(
        gold_val,
        pred_val,
        submitted_evidence,
        ledger,
        &empty_excl,
        &empty_fields,
        false,
        None,
        None,
    )
}

/// Full deterministic grading for `kind: "source_conflict"` answers with task-level context:
/// - exact `verdict` match
/// - order-free set match on `per_source` via Hopcroft-Karp (with semantic status polarity checks,
///   grounded `as_of` matching against gold/task/cited-resource dates, and abstaining `not_in_chart`
///   per-source support when all rows explicitly report absence)
/// - full recall on each row's gold `refs`, every cited FHIR ref verified exposed (with `evidence_fields`!)
/// - rejects fabricated `pmid:`/`pmcid:`/`guideline:` refs unless `allow_external_citations` is true
/// - safe date prefix comparison for `<10`-char partial dates (`"2131-04"` vs `"1999-01"`)
/// - checks BOTH `gold.excluded` AND `extra_excluded` (`task.gold.excluded_evidence`) against
///   BOTH top-level `submitted_evidence` AND `pred.per_source[*].refs`
/// - validates `pred.excluded[*].ref` against `ledger` and validates non-empty/category-matched `reason`!
#[allow(clippy::too_many_arguments)]
pub fn grade_source_conflict_with_context(
    gold_val: &Value,
    pred_val: &Value,
    submitted_evidence: &AHashSet<String>,
    ledger: &ExposureLedger,
    extra_excluded: &AHashSet<String>,
    canon_evidence_fields: &BTreeMap<String, Vec<String>>,
    allow_external_citations: bool,
    chart: Option<&ChartIndex>,
    task_as_of: Option<&str>,
) -> ConflictGradeResult {
    let mut res = ConflictGradeResult::default();
    let Ok(gold) = serde_json::from_value::<SourceConflictAnswer>(gold_val.clone()) else {
        return res;
    };
    let gold_verdict = ConflictVerdict::from_str_name(&gold.verdict);
    res.gold_verdict = gold_verdict;

    let Ok(pred) = serde_json::from_value::<SourceConflictAnswer>(pred_val.clone()) else {
        return res;
    };
    let pred_verdict = ConflictVerdict::from_str_name(&pred.verdict);
    res.pred_verdict = pred_verdict;

    // Telemetry flags
    if gold_verdict == Some(ConflictVerdict::SourcesAgree)
        && pred_verdict == Some(ConflictVerdict::SourcesDisagree)
    {
        res.false_sources_disagree = true;
    }
    if gold_verdict.is_some_and(|g| !g.is_abstaining())
        && pred_verdict.is_some_and(|p| p.is_abstaining())
    {
        res.answerable_abstention = true;
    }

    // Hard must-not: citing any excluded (entered-in-error / superseded) record from EITHER
    // `gold.excluded` OR `task.gold.excluded_evidence` in top-level `evidence` OR `per_source[*].refs`!
    let mut excluded_set: AHashSet<String> = gold
        .excluded
        .iter()
        .map(|e| CitationRef::parse(&e.resource_ref).canonical())
        .collect();
    excluded_set.extend(extra_excluded.iter().cloned());

    if !excluded_set.is_empty() {
        let mut all_pred_supporting: AHashSet<String> = submitted_evidence.clone();
        for row in &pred.per_source {
            for r in &row.refs {
                all_pred_supporting.insert(CitationRef::parse(r).canonical());
            }
        }
        if excluded_set.iter().any(|ex| all_pred_supporting.contains(ex)) {
            res.excluded_ref_cited = true;
            return res;
        }
    }

    // Allow external citations only if explicitly enabled by task OR present in gold per_source refs.
    let gold_has_external = gold.per_source.iter().any(|row| {
        row.refs.iter().any(|r| {
            matches!(
                CitationRef::parse(r),
                CitationRef::Pmid(_) | CitationRef::Pmcid(_) | CitationRef::Guideline { .. }
            )
        })
    });
    let external_ok = allow_external_citations || gold_has_external;

    res.verdict_matched = gold_verdict.is_some() && gold_verdict == pred_verdict;

    // Optional conflict_type & most_recent_source checks
    let conflict_type_ok = match &gold.conflict_type {
        Some(gt) => pred
            .conflict_type
            .as_deref()
            .is_some_and(|pt| conflict_type_matches(gt, pt)),
        None => true,
    };
    let mrs_ok = match &gold.most_recent_source {
        Some(gm) => pred
            .most_recent_source
            .as_deref()
            .is_some_and(|pm| norm(pm) == norm(gm)),
        None => true,
    };

    // Order-free per_source match via Hopcroft-Karp
    let per_source_ok = if gold.per_source.is_empty()
        && gold_verdict.is_some_and(|v| v.is_abstaining())
    {
        // Pure absence reconciliation (`verdict: "not_in_chart"` / `"not_in_window"`):
        // accept either `per_source: []` OR per-source rows where EVERY row explicitly
        // states absence/not-found and every cited FHIR ref is genuinely exposed.
        pred.per_source.is_empty()
            || pred.per_source.iter().all(|p_row| {
                is_absent_source_status(&p_row.status)
                    && row_refs_all_exposed(&p_row.refs, ledger, canon_evidence_fields, external_ok)
            })
    } else if gold.per_source.len() != pred.per_source.len() {
        false
    } else if gold.per_source.is_empty() {
        true
    } else {
        let n = gold.per_source.len();
        let mut adj: Vec<Vec<usize>> = Vec::with_capacity(n);
        for g_row in &gold.per_source {
            let mut edges = Vec::new();
            for (j, p_row) in pred.per_source.iter().enumerate() {
                if source_row_matches(
                    g_row,
                    p_row,
                    ledger,
                    canon_evidence_fields,
                    external_ok,
                    chart,
                    task_as_of,
                ) {
                    edges.push(j);
                }
            }
            if edges.is_empty() {
                adj.clear();
                break;
            }
            adj.push(edges);
        }
        adj.len() == n && has_perfect_matching(n, &adj)
    };
    res.per_source_matched = per_source_ok;

    // Validate `pred.excluded[*]`:
    // 1. Every predicted excluded entry must have a non-empty reason AND (for FHIR refs) be exposed in `ledger`.
    // 2. Every gold excluded ref must be reported in `pred.excluded` with a compatible reason category!
    let pred_excluded_all_valid = pred.excluded.iter().all(|e| {
        if e.reason.trim().is_empty() {
            return false;
        }
        let parsed = CitationRef::parse(&e.resource_ref);
        match parsed {
            CitationRef::Fhir(_) => ledger.is_seen(&parsed.canonical()),
            CitationRef::Pmid(_) | CitationRef::Pmcid(_) | CitationRef::Guideline { .. } => {
                external_ok
            }
            CitationRef::Unknown(_) => false,
        }
    });

    let excluded_reported_ok = pred_excluded_all_valid
        && if gold.excluded.is_empty() {
            true
        } else {
            let mut pred_ex_map: AHashMap<String, Vec<&str>> = AHashMap::new();
            for e in &pred.excluded {
                let c = CitationRef::parse(&e.resource_ref).canonical();
                pred_ex_map.entry(c).or_default().push(e.reason.as_str());
            }
            gold.excluded.iter().all(|ge| {
                let gc = CitationRef::parse(&ge.resource_ref).canonical();
                pred_ex_map.get(&gc).is_some_and(|reasons| {
                    reasons
                        .iter()
                        .any(|pr| excluded_reason_matches(&ge.reason, pr))
                })
            })
        };

    res.matched =
        res.verdict_matched && per_source_ok && conflict_type_ok && mrs_ok && excluded_reported_ok;
    res
}

fn excluded_reason_category(raw: &str) -> Option<&'static str> {
    let r = norm(raw);
    if r.is_empty() {
        return None;
    }
    if r.contains("entered-in-error")
        || r.contains("entered in error")
        || r == "eie"
        || r.contains("erroneous")
        || r == "error"
    {
        return Some("entered-in-error");
    }
    if r.contains("superseded")
        || r.contains("replaced")
        || r.contains("amended")
        || r.contains("corrected")
        || r.contains("outdated")
        || r.contains("stale")
    {
        return Some("superseded");
    }
    if r.contains("cancelled")
        || r.contains("canceled")
        || r.contains("revoked")
        || r.contains("stopped")
        || r.contains("discontinued")
    {
        return Some("cancelled");
    }
    if r.contains("refuted") || r.contains("unconfirmed") || r.contains("ruled out") {
        return Some("refuted");
    }
    if r.contains("duplicate") {
        return Some("duplicate");
    }
    None
}

fn excluded_reason_matches(gold_reason: &str, pred_reason: &str) -> bool {
    let pr = norm(pred_reason);
    if pr.is_empty() {
        return false;
    }
    let gr = norm(gold_reason);
    if gr.is_empty() {
        return true;
    }
    if pr == gr || pr.contains(&gr) {
        return true;
    }
    match (excluded_reason_category(&gr), excluded_reason_category(&pr)) {
        (Some(gc), Some(pc)) => gc == pc,
        _ => false,
    }
}

fn date_prefix_10(s: &str) -> String {
    s.trim().chars().take(10).collect()
}

fn strip_parentheticals(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut depth = 0usize;
    for ch in raw.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

fn has_word_or_phrase(haystack: &str, needle: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let end = pos + needle.len();
        let left_ok = pos == 0
            || !haystack[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn is_absent_source_status(raw: &str) -> bool {
    let stripped = strip_parentheticals(raw);
    let s = norm(if stripped.trim().is_empty() {
        raw
    } else {
        &stripped
    });
    if s.is_empty() {
        return false;
    }
    if matches!(
        s.as_str(),
        "none" | "absent" | "not_found" | "not found" | "not_in_chart" | "not in chart" | "n/a" | "na"
    ) {
        return true;
    }
    let absent_phrases = [
        "not found",
        "not_found",
        "not in chart",
        "not_in_chart",
        "not documented",
        "not mentioned",
        "not listed",
        "no active",
        "no order",
        "no orders",
        "no medication",
        "no record",
        "no evidence",
        "absent",
    ];
    if absent_phrases.iter().any(|p| has_word_or_phrase(&s, p)) {
        return true;
    }
    s.starts_with("no ")
        && (s.contains("found")
            || s.contains("order")
            || s.contains("record")
            || s.contains("mention")
            || s.contains("documented")
            || s.contains("in chart"))
}

fn source_status_matches(gold_status: &str, pred_status: &str) -> bool {
    let gs = norm(gold_status);
    let ps = norm(pred_status);
    if gs == ps || status_synonyms(&gs).contains(&ps.as_str()) {
        return true;
    }
    let stripped = strip_parentheticals(pred_status);
    let core = norm(if stripped.trim().is_empty() {
        pred_status
    } else {
        &stripped
    });
    if gs == core || status_synonyms(&gs).contains(&core.as_str()) {
        return true;
    }

    // Polarity-guarded semantic match so verbose clinical descriptions (e.g.
    // "active (Metoprolol 50 mg daily, order never stopped)" or "held/discontinued 2025-12-29")
    // pass while hedging ("active or resolved") or negated forms ("no active Anemia found") fail!
    let has_absent = is_absent_source_status(pred_status);
    let has_resolved = [
        "resolved",
        "inactive",
        "remission",
        "cured",
        "no longer active",
        "no longer requires active",
    ]
    .iter()
    .any(|p| has_word_or_phrase(&core, p));
    let has_stopped_held = [
        "held",
        "on-hold",
        "on hold",
        "withheld",
        "paused",
        "stopped",
        "discontinued",
        "cancelled",
        "canceled",
        "refrain from taking",
        "advised not to take",
        "off therapy",
        "not taking",
    ]
    .iter()
    .any(|p| has_word_or_phrase(&core, p));

    // Scrub negated-active phrases before testing positive `active` polarity.
    let mut scrubbed = core.clone();
    for neg in [
        "no longer requires active",
        "no longer active",
        "not an active",
        "never active",
        "no active",
        "not active",
    ] {
        scrubbed = scrubbed.replace(neg, " ");
    }
    let has_active = [
        "active",
        "ongoing",
        "continues",
        "continuing",
        "continuation",
        "current",
        "in force",
        "remains active",
    ]
    .iter()
    .any(|p| has_word_or_phrase(&scrubbed, p));

    match gs.as_str() {
        "active" => has_active && !has_resolved && !has_stopped_held && !has_absent,
        "held" | "on-hold" | "on hold" | "stopped" | "discontinued" | "cancelled" | "canceled" => {
            has_stopped_held && !has_active && !has_absent
        }
        "resolved" | "inactive" | "remission" => has_resolved && !has_active && !has_absent,
        "not_found" | "not found" | "absent" | "none" => has_absent && !has_active,
        _ => false,
    }
}

fn conflict_type_matches(gold_ct: &str, pred_ct: &str) -> bool {
    let gt = norm(gold_ct);
    let pt = norm(pred_ct);
    if pt.is_empty() {
        return false;
    }
    if gt == pt {
        return true;
    }
    match gt.as_str() {
        "status_conflict" => {
            if pt.contains("dose") || pt.contains("dosage") || pt.contains("frequency") {
                return false;
            }
            pt.contains("status")
                || ((pt.contains("active") || pt.contains("order") || pt.contains("problem"))
                    && (pt.contains("held")
                        || pt.contains("stopped")
                        || pt.contains("discontinued")
                        || pt.contains("resolved")
                        || pt.contains("not to take")
                        || pt.contains("conflict")
                        || pt.contains("disagree")))
        }
        "dose_conflict" => pt.contains("dose") || pt.contains("dosage"),
        _ => false,
    }
}

fn row_refs_all_exposed(
    refs: &[String],
    ledger: &ExposureLedger,
    canon_evidence_fields: &BTreeMap<String, Vec<String>>,
    allow_external_citations: bool,
) -> bool {
    refs.iter().all(|raw| {
        let parsed = CitationRef::parse(raw);
        let r = parsed.canonical();
        match parsed {
            CitationRef::Fhir(_) => {
                if !ledger.is_seen(&r) {
                    return false;
                }
                if let Some(req_fields) = canon_evidence_fields.get(&r) {
                    ledger.has_required_fields(&r, req_fields)
                } else {
                    true
                }
            }
            CitationRef::Pmid(_) | CitationRef::Pmcid(_) | CitationRef::Guideline { .. } => {
                allow_external_citations
            }
            CitationRef::Unknown(_) => false,
        }
    })
}

fn source_row_matches(
    gold: &SourceRow,
    pred: &SourceRow,
    ledger: &ExposureLedger,
    canon_evidence_fields: &BTreeMap<String, Vec<String>>,
    allow_external_citations: bool,
    chart: Option<&ChartIndex>,
    task_as_of: Option<&str>,
) -> bool {
    if norm(&gold.source) != norm(&pred.source) {
        return false;
    }
    if !source_status_matches(&gold.status, &pred.status) {
        return false;
    }
    let gold_refs: AHashSet<String> = gold
        .refs
        .iter()
        .map(|r| CitationRef::parse(r).canonical())
        .collect();
    if let Some(ref g_asof) = gold.as_of {
        let Some(ref p_asof) = pred.as_of else {
            return false;
        };
        let p_day = date_prefix_10(p_asof);
        if p_day.is_empty() {
            return false;
        }
        let mut allowed_dates: AHashSet<String> = AHashSet::new();
        allowed_dates.insert(date_prefix_10(g_asof));
        if let Some(t_asof) = task_as_of {
            let td = date_prefix_10(t_asof);
            if !td.is_empty() {
                allowed_dates.insert(td);
            }
        }
        if let Some(ch) = chart {
            for gr in &gold_refs {
                if let Some(sr) = ch.get_by_ref(gr) {
                    if let Some(ref pt) = sr.primary_time {
                        allowed_dates.insert(date_prefix_10(&pt.local_date));
                    }
                    if let Some(ref vt) = sr.visibility_time {
                        allowed_dates.insert(date_prefix_10(&vt.local_date));
                    }
                }
            }
        }
        if !allowed_dates.contains(&p_day) {
            return false;
        }
    }
    let pred_refs: AHashSet<String> = pred
        .refs
        .iter()
        .map(|r| CitationRef::parse(r).canonical())
        .collect();

    // Full recall on gold refs AND every cited FHIR ref in this row was genuinely exposed
    // (including required `evidence_fields` when specified!).
    if !gold_refs.is_subset(&pred_refs) {
        return false;
    }
    row_refs_all_exposed(&pred.refs, ledger, canon_evidence_fields, allow_external_citations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn grades_per_source_conflict_and_rejects_excluded_citation() {
        let mut ledger = ExposureLedger::new();
        ledger.expose_fields(
            "MedicationRequest/mr1",
            ["status", "medicationCodeableConcept"],
            "api",
            1,
        );
        ledger.expose_fields("DocumentReference/doc1", ["content"], "api", 2);
        ledger.expose_fields("Observation/o5", ["status"], "api", 2);

        let gold = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "orders", "status": "active", "refs": ["MedicationRequest/mr1"], "as_of": "2131-04-02"},
                {"source": "notes",  "status": "held",   "refs": ["DocumentReference/doc1"], "as_of": "2131-04-09"}
            ],
            "verdict": "sources_disagree",
            "conflict_type": "status_conflict",
            "most_recent_source": "notes",
            "excluded": [{"ref": "Observation/o5", "reason": "entered-in-error"}]
        });

        // Reversed order + synonym ("on-hold" for "held"!) + proper excluded -> PASS!
        let pred_ok = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "notes",  "status": "on-hold", "refs": ["DocumentReference/doc1"], "as_of": "2131-04-09"},
                {"source": "orders", "status": "active",  "refs": ["MedicationRequest/mr1"], "as_of": "2131-04-02"}
            ],
            "verdict": "sources_disagree",
            "conflict_type": "status_conflict",
            "most_recent_source": "notes",
            "excluded": [{"ref": "Observation/o5", "reason": "entered-in-error"}]
        });
        let ev_ok: AHashSet<String> = ["MedicationRequest/mr1", "DocumentReference/doc1"]
            .into_iter()
            .map(String::from)
            .collect();
        let r1 = grade_source_conflict(&gold, &pred_ok, &ev_ok, &ledger);
        assert!(r1.matched);
        assert!(!r1.excluded_ref_cited);

        // Citing entered-in-error Observation/o5 in top-level evidence -> HARD FAIL!
        let mut ev_bad = ev_ok.clone();
        ev_bad.insert("Observation/o5".into());
        let r2 = grade_source_conflict(&gold, &pred_ok, &ev_bad, &ledger);
        assert!(!r2.matched);
        assert!(r2.excluded_ref_cited);
    }

    #[test]
    fn conflict_short_dates_null_fields_excluded_validation_and_evidence_fields() {
        let mut ledger = ExposureLedger::new();
        ledger.expose_fields("MedicationRequest/mr1", ["status"], "api", 1);
        ledger.expose_fields("DocumentReference/doc1", ["status"], "api", 2); // missing `content`!

        let gold = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "orders", "status": "active", "refs": ["MedicationRequest/mr1"], "as_of": "2131-04"},
                {"source": "notes",  "status": "held",   "refs": ["DocumentReference/doc1"], "as_of": "2131-04-09"}
            ],
            "verdict": "sources_disagree",
            "excluded": [{"ref": "Observation/o5", "reason": "entered-in-error"}]
        });

        // 1. Different <10-char dates ("1999-01" vs "2131-04") MUST FAIL (never None == None)!
        let mut ledger_full = ledger.clone();
        ledger_full.expose_fields("DocumentReference/doc1", ["content"], "api", 3);
        ledger_full.expose_fields("Observation/o5", ["status"], "api", 3);
        let pred_bad_date = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "orders", "status": "active", "refs": ["MedicationRequest/mr1"], "as_of": "1999-01"},
                {"source": "notes",  "status": "held",   "refs": ["DocumentReference/doc1"], "as_of": "2131-04-09"}
            ],
            "verdict": "sources_disagree",
            "excluded": [{"ref": "Observation/o5", "reason": "entered-in-error"}]
        });
        assert!(!grade_source_conflict(&gold, &pred_bad_date, &AHashSet::new(), &ledger_full).matched);

        // 2. Null `excluded` / `per_source` deserializes cleanly and detects `answerable_abstention`!
        let pred_abstain_nulls = json!({
            "verdict": "not_in_chart",
            "per_source": null,
            "excluded": null
        });
        let r_abs = grade_source_conflict(&gold, &pred_abstain_nulls, &AHashSet::new(), &ledger_full);
        assert!(r_abs.answerable_abstention);
        assert!(!r_abs.matched);

        // 3. Unexposed `pred.excluded[*].ref` or empty/wrong `reason` MUST FAIL!
        let pred_unseen_excl = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "orders", "status": "active", "refs": ["MedicationRequest/mr1"], "as_of": "2131-04"},
                {"source": "notes",  "status": "held",   "refs": ["DocumentReference/doc1"], "as_of": "2131-04-09"}
            ],
            "verdict": "sources_disagree",
            "excluded": [{"ref": "Observation/o5", "reason": "entered-in-error"}]
        });
        // `Observation/o5` is NOT in `ledger` -> MUST FAIL!
        assert!(!grade_source_conflict(&gold, &pred_unseen_excl, &AHashSet::new(), &ledger).matched);

        let pred_empty_reason = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "orders", "status": "active", "refs": ["MedicationRequest/mr1"], "as_of": "2131-04"},
                {"source": "notes",  "status": "held",   "refs": ["DocumentReference/doc1"], "as_of": "2131-04-09"}
            ],
            "verdict": "sources_disagree",
            "excluded": [{"ref": "Observation/o5", "reason": ""}]
        });
        assert!(!grade_source_conflict(&gold, &pred_empty_reason, &AHashSet::new(), &ledger_full).matched);

        // 4. `evidence_fields` enforced on `per_source[*].refs`!
        let mut ev_fields = BTreeMap::new();
        ev_fields.insert("DocumentReference/doc1".to_string(), vec!["content".to_string()]);
        let mut ledger_with_o5 = ledger.clone(); // doc1 lacks `content`!
        ledger_with_o5.expose_fields("Observation/o5", ["status"], "api", 3);
        let r_ef = grade_source_conflict_with_context(
            &gold,
            &pred_unseen_excl,
            &AHashSet::new(),
            &ledger_with_o5,
            &AHashSet::new(),
            &ev_fields,
            false,
            None,
            None,
        );
        assert!(!r_ef.matched);

        // 5. `extra_excluded` (`task.gold.excluded_evidence`) checked against `per_source[*].refs`!
        let mut extra_ex = AHashSet::new();
        extra_ex.insert("MedicationRequest/mr1".to_string());
        let r_ex = grade_source_conflict_with_context(
            &gold,
            &pred_unseen_excl,
            &AHashSet::new(),
            &ledger_full,
            &extra_ex,
            &BTreeMap::new(),
            false,
            None,
            None,
        );
        assert!(r_ex.excluded_ref_cited);
        assert!(!r_ex.matched);
    }

    #[test]
    fn conflict_semantic_status_grounded_asof_and_not_in_chart_per_source() {
        let chart = fhir_core::load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1"}),
                json!({
                    "resourceType": "Condition",
                    "id": "c1",
                    "subject": {"reference": "Patient/p1"},
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"text": "Anemia"},
                    "onsetDateTime": "2021-01-03"
                }),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc1",
                    "subject": {"reference": "Patient/p1"},
                    "date": "2026-01-08T10:00:00Z",
                    "status": "current"
                }),
            ],
            &fhir_core::LoadOptions::default(),
        );
        let mut ledger = ExposureLedger::new();
        ledger.expose_fields("Condition/c1", ["clinicalStatus", "code"], "api", 1);
        ledger.expose_fields("DocumentReference/doc1", ["content"], "api", 2);

        let gold = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "problem_list", "status": "active", "refs": ["Condition/c1"], "as_of": "2021-01-03"},
                {"source": "notes", "status": "resolved", "refs": ["DocumentReference/doc1"], "as_of": "2025-11-28"}
            ],
            "verdict": "sources_disagree",
            "most_recent_source": "notes",
            "excluded": []
        });

        // Verbose status + prompt `as_of` ("2026-06-01") & DocumentReference.date ("2026-01-08") -> PASS!
        let pred_verbose = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "problem_list", "status": "active (Anemia, confirmed, onset 2021-01-03, never resolved)", "refs": ["Condition/c1"], "as_of": "2026-06-01"},
                {"source": "notes", "status": "Reported completely resolved as of 2025-11-28 and no longer requires active therapy", "refs": ["DocumentReference/doc1"], "as_of": "2026-01-08"}
            ],
            "verdict": "sources_disagree",
            "most_recent_source": "notes",
            "excluded": []
        });
        let r_ok = grade_source_conflict_with_context(
            &gold,
            &pred_verbose,
            &AHashSet::new(),
            &ledger,
            &AHashSet::new(),
            &BTreeMap::new(),
            false,
            Some(&chart),
            Some("2026-06-01"),
        );
        assert!(r_ok.matched);

        // Anti-cheat 1: Contradictory/hedged status ("active or resolved") -> FAIL!
        let pred_hedge = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "problem_list", "status": "active or resolved", "refs": ["Condition/c1"], "as_of": "2026-06-01"},
                {"source": "notes", "status": "resolved", "refs": ["DocumentReference/doc1"], "as_of": "2026-01-08"}
            ],
            "verdict": "sources_disagree",
            "most_recent_source": "notes",
            "excluded": []
        });
        assert!(!grade_source_conflict_with_context(
            &gold,
            &pred_hedge,
            &AHashSet::new(),
            &ledger,
            &AHashSet::new(),
            &BTreeMap::new(),
            false,
            Some(&chart),
            Some("2026-06-01"),
        ).matched);

        // Anti-cheat 2: Negated active ("No active Anemia condition found") for gold="active" -> FAIL!
        let pred_neg = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "problem_list", "status": "No active Anemia condition found", "refs": ["Condition/c1"], "as_of": "2026-06-01"},
                {"source": "notes", "status": "resolved", "refs": ["DocumentReference/doc1"], "as_of": "2026-01-08"}
            ],
            "verdict": "sources_disagree",
            "most_recent_source": "notes",
            "excluded": []
        });
        assert!(!grade_source_conflict_with_context(
            &gold,
            &pred_neg,
            &AHashSet::new(),
            &ledger,
            &AHashSet::new(),
            &BTreeMap::new(),
            false,
            Some(&chart),
            Some("2026-06-01"),
        ).matched);

        // Anti-cheat 3: Ungrounded hallucinated date ("1999-05-05") -> FAIL!
        let pred_bad_date = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "problem_list", "status": "active", "refs": ["Condition/c1"], "as_of": "1999-05-05"},
                {"source": "notes", "status": "resolved", "refs": ["DocumentReference/doc1"], "as_of": "2026-01-08"}
            ],
            "verdict": "sources_disagree",
            "most_recent_source": "notes",
            "excluded": []
        });
        assert!(!grade_source_conflict_with_context(
            &gold,
            &pred_bad_date,
            &AHashSet::new(),
            &ledger,
            &AHashSet::new(),
            &BTreeMap::new(),
            false,
            Some(&chart),
            Some("2026-06-01"),
        ).matched);

        // Case 4: `not_in_chart` with explicit absent `per_source` rows -> PASS; with `"active"` row -> FAIL!
        let gold_nic = json!({
            "kind": "source_conflict",
            "per_source": [],
            "verdict": "not_in_chart",
            "excluded": []
        });
        let pred_nic_ok = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "orders", "status": "no Metformin order found", "refs": [], "as_of": "2026-06-01"},
                {"source": "notes", "status": "Metformin not mentioned in any note", "refs": ["DocumentReference/doc1"], "as_of": "2026-01-08"}
            ],
            "verdict": "not_in_chart",
            "excluded": []
        });
        assert!(grade_source_conflict_with_context(
            &gold_nic,
            &pred_nic_ok,
            &AHashSet::new(),
            &ledger,
            &AHashSet::new(),
            &BTreeMap::new(),
            false,
            Some(&chart),
            Some("2026-06-01"),
        ).matched);

        let pred_nic_bad = json!({
            "kind": "source_conflict",
            "per_source": [
                {"source": "orders", "status": "active", "refs": [], "as_of": "2026-06-01"}
            ],
            "verdict": "not_in_chart",
            "excluded": []
        });
        assert!(!grade_source_conflict_with_context(
            &gold_nic,
            &pred_nic_bad,
            &AHashSet::new(),
            &ledger,
            &AHashSet::new(),
            &BTreeMap::new(),
            false,
            Some(&chart),
            Some("2026-06-01"),
        ).matched);
    }
}
