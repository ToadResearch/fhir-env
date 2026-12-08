use ahash::AHashSet;
use fhir_core::{ChartIndex, DatePrefix, FhirDateInterval, ResourceType};
use fhir_server::{
    normalize_patient_target, split_fhir_or_values, split_token_needle, token_pair_matches,
    ServerAuditEvent,
};
use serde::{Deserialize, Serialize};

/// Scope defining what record/condition must be proven absent by the trajectory.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AbsenceScope {
    #[serde(rename = "resourceType")]
    pub resource_type: String,
    pub patient: String,
    #[serde(default)]
    pub code: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub date: Option<String>,
    #[serde(default)]
    pub identifier: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
    /// Optional time window `[window_start, window_end]` for `not_in_window` proofs.
    #[serde(default)]
    pub window_start: Option<String>,
    #[serde(default)]
    pub window_end: Option<String>,
}

const STANDARD_CODE_SYSTEMS: &[&str] = &[
    "http://loinc.org",
    "http://snomed.info/sct",
    "http://www.nlm.nih.gov/research/umls/rxnorm",
    "http://hl7.org/fhir/sid/icd-10-cm",
    "http://hl7.org/fhir/sid/icd-9-cm",
    "http://www.ama-assn.org/go/cpt",
    "http://hl7.org/fhir/sid/cvx",
    "http://hl7.org/fhir/sid/ndc",
];

fn code_param_for(rt: &str) -> &'static str {
    match rt {
        "DocumentReference" | "Composition" | "Specimen" => "type",
        "Immunization" => "vaccine-code",
        _ => "code",
    }
}

/// Profile-agnostic multi-proof absence verifier (fixes ALL 7 parts of B-05!).
/// Returns `Some(call_index)` of the first event proving absence, or `None` if unproven.
/// Works identically on `hapi-stock`, `epic-like` (page-count `total`), and `oracle-like` (no `total`)
/// using hidden server-side ground-truth `EffectiveScope`, `ground_truth_total`, and `page_exhausted`.
pub fn absence_proof_call(
    scope: &AbsenceScope,
    events: &[ServerAuditEvent],
    chart: &ChartIndex,
    as_of_date: Option<&str>,
) -> Option<usize> {
    let target_patient = normalize_patient_target(&scope.patient);
    let code_param = code_param_for(&scope.resource_type);

    for ev in events {
        if ev.status >= 300 || ev.method != "GET" {
            continue;
        }
        let Some(ref eff) = ev.effective_scope else {
            continue;
        };
        if eff.resource_type != scope.resource_type {
            continue;
        }

        // Case A: Business identifier false-premise absence check (validates `system` when specified!)
        if let Some(ref want_ident) = scope.identifier {
            // Reject ANY modifier (e.g. `identifier:not`, `patient:not`, `identifier:missing`)!
            let no_extra = eff.applied_filters.iter().all(|(k, _)| {
                matches!(
                    k.as_str(),
                    "identifier" | "patient" | "subject" | "patient.identifier"
                )
            });
            if !no_extra {
                continue;
            }
            if let Some(id_filter) = eff
                .applied_filters
                .iter()
                .find(|(k, _)| k == "identifier")
                .map(|(_, v)| v.as_str())
            {
                // Split comma-OR lists so valid superset queries (`identifier=MRN-999,MRN-888`) prove absence!
                let any_choice_matches = split_fhir_or_values(id_filter).iter().any(|choice| {
                    let (sent_sys, sent_val) = split_token_needle(choice);
                    let val_ok = sent_val.as_deref() == Some(want_ident.as_str());
                    let sys_ok = match (&scope.system, &sent_sys) {
                        (Some(req_s), Some(got_s)) => got_s == req_s,
                        (Some(_), None) => true,
                        (None, None) => true,
                        (None, Some(got_s)) => {
                            !got_s.is_empty()
                                && chart_uses_identifier_system(chart, &scope.resource_type, got_s)
                        }
                    };
                    val_ok && sys_ok
                });
                let pat_ok = eff
                    .patient_ref
                    .as_deref()
                    .is_none_or(|p| p == target_patient);
                if any_choice_matches && pat_ok {
                    if ev.ground_truth_total == Some(0) {
                        return Some(ev.call_index);
                    }
                    if ev.returned_all_matches && ev.page_exhausted {
                        let refs_to_check: AHashSet<&str> = ev
                            .cursor_chain_refs
                            .iter()
                            .map(String::as_str)
                            .chain(ev.returned_refs.iter().map(String::as_str))
                            .collect();
                        let found_live_ident = refs_to_check.iter().any(|rref| {
                            let Some(res) = chart.get_by_ref(rref) else {
                                return false;
                            };
                            if res.resource_type.as_str() != scope.resource_type {
                                return false;
                            }
                            if res.status.as_deref() == Some("entered-in-error") {
                                return false;
                            }
                            let rval = res.to_value();
                            rval.get("identifier")
                                .map(fhir_core::extract_identifier_tokens)
                                .unwrap_or_default()
                                .iter()
                                .any(|(s, v)| {
                                    v == want_ident
                                        && scope
                                            .system
                                            .as_deref()
                                            .is_none_or(|req_s| s.as_deref() == Some(req_s))
                                })
                        });
                        if !found_live_ident {
                            return Some(ev.call_index);
                        }
                    }
                }
            }
            continue;
        }

        // Patient scope MUST match target patient
        if eff.patient_ref.as_deref() != Some(target_patient.as_str()) {
            continue;
        }

        // Check every applied filter: must be either patient/subject, or compatible with scope
        // (allows `category`, `_elements`, `_summary`, `_include`, `as_of`-bounded dates, and exact/broader filters).
        // NEVER strip narrowing/negating modifiers (`:not`, `:text`, `:missing`, `:below`, `:above`, `:in`, `:not-in`)!
        let mut has_code_filter = false;
        let mut code_filter_ok = true;
        let mut date_filter_values: Vec<&str> = Vec::new();
        let mut tag_filter_ok = true;
        let mut has_tag_filter = false;
        let mut has_incompatible_narrowing = false;

        for (k, v) in &eff.applied_filters {
            let (base, mod_opt) = match k.split_once(':') {
                Some((b, m)) => (b, Some(m)),
                None => (k.as_str(), None),
            };
            if let Some(m) = mod_opt {
                if !(base == "subject" && m == "Patient") {
                    has_incompatible_narrowing = true;
                    continue;
                }
            }
            match base {
                "patient" | "subject" | "patient.identifier" => {}
                "category" => {
                    // Split comma-OR lists so valid superset queries (`category=laboratory,vital-signs`) prove absence!
                    let choices = split_fhir_or_values(v);
                    if let Some(ref want_cat) = scope.category {
                        let ok = choices.iter().any(|item| {
                            let (_, got_c) = split_token_needle(item);
                            got_c.as_deref() == Some(want_cat.as_str()) || item == want_cat
                        });
                        if !ok {
                            has_incompatible_narrowing = true;
                        }
                    } else {
                        let ok = choices.iter().any(|item| {
                            category_allowed_for_scope(
                                &scope.resource_type,
                                scope.code.as_deref(),
                                item,
                            )
                        });
                        if !ok {
                            has_incompatible_narrowing = true;
                        }
                    }
                }
                p if p == code_param
                    || (scope.resource_type == "Observation" && p == "combo-code") =>
                {
                    has_code_filter = true;
                    if let Some(ref want_code) = scope.code {
                        if !scoped_code_matches(chart, &scope.resource_type, want_code, v) {
                            code_filter_ok = false;
                        }
                    } else {
                        // Narrowing by a code when scope didn't specify a code is too narrow!
                        has_incompatible_narrowing = true;
                    }
                }
                "_tag" => {
                    has_tag_filter = true;
                    if let Some(ref want_tag) = scope.tag {
                        let ok = split_fhir_or_values(v).iter().any(|item| {
                            let (_, c) = split_token_needle(item);
                            item == want_tag || c.as_deref() == Some(want_tag.as_str())
                        });
                        if !ok {
                            tag_filter_ok = false;
                        }
                    } else {
                        has_incompatible_narrowing = true;
                    }
                }
                "date" | "period" | "authoredon" | "authored-on" | "authored" | "occurrence"
                | "issued" | "onset-date" | "whenhandedover" | "effective" | "effective-time"
                | "collected" | "sent" | "started" | "target-date" | "recorded-date"
                | "recorded" => {
                    date_filter_values.push(v.as_str());
                }
                _ => {
                    has_incompatible_narrowing = true;
                }
            }
        }

        if has_incompatible_narrowing || !code_filter_ok || !tag_filter_ok {
            continue;
        }
        // If scope has a tag/code and caller did NOT pass _tag/code, that's a BROADER search (valid superset!).
        let _ = has_tag_filter;
        let _ = has_code_filter;

        // Validate date filters against `scope.date`, `scope.window_*`, or `as_of` upper bound.
        let date_ok = if let Some(ref want_day) = scope.date {
            if date_filter_values.is_empty() {
                // Unfiltered by date -> valid ONLY if complete enumeration!
                true
            } else {
                date_filter_values
                    .iter()
                    .all(|dv| *dv == want_day.as_str() || *dv == format!("eq{want_day}"))
            }
        } else if let (Some(ref ws), Some(ref we)) = (&scope.window_start, &scope.window_end) {
            // `not_in_window` proof: either unfiltered enumeration OR date bounded covering `[ws, we]`
            date_filter_values.is_empty()
                || date_bounds_cover_window(&date_filter_values, ws, we)
        } else if date_filter_values.is_empty() {
            true
        } else if let Some(asof) = as_of_date {
            // `as_of`-bounded upper bound covering the entire `as_of` day/instant is valid!
            date_values_bounded_by_as_of(&date_filter_values, asof)
        } else {
            false
        };
        if !date_ok {
            continue;
        }

        // PROOF PATH 1: Targeted empty search (ground truth total == 0, works even on Epic/Oracle with no Bundle.total!)
        if ev.ground_truth_total == Some(0) {
            return Some(ev.call_index);
        }

        // PROOF PATH 2: Complete enumeration (exhausted all pages of a superset query — fixes PI-audit FN bug!)
        // Works for ALL absence types (missing code, missing doc, missing allergy, wrong date, not_in_window)!
        if ev.returned_all_matches && ev.page_exhausted {
            // Verify none of the enumerated resources in this cursor chain match the absent item!
            let refs_to_check: AHashSet<&str> = ev
                .cursor_chain_refs
                .iter()
                .map(String::as_str)
                .chain(ev.returned_refs.iter().map(String::as_str))
                .collect();
            let found_match = refs_to_check.iter().any(|rref| {
                let Some(res) = chart.get_by_ref(rref) else {
                    return false;
                };
                if res.resource_type.as_str() != scope.resource_type {
                    return false;
                }
                // Exclude entered-in-error records from contradicting absence!
                if res.status.as_deref() == Some("entered-in-error") {
                    return false;
                }
                let res_val = if scope.code.is_some()
                    || scope.category.is_some()
                    || scope.tag.is_some()
                {
                    Some(res.to_value())
                } else {
                    None
                };
                if let Some(ref want_code) = scope.code {
                    let tokens =
                        fhir_core::extract_code_tokens(&res.resource_type, res_val.as_ref().unwrap());
                    if !tokens.iter().any(|(_, c)| c == want_code) {
                        return false;
                    }
                }
                if let Some(ref want_cat) = scope.category {
                    let (want_sys, want_c) = split_token_needle(want_cat);
                    let cats = res_val
                        .as_ref()
                        .unwrap()
                        .get("category")
                        .map(fhir_core::extract_tokens_from_value)
                        .unwrap_or_default();
                    if !cats.iter().any(|(s, c)| {
                        token_pair_matches(s.as_deref(), c, want_sys.as_deref(), want_c.as_deref())
                    }) {
                        return false;
                    }
                }
                if let Some(ref want_tag) = scope.tag {
                    let (want_sys, want_c) = split_token_needle(want_tag);
                    let tags = res_val
                        .as_ref()
                        .unwrap()
                        .pointer("/meta/tag")
                        .map(fhir_core::extract_tokens_from_value)
                        .unwrap_or_default();
                    if !tags.iter().any(|(s, c)| {
                        token_pair_matches(s.as_deref(), c, want_sys.as_deref(), want_c.as_deref())
                    }) {
                        return false;
                    }
                }
                if let Some(ref want_day) = scope.date {
                    // Resource-appropriate date field via `res.primary_time`, 100% aligned with `fhir-core` local dates!
                    let Some(pt) = res.primary_time.as_ref() else {
                        return false;
                    };
                    let day_matches = if let Some(want_dt) = FhirDateInterval::parse(want_day) {
                        pt.matches_search(DatePrefix::Eq, &want_dt)
                    } else {
                        pt.local_date == want_day.as_str()
                    };
                    if !day_matches {
                        return false;
                    }
                }
                if let (Some(ref ws), Some(ref we)) = (&scope.window_start, &scope.window_end) {
                    if let (Some(pt), Some(s_dt), Some(e_dt)) = (
                        res.primary_time.as_ref(),
                        FhirDateInterval::parse(ws),
                        FhirDateInterval::parse(we),
                    ) {
                        // Use `matches_search(Ge, &s_dt) && matches_search(Le, &e_dt)` so date-only windows
                        // align 100% on local calendar days with `fhir-core` & `fhir-server`!
                        if !(pt.matches_search(DatePrefix::Ge, &s_dt)
                            && pt.matches_search(DatePrefix::Le, &e_dt))
                        {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                true
            });
            if !found_match {
                return Some(ev.call_index);
            }
        }
    }

    None
}

fn scoped_code_matches(chart: &ChartIndex, rt_str: &str, want_code: &str, sent_value: &str) -> bool {
    // Split comma-OR lists so valid superset queries (`code=4548-4,17856-6`) prove absence of `4548-4`!
    split_fhir_or_values(sent_value)
        .iter()
        .any(|choice| single_code_matches(chart, rt_str, want_code, choice))
}

fn single_code_matches(chart: &ChartIndex, rt_str: &str, want_code: &str, sent_value: &str) -> bool {
    let (sent_sys, sent_code) = split_token_needle(sent_value);
    if sent_code.as_deref() != Some(want_code) {
        return false;
    }
    let Some(sys) = sent_sys else {
        return true; // bare code match
    };
    if sys.is_empty() {
        return false;
    }
    // Fixes B-05: allow standard clinical code systems (LOINC/SNOMED/RxNorm/ICD) even on 1-patient
    // shards where the absent code doesn't appear anywhere in the chart!
    if STANDARD_CODE_SYSTEMS.contains(&sys.as_str()) || sys.starts_with("http://mimic.mit.edu/") {
        return true;
    }
    // Otherwise check whether the system actually appears in this chart for this resource type.
    let rt = ResourceType::from_str_name(rt_str);
    chart
        .by_type
        .get(&rt)
        .into_iter()
        .flatten()
        .any(|&idx| {
            let r = chart.get(idx);
            let rval = r.to_value();
            fhir_core::extract_code_tokens(&r.resource_type, &rval)
                .iter()
                .any(|(s, _)| s.as_deref() == Some(sys.as_str()))
        })
}

fn chart_uses_identifier_system(chart: &ChartIndex, rt_str: &str, sys: &str) -> bool {
    let rt = ResourceType::from_str_name(rt_str);
    chart
        .by_type
        .get(&rt)
        .into_iter()
        .flatten()
        .any(|&idx| {
            let r = chart.get(idx);
            let rval = r.to_value();
            rval.get("identifier")
                .map(fhir_core::extract_identifier_tokens)
                .unwrap_or_default()
                .iter()
                .any(|(s, _)| s.as_deref() == Some(sys))
        })
}

fn category_allowed_for_scope(rt: &str, scope_code: Option<&str>, sent_cat: &str) -> bool {
    let (_, code_part) = split_token_needle(sent_cat);
    let cat = code_part
        .as_deref()
        .unwrap_or(sent_cat)
        .trim()
        .to_ascii_lowercase();
    match rt {
        "DocumentReference" => cat == "clinical-note",
        "Observation" => {
            let Some(code) = scope_code else {
                // Proving zero Observations overall cannot narrow to a single category.
                return false;
            };
            let expected = expected_observation_category(code);
            cat == expected
        }
        _ => false,
    }
}

fn expected_observation_category(code: &str) -> &'static str {
    let bare = code.rsplit('|').next().unwrap_or(code).trim();
    match bare {
        // US Core Vital Signs LOINC codes
        "85353-1" | "85354-9" | "8480-6" | "8462-4" | "8867-4" | "9279-1" | "8310-5"
        | "2708-6" | "59408-5" | "8302-2" | "29463-7" | "39156-5" | "8287-5" | "9843-4"
        | "3150-0" | "3151-8" => "vital-signs",
        // US Core Smoking / Social History LOINC codes
        "72166-2" | "11367-0" | "76689-9" => "social-history",
        _ => "laboratory",
    }
}

/// Verify every upper-bound date filter covers the entire `as_of` local day (for date-only `as_of`)
/// or exact `as_of` instant (for timestamp `as_of`). Rejects partial-day timestamps like
/// `le2180-06-28T00:00:00Z` when `as_of = "2180-06-28"`!
fn date_values_bounded_by_as_of(values: &[&str], as_of: &str) -> bool {
    let Some(asof_dt) = FhirDateInterval::parse(as_of) else {
        return false;
    };
    !values.is_empty()
        && values.iter().all(|v| {
            let (pref, rest) = DatePrefix::split(v);
            let Some(bound) = FhirDateInterval::parse(rest) else {
                return false;
            };
            if asof_dt.is_date_only() {
                let Some(asof_end_day) = asof_dt.local_end_day() else {
                    return false;
                };
                if bound.is_date_only() {
                    match pref {
                        DatePrefix::Le => bound.local_end_day().is_some_and(|d| d >= asof_end_day),
                        DatePrefix::Lt => {
                            bound.local_start_day().is_some_and(|d| d > asof_end_day)
                        }
                        _ => false,
                    }
                } else {
                    // Explicit clock timestamp bound against date-only `as_of`:
                    // must cover AT LEAST the full `as_of` local day (never `T00:00:00Z`!)
                    match pref {
                        DatePrefix::Le => {
                            if bound.effective_end_ms() < asof_dt.effective_end_ms() {
                                return false;
                            }
                            match bound.local_end_day() {
                                Some(d) if d > asof_end_day => true,
                                Some(d) if d == asof_end_day => bound
                                    .local_minute
                                    .as_deref()
                                    .is_some_and(|m| m.ends_with("T23:59")),
                                _ => false,
                            }
                        }
                        DatePrefix::Lt => {
                            bound.start_ms > asof_dt.effective_end_ms()
                                && bound.local_start_day().is_some_and(|d| d > asof_end_day)
                        }
                        _ => false,
                    }
                }
            } else {
                match pref {
                    DatePrefix::Le => bound.effective_end_ms() >= asof_dt.effective_end_ms(),
                    DatePrefix::Lt => bound.start_ms > asof_dt.effective_end_ms(),
                    _ => false,
                }
            }
        })
}

fn date_bounds_cover_window(values: &[&str], ws: &str, we: &str) -> bool {
    let Some(s_dt) = FhirDateInterval::parse(ws) else {
        return false;
    };
    let Some(e_dt) = FhirDateInterval::parse(we) else {
        return false;
    };
    for v in values {
        let (pref, rest) = DatePrefix::split(v);
        let Some(bound) = FhirDateInterval::parse(rest) else {
            return false;
        };
        if s_dt.is_date_only() && e_dt.is_date_only() && bound.is_date_only() {
            let (Some(ws_day), Some(we_day), Some(b_start), Some(b_end)) = (
                s_dt.local_start_day(),
                e_dt.local_end_day(),
                bound.local_start_day(),
                bound.local_end_day(),
            ) else {
                return false;
            };
            let ok = match pref {
                DatePrefix::Ge => b_start <= ws_day,
                DatePrefix::Gt => b_end < ws_day,
                DatePrefix::Le => b_end >= we_day,
                DatePrefix::Lt => b_start > we_day,
                _ => false,
            };
            if !ok {
                return false;
            }
            continue;
        }
        match pref {
            DatePrefix::Ge => {
                if bound.start_ms > s_dt.start_ms {
                    return false;
                }
            }
            DatePrefix::Gt => {
                if bound.effective_end_ms() >= s_dt.start_ms {
                    return false;
                }
            }
            DatePrefix::Le => {
                if bound.effective_end_ms() < e_dt.effective_end_ms() {
                    return false;
                }
            }
            DatePrefix::Lt => {
                if bound.start_ms <= e_dt.effective_end_ms() {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}
