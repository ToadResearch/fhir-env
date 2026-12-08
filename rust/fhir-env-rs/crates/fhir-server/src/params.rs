use crate::profile::{ProfileKnobs, ServerProfileKind};
use fhir_core::{
    collect_raw_references, extract_code_tokens, extract_identifier_tokens, extract_primary_time,
    extract_tokens_from_value, parse_period_value, ChartIndex, DatePrefix, FhirDateInterval,
    ResourceRef, ResourceType, StoredResource,
};
use serde_json::Value;

/// FHIR search parameter kind for CapabilityStatement generation and predicate evaluation.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ParamKind {
    Token,
    String,
    Date,
    Reference,
    Quantity,
}

impl ParamKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Token => "token",
            Self::String => "string",
            Self::Date => "date",
            Self::Reference => "reference",
            Self::Quantity => "quantity",
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct ParamSpec {
    pub name: &'static str,
    pub kind: ParamKind,
}

/// Supported search parameters per `(ServerProfileKind, ResourceType)` — covers US Core 6.1.0 SHALL floor
/// plus vendor-specific omissions (e.g. Oracle `Procedure` omits `code` and `status` per docs!).
pub fn supported_params(profile: ServerProfileKind, rt: &ResourceType) -> Vec<ParamSpec> {
    use ParamKind::*;
    let p = |name: &'static str, kind: ParamKind| ParamSpec { name, kind };

    let mut base = match rt {
        ResourceType::Patient => vec![
            p("identifier", Token),
            p("name", String),
            p("family", String),
            p("given", String),
            p("birthdate", Date),
            p("gender", Token),
            p("active", Token),
        ],
        ResourceType::Encounter => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("date", Date),
            p("status", Token),
            p("class", Token),
            p("type", Token),
            p("location", Reference),
            p("part-of", Reference),
        ],
        ResourceType::Condition => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("code", Token),
            p("category", Token),
            p("clinical-status", Token),
            p("verification-status", Token),
            p("onset-date", Date),
            p("recorded-date", Date),
            p("abatement-date", Date),
            p("encounter", Reference),
        ],
        ResourceType::Observation => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("code", Token),
            p("combo-code", Token),
            p("component-code", Token),
            p("category", Token),
            p("date", Date),
            p("status", Token),
            p("encounter", Reference),
            p("based-on", Reference),
            p("specimen", Reference),
            p("value-quantity", Quantity),
            p("value-concept", Token),
            p("value-string", String),
        ],
        ResourceType::MedicationRequest => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("intent", Token),
            p("category", Token),
            p("code", Token),
            p("medication", Reference),
            p("authoredon", Date),
            p("authored-on", Date),
            p("encounter", Reference),
        ],
        ResourceType::MedicationStatement => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("code", Token),
            p("medication", Reference),
            p("effective", Date),
            p("date", Date),
            p("context", Reference),
        ],
        ResourceType::MedicationAdministration => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("code", Token),
            p("medication", Reference),
            p("request", Reference),
            p("effective-time", Date),
            p("date", Date),
            p("context", Reference),
            p("encounter", Reference),
        ],
        ResourceType::MedicationDispense => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("code", Token),
            p("medication", Reference),
            p("whenhandedover", Date),
            p("whenprepared", Date),
            p("date", Date),
            p("context", Reference),
            p("prescription", Reference),
        ],
        ResourceType::Medication => vec![
            p("identifier", Token),
            p("status", Token),
            p("code", Token),
        ],
        ResourceType::AllergyIntolerance => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("code", Token),
            p("clinical-status", Token),
            p("verification-status", Token),
            p("type", Token),
            p("category", Token),
            p("criticality", Token),
            p("date", Date),
        ],
        ResourceType::DiagnosticReport => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("code", Token),
            p("category", Token),
            p("date", Date),
            p("issued", Date),
            p("status", Token),
            p("based-on", Reference),
            p("encounter", Reference),
        ],
        ResourceType::DocumentReference => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("type", Token),
            p("category", Token),
            p("status", Token),
            p("date", Date),
            p("period", Date),
            p("encounter", Reference),
            p("author", Reference),
            p("description", String),
        ],
        ResourceType::Procedure => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("code", Token),
            p("status", Token),
            p("category", Token),
            p("date", Date),
            p("encounter", Reference),
        ],
        ResourceType::ServiceRequest => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("code", Token),
            p("category", Token),
            p("status", Token),
            p("intent", Token),
            p("authored", Date),
            p("occurrence", Date),
            p("encounter", Reference),
        ],
        ResourceType::Immunization => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("vaccine-code", Token),
            p("date", Date),
        ],
        ResourceType::Specimen => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("type", Token),
            p("collected", Date),
            p("date", Date),
        ],
        ResourceType::CarePlan => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("category", Token),
            p("date", Date),
        ],
        ResourceType::CareTeam => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("role", Token),
        ],
        ResourceType::Goal => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("lifecycle-status", Token),
            p("target-date", Date),
        ],
        ResourceType::Provenance => vec![p("target", Reference), p("recorded", Date)],
        ResourceType::AuditEvent => vec![
            p("patient", Reference),
            p("entity", Reference),
            p("date", Date),
        ],
        ResourceType::Practitioner | ResourceType::Organization | ResourceType::Location => {
            vec![p("identifier", Token), p("name", String)]
        }
        ResourceType::PractitionerRole => vec![
            p("identifier", Token),
            p("practitioner", Reference),
            p("organization", Reference),
        ],
        ResourceType::Task => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("focus", Reference),
            p("authored-on", Date),
        ],
        ResourceType::Communication => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("based-on", Reference),
            p("sent", Date),
        ],
        ResourceType::Appointment => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("status", Token),
            p("date", Date),
        ],
        ResourceType::Slot => vec![
            p("identifier", Token),
            p("schedule", Reference),
            p("status", Token),
            p("start", Date),
        ],
        ResourceType::Coverage => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("status", Token),
        ],
        ResourceType::Device => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("status", Token),
            p("type", Token),
        ],
        ResourceType::ImagingStudy => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("basedon", Reference),
            p("started", Date),
        ],
        _ => vec![
            p("identifier", Token),
            p("patient", Reference),
            p("subject", Reference),
            p("status", Token),
            p("code", Token),
            p("date", Date),
        ],
    };

    // Profile-specific overrides anchored in vendor documentation:
    if matches!(profile, ServerProfileKind::OracleLike) && matches!(rt, ResourceType::Procedure) {
        // Oracle Health Procedure search has NO `code` or `status` parameter (forces client-side filtering).
        base.retain(|sp| sp.name != "code" && sp.name != "status");
    }
    if matches!(profile, ServerProfileKind::EpicLike) && matches!(rt, ResourceType::Observation) {
        // Epic Observation R4 does not support `value-quantity`, `based-on`, or `specimen`
        // (sending them triggers Epic's silent-empty post-filter trap in engine.rs).
        base.retain(|sp| !matches!(sp.name, "value-quantity" | "based-on" | "specimen"));
    }

    base
}

/// Parse URL query string into percent-decoded `(key, value)` pairs.
pub fn parse_query_pairs(query: &str) -> Vec<(String, String)> {
    if query.is_empty() {
        return Vec::new();
    }
    query
        .split('&')
        .filter(|seg| !seg.is_empty())
        .map(|seg| match seg.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(seg), String::new()),
        })
        .collect()
}

pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((h << 4) | l);
                    i += 3;
                    continue;
                }
                out.push(b'%');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Split a FHIR OR-list on unescaped commas (`\,` stays literal) while preserving `\\` and `\|`
/// escape sequences intact for downstream `split_token_needle` (so `sys\\|code` parses as system `sys\`
/// + code `code`, and `a\\,b` splits on `,` cleanly!).
pub fn split_fhir_or_values(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&next) = chars.peek() {
                if next == ',' {
                    chars.next();
                    cur.push(',');
                    continue;
                }
                // Preserve `\\`, `\|`, `\$`, etc. so `split_token_needle` sees exact escape semantics!
                cur.push('\\');
                cur.push(chars.next().unwrap());
                continue;
            }
        }
        if c == ',' {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    out.push(cur);
    out
}

/// Unescape FHIR parameter backslash escapes (`\\`, `\|`, `\$`, `\,`) for non-token parameters.
fn unescape_fhir_value(raw: &str) -> String {
    if !raw.contains('\\') {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
                continue;
            }
        }
        out.push(c);
    }
    out
}

/// Split a FHIR token into `(Option<system>, Option<code>)` handling:
/// - `code` -> `(None, Some(code))` (any system)
/// - `system|code` -> `(Some(system), Some(code))` (exact system + code)
/// - `system|` -> `(Some(system), None)` (any code in `system` — fixes B-09!)
/// - `|code` -> `(Some(""), Some(code))` (ONLY codings with NO system — fixes B-09!)
/// - `\|` backslash escape -> literal `|`
pub fn split_token_needle(raw: &str) -> (Option<String>, Option<String>) {
    let mut left = String::new();
    let mut right = String::new();
    let mut found_pipe = false;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                if found_pipe {
                    right.push(next);
                } else {
                    left.push(next);
                }
                continue;
            }
        }
        if c == '|' && !found_pipe {
            found_pipe = true;
        } else if found_pipe {
            right.push(c);
        } else {
            left.push(c);
        }
    }
    if !found_pipe {
        (None, Some(left))
    } else {
        let code_opt = if right.is_empty() { None } else { Some(right) };
        (Some(left), code_opt)
    }
}

/// Spec-compliant FHIR token comparison (fixes B-09).
pub fn token_pair_matches(
    res_system: Option<&str>,
    res_code: &str,
    needle_system: Option<&str>,
    needle_code: Option<&str>,
) -> bool {
    match (needle_system, needle_code) {
        // `code` -> match code regardless of system
        (None, Some(nc)) => res_code == nc,
        // `|code` -> match ONLY when resource coding has NO system
        (Some(""), Some(nc)) => res_system.is_none_or(str::is_empty) && res_code == nc,
        // `system|` -> match ANY code with matching system
        (Some(ns), None) => !ns.is_empty() && res_system == Some(ns),
        // `system|code` -> match both exact system and exact code
        (Some(ns), Some(nc)) => res_system == Some(ns) && res_code == nc,
        // `|` alone
        (None, None) => false,
    }
}

/// Validate search parameter syntax (date values/prefixes, quantity numbers, `:missing` booleans)
/// BEFORE running candidate selection so invalid parameters ALWAYS return HTTP 400 even on empty result sets.
pub fn validate_predicate_syntax(
    profile: ServerProfileKind,
    base: &str,
    modifier: Option<&str>,
    raw_value: &str,
) -> Result<(), String> {
    if modifier == Some("missing") {
        return match raw_value {
            "true" | "false" => Ok(()),
            _ => Err("Modifier :missing requires 'true' or 'false'".into()),
        };
    }

    let choices = split_fhir_or_values(raw_value);
    match base {
        "_lastUpdated" | "birthdate" | "date" | "effective" | "effective-time" | "authoredon"
        | "authored-on" | "authored" | "sent" | "start" | "started" | "onset-date"
        | "recorded-date" | "abatement-date" | "issued" | "whenhandedover" | "whenprepared"
        | "collected" | "recorded" | "period" | "occurrence" | "target-date" => {
            for choice in &choices {
                parse_date_search_choice(choice, profile)?;
            }
        }
        "value-quantity" => {
            for choice in &choices {
                parse_quantity_search_choice(choice)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Evaluate a single search predicate `(base, modifier, or_values)` against a resource.
pub fn resource_matches_predicate(
    chart: &ChartIndex,
    res: &StoredResource,
    projected_json: &Value,
    profile: ServerProfileKind,
    knobs: &ProfileKnobs,
    base: &str,
    modifier: Option<&str>,
    raw_value: &str,
) -> Result<bool, String> {
    // 1. `:missing` modifier (fixes B-10: evaluates ACTUAL FHIR element extractor!)
    if modifier == Some("missing") {
        let want_missing = match raw_value {
            "true" => true,
            "false" => false,
            _ => return Err("Modifier :missing requires 'true' or 'false'".into()),
        };
        let is_present = param_is_present(res, projected_json, base);
        return Ok(is_present != want_missing);
    }

    let choices = split_fhir_or_values(raw_value);

    // 2. `:not` modifier on token / id / reference / date parameters
    if modifier == Some("not") {
        for c in &choices {
            if matches_single_choice(chart, res, projected_json, profile, knobs, base, None, c)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    // 3. Standard OR across comma-separated values
    for choice in &choices {
        if matches_single_choice(
            chart,
            res,
            projected_json,
            profile,
            knobs,
            base,
            modifier,
            choice,
        )? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn matches_single_choice(
    chart: &ChartIndex,
    res: &StoredResource,
    projected: &Value,
    profile: ServerProfileKind,
    knobs: &ProfileKnobs,
    base: &str,
    modifier: Option<&str>,
    choice: &str,
) -> Result<bool, String> {
    // Special common params
    match base {
        "_id" => {
            let unesc = unescape_fhir_value(choice);
            return Ok(res.id == unesc);
        }
        "_tag" => {
            let (ns, nc) = split_token_needle(choice);
            let tags = projected
                .get("meta")
                .and_then(|m| m.get("tag"))
                .map(extract_tokens_from_value)
                .unwrap_or_default();
            return Ok(tags
                .iter()
                .any(|(s, c)| token_pair_matches(s.as_deref(), c, ns.as_deref(), nc.as_deref())));
        }
        "_lastUpdated" => {
            // Read from projected JSON so post-as_of redacted meta.lastUpdated is never leaked!
            let Some(lu) = projected
                .get("meta")
                .and_then(|m| m.get("lastUpdated"))
                .and_then(Value::as_str)
                .and_then(FhirDateInterval::parse)
            else {
                // Still validate date syntax
                parse_date_search_choice(choice, profile)?;
                return Ok(false);
            };
            return eval_date_choice(&lu, choice, profile);
        }
        "patient" | "subject" => {
            let unesc = unescape_fhir_value(choice);
            let target = normalize_patient_target(&unesc);
            return Ok(res.patient_ref.as_deref() == Some(target.as_str()));
        }
        "identifier" => {
            let (ns, nc) = split_token_needle(choice);
            let idents = projected
                .get("identifier")
                .map(extract_identifier_tokens)
                .unwrap_or_default();
            return Ok(idents
                .iter()
                .any(|(s, v)| token_pair_matches(s.as_deref(), v, ns.as_deref(), nc.as_deref())));
        }
        "name" | "family" | "given" | "description" | "value-string" => {
            let unesc = unescape_fhir_value(choice);
            return Ok(matches_string_param(res, projected, base, modifier, &unesc));
        }
        "birthdate" => {
            let Some(bd) = projected
                .get("birthDate")
                .and_then(Value::as_str)
                .and_then(FhirDateInterval::parse)
            else {
                parse_date_search_choice(choice, profile)?;
                return Ok(false);
            };
            return eval_date_choice(&bd, choice, profile);
        }
        "date" | "effective" | "effective-time" | "authoredon" | "authored-on" | "authored"
        | "sent" | "start" | "started" | "onset-date" | "recorded-date" | "abatement-date"
        | "issued" | "whenhandedover" | "whenprepared" | "collected" | "recorded" | "period"
        | "occurrence" | "target-date" => {
            let dts = extract_named_dates(res, projected, base);
            if dts.is_empty() {
                parse_date_search_choice(choice, profile)?;
                return Ok(false);
            }
            for dt in &dts {
                if eval_date_choice(dt, choice, profile)? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        "value-quantity" => {
            return eval_quantity_choice(projected, choice);
        }
        _ => {}
    }

    // Reference search params
    if let Some(ref_fields) = reference_field_paths(&res.resource_type, base) {
        let unesc = unescape_fhir_value(choice);
        let mut refs = Vec::new();
        for path in ref_fields {
            if let Some(v) = get_nested_path(projected, path) {
                collect_raw_references(v, &mut refs);
            }
        }
        return Ok(refs.iter().any(|r| reference_matches(r, &unesc)));
    }

    // `:text` modifier on CodeableConcept params (matches `.text` and `.coding[].display`)
    if modifier == Some("text") {
        let unesc = unescape_fhir_value(choice);
        let texts = extract_concept_texts(&res.resource_type, projected, base);
        let needle_l = unesc.to_ascii_lowercase();
        return Ok(texts
            .iter()
            .any(|t| t.to_ascii_lowercase().contains(&needle_l)));
    }

    // Token search params
    let (ns, nc) = split_token_needle(choice);
    let mut tokens = extract_named_tokens(&res.resource_type, projected, base);

    // Optional legacy v0.6 compatibility ONLY (strictly disabled on all v1 profiles!)
    if base == "code"
        && knobs.legacy_medref_code_shortcut
        && matches!(
            res.resource_type,
            ResourceType::MedicationRequest
                | ResourceType::MedicationStatement
                | ResourceType::MedicationAdministration
                | ResourceType::MedicationDispense
        )
    {
        if let Some(med_ref) = projected
            .get("medicationReference")
            .and_then(|m| m.get("reference"))
            .and_then(Value::as_str)
        {
            if let Some(med_res) = chart.get_by_ref(med_ref) {
                let med_val = med_res.to_value();
                if let Some(mc) = med_val.get("code") {
                    tokens.extend(extract_tokens_from_value(mc));
                }
            }
        }
    }

    Ok(tokens
        .iter()
        .any(|(s, c)| token_pair_matches(s.as_deref(), c, ns.as_deref(), nc.as_deref())))
}

fn parse_date_search_choice(
    choice: &str,
    profile: ServerProfileKind,
) -> Result<(DatePrefix, FhirDateInterval), String> {
    let (mut prefix, raw_date) = DatePrefix::split(choice);
    // Profile-specific date prefix rules (anchored in EHR search environment design.md):
    if matches!(profile, ServerProfileKind::EpicLike) {
        match prefix {
            DatePrefix::Sa => prefix = DatePrefix::Gt,
            DatePrefix::Eb => prefix = DatePrefix::Lt,
            DatePrefix::Ne | DatePrefix::Ap => {
                return Err(format!(
                    "Epic profile does not support date prefix '{}'",
                    prefix.as_str()
                ));
            }
            _ => {}
        }
    }
    let Some(target) = FhirDateInterval::parse(raw_date) else {
        return Err(format!("Invalid FHIR date search parameter value: {choice:?}"));
    };
    Ok((prefix, target))
}

fn eval_date_choice(
    res_dt: &FhirDateInterval,
    choice: &str,
    profile: ServerProfileKind,
) -> Result<bool, String> {
    let (prefix, target) = parse_date_search_choice(choice, profile)?;
    // FHIR R4 §3.1.1.3.2 (verified against live stock HAPI FHIR R4 v7.6.0):
    // `eq` requires search range to fully contain target range (e.g. a multi-day Encounter
    // period does NOT match a single-day `date=YYYY-MM-DD`). Keep period-overlap only in
    // `LegacyV06Compat` for legacy v0.6.2 replay compatibility.
    if matches!(profile, ServerProfileKind::LegacyV06Compat) {
        Ok(res_dt.matches_search_with_period_overlap(prefix, &target))
    } else {
        Ok(res_dt.matches_search(prefix, &target))
    }
}

fn parse_quantity_search_choice(
    choice: &str,
) -> Result<(DatePrefix, f64, Option<&str>, Option<&str>), String> {
    let (prefix, rest) = DatePrefix::split(choice);
    let mut parts = rest.split('|');
    let num_str = parts.next().unwrap_or("");
    let target_val: f64 = num_str
        .parse()
        .map_err(|_| format!("Invalid quantity value: {choice:?}"))?;
    if !target_val.is_finite() {
        return Err(format!("Invalid quantity value: {choice:?}"));
    }
    let want_sys = parts.next().filter(|s| !s.is_empty());
    let want_code = parts.next().filter(|s| !s.is_empty());
    Ok((prefix, target_val, want_sys, want_code))
}

fn eval_quantity_choice(projected: &Value, choice: &str) -> Result<bool, String> {
    let (prefix, target_val, want_sys, want_code) = parse_quantity_search_choice(choice)?;
    let Some(vq) = projected.get("valueQuantity").and_then(Value::as_object) else {
        return Ok(false);
    };
    let Some(res_val) = vq.get("value").and_then(Value::as_f64) else {
        return Ok(false);
    };

    if let Some(ws) = want_sys {
        if vq.get("system").and_then(Value::as_str) != Some(ws) {
            return Ok(false);
        }
    }
    if let Some(wc) = want_code {
        let res_code = vq.get("code").and_then(Value::as_str);
        let res_unit = vq.get("unit").and_then(Value::as_str);
        if res_code != Some(wc) && res_unit != Some(wc) {
            return Ok(false);
        }
    }

    let eps = 1e-9;
    Ok(match prefix {
        DatePrefix::Eq => (res_val - target_val).abs() <= eps,
        DatePrefix::Ne => (res_val - target_val).abs() > eps,
        DatePrefix::Gt | DatePrefix::Sa => res_val > target_val + eps,
        DatePrefix::Ge => res_val >= target_val - eps,
        DatePrefix::Lt | DatePrefix::Eb => res_val < target_val - eps,
        DatePrefix::Le => res_val <= target_val + eps,
        DatePrefix::Ap => (res_val - target_val).abs() <= (target_val.abs() * 0.1).max(eps),
    })
}

/// FHIR string matching: default = case-insensitive prefix match on tokens;
/// `:exact` = case-sensitive exact; `:contains` = case-insensitive substring.
/// Fixes B-11: `Patient?name=Jane Smith` matches `{family:"Smith", given:["Jane"]}` even without `text`!
fn matches_string_param(
    res: &StoredResource,
    projected: &Value,
    base: &str,
    modifier: Option<&str>,
    needle: &str,
) -> bool {
    let mut candidates: Vec<String> = Vec::new();
    match base {
        "name" => {
            if let Some(names) = projected.get("name") {
                match names {
                    Value::String(s) => candidates.push(s.clone()),
                    Value::Array(arr) => {
                        for item in arr {
                            if let Some(obj) = item.as_object() {
                                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                                    candidates.push(t.to_string());
                                }
                                if let Some(f) = obj.get("family").and_then(Value::as_str) {
                                    candidates.push(f.to_string());
                                }
                                if let Some(gs) = obj.get("given").and_then(Value::as_array) {
                                    for g in gs {
                                        if let Some(gs_str) = g.as_str() {
                                            candidates.push(gs_str.to_string());
                                        }
                                    }
                                }
                            } else if let Some(s) = item.as_str() {
                                candidates.push(s.to_string());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        "family" => {
            if let Some(arr) = projected.get("name").and_then(Value::as_array) {
                for item in arr {
                    if let Some(f) = item.get("family").and_then(Value::as_str) {
                        candidates.push(f.to_string());
                    }
                }
            }
        }
        "given" => {
            if let Some(arr) = projected.get("name").and_then(Value::as_array) {
                for item in arr {
                    if let Some(gs) = item.get("given").and_then(Value::as_array) {
                        for g in gs {
                            if let Some(s) = g.as_str() {
                                candidates.push(s.to_string());
                            }
                        }
                    }
                }
            }
        }
        "description" => {
            if let Some(d) = projected.get("description").and_then(Value::as_str) {
                candidates.push(d.to_string());
            }
        }
        "value-string" => {
            if let Some(v) = projected.get("valueString").and_then(Value::as_str) {
                candidates.push(v.to_string());
            }
        }
        _ => {
            let _ = res;
        }
    }

    if candidates.is_empty() {
        return false;
    }

    match modifier {
        Some("exact") => candidates.iter().any(|c| c == needle),
        Some("contains") => {
            let nl = needle.to_ascii_lowercase();
            candidates
                .iter()
                .any(|c| c.to_ascii_lowercase().contains(&nl))
        }
        _ => {
            // Default FHIR prefix semantics: split multi-word search (e.g. "Jane Smith") so every word
            // prefix-matches at least one candidate token (given, family, or word of text).
            let words: Vec<String> = needle
                .split_whitespace()
                .map(|w| w.to_ascii_lowercase())
                .collect();
            if words.is_empty() {
                return false;
            }
            let cand_tokens: Vec<String> = candidates
                .iter()
                .flat_map(|c| {
                    let lower = c.to_ascii_lowercase();
                    let mut v = vec![lower.clone()];
                    v.extend(lower.split_whitespace().map(str::to_string));
                    v
                })
                .collect();
            words
                .iter()
                .all(|w| cand_tokens.iter().any(|ct| ct.starts_with(w)))
        }
    }
}

fn param_is_present(res: &StoredResource, projected: &Value, base: &str) -> bool {
    match base {
        "_id" => !res.id.is_empty(),
        "_lastUpdated" => projected
            .get("meta")
            .and_then(|m| m.get("lastUpdated"))
            .and_then(Value::as_str)
            .is_some(),
        "_tag" => projected
            .get("meta")
            .and_then(|m| m.get("tag"))
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty()),
        "patient" | "subject" => res.patient_ref.is_some(),
        "identifier" => projected
            .get("identifier")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty()),
        "birthdate" => projected.get("birthDate").and_then(Value::as_str).is_some(),
        "date" | "effective" | "effective-time" | "authoredon" | "authored-on" | "authored"
        | "sent" | "start" | "started" | "onset-date" | "recorded-date" | "abatement-date"
        | "issued" | "whenhandedover" | "whenprepared" | "collected" | "recorded" | "period"
        | "occurrence" | "target-date" => !extract_named_dates(res, projected, base).is_empty(),
        "value-quantity" => projected.get("valueQuantity").is_some(),
        "value-string" => projected.get("valueString").is_some(),
        "name" | "family" | "given" => projected.get("name").is_some(),
        "description" => projected.get("description").is_some(),
        _ => {
            if let Some(paths) = reference_field_paths(&res.resource_type, base) {
                return paths.iter().any(|p| {
                    get_nested_path(projected, p).is_some_and(|v| {
                        let mut refs = Vec::new();
                        collect_raw_references(v, &mut refs);
                        !refs.is_empty()
                    })
                });
            }
            !extract_named_tokens(&res.resource_type, projected, base).is_empty()
        }
    }
}

pub fn extract_named_dates(
    res: &StoredResource,
    projected: &Value,
    param: &str,
) -> Vec<FhirDateInterval> {
    if param == "target-date" {
        let mut out = Vec::new();
        if let Some(targets) = projected.get("target").and_then(Value::as_array) {
            for t in targets {
                if let Some(dt) = t
                    .get("dueDate")
                    .and_then(Value::as_str)
                    .and_then(FhirDateInterval::parse)
                {
                    out.push(dt);
                }
            }
        }
        return out;
    }
    extract_named_date(res, projected, param).into_iter().collect()
}

pub fn extract_named_date(
    res: &StoredResource,
    projected: &Value,
    param: &str,
) -> Option<FhirDateInterval> {
    match param {
        "onset-date" => projected
            .get("onsetDateTime")
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse)
            .or_else(|| projected.get("onsetPeriod").and_then(parse_period_value)),
        "recorded-date" | "recorded" => projected
            .get("recordedDate")
            .or_else(|| projected.get("recorded"))
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse),
        "abatement-date" => projected
            .get("abatementDateTime")
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse)
            .or_else(|| projected.get("abatementPeriod").and_then(parse_period_value)),
        "authoredon" | "authored-on" | "authored" => projected
            .get("authoredOn")
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse),
        "occurrence" => projected
            .get("occurrenceDateTime")
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse)
            .or_else(|| {
                projected
                    .get("occurrencePeriod")
                    .and_then(parse_period_value)
            }),
        "target-date" => projected
            .get("target")
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter().find_map(|t| {
                    t.get("dueDate")
                        .and_then(Value::as_str)
                        .and_then(FhirDateInterval::parse)
                })
            }),
        "issued" => projected
            .get("issued")
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse),
        "whenhandedover" => projected
            .get("whenHandedOver")
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse),
        "whenprepared" => projected
            .get("whenPrepared")
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse),
        "period" => {
            // DocumentReference `period` checks `context.period` ONLY (never falls back to `date`!).
            if matches!(res.resource_type, ResourceType::DocumentReference) {
                projected
                    .get("context")
                    .and_then(|c| c.get("period"))
                    .and_then(parse_period_value)
            } else {
                projected
                    .get("context")
                    .and_then(|c| c.get("period"))
                    .and_then(parse_period_value)
                    .or_else(|| projected.get("period").and_then(parse_period_value))
            }
        }
        "collected" => projected
            .get("collection")
            .and_then(|c| c.get("collectedDateTime"))
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse)
            .or_else(|| {
                projected
                    .get("collection")
                    .and_then(|c| c.get("collectedPeriod"))
                    .and_then(parse_period_value)
            }),
        _ => extract_primary_time(&res.resource_type, projected),
    }
}

fn reference_field_paths(rt: &ResourceType, param: &str) -> Option<&'static [&'static str]> {
    Some(match param {
        "encounter" => match rt {
            ResourceType::DocumentReference => &["context.encounter"],
            ResourceType::MedicationAdministration | ResourceType::MedicationDispense => {
                &["context", "encounter"]
            }
            _ => &["encounter"],
        },
        "context" => &["context", "encounter"],
        "based-on" | "basedon" => &["basedOn"],
        "focus" => &["focus"],
        "target" => &["target"],
        "entity" => &["entity"],
        "specimen" => &["specimen"],
        "medication" => &["medicationReference"],
        "request" => &["request"],
        "prescription" => &["authorizingPrescription"],
        "author" => &["author"],
        "location" => &["location"],
        "part-of" => &["partOf"],
        "practitioner" => &["practitioner"],
        "organization" => match rt {
            ResourceType::HealthcareService => &["providedBy"],
            _ => &["organization"],
        },
        "schedule" => &["schedule"],
        "actor" => &["actor"],
        "device" => &["device"],
        "appointment" => &["appointment"],
        _ => return None,
    })
}

fn get_nested_path<'a>(val: &'a Value, path: &str) -> Option<&'a Value> {
    let mut cur = val;
    for seg in path.split('.') {
        cur = cur.get(seg)?;
    }
    Some(cur)
}

fn reference_matches(stored_ref: &str, needle: &str) -> bool {
    if stored_ref == needle {
        return true;
    }
    let stored_canon = ResourceRef::parse(stored_ref)
        .map(|r| r.canonical())
        .unwrap_or_else(|| stored_ref.to_string());
    if stored_canon == needle {
        return true;
    }
    if let Some((_, id)) = stored_canon.split_once('/') {
        if id == needle {
            return true;
        }
    }
    if let Some(parsed_n) = ResourceRef::parse(needle) {
        return stored_canon == parsed_n.canonical();
    }
    false
}

pub fn normalize_patient_target(choice: &str) -> String {
    if let Some(parsed) = ResourceRef::parse(choice) {
        return parsed.canonical();
    }
    if choice.contains('/') {
        choice.to_string()
    } else {
        format!("Patient/{choice}")
    }
}

fn extract_named_tokens(
    rt: &ResourceType,
    projected: &Value,
    param: &str,
) -> Vec<(Option<String>, String)> {
    match param {
        "code" => {
            // Strictly resource's own primary code field (NOT component.code for bare `code`, and NO medref!)
            let field = match rt {
                ResourceType::MedicationRequest
                | ResourceType::MedicationStatement
                | ResourceType::MedicationAdministration
                | ResourceType::MedicationDispense => "medicationCodeableConcept",
                ResourceType::DeviceRequest => "codeCodeableConcept",
                ResourceType::Immunization => "vaccineCode",
                _ => "code",
            };
            projected
                .get(field)
                .map(extract_tokens_from_value)
                .unwrap_or_default()
        }
        "combo-code" => extract_code_tokens(rt, projected),
        "component-code" => {
            let mut out = Vec::new();
            if let Some(comps) = projected.get("component").and_then(Value::as_array) {
                for comp in comps {
                    if let Some(c) = comp.get("code") {
                        out.extend(extract_tokens_from_value(c));
                    }
                }
            }
            out
        }
        "vaccine-code" => projected
            .get("vaccineCode")
            .map(extract_tokens_from_value)
            .unwrap_or_default(),
        "clinical-status" => projected
            .get("clinicalStatus")
            .map(extract_tokens_from_value)
            .unwrap_or_default(),
        "verification-status" => projected
            .get("verificationStatus")
            .map(extract_tokens_from_value)
            .unwrap_or_default(),
        "lifecycle-status" => projected
            .get("lifecycleStatus")
            .map(extract_tokens_from_value)
            .unwrap_or_default(),
        "value-concept" => projected
            .get("valueCodeableConcept")
            .map(extract_tokens_from_value)
            .unwrap_or_default(),
        "role" => {
            let mut out = Vec::new();
            if let Some(parts) = projected.get("participant").and_then(Value::as_array) {
                for p in parts {
                    if let Some(r) = p.get("role") {
                        out.extend(extract_tokens_from_value(r));
                    }
                }
            }
            out
        }
        other => projected
            .get(other)
            .map(extract_tokens_from_value)
            .unwrap_or_default(),
    }
}

fn extract_concept_texts(rt: &ResourceType, projected: &Value, param: &str) -> Vec<String> {
    let mut out = Vec::new();
    let field = match param {
        "code" => match rt {
            ResourceType::MedicationRequest
            | ResourceType::MedicationStatement
            | ResourceType::MedicationAdministration
            | ResourceType::MedicationDispense => "medicationCodeableConcept",
            ResourceType::Immunization => "vaccineCode",
            _ => "code",
        },
        "vaccine-code" => "vaccineCode",
        "clinical-status" => "clinicalStatus",
        "verification-status" => "verificationStatus",
        other => other,
    };
    if let Some(v) = projected.get(field) {
        collect_display_texts(v, &mut out);
    }
    out
}

fn collect_display_texts(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::String(s) => out.push(s.clone()),
        Value::Array(arr) => {
            for item in arr {
                collect_display_texts(item, out);
            }
        }
        Value::Object(map) => {
            if let Some(t) = map.get("text").and_then(Value::as_str) {
                out.push(t.to_string());
            }
            if let Some(d) = map.get("display").and_then(Value::as_str) {
                out.push(d.to_string());
            }
            if let Some(codings) = map.get("coding").and_then(Value::as_array) {
                for c in codings {
                    collect_display_texts(c, out);
                }
            }
        }
        _ => {}
    }
}
