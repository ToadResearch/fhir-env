//! Chart loading and normalisation: one compact row per FHIR resource.
//!
//! A chart is one shard (NDJSON), the same file the fhir-env server indexes. The browser gets
//! the rows; full resource JSON is fetched on demand.

use base64::Engine;
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::HashMap;

#[derive(Serialize, Clone, Default)]
pub struct Row {
    #[serde(rename = "ref")]
    pub reference: String,
    #[serde(rename = "type")]
    pub rtype: String,
    pub id: String,
    pub section: &'static str,
    pub date: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub end: String,
    pub status: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub vstatus: String,
    pub title: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub code: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub csys: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub cat: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub enc: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub foreign: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub value: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num: Option<f64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub unit: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub flag: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub range: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub ver: String,
    #[serde(rename = "hasText", skip_serializing_if = "std::ops::Not::not")]
    pub has_text: bool,
    #[serde(skip_serializing_if = "Map::is_empty")]
    pub x: Map<String, Value>,
}

#[derive(Serialize, Clone, Default)]
pub struct PatientHeader {
    pub id: String,
    pub name: String,
    pub gender: String,
    #[serde(rename = "birthDate")]
    pub birth_date: String,
    pub deceased: bool,
    pub mrn: String,
    pub city: String,
    pub phone: String,
    pub language: String,
    pub race: String,
    pub ethnicity: String,
    pub marital: String,
}

pub struct Chart {
    pub key: String,
    pub patient_id: String,
    pub patient: PatientHeader,
    pub rows: Vec<Row>,
    /// `Type/id` -> raw resource.
    pub resources: HashMap<String, Value>,
    /// bare id -> every `Type/id` carrying it.
    pub by_id: HashMap<String, Vec<String>>,
}

fn s(v: &Value, key: &str) -> String {
    v.get(key).and_then(Value::as_str).unwrap_or("").to_string()
}

fn first(v: &Value) -> &Value {
    match v {
        Value::Array(a) => a.first().unwrap_or(&Value::Null),
        other => other,
    }
}

/// Display text of a CodeableConcept / Coding (or the first of a list of them).
fn cc(v: &Value) -> String {
    let v = first(v);
    if let Some(text) = v.as_str() {
        return text.to_string();
    }
    if let Some(t) = v.get("text").and_then(Value::as_str) {
        return t.to_string();
    }
    let codings = v.get("coding").and_then(Value::as_array);
    for field in ["display", "code"] {
        if let Some(found) = codings.and_then(|c| c.iter().find_map(|x| x.get(field).and_then(Value::as_str))) {
            return found.to_string();
        }
    }
    v.get("display").or_else(|| v.get("code")).and_then(Value::as_str).unwrap_or("").to_string()
}

fn sys_short(system: &str) -> String {
    let lower = system.to_ascii_lowercase();
    for (needle, short) in [
        ("loinc", "LOINC"), ("snomed", "SNOMED"), ("rxnorm", "RxNorm"), ("icd10", "ICD-10"),
        ("icd-10", "ICD-10"), ("icd9", "ICD-9"), ("icd-9", "ICD-9"), ("cvx", "CVX"), ("hcpcs", "HCPCS"),
    ] {
        if lower.contains(needle) {
            return short.to_string();
        }
    }
    system.rsplit('/').next().unwrap_or("").chars().take(24).collect()
}

fn first_code(v: &Value) -> (String, String) {
    let v = first(v);
    if let Some(codings) = v.get("coding").and_then(Value::as_array) {
        for c in codings {
            if let Some(code) = c.get("code").and_then(Value::as_str) {
                return (code.to_string(), sys_short(c.get("system").and_then(Value::as_str).unwrap_or("")));
            }
        }
    }
    (String::new(), String::new())
}

fn fmt_num(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e12 {
        format!("{}", n as i64)
    } else {
        let t = format!("{n:.4}");
        t.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn qty(v: &Value) -> (String, Option<f64>, String) {
    let Some(value) = v.get("value") else { return Default::default() };
    let unit = v.get("unit").or_else(|| v.get("code")).and_then(Value::as_str).unwrap_or("").to_string();
    match value.as_f64() {
        Some(n) => (fmt_num(n), Some(n), unit),
        None => (value.as_str().unwrap_or("").to_string(), None, unit),
    }
}

fn reference(v: &Value) -> String {
    s(v, "reference")
}

fn display(v: &Value) -> String {
    s(first(v), "display")
}

const DATE_FIELDS: [&str; 13] = [
    "effectiveDateTime", "effectiveInstant", "onsetDateTime", "recordedDate", "authoredOn",
    "occurrenceDateTime", "performedDateTime", "date", "issued", "recorded", "dateAsserted",
    "whenHandedOver", "created",
];
const PERIOD_FIELDS: [&str; 4] = ["effectivePeriod", "performedPeriod", "period", "occurrencePeriod"];

fn date_of(r: &Value) -> (String, String) {
    for f in PERIOD_FIELDS {
        if let Some(p) = r.get(f) {
            let (start, end) = (s(p, "start"), s(p, "end"));
            if !start.is_empty() || !end.is_empty() {
                return (start, end);
            }
        }
    }
    for f in DATE_FIELDS {
        if let Some(d) = r.get(f).and_then(Value::as_str) {
            return (d.to_string(), String::new());
        }
    }
    let collected = r.get("collection").map(|c| s(c, "collectedDateTime")).unwrap_or_default();
    (collected, String::new())
}

fn section_of(rtype: &str) -> &'static str {
    match rtype {
        "Condition" => "problems",
        "MedicationRequest" | "MedicationStatement" => "meds",
        "MedicationAdministration" | "MedicationDispense" => "mar",
        "DiagnosticReport" => "reports",
        "DocumentReference" => "notes",
        "Encounter" => "encounters",
        "ServiceRequest" | "Task" | "CommunicationRequest" => "orders",
        "Procedure" => "procedures",
        "Immunization" => "immunizations",
        "AllergyIntolerance" => "allergies",
        "CarePlan" | "CareTeam" | "Goal" => "careplans",
        "Patient" => "demographics",
        _ => "other",
    }
}

fn obs_section(r: &Value) -> &'static str {
    let mut cats: Vec<&str> = Vec::new();
    if let Some(list) = r.get("category").and_then(Value::as_array) {
        for c in list {
            if let Some(codings) = c.get("coding").and_then(Value::as_array) {
                cats.extend(codings.iter().filter_map(|x| x.get("code").and_then(Value::as_str)));
            }
        }
    }
    let profile = r
        .pointer("/meta/profile")
        .and_then(Value::as_array)
        .map(|p| p.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" "))
        .unwrap_or_default();
    if cats.contains(&"vital-signs") {
        "vitals"
    } else if cats.contains(&"laboratory") || profile.contains("labevents") || profile.contains("micro") {
        "labs"
    } else if profile.contains("chartevents") || profile.contains("outputevents") || profile.contains("datetimeevents") {
        "vitals"
    } else if cats.contains(&"social-history") || cats.contains(&"survey") {
        "social"
    } else if r.get("valueQuantity").is_some() || r.get("component").is_some() {
        "labs"
    } else {
        "social"
    }
}

/// Decoded text of the first inline attachment (clinical notes, report narratives).
pub fn note_text(r: &Value) -> Option<String> {
    let mut atts: Vec<&Value> = Vec::new();
    if let Some(content) = r.get("content").and_then(Value::as_array) {
        atts.extend(content.iter().filter_map(|c| c.get("attachment")));
    }
    if let Some(forms) = r.get("presentedForm").and_then(Value::as_array) {
        atts.extend(forms.iter());
    }
    for att in atts {
        if let Some(data) = att.get("data").and_then(Value::as_str) {
            let bytes = base64::engine::general_purpose::STANDARD.decode(data.trim()).ok()?;
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
    }
    None
}

fn put(x: &mut Map<String, Value>, key: &str, value: String) {
    if !value.is_empty() {
        x.insert(key.to_string(), Value::String(value));
    }
}

fn clip(text: String, max: usize) -> String {
    if text.chars().count() <= max { text } else { text.chars().take(max).collect() }
}

pub fn normalise(r: &Value, patient_id: &str, meds: &HashMap<String, String>) -> Row {
    let rtype = s(r, "resourceType");
    let id = s(r, "id");
    let (date, end) = date_of(r);
    let mut row = Row {
        reference: format!("{rtype}/{id}"),
        section: section_of(&rtype),
        date,
        end,
        ..Default::default()
    };
    row.status = match r.get("status").and_then(Value::as_str) {
        Some(st) => st.to_string(),
        None => first_code(r.get("clinicalStatus").unwrap_or(&Value::Null)).0,
    };
    row.vstatus = first_code(r.get("verificationStatus").unwrap_or(&Value::Null)).0;
    let null = Value::Null;
    let g = |k: &str| r.get(k).unwrap_or(&null);

    let mut subject = reference(g("subject"));
    if subject.is_empty() {
        subject = reference(g("patient"));
    }
    if subject.is_empty() {
        subject = reference(g("for"));
    }
    let own = format!("Patient/{patient_id}");
    if subject.starts_with("Patient/") && subject != own {
        row.foreign = subject;
    }
    if rtype == "Patient" && id != patient_id {
        row.foreign = format!("Patient/{id}");
    }
    row.enc = reference(g("encounter"));
    if row.enc.is_empty() {
        row.enc = reference(g("context"));
    }
    if row.enc.is_empty() {
        row.enc = reference(first(g("context").get("encounter").unwrap_or(&null)));
    }
    let code_obj = ["code", "medicationCodeableConcept", "vaccineCode", "type"]
        .iter()
        .map(|k| g(k))
        .find(|v| !v.is_null())
        .unwrap_or(&null);
    row.title = cc(code_obj);
    (row.code, row.csys) = first_code(code_obj);
    row.cat = cc(g("category"));
    let mut x = Map::new();

    match rtype.as_str() {
        "Observation" => {
            row.section = obs_section(r);
            let (mut text, num, mut unit) = qty(g("valueQuantity"));
            if text.is_empty() {
                text = cc(g("valueCodeableConcept"));
            }
            if text.is_empty() {
                for k in ["valueString", "valueBoolean", "valueInteger", "valueDateTime"] {
                    match g(k) {
                        Value::Null => {}
                        Value::String(t) => text = t.clone(),
                        other => text = other.to_string(),
                    }
                    if !text.is_empty() {
                        break;
                    }
                }
            }
            if text.is_empty() {
                let comps: Vec<(String, String, String)> = g("component")
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|c| {
                                let (t, _, u) = qty(c.get("valueQuantity").unwrap_or(&null));
                                (!t.is_empty()).then(|| (cc(c.get("code").unwrap_or(&null)), t, u))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let systolic = comps.iter().find(|c| c.0.contains("ystolic"));
                let diastolic = comps.iter().find(|c| c.0.contains("iastolic"));
                if let (Some(sy), Some(di)) = (systolic, diastolic) {
                    text = format!("{}/{}", sy.1, di.1);
                    unit = sy.2.clone();
                } else {
                    text = comps.iter().take(4).map(|(n, v, u)| format!("{n} {v} {u}").trim().to_string()).collect::<Vec<_>>().join("; ");
                }
            }
            row.value = text;
            row.unit = unit;
            row.num = num;
            row.flag = first_code(g("interpretation")).0;
            let rr = first(g("referenceRange"));
            row.range = s(rr, "text");
            if row.range.is_empty() && !rr.is_null() {
                let (lo, hi) = (qty(rr.get("low").unwrap_or(&null)).0, qty(rr.get("high").unwrap_or(&null)).0);
                if !lo.is_empty() || !hi.is_empty() {
                    row.range = format!("{lo} - {hi}");
                }
            }
            if row.date.is_empty() {
                row.date = s(r, "issued");
            }
        }
        "Condition" => {
            let onset = s(r, "onsetDateTime");
            row.date = if onset.is_empty() { s(r, "recordedDate") } else { onset };
            row.end = s(r, "abatementDateTime");
            put(&mut x, "recorded", s(r, "recordedDate"));
        }
        "MedicationRequest" | "MedicationStatement" | "MedicationAdministration" | "MedicationDispense" => {
            if row.title.is_empty() {
                let mref = reference(g("medicationReference"));
                let mid = mref.rsplit('/').next().unwrap_or("");
                row.title = meds.get(mid).cloned().filter(|t| !t.is_empty()).unwrap_or_else(|| {
                    let d = s(g("medicationReference"), "display");
                    if d.is_empty() { mref.clone() } else { d }
                });
            }
            let dosage = r.get("dosageInstruction").or_else(|| r.get("dosage")).unwrap_or(&null);
            if dosage.is_object() {
                let (t, _, u) = qty(dosage.get("dose").unwrap_or(&null));
                let text = s(dosage, "text");
                let dose = if !text.is_empty() && !text.chars().all(|c| c.is_ascii_digit()) { text } else { format!("{t} {u}").trim().to_string() };
                put(&mut x, "dose", dose);
                let route = cc(dosage.get("route").unwrap_or(&null));
                put(&mut x, "route", if route.is_empty() { cc(dosage.get("method").unwrap_or(&null)) } else { route });
            } else {
                let d0 = first(dosage);
                let mut dose = s(d0, "text");
                if dose.is_empty() {
                    if let Some(rates) = d0.get("doseAndRate").and_then(Value::as_array) {
                        for dr in rates {
                            let (t, _, u) = qty(dr.get("doseQuantity").unwrap_or(&null));
                            if !t.is_empty() {
                                dose = format!("{t} {u}").trim().to_string();
                            }
                        }
                    }
                }
                put(&mut x, "dose", dose);
                put(&mut x, "route", cc(d0.get("route").unwrap_or(&null)));
            }
            put(&mut x, "intent", s(r, "intent"));
            put(&mut x, "requester", s(g("requester"), "display"));
            let reason = cc(g("reasonCode"));
            put(&mut x, "reason", if reason.is_empty() { cc(g("statusReason")) } else { reason });
        }
        "Encounter" => {
            row.title = cc(g("type"));
            if row.title.is_empty() {
                row.title = cc(g("serviceType"));
            }
            if row.title.is_empty() {
                row.title = "Encounter".into();
            }
            put(&mut x, "class", s(g("class"), "code"));
            let loc = s(first(g("location")).get("location").unwrap_or(&null), "display");
            put(&mut x, "location", if loc.is_empty() { s(g("serviceProvider"), "display") } else { loc });
            put(&mut x, "provider", s(first(g("participant")).get("individual").unwrap_or(&null), "display"));
            put(&mut x, "reason", cc(g("reasonCode")));
        }
        "DocumentReference" | "DiagnosticReport" => {
            if rtype == "DocumentReference" {
                put(&mut x, "author", display(g("author")));
                let t = cc(g("type"));
                if !t.is_empty() {
                    row.title = t;
                }
                put(&mut x, "docStatus", s(r, "docStatus"));
            } else {
                put(&mut x, "conclusion", clip(s(r, "conclusion"), 300));
                put(&mut x, "author", display(g("performer")));
                let results: Vec<Value> = g("result")
                    .as_array()
                    .map(|a| a.iter().take(60).map(|o| Value::String(reference(o))).collect())
                    .unwrap_or_default();
                if !results.is_empty() {
                    x.insert("results".into(), Value::Array(results));
                }
            }
            if let Some(text) = note_text(r) {
                x.insert("chars".into(), Value::from(text.chars().count()));
                row.has_text = true;
            }
        }
        "Procedure" => {
            put(&mut x, "reason", cc(g("reasonCode")));
            put(&mut x, "location", s(g("location"), "display"));
        }
        "AllergyIntolerance" => {
            put(&mut x, "criticality", s(r, "criticality"));
            let reactions = g("reaction").as_array().cloned().unwrap_or_default();
            let manifest: Vec<String> = reactions
                .iter()
                .flat_map(|rx| rx.get("manifestation").and_then(Value::as_array).cloned().unwrap_or_default())
                .map(|m| cc(&m))
                .collect();
            put(&mut x, "reaction", manifest.join("; "));
            put(&mut x, "severity", reactions.first().map(|rx| s(rx, "severity")).unwrap_or_default());
            let kinds: Vec<&str> = g("category").as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            put(&mut x, "kind", kinds.join(", "));
            row.cat.clear();
        }
        "ServiceRequest" | "Task" | "CommunicationRequest" => {
            put(&mut x, "intent", s(r, "intent"));
            put(&mut x, "priority", s(r, "priority"));
            put(&mut x, "requester", s(g("requester"), "display"));
            if row.title.is_empty() {
                row.title = s(r, "title");
            }
            if row.title.is_empty() {
                row.title = s(r, "description");
            }
        }
        "CarePlan" => {
            if row.title.is_empty() {
                row.title = "Care plan".into();
            }
            let acts: Vec<String> = g("activity")
                .as_array()
                .map(|a| a.iter().map(|act| cc(act.pointer("/detail/code").unwrap_or(&null))).filter(|t| !t.is_empty()).collect())
                .unwrap_or_default();
            put(&mut x, "activities", clip(acts.join("; "), 300));
        }
        "CareTeam" => {
            if row.title.is_empty() {
                row.title = "Care team".into();
            }
            let members: Vec<String> = g("participant")
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|p| {
                            let m = s(p.get("member").unwrap_or(&null), "display");
                            let role = cc(p.get("role").unwrap_or(&null));
                            (!m.is_empty()).then(|| if role.is_empty() { m } else { format!("{m} ({role})") })
                        })
                        .collect()
                })
                .unwrap_or_default();
            put(&mut x, "members", clip(members.join("; "), 300));
        }
        "Provenance" => {
            row.title = format!("Provenance: {}", s(first(g("agent")).get("who").unwrap_or(&null), "display"));
            let targets: Vec<Value> = g("target").as_array().map(|a| a.iter().take(40).map(|t| Value::String(reference(t))).collect()).unwrap_or_default();
            if !targets.is_empty() {
                x.insert("targets".into(), Value::Array(targets));
            }
        }
        "Organization" | "Location" | "Practitioner" => {
            if let Some(name) = g("name").as_str() {
                row.title = name.to_string();
            }
        }
        "Device" => {
            let name = s(first(g("deviceName")), "name");
            if !name.is_empty() {
                row.title = name;
            }
        }
        "Specimen" => {
            row.title = cc(g("type"));
        }
        "Medication" => {
            if row.title.is_empty() {
                row.title = meds.get(&id).cloned().unwrap_or_default();
            }
        }
        _ => {}
    }
    if row.title.is_empty() {
        row.title = rtype.clone();
    }
    let version = s(g("meta"), "versionId");
    if !version.is_empty() && version != "1" {
        row.ver = version;
    }
    row.rtype = rtype;
    row.id = id;
    row.x = x;
    row
}

fn patient_header(p: &Value) -> PatientHeader {
    let null = Value::Null;
    let names = p.get("name").and_then(Value::as_array).cloned().unwrap_or_default();
    let official = names.iter().find(|n| s(n, "use") == "official").or(names.first()).unwrap_or(&null);
    let given: Vec<&str> = official.get("given").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    let family = s(official, "family");
    let name = match (family.is_empty(), given.is_empty()) {
        (false, false) => format!("{family}, {}", given.join(" ")),
        (false, true) => family,
        (true, false) => given.join(" "),
        _ => "Unknown".into(),
    };
    let mut mrn = String::new();
    for ident in p.get("identifier").and_then(Value::as_array).into_iter().flatten() {
        let is_mr = ident
            .pointer("/type/coding")
            .and_then(Value::as_array)
            .is_some_and(|c| c.iter().any(|x| s(x, "code") == "MR"));
        if is_mr {
            mrn = s(ident, "value");
        }
    }
    let addr = first(p.get("address").unwrap_or(&null));
    let city = [s(addr, "city"), s(addr, "state")].into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(", ");
    let ext_text = |tail: &str| -> String {
        for ext in p.get("extension").and_then(Value::as_array).into_iter().flatten() {
            if s(ext, "url").ends_with(tail) {
                for sub in ext.get("extension").and_then(Value::as_array).into_iter().flatten() {
                    if s(sub, "url") == "text" {
                        return s(sub, "valueString");
                    }
                }
            }
        }
        String::new()
    };
    let phone = p
        .get("telecom")
        .and_then(Value::as_array)
        .and_then(|t| t.iter().find(|x| s(x, "system") == "phone"))
        .map(|t| s(t, "value"))
        .unwrap_or_default();
    PatientHeader {
        id: s(p, "id"),
        name,
        gender: s(p, "gender"),
        birth_date: s(p, "birthDate"),
        deceased: p.get("deceasedDateTime").is_some() || p.get("deceasedBoolean").and_then(Value::as_bool).unwrap_or(false),
        mrn,
        city,
        phone,
        language: cc(first(p.get("communication").unwrap_or(&null)).get("language").unwrap_or(&null)),
        race: ext_text("us-core-race"),
        ethnicity: ext_text("us-core-ethnicity"),
        marital: cc(p.get("maritalStatus").unwrap_or(&null)),
    }
}

impl Chart {
    /// Build a chart from NDJSON text. `patient_hint` is the task's patient id when known.
    pub fn from_ndjson(key: &str, text: &str, patient_hint: Option<&str>) -> Chart {
        let mut resources: HashMap<String, Value> = HashMap::new();
        let mut first_patient = String::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let Ok(r) = serde_json::from_str::<Value>(line) else { continue };
            let (rtype, id) = (s(&r, "resourceType"), s(&r, "id"));
            if rtype.is_empty() || id.is_empty() {
                continue;
            }
            if rtype == "Patient" && first_patient.is_empty() {
                first_patient = id.clone();
            }
            resources.insert(format!("{rtype}/{id}"), r);
        }
        let patient_id = match patient_hint {
            Some(h) if resources.contains_key(&format!("Patient/{h}")) => h.to_string(),
            _ => first_patient,
        };
        let meds: HashMap<String, String> = resources
            .values()
            .filter(|r| s(r, "resourceType") == "Medication")
            .map(|r| (s(r, "id"), cc(r.get("code").unwrap_or(&Value::Null))))
            .collect();
        let mut rows: Vec<Row> = resources.values().map(|r| normalise(r, &patient_id, &meds)).collect();
        rows.sort_by(|a, b| b.date.cmp(&a.date).then_with(|| a.reference.cmp(&b.reference)));
        let mut by_id: HashMap<String, Vec<String>> = HashMap::new();
        for reference in resources.keys() {
            if let Some((_, id)) = reference.split_once('/') {
                by_id.entry(id.to_string()).or_default().push(reference.clone());
            }
        }
        let patient = resources.get(&format!("Patient/{patient_id}")).map(patient_header).unwrap_or_default();
        Chart { key: key.to_string(), patient_id, patient, rows, resources, by_id }
    }

    /// Pretty JSON for the detail drawer (inline base64 is elided) plus decoded note text.
    pub fn resource_detail(&self, reference: &str) -> Option<Value> {
        let r = self.resources.get(reference)?;
        let text = note_text(r);
        let mut shown = r.clone();
        elide_base64(&mut shown);
        Some(serde_json::json!({
            "ref": reference,
            "json": serde_json::to_string_pretty(&shown).unwrap_or_default(),
            "text": text,
        }))
    }
}

fn elide_base64(v: &mut Value) {
    match v {
        Value::Object(map) => {
            for (k, child) in map.iter_mut() {
                if k == "data" {
                    if let Some(text) = child.as_str() {
                        if text.len() > 200 {
                            *child = Value::String(format!("<base64, {} chars: decoded text shown separately>", text.len()));
                            continue;
                        }
                    }
                }
                elide_base64(child);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(elide_base64),
        _ => {}
    }
}
