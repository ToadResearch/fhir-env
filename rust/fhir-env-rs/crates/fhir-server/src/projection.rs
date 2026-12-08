use fhir_core::ResourceType;
use serde_json::{json, Map, Value};

/// Summary mode for FHIR `_summary` search/read control.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SummaryMode {
    True,
    Text,
    Data,
    Count,
    False,
}

impl SummaryMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "true" => Some(Self::True),
            "text" => Some(Self::Text),
            "data" => Some(Self::Data),
            "count" => Some(Self::Count),
            "false" => Some(Self::False),
            _ => None,
        }
    }
}

/// Apply `_elements` and/or `_summary` projection to a resource, returning
/// `(projected_json, exposed_top_level_fields)`.
/// Adds the FHIR `SUBSETTED` tag to `meta.tag` whenever fields are omitted.
pub fn project_payload(
    rt: &ResourceType,
    resource: &Value,
    elements: Option<&[String]>,
    summary: Option<SummaryMode>,
) -> (Value, Vec<String>) {
    let Some(obj) = resource.as_object() else {
        return (resource.clone(), Vec::new());
    };

    if let Some(elems) = elements {
        let mut out = Map::new();
        let mut exposed = Vec::new();
        for mandatory in ["resourceType", "id"] {
            if let Some(v) = obj.get(mandatory) {
                out.insert(mandatory.to_string(), v.clone());
                exposed.push(mandatory.to_string());
            }
        }
        for req in elems {
            let top = req.split('.').next().unwrap_or(req.as_str()).trim();
            if top.is_empty() || top == "resourceType" || top == "id" || top == "meta" {
                continue;
            }
            if let Some(v) = obj.get(top) {
                if !out.contains_key(top) {
                    out.insert(top.to_string(), v.clone());
                    exposed.push(top.to_string());
                }
            }
        }
        let meta = add_subsetted_tag(obj.get("meta"));
        out.insert("meta".to_string(), meta);
        exposed.push("meta".to_string());
        exposed.sort();
        exposed.dedup();
        let proj = Value::Object(out);
        if matches!(rt, ResourceType::DocumentReference) && !docref_has_inline_data(&proj) {
            exposed.retain(|f| f != "content");
        }
        return (proj, exposed);
    }

    let (proj, mut exposed) = match summary {
        None | Some(SummaryMode::False) | Some(SummaryMode::Count) => {
            let mut exposed: Vec<String> = obj.keys().cloned().collect();
            exposed.sort();
            (resource.clone(), exposed)
        }
        Some(SummaryMode::Text) => {
            let mut out = Map::new();
            let mut exposed = Vec::new();
            for k in ["resourceType", "id", "text"] {
                if let Some(v) = obj.get(k) {
                    out.insert(k.to_string(), v.clone());
                    exposed.push(k.to_string());
                }
            }
            out.insert("meta".to_string(), add_subsetted_tag(obj.get("meta")));
            exposed.push("meta".to_string());
            exposed.sort();
            (Value::Object(out), exposed)
        }
        Some(SummaryMode::Data) => {
            let mut out = obj.clone();
            out.remove("text");
            out.insert("meta".to_string(), add_subsetted_tag(obj.get("meta")));
            let mut exposed: Vec<String> = out.keys().cloned().collect();
            exposed.sort();
            (Value::Object(out), exposed)
        }
        Some(SummaryMode::True) => {
            let keep = summary_fields_for(rt);
            let mut out = Map::new();
            let mut exposed = Vec::new();
            for k in keep {
                if *k == "meta" {
                    continue;
                }
                if let Some(v) = obj.get(*k) {
                    out.insert((*k).to_string(), v.clone());
                    exposed.push((*k).to_string());
                }
            }
            out.insert("meta".to_string(), add_subsetted_tag(obj.get("meta")));
            exposed.push("meta".to_string());
            exposed.sort();
            exposed.dedup();
            (Value::Object(out), exposed)
        }
    };
    if matches!(rt, ResourceType::DocumentReference) && !docref_has_inline_data(&proj) {
        exposed.retain(|f| f != "content");
    }
    (proj, exposed)
}

fn docref_has_inline_data(val: &Value) -> bool {
    val.get("content")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().any(|item| {
                item.get("attachment")
                    .and_then(|a| a.get("data"))
                    .and_then(Value::as_str)
                    .is_some_and(|d| !d.is_empty())
            })
        })
}

fn add_subsetted_tag(existing_meta: Option<&Value>) -> Value {
    let mut meta = existing_meta
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let subsetted = json!({
        "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationValue",
        "code": "SUBSETTED"
    });
    let tags = meta
        .entry("tag".to_string())
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Some(arr) = tags.as_array_mut() {
        let already = arr
            .iter()
            .any(|t| t.get("code").and_then(Value::as_str) == Some("SUBSETTED"));
        if !already {
            arr.push(subsetted);
        }
    }
    Value::Object(meta)
}

/// Standard FHIR R4 `isSummary` fields per resource type.
fn summary_fields_for(rt: &ResourceType) -> &'static [&'static str] {
    match rt {
        ResourceType::Patient => &[
            "resourceType",
            "id",
            "identifier",
            "active",
            "name",
            "telecom",
            "gender",
            "birthDate",
            "deceasedBoolean",
            "deceasedDateTime",
            "address",
            "managingOrganization",
        ],
        ResourceType::Observation => &[
            "resourceType",
            "id",
            "identifier",
            "basedOn",
            "partOf",
            "status",
            "code",
            "subject",
            "focus",
            "encounter",
            "effectiveDateTime",
            "effectivePeriod",
            "effectiveTiming",
            "effectiveInstant",
            "issued",
            "performer",
            "valueQuantity",
            "valueCodeableConcept",
            "valueString",
            "valueBoolean",
            "valueInteger",
            "valueRange",
            "valueRatio",
            "valueTime",
            "valueDateTime",
            "valuePeriod",
            "dataAbsentReason",
            "hasMember",
            "derivedFrom",
            "component",
        ],
        ResourceType::Condition => &[
            "resourceType",
            "id",
            "identifier",
            "clinicalStatus",
            "verificationStatus",
            "code",
            "bodySite",
            "subject",
            "encounter",
            "onsetDateTime",
            "onsetPeriod",
            "onsetString",
            "recordedDate",
            "recorder",
            "asserter",
        ],
        ResourceType::MedicationRequest => &[
            "resourceType",
            "id",
            "status",
            "intent",
            "priority",
            "doNotPerform",
            "reportedBoolean",
            "reportedReference",
            "medicationCodeableConcept",
            "medicationReference",
            "subject",
            "authoredOn",
            "requester",
            "reasonCode",
            "reasonReference",
        ],
        ResourceType::MedicationAdministration => &[
            "resourceType",
            "id",
            "status",
            "category",
            "medicationCodeableConcept",
            "medicationReference",
            "subject",
            "context",
            "effectiveDateTime",
            "effectivePeriod",
            "performer",
            "request",
        ],
        ResourceType::MedicationDispense => &[
            "resourceType",
            "id",
            "status",
            "category",
            "medicationCodeableConcept",
            "medicationReference",
            "subject",
            "context",
            "whenPrepared",
            "whenHandedOver",
        ],
        ResourceType::MedicationStatement => &[
            "resourceType",
            "id",
            "identifier",
            "status",
            "category",
            "medicationCodeableConcept",
            "medicationReference",
            "subject",
            "context",
            "effectiveDateTime",
            "effectivePeriod",
            "dateAsserted",
        ],
        ResourceType::Encounter => &[
            "resourceType",
            "id",
            "identifier",
            "status",
            "class",
            "type",
            "serviceType",
            "subject",
            "participant",
            "reasonCode",
            "diagnosis",
        ],
        ResourceType::DocumentReference => &[
            "resourceType",
            "id",
            "masterIdentifier",
            "identifier",
            "status",
            "docStatus",
            "type",
            "category",
            "subject",
            "date",
            "author",
            "description",
            "content",
            "context",
        ],
        ResourceType::DiagnosticReport => &[
            "resourceType",
            "id",
            "identifier",
            "status",
            "category",
            "code",
            "subject",
            "encounter",
            "effectiveDateTime",
            "effectivePeriod",
            "issued",
            "performer",
            "conclusion",
        ],
        ResourceType::AllergyIntolerance => &[
            "resourceType",
            "id",
            "identifier",
            "clinicalStatus",
            "verificationStatus",
            "type",
            "category",
            "criticality",
            "code",
            "patient",
            "encounter",
            "recordedDate",
            "reaction",
        ],
        ResourceType::Procedure => &[
            "resourceType",
            "id",
            "identifier",
            "status",
            "statusReason",
            "category",
            "code",
            "subject",
            "encounter",
            "performedDateTime",
            "performedPeriod",
            "performedString",
            "performer",
            "reasonCode",
            "outcome",
        ],
        ResourceType::ServiceRequest => &[
            "resourceType",
            "id",
            "identifier",
            "status",
            "intent",
            "category",
            "priority",
            "code",
            "subject",
            "encounter",
            "occurrenceDateTime",
            "occurrencePeriod",
            "authoredOn",
            "requester",
        ],
        ResourceType::Immunization => &[
            "resourceType",
            "id",
            "status",
            "statusReason",
            "vaccineCode",
            "patient",
            "encounter",
            "occurrenceDateTime",
            "occurrenceString",
            "primarySource",
        ],
        _ => &[
            "resourceType",
            "id",
            "identifier",
            "status",
            "code",
            "type",
            "category",
            "subject",
            "patient",
            "date",
            "period",
        ],
    }
}

/// Transform a `DocumentReference` into Epic's two-hop `DocumentReference -> Binary/<id>` form
/// when `epic_two_hop_notes` is enabled, stripping inline `attachment.data` and setting `url`.
pub fn apply_epic_two_hop_docref(raw: &Value, binary_ids: &[String]) -> Value {
    if binary_ids.is_empty() {
        return raw.clone();
    }
    let mut cloned = raw.clone();
    if let Some(contents) = cloned.get_mut("content").and_then(Value::as_array_mut) {
        for (i, item) in contents.iter_mut().enumerate() {
            let suffix = format!("-b{i}");
            let matched_id = binary_ids
                .iter()
                .find(|id| id.ends_with(&suffix))
                .or_else(|| binary_ids.get(i));
            if let Some(bin_id) = matched_id {
                if let Some(att) = item.get_mut("attachment").and_then(Value::as_object_mut) {
                    let has_non_empty_data = att
                        .get("data")
                        .and_then(Value::as_str)
                        .is_some_and(|d| !d.is_empty());
                    if has_non_empty_data {
                        att.remove("data");
                        att.insert("url".to_string(), Value::String(format!("Binary/{bin_id}")));
                    }
                }
            }
        }
    }
    cloned
}

/// Slot-aligned variant of `apply_epic_two_hop_docref` preserving 1-to-1 `content[i]` indexing
/// even when earlier attachments omit or leave empty `data`.
pub fn apply_epic_two_hop_docref_slots(raw: &Value, content_binary_ids: &[Option<String>]) -> Value {
    if content_binary_ids.iter().all(Option::is_none) {
        return raw.clone();
    }
    let mut cloned = raw.clone();
    if let Some(contents) = cloned.get_mut("content").and_then(Value::as_array_mut) {
        for (i, item) in contents.iter_mut().enumerate() {
            if let Some(Some(bin_id)) = content_binary_ids.get(i) {
                if let Some(att) = item.get_mut("attachment").and_then(Value::as_object_mut) {
                    if att.remove("data").is_some() {
                        att.insert("url".to_string(), Value::String(format!("Binary/{bin_id}")));
                    }
                }
            }
        }
    }
    cloned
}
