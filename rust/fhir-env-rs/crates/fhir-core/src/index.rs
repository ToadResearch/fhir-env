use crate::model::{FhirDateInterval, ResIdx, ResourceRef, ResourceType};
use ahash::{AHashMap, AHashSet};
use serde_json::Value;

/// Virtual `Binary` resource synthesized from an inline base64 `DocumentReference.content[].attachment.data`,
/// enabling realistic Epic two-hop `DocumentReference -> Binary` retrieval without mutating the chart.
#[derive(Clone, Debug)]
pub struct VirtualBinary {
    pub id: String,
    pub content_type: String,
    pub data_b64: String,
    pub doc_ref_idx: ResIdx,
    pub patient_ref: Option<String>,
    pub primary_time: Option<FhirDateInterval>,
    pub version_id: String,
}

/// One indexed FHIR R4 resource inside an immutable `ChartIndex`.
/// Stores compact UTF-8 JSON bytes (`raw_bytes: Box<[u8]>`) instead of an expanded `serde_json::Value`
/// DOM tree — cutting RAM usage by ~8× (~1 GB for all 100 MIMIC-IV patients / 936K records)!
#[derive(Clone, Debug)]
pub struct StoredResource {
    pub idx: ResIdx,
    pub resource_type: ResourceType,
    pub id: String,
    pub full_ref: String,
    pub patient_ref: Option<String>,
    pub primary_time: Option<FhirDateInterval>,
    /// Chart-entry availability time used for `as_of` temporal visibility masking
    /// (e.g., `Condition.recordedDate` over `onsetDateTime`, `max(effective, issued)` for labs/reports).
    pub visibility_time: Option<FhirDateInterval>,
    pub last_updated: Option<FhirDateInterval>,
    pub version_id: String,
    pub status: Option<String>,
    /// Compact serialized UTF-8 JSON bytes (1.0× size vs 8× DOM tree).
    pub raw_bytes: Box<[u8]>,
    /// Virtual Binary IDs derived from inline DocumentReference attachments.
    pub binary_ids: Vec<String>,
    /// Slot-aligned virtual Binary IDs matching `DocumentReference.content[i]` 1-to-1.
    pub content_binary_ids: Vec<Option<String>>,
}

impl StoredResource {
    /// Parse compact JSON bytes into a `serde_json::Value` on demand (only for page hits or deep predicates).
    pub fn to_value(&self) -> Value {
        serde_json::from_slice(&self.raw_bytes).unwrap_or(Value::Null)
    }
}

/// Options controlling chart sanitization & indexing at load time.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Resource types to skip at load time (e.g. `Claim`, `ExplanationOfBenefit` on Synthea).
    pub exclude_types: AHashSet<ResourceType>,
    /// Strip synthetic/origin/benchmark `meta.tag` entries that leak gold provenance (default: true).
    pub strip_origin_tags: bool,
    /// Seed realistic `meta.versionId` values (1..=7) when missing or flat `"1"` (default: true).
    pub seed_realistic_versions: bool,
    /// Synthesize virtual `Binary/<doc_id>-b<i>` records for inline `DocumentReference` attachments (default: true).
    pub synthesize_binaries: bool,
    /// Optional single-patient filter when loading a multi-patient raw NDJSON directory.
    pub patient_filter: Option<String>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            exclude_types: AHashSet::new(),
            strip_origin_tags: true,
            seed_realistic_versions: true,
            synthesize_binaries: true,
            patient_filter: None,
        }
    }
}

impl LoadOptions {
    /// Options for legacy v0.6 regression parity replay (preserves raw `versionId="1"` and tags).
    pub fn legacy_compat() -> Self {
        Self {
            exclude_types: AHashSet::new(),
            strip_origin_tags: false,
            seed_realistic_versions: false,
            synthesize_binaries: true,
            patient_filter: None,
        }
    }
}

/// Immutable, thread-safe (`Send + Sync`), `Arc`-shareable indexed FHIR patient chart.
/// Built once per shard load and shared across arbitrary concurrent RL rollouts with O(1) reset.
#[derive(Debug)]
pub struct ChartIndex {
    pub resources: Vec<StoredResource>,
    pub by_ref: AHashMap<String, ResIdx>,
    pub by_type: AHashMap<ResourceType, Vec<ResIdx>>,
    pub by_type_patient: AHashMap<(ResourceType, String), Vec<ResIdx>>,
    /// Indexed by bare code AND `system|code` (strictly NO medicationReference shortcut).
    pub by_type_code: AHashMap<(ResourceType, String), Vec<ResIdx>>,
    pub by_type_category: AHashMap<(ResourceType, String), Vec<ResIdx>>,
    pub by_type_identifier: AHashMap<(ResourceType, String), Vec<ResIdx>>,
    /// Reverse reference index for O(1) `_revinclude`: `(target_idx, "SourceType:param") -> Vec<source_idx>`.
    pub rev_refs: AHashMap<(ResIdx, String), Vec<ResIdx>>,
    /// Virtual `Binary/<id>` map for Epic two-hop note retrieval.
    pub virtual_binaries: AHashMap<String, VirtualBinary>,
    /// Standalone `Binary` ResIdx -> referencing `DocumentReference` ResIdx list (for `as_of` inheritance).
    pub binary_doc_refs: AHashMap<ResIdx, Vec<ResIdx>>,
    /// All patient IDs present in this chart.
    pub patient_ids: Vec<String>,
}

/// Incremental streaming builder for `ChartIndex` — drops each temporary `serde_json::Value` DOM
/// immediately after indexing & compact serialization so peak RAM stays ~1× raw JSON size!
pub struct ChartBuilder {
    opts: LoadOptions,
    resources: Vec<StoredResource>,
    by_ref: AHashMap<String, ResIdx>,
    by_type: AHashMap<ResourceType, Vec<ResIdx>>,
    by_type_patient: AHashMap<(ResourceType, String), Vec<ResIdx>>,
    by_type_code: AHashMap<(ResourceType, String), Vec<ResIdx>>,
    by_type_category: AHashMap<(ResourceType, String), Vec<ResIdx>>,
    by_type_identifier: AHashMap<(ResourceType, String), Vec<ResIdx>>,
    virtual_binaries: AHashMap<String, VirtualBinary>,
    patient_ids: Vec<String>,
    pending_prov_targets: Vec<(usize, Vec<String>)>,
    pending_rev_edges: Vec<(ResIdx, String, String)>,
    pending_binary_refs: Vec<(ResIdx, String)>,
}

impl ChartBuilder {
    pub fn new(opts: LoadOptions) -> Self {
        Self {
            opts,
            resources: Vec::new(),
            by_ref: AHashMap::new(),
            by_type: AHashMap::new(),
            by_type_patient: AHashMap::new(),
            by_type_code: AHashMap::new(),
            by_type_category: AHashMap::new(),
            by_type_identifier: AHashMap::new(),
            virtual_binaries: AHashMap::new(),
            patient_ids: Vec::new(),
            pending_prov_targets: Vec::new(),
            pending_rev_edges: Vec::new(),
            pending_binary_refs: Vec::new(),
        }
    }

    pub fn push_value(&mut self, mut raw: Value) {
        let (rt_str, id_str) = {
            let Some(obj) = raw.as_object() else { return };
            let Some(rt_s) = obj.get("resourceType").and_then(Value::as_str) else {
                return;
            };
            let Some(id_s) = obj.get("id").and_then(Value::as_str) else {
                return;
            };
            if id_s.is_empty() {
                return;
            }
            (rt_s.to_string(), id_s.to_string())
        };
        let rt = ResourceType::from_str_name(&rt_str);
        if self.opts.exclude_types.contains(&rt) {
            return;
        }
        let full_ref = format!("{rt_str}/{id_str}");
        if self.by_ref.contains_key(&full_ref) {
            return;
        }

        if self.opts.strip_origin_tags {
            sanitize_origin_tags(&mut raw);
        }
        let version_id =
            ensure_version_id(&mut raw, &full_ref, &rt, self.opts.seed_realistic_versions);
        let patient_ref = extract_patient_ref(&rt, &raw);
        let primary_time = extract_primary_time(&rt, &raw);
        let visibility_time = extract_visibility_time(&rt, &raw);
        let last_updated = raw
            .get("meta")
            .and_then(|m| m.get("lastUpdated"))
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse);
        let status = extract_status(&raw);

        let idx = ResIdx(self.resources.len() as u32);
        let mut binary_ids = Vec::new();
        let mut content_binary_ids = Vec::new();
        if matches!(rt, ResourceType::DocumentReference) {
            if let Some(contents) = raw.get("content").and_then(Value::as_array) {
                content_binary_ids.resize(contents.len(), None);
                for (i, item) in contents.iter().enumerate() {
                    if let Some(att) = item.get("attachment").and_then(Value::as_object) {
                        if let Some(url) = att.get("url").and_then(Value::as_str) {
                            if let Some(parsed) = ResourceRef::parse(url) {
                                if parsed.resource_type == "Binary" {
                                    self.pending_binary_refs.push((idx, parsed.canonical()));
                                }
                            }
                        }
                        if self.opts.synthesize_binaries {
                            if let Some(data) = att.get("data").and_then(Value::as_str) {
                                if !data.is_empty() {
                                    let bin_id = format!("{id_str}-b{i}");
                                    let bin_ref = format!("Binary/{bin_id}");
                                    let content_type = att
                                        .get("contentType")
                                        .and_then(Value::as_str)
                                        .unwrap_or("text/plain")
                                        .to_string();
                                    self.virtual_binaries.insert(
                                        bin_ref,
                                        VirtualBinary {
                                            id: bin_id.clone(),
                                            content_type,
                                            data_b64: data.to_string(),
                                            doc_ref_idx: idx,
                                            patient_ref: patient_ref.clone(),
                                            primary_time: primary_time.clone(),
                                            version_id: version_id.clone(),
                                        },
                                    );
                                    binary_ids.push(bin_id.clone());
                                    content_binary_ids[i] = Some(bin_id);
                                }
                            }
                        }
                    }
                }
            }
        }

        if matches!(rt, ResourceType::Patient) {
            self.patient_ids.push(id_str.clone());
        }

        // Capture Provenance / AuditEvent targets for B-14 patient attribution in `finish()`.
        if patient_ref.is_none()
            && matches!(rt, ResourceType::Provenance | ResourceType::AuditEvent)
        {
            let target_field = if matches!(rt, ResourceType::Provenance) {
                raw.get("target")
            } else {
                raw.get("entity")
            };
            let mut refs = Vec::new();
            if let Some(v) = target_field {
                collect_raw_references(v, &mut refs);
            }
            if !refs.is_empty() {
                self.pending_prov_targets.push((self.resources.len(), refs));
            }
        }

        // Populate inverted indexes immediately before dropping `raw` DOM!
        self.by_type.entry(rt.clone()).or_default().push(idx);
        if let Some(ref pat) = patient_ref {
            self.by_type_patient
                .entry((rt.clone(), pat.clone()))
                .or_default()
                .push(idx);
        }

        let mut seen_code_keys: AHashSet<String> = AHashSet::new();
        for (sys, code) in extract_code_tokens(&rt, &raw) {
            if seen_code_keys.insert(code.clone()) {
                self.by_type_code
                    .entry((rt.clone(), code.clone()))
                    .or_default()
                    .push(idx);
            }
            if let Some(s) = sys {
                let full_key = format!("{s}|{code}");
                if seen_code_keys.insert(full_key.clone()) {
                    self.by_type_code
                        .entry((rt.clone(), full_key))
                        .or_default()
                        .push(idx);
                }
            }
        }

        if let Some(cat) = raw.get("category") {
            let mut seen_cat: AHashSet<String> = AHashSet::new();
            for (sys, code) in extract_tokens_from_value(cat) {
                if seen_cat.insert(code.clone()) {
                    self.by_type_category
                        .entry((rt.clone(), code.clone()))
                        .or_default()
                        .push(idx);
                }
                if let Some(s) = sys {
                    let fk = format!("{s}|{code}");
                    if seen_cat.insert(fk.clone()) {
                        self.by_type_category
                            .entry((rt.clone(), fk))
                            .or_default()
                            .push(idx);
                    }
                }
            }
        }

        if let Some(ident) = raw.get("identifier") {
            let mut seen_id: AHashSet<String> = AHashSet::new();
            for (sys, val) in extract_identifier_tokens(ident) {
                if seen_id.insert(val.clone()) {
                    self.by_type_identifier
                        .entry((rt.clone(), val.clone()))
                        .or_default()
                        .push(idx);
                }
                if let Some(s) = sys {
                    let fk = format!("{s}|{val}");
                    if seen_id.insert(fk.clone()) {
                        self.by_type_identifier
                            .entry((rt.clone(), fk))
                            .or_default()
                            .push(idx);
                    }
                }
            }
        }

        for (param_name, target_ref) in extract_revinclude_edges(&rt, &raw) {
            self.pending_rev_edges
                .push((idx, format!("{}:{param_name}", rt.as_str()), target_ref));
        }

        // Compact UTF-8 serialization — `raw` DOM is dropped right after this line!
        let raw_bytes = serde_json::to_vec(&raw)
            .unwrap_or_else(|_| b"{}".to_vec())
            .into_boxed_slice();

        self.by_ref.insert(full_ref.clone(), idx);
        self.resources.push(StoredResource {
            idx,
            resource_type: rt,
            id: id_str,
            full_ref,
            patient_ref,
            primary_time,
            visibility_time,
            last_updated,
            version_id,
            status,
            raw_bytes,
            binary_ids,
            content_binary_ids,
        });
    }

    pub fn finish(mut self) -> ChartIndex {
        // Resolve B-14 Provenance & AuditEvent patient attribution.
        for (i, refs) in self.pending_prov_targets {
            let mut found_pat = None;
            for target in refs {
                let norm = ResourceRef::parse(&target)
                    .map(|rr| rr.canonical())
                    .unwrap_or(target);
                if norm.starts_with("Patient/") {
                    found_pat = Some(norm);
                    break;
                }
                if let Some(&target_idx) = self.by_ref.get(&norm) {
                    if let Some(ref pat) = self.resources[target_idx.0 as usize].patient_ref {
                        found_pat = Some(pat.clone());
                        break;
                    }
                }
            }
            if let Some(pat) = found_pat {
                let rt = self.resources[i].resource_type.clone();
                let idx = self.resources[i].idx;
                self.resources[i].patient_ref = Some(pat.clone());
                self.by_type_patient.entry((rt, pat)).or_default().push(idx);
            }
        }

        // Resolve standalone Binary -> referencing DocumentReference map (for `as_of` & patient inheritance).
        let mut binary_doc_refs: AHashMap<ResIdx, Vec<ResIdx>> = AHashMap::new();
        for (doc_idx, bin_ref) in self.pending_binary_refs {
            if let Some(&bin_idx) = self.by_ref.get(&bin_ref) {
                let entry = binary_doc_refs.entry(bin_idx).or_default();
                if !entry.contains(&doc_idx) {
                    entry.push(doc_idx);
                }
                if self.resources[bin_idx.0 as usize].patient_ref.is_none() {
                    if let Some(pat) = self.resources[doc_idx.0 as usize].patient_ref.clone() {
                        self.resources[bin_idx.0 as usize].patient_ref = Some(pat);
                    }
                }
            }
        }

        let mut rev_refs: AHashMap<(ResIdx, String), Vec<ResIdx>> = AHashMap::new();
        for (src_idx, edge_key, target_ref) in self.pending_rev_edges {
            if let Some(&target_idx) = self.by_ref.get(&target_ref) {
                rev_refs.entry((target_idx, edge_key)).or_default().push(src_idx);
            }
        }

        self.patient_ids.sort();
        self.patient_ids.dedup();

        ChartIndex {
            resources: self.resources,
            by_ref: self.by_ref,
            by_type: self.by_type,
            by_type_patient: self.by_type_patient,
            by_type_code: self.by_type_code,
            by_type_category: self.by_type_category,
            by_type_identifier: self.by_type_identifier,
            rev_refs,
            virtual_binaries: self.virtual_binaries,
            binary_doc_refs,
            patient_ids: self.patient_ids,
        }
    }
}

impl ChartIndex {
    pub fn build(raw_resources: Vec<Value>, opts: &LoadOptions) -> Self {
        let mut builder = ChartBuilder::new(opts.clone());
        for raw in raw_resources {
            builder.push_value(raw);
        }
        builder.finish()
    }

    pub fn get(&self, idx: ResIdx) -> &StoredResource {
        &self.resources[idx.0 as usize]
    }

    pub fn get_by_ref(&self, full_ref: &str) -> Option<&StoredResource> {
        let idx = *self.by_ref.get(full_ref)?;
        Some(self.get(idx))
    }

    pub fn len(&self) -> usize {
        self.resources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.resources.is_empty()
    }
}

/// Remove synthetic/origin/benchmark `meta.tag` markers that leak provenance (fixes B-14).
fn sanitize_origin_tags(raw: &mut Value) {
    let Some(meta) = raw.get_mut("meta").and_then(Value::as_object_mut) else {
        return;
    };
    let Some(tags) = meta.get_mut("tag").and_then(Value::as_array_mut) else {
        return;
    };
    tags.retain(|t| {
        let sys = t.get("system").and_then(Value::as_str).unwrap_or("");
        let code = t.get("code").and_then(Value::as_str).unwrap_or("");
        let sys_l = sys.to_ascii_lowercase();
        let code_l = code.to_ascii_lowercase();
        let is_origin_leak = sys_l.contains("origin")
            || sys_l.contains("synthetic-hospital")
            || sys_l.contains("benchmark")
            || sys_l.contains("generator")
            || code_l.starts_with("origin-")
            || code_l.starts_with("synth-")
            || code_l == "gold"
            || code_l == "distractor";
        !is_origin_leak
    });
    if tags.is_empty() {
        meta.remove("tag");
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Ensure every resource has a `meta.versionId`, seeding realistic non-uniform versions (1..=7)
/// when `seed_realistic` is enabled so 98.6% of records don't sit at `W/"1"` (fixes B-14).
fn ensure_version_id(
    raw: &mut Value,
    full_ref: &str,
    rt: &ResourceType,
    seed_realistic: bool,
) -> String {
    let existing = raw
        .get("meta")
        .and_then(|m| m.get("versionId"))
        .and_then(Value::as_str)
        .map(str::to_string);

    let chosen = match existing {
        Some(v) if !v.is_empty() && (!seed_realistic || v != "1") => v,
        _ => {
            if !seed_realistic {
                "1".to_string()
            } else {
                let h = fnv1a_64(full_ref.as_bytes());
                let status = raw.get("status").and_then(Value::as_str).unwrap_or("");
                let base_ver = match status {
                    "amended" | "corrected" | "entered-in-error" | "stopped" | "cancelled" => {
                        2 + (h % 4)
                    }
                    _ => match rt {
                        ResourceType::Patient
                        | ResourceType::Condition
                        | ResourceType::MedicationRequest
                        | ResourceType::CarePlan => 1 + (h % 6),
                        ResourceType::Encounter | ResourceType::DocumentReference => 1 + (h % 4),
                        _ => {
                            let bucket = h % 20;
                            if bucket < 9 {
                                1
                            } else if bucket < 15 {
                                2
                            } else if bucket < 18 {
                                3
                            } else {
                                4
                            }
                        }
                    },
                };
                base_ver.to_string()
            }
        }
    };

    if let Some(obj) = raw.as_object_mut() {
        let meta = obj
            .entry("meta".to_string())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        if let Some(meta_obj) = meta.as_object_mut() {
            meta_obj.insert("versionId".to_string(), Value::String(chosen.clone()));
        }
    }
    chosen
}

pub fn collect_raw_references(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            if let Some(r) = map.get("reference").and_then(Value::as_str) {
                out.push(r.to_string());
            }
            for (k, v) in map {
                if k != "reference" {
                    collect_raw_references(v, out);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_raw_references(item, out);
            }
        }
        _ => {}
    }
}

pub fn extract_patient_ref(rt: &ResourceType, raw: &Value) -> Option<String> {
    if matches!(rt, ResourceType::Patient) {
        let id = raw.get("id").and_then(Value::as_str)?;
        return Some(format!("Patient/{id}"));
    }
    for key in ["subject", "patient", "beneficiary", "for"] {
        if let Some(v) = raw.get(key) {
            let mut refs = Vec::new();
            collect_raw_references(v, &mut refs);
            for r in refs {
                if let Some(parsed) = ResourceRef::parse(&r) {
                    if parsed.resource_type == "Patient" {
                        return Some(parsed.canonical());
                    }
                }
            }
        }
    }
    if matches!(rt, ResourceType::Appointment) {
        if let Some(v) = raw.get("participant") {
            let mut refs = Vec::new();
            collect_raw_references(v, &mut refs);
            for r in refs {
                if let Some(parsed) = ResourceRef::parse(&r) {
                    if parsed.resource_type == "Patient" {
                        return Some(parsed.canonical());
                    }
                }
            }
        }
    }
    if matches!(rt, ResourceType::AppointmentResponse) {
        if let Some(v) = raw.get("actor") {
            let mut refs = Vec::new();
            collect_raw_references(v, &mut refs);
            for r in refs {
                if let Some(parsed) = ResourceRef::parse(&r) {
                    if parsed.resource_type == "Patient" {
                        return Some(parsed.canonical());
                    }
                }
            }
        }
    }
    None
}

pub fn extract_status(raw: &Value) -> Option<String> {
    if let Some(s) = raw.get("status").and_then(Value::as_str) {
        return Some(s.to_string());
    }
    if let Some(cs) = raw.get("clinicalStatus") {
        if let Some(code) = cs
            .get("coding")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("code"))
            .and_then(Value::as_str)
        {
            return Some(code.to_string());
        }
    }
    if let Some(ls) = raw.get("lifecycleStatus").and_then(Value::as_str) {
        return Some(ls.to_string());
    }
    None
}

/// Extract primary clinical date/period interval for sorting and date search (fixes B-12).
pub fn extract_primary_time(rt: &ResourceType, raw: &Value) -> Option<FhirDateInterval> {
    if matches!(rt, ResourceType::Patient) {
        return None;
    }

    if matches!(rt, ResourceType::Goal) {
        if let Some(targets) = raw.get("target").and_then(Value::as_array) {
            for t in targets {
                if let Some(s) = t.get("dueDate").and_then(Value::as_str) {
                    if let Some(dt) = FhirDateInterval::parse(s) {
                        return Some(dt);
                    }
                }
            }
        }
        if let Some(s) = raw.get("startDate").and_then(Value::as_str) {
            if let Some(dt) = FhirDateInterval::parse(s) {
                return Some(dt);
            }
        }
    }

    let scalar_fields: &[&str] = match rt {
        ResourceType::Condition => &["onsetDateTime", "recordedDate", "assertedDate", "date"],
        ResourceType::AllergyIntolerance => &["recordedDate", "onsetDateTime", "lastOccurrence"],
        ResourceType::MedicationRequest => &["authoredOn", "date"],
        ResourceType::MedicationStatement => &["effectiveDateTime", "dateAsserted"],
        ResourceType::MedicationDispense => &["whenHandedOver", "whenPrepared"],
        ResourceType::Immunization => &["occurrenceDateTime", "recorded"],
        ResourceType::DocumentReference => &["date"],
        // DiagnosticReport checks effectiveDateTime -> effectivePeriod BEFORE issued!
        ResourceType::DiagnosticReport => &["effectiveDateTime"],
        // ServiceRequest checks occurrenceDateTime -> occurrencePeriod BEFORE authoredOn!
        ResourceType::ServiceRequest => &["occurrenceDateTime"],
        ResourceType::Procedure => &["performedDateTime"],
        ResourceType::Task => &["authoredOn"],
        _ => &[
            "effectiveDateTime",
            "effectiveInstant",
            "performedDateTime",
            "issued",
            "authoredOn",
            "date",
            "dateTime",
            "dateAsserted",
            "sent",
            "recordedDate",
            "recorded",
            "whenHandedOver",
            "whenPrepared",
            "occurrenceDateTime",
            "started",
            "start",
            "onsetDateTime",
            "assertedDate",
            "startDate",
        ],
    };

    for field in scalar_fields {
        if let Some(s) = raw.get(*field).and_then(Value::as_str) {
            if let Some(dt) = FhirDateInterval::parse(s) {
                return Some(dt);
            }
        }
    }

    for pfield in [
        "effectivePeriod",
        "performedPeriod",
        "period",
        "onsetPeriod",
        "occurrencePeriod",
        "executionPeriod",
        "context",
    ] {
        if pfield == "context" {
            if let Some(p) = raw.get("context").and_then(|c| c.get("period")) {
                if let Some(dt) = parse_period_value(p) {
                    return Some(dt);
                }
            }
            continue;
        }
        if let Some(p) = raw.get(pfield) {
            if let Some(dt) = parse_period_value(p) {
                return Some(dt);
            }
        }
    }

    if let Some(coll) = raw.get("collection") {
        if let Some(s) = coll.get("collectedDateTime").and_then(Value::as_str) {
            if let Some(dt) = FhirDateInterval::parse(s) {
                return Some(dt);
            }
        }
        if let Some(p) = coll.get("collectedPeriod") {
            if let Some(dt) = parse_period_value(p) {
                return Some(dt);
            }
        }
    }

    for field in ["issued", "authoredOn", "recordedDate", "date", "dateAsserted", "startDate"] {
        if let Some(s) = raw.get(field).and_then(Value::as_str) {
            if let Some(dt) = FhirDateInterval::parse(s) {
                return Some(dt);
            }
        }
    }

    None
}

/// Extract chart-entry availability timestamp for `as_of` temporal visibility checks:
/// - `Condition`: prioritizes `recordedDate` over `onsetDateTime` so future diagnoses with historical onset do not leak.
/// - `Observation` / `DiagnosticReport`: uses `max(effective, issued)` so post-`as_of` issued reports do not leak.
/// - `ServiceRequest`: prioritizes `authoredOn`, falling back to `occurrenceDateTime`/`occurrencePeriod`.
/// - `Goal`: prioritizes `startDate`, falling back to `target[].dueDate`.
pub fn extract_visibility_time(rt: &ResourceType, raw: &Value) -> Option<FhirDateInterval> {
    if matches!(rt, ResourceType::Patient) {
        return None;
    }
    match rt {
        ResourceType::Condition => {
            for field in ["recordedDate", "assertedDate", "date"] {
                if let Some(s) = raw.get(field).and_then(Value::as_str) {
                    if let Some(dt) = FhirDateInterval::parse(s) {
                        return Some(dt);
                    }
                }
            }
            extract_primary_time(rt, raw)
        }
        ResourceType::Observation | ResourceType::DiagnosticReport => {
            let eff = extract_primary_time(rt, raw);
            let issued = raw
                .get("issued")
                .and_then(Value::as_str)
                .and_then(FhirDateInterval::parse);
            match (eff, issued) {
                (Some(e), Some(i)) => {
                    if i.visibility_start_ms() >= e.visibility_start_ms() {
                        Some(i)
                    } else {
                        Some(e)
                    }
                }
                (Some(e), None) => Some(e),
                (None, Some(i)) => Some(i),
                (None, None) => None,
            }
        }
        ResourceType::ServiceRequest => raw
            .get("authoredOn")
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse)
            .or_else(|| extract_primary_time(rt, raw)),
        ResourceType::Goal => raw
            .get("startDate")
            .and_then(Value::as_str)
            .and_then(FhirDateInterval::parse)
            .or_else(|| extract_primary_time(rt, raw)),
        _ => extract_primary_time(rt, raw),
    }
}

pub fn parse_period_value(v: &Value) -> Option<FhirDateInterval> {
    let obj = v.as_object()?;
    let start = obj.get("start").and_then(Value::as_str);
    let end = obj.get("end").and_then(Value::as_str);
    FhirDateInterval::from_period(start, end)
}

pub fn extract_tokens_from_value(v: &Value) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    match v {
        Value::String(s) => out.push((None, s.clone())),
        Value::Bool(b) => out.push((None, if *b { "true" } else { "false" }.to_string())),
        Value::Array(arr) => {
            for item in arr {
                out.extend(extract_tokens_from_value(item));
            }
        }
        Value::Object(map) => {
            if let Some(codings) = map.get("coding").and_then(Value::as_array) {
                for c in codings {
                    if let Some(code) = c.get("code").and_then(Value::as_str) {
                        let sys = c.get("system").and_then(Value::as_str).map(str::to_string);
                        out.push((sys, code.to_string()));
                    }
                }
            } else if let Some(code) = map.get("code").and_then(Value::as_str) {
                let sys = map.get("system").and_then(Value::as_str).map(str::to_string);
                out.push((sys, code.to_string()));
            } else if let Some(val) = map.get("value").and_then(Value::as_str) {
                let sys = map.get("system").and_then(Value::as_str).map(str::to_string);
                out.push((sys, val.to_string()));
            }
        }
        _ => {}
    }
    out
}

pub fn extract_identifier_tokens(v: &Value) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    match v {
        Value::Array(arr) => {
            for item in arr {
                out.extend(extract_identifier_tokens(item));
            }
        }
        Value::Object(map) => {
            if let Some(val) = map.get("value").and_then(Value::as_str) {
                let sys = map.get("system").and_then(Value::as_str).map(str::to_string);
                out.push((sys, val.to_string()));
            }
        }
        _ => {}
    }
    out
}

/// Extract `(system, code)` pairs from a resource's primary clinical code field(s).
/// Strictly does NOT follow `medicationReference` (removes B-14 shortcut!).
pub fn extract_code_tokens(rt: &ResourceType, raw: &Value) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    let field = match rt {
        ResourceType::MedicationRequest
        | ResourceType::MedicationStatement
        | ResourceType::MedicationAdministration
        | ResourceType::MedicationDispense => "medicationCodeableConcept",
        ResourceType::DeviceRequest => "codeCodeableConcept",
        ResourceType::Immunization => "vaccineCode",
        ResourceType::DocumentReference | ResourceType::Composition => "type",
        _ => "code",
    };
    if let Some(v) = raw.get(field) {
        out.extend(extract_tokens_from_value(v));
    }
    if matches!(rt, ResourceType::Observation) {
        if let Some(comps) = raw.get("component").and_then(Value::as_array) {
            for comp in comps {
                if let Some(c) = comp.get("code") {
                    out.extend(extract_tokens_from_value(c));
                }
            }
        }
    }
    out
}

fn extract_revinclude_edges(rt: &ResourceType, raw: &Value) -> Vec<(&'static str, String)> {
    let mut edges = Vec::new();
    let mut push_field = |param: &'static str, v: Option<&Value>| {
        if let Some(val) = v {
            let mut refs = Vec::new();
            collect_raw_references(val, &mut refs);
            for r in refs {
                if let Some(parsed) = ResourceRef::parse(&r) {
                    edges.push((param, parsed.canonical()));
                }
            }
        }
    };

    match rt {
        ResourceType::Provenance => push_field("target", raw.get("target")),
        ResourceType::AuditEvent => push_field("entity", raw.get("entity")),
        ResourceType::Observation => {
            push_field("patient", raw.get("subject"));
            push_field("encounter", raw.get("encounter"));
            push_field("based-on", raw.get("basedOn"));
            push_field("specimen", raw.get("specimen"));
            push_field("has-member", raw.get("hasMember"));
        }
        ResourceType::Condition => {
            push_field("patient", raw.get("subject"));
            push_field("encounter", raw.get("encounter"));
        }
        ResourceType::DiagnosticReport => {
            push_field("patient", raw.get("subject"));
            push_field("encounter", raw.get("encounter"));
            push_field("based-on", raw.get("basedOn"));
            push_field("result", raw.get("result"));
        }
        ResourceType::DocumentReference => {
            push_field("patient", raw.get("subject"));
            push_field(
                "encounter",
                raw.get("context").and_then(|c| c.get("encounter")),
            );
        }
        ResourceType::MedicationRequest => {
            push_field("patient", raw.get("subject"));
            push_field("encounter", raw.get("encounter"));
            push_field("medication", raw.get("medicationReference"));
        }
        ResourceType::MedicationAdministration => {
            push_field("patient", raw.get("subject"));
            push_field("request", raw.get("request"));
            push_field("context", raw.get("context"));
            push_field("encounter", raw.get("context"));
            push_field("medication", raw.get("medicationReference"));
        }
        ResourceType::MedicationDispense => {
            push_field("patient", raw.get("subject"));
            push_field("context", raw.get("context"));
            push_field("prescription", raw.get("authorizingPrescription"));
            push_field("medication", raw.get("medicationReference"));
        }
        ResourceType::Procedure => {
            push_field("patient", raw.get("subject"));
            push_field("encounter", raw.get("encounter"));
        }
        ResourceType::Encounter => {
            push_field("patient", raw.get("subject"));
            push_field("part-of", raw.get("partOf"));
            push_field("location", raw.get("location"));
        }
        ResourceType::ServiceRequest => {
            push_field("patient", raw.get("subject"));
            push_field("encounter", raw.get("encounter"));
        }
        ResourceType::Task => {
            push_field("patient", raw.get("for"));
            push_field("focus", raw.get("focus"));
        }
        ResourceType::Communication => {
            push_field("patient", raw.get("subject"));
            push_field("based-on", raw.get("basedOn"));
        }
        _ => {
            push_field("patient", raw.get("subject").or_else(|| raw.get("patient")));
        }
    }
    edges
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn primary_and_visibility_time_extraction_regressions() {
        // ServiceRequest.occurrencePeriod
        let sr = json!({
            "resourceType": "ServiceRequest",
            "id": "sr1",
            "occurrencePeriod": {"start": "2180-08-05", "end": "2180-08-10"}
        });
        assert_eq!(
            extract_primary_time(&ResourceType::ServiceRequest, &sr)
                .unwrap()
                .local_date,
            "2180-08-05"
        );

        // Task.executionPeriod
        let task = json!({
            "resourceType": "Task",
            "id": "t1",
            "executionPeriod": {"start": "2180-08-06", "end": "2180-08-07"}
        });
        assert_eq!(
            extract_primary_time(&ResourceType::Task, &task)
                .unwrap()
                .local_date,
            "2180-08-06"
        );

        // Goal.target[].dueDate and startDate fallback
        let goal = json!({
            "resourceType": "Goal",
            "id": "g1",
            "target": [{"dueDate": "2180-09-01"}]
        });
        assert_eq!(
            extract_primary_time(&ResourceType::Goal, &goal)
                .unwrap()
                .local_date,
            "2180-09-01"
        );
        let goal_start = json!({
            "resourceType": "Goal",
            "id": "g2",
            "startDate": "2180-07-01"
        });
        assert_eq!(
            extract_primary_time(&ResourceType::Goal, &goal_start)
                .unwrap()
                .local_date,
            "2180-07-01"
        );

        // Condition: onsetDateTime primary for search, recordedDate primary for visibility!
        let cond = json!({
            "resourceType": "Condition",
            "id": "c1",
            "onsetDateTime": "2175-01-01",
            "recordedDate": "2180-08-05"
        });
        assert_eq!(
            extract_primary_time(&ResourceType::Condition, &cond)
                .unwrap()
                .local_date,
            "2175-01-01"
        );
        assert_eq!(
            extract_visibility_time(&ResourceType::Condition, &cond)
                .unwrap()
                .local_date,
            "2180-08-05"
        );

        // DiagnosticReport: effectivePeriod before issued for primary_time, max(effective, issued) for visibility!
        let dr = json!({
            "resourceType": "DiagnosticReport",
            "id": "dr1",
            "effectivePeriod": {"start": "2180-07-20", "end": "2180-07-21"},
            "issued": "2180-08-02T09:00:00-04:00"
        });
        assert_eq!(
            extract_primary_time(&ResourceType::DiagnosticReport, &dr)
                .unwrap()
                .local_date,
            "2180-07-20"
        );
        assert_eq!(
            extract_visibility_time(&ResourceType::DiagnosticReport, &dr)
                .unwrap()
                .local_date,
            "2180-08-02"
        );
    }

    #[test]
    fn preserves_multi_attachment_slot_alignment_and_links_standalone_binary() {
        let chart = ChartIndex::build(
            vec![
                json!({"resourceType": "Patient", "id": "p1"}),
                json!({
                    "resourceType": "Binary",
                    "id": "standalone-1",
                    "contentType": "text/plain",
                    "data": "aGVsbG8="
                }),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-multi",
                    "status": "current",
                    "subject": {"reference": "Patient/p1"},
                    "date": "2180-08-05T10:00:00-04:00",
                    "content": [
                        {"attachment": {"contentType": "text/plain", "url": "Binary/standalone-1"}},
                        {"attachment": {"contentType": "text/plain", "data": "d29ybGQ="}}
                    ]
                }),
            ],
            &LoadOptions::default(),
        );
        let doc = chart.get_by_ref("DocumentReference/doc-multi").unwrap();
        assert_eq!(doc.content_binary_ids.len(), 2);
        assert_eq!(doc.content_binary_ids[0], None);
        assert_eq!(doc.content_binary_ids[1].as_deref(), Some("doc-multi-b1"));
        assert!(chart.virtual_binaries.contains_key("Binary/doc-multi-b1"));

        let bin = chart.get_by_ref("Binary/standalone-1").unwrap();
        assert_eq!(bin.patient_ref.as_deref(), Some("Patient/p1"));
        assert_eq!(chart.binary_doc_refs.get(&bin.idx), Some(&vec![doc.idx]));
    }
}
