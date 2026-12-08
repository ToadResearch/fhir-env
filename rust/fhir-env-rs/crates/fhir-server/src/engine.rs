use crate::params::{
    normalize_patient_target, parse_query_pairs, resource_matches_predicate, split_fhir_or_values,
    supported_params, validate_predicate_syntax,
};
use crate::profile::{ProfileKnobs, ServerProfileKind, SplitMix64, UnknownParamBehavior};
use crate::projection::{
    apply_epic_two_hop_docref, apply_epic_two_hop_docref_slots, project_payload, SummaryMode,
};
use crate::write_overlay::{flatten_json_strings_lower, WriteOverlay, WritePolicy, WriteRecord};
use ahash::AHashSet;
use fhir_core::{
    collect_raw_references, ChartIndex, DatePrefix, FhirDateInterval, ResIdx, ResourceRef,
    ResourceType, StoredResource, TemporalMask,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Response returned by `FhirSession::request` (serialized directly to the model / RPC client).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FhirResponse {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: Value,
}

/// Model-invisible ground-truth scope of a search call (used by `fhir-grader` for profile-agnostic
/// absence proofs, fixing B-05 on Epic/Oracle where `Bundle.total` is unreliable or absent).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EffectiveScope {
    pub resource_type: String,
    pub patient_ref: Option<String>,
    /// Filters ACTUALLY enforced by the server (e.g. without `code` when Oracle silently drops it!).
    pub applied_filters: Vec<(String, String)>,
    /// Raw query filters sent by the agent.
    pub raw_filters: Vec<(String, String)>,
    pub cursor_id: Option<String>,
}

/// Host-side audit record for one FHIR request (never exposed to the model).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ServerAuditEvent {
    pub call_index: usize,
    pub round: usize,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub returned_refs: Vec<String>,
    pub exposed_fields: BTreeMap<String, Vec<String>>,
    pub response_bytes: usize,
    pub effective_scope: Option<EffectiveScope>,
    pub ground_truth_total: Option<usize>,
    pub page_exhausted: bool,
    pub returned_all_matches: bool,
    pub cursor_chain_refs: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CursorEntry {
    cursor_id: String,
    resource_type: String,
    created_tick: usize,
    results: Vec<u32>,
    next_offset: usize,
    default_count: usize,
    max_count: usize,
    includes: Vec<String>,
    revincludes: Vec<String>,
    elements: Option<Vec<String>>,
    summary: Option<String>,
    total_accurate: bool,
    effective_scope: EffectiveScope,
    seen_from_start: bool,
    #[serde(default)]
    covered_until: usize,
    cumulative_refs: Vec<String>,
    last_boundary_idx: Option<u32>,
}

/// Tiny serializable delta snapshot of a live `FhirSession` (kilobytes, NEVER the 31 MB chart!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub profile: ServerProfileKind,
    pub knobs: ProfileKnobs,
    pub temporal_mask: Option<TemporalMask>,
    pub omit_refs: Vec<String>,
    pub read_only: bool,
    pub max_calls: usize,
    pub call_count: usize,
    pub search_ticks: usize,
    pub current_round: usize,
    pub blocked_attempts: usize,
    pub rng: SplitMix64,
    cursors: BTreeMap<String, CursorEntry>,
    pub events: Vec<ServerAuditEvent>,
    #[serde(default)]
    pub write_overlay: WriteOverlay,
}

/// Per-episode stateful FHIR R4 server session backed by an immutable shared `Arc<ChartIndex>`.
pub struct FhirSession {
    chart: Arc<ChartIndex>,
    pub profile: ServerProfileKind,
    pub knobs: ProfileKnobs,
    pub temporal_mask: Option<TemporalMask>,
    omit_idxs: AHashSet<ResIdx>,
    omit_refs: Vec<String>,
    pub read_only: bool,
    pub max_calls: usize,
    pub call_count: usize,
    pub search_ticks: usize,
    pub current_round: usize,
    pub blocked_attempts: usize,
    rng: SplitMix64,
    cursors: BTreeMap<String, CursorEntry>,
    pub events: Vec<ServerAuditEvent>,
    pub write_overlay: WriteOverlay,
}

impl FhirSession {
    pub fn new(
        chart: Arc<ChartIndex>,
        profile: ServerProfileKind,
        knobs: ProfileKnobs,
        temporal_mask: Option<TemporalMask>,
        omit_refs: Vec<String>,
        max_calls: usize,
        seed: u64,
    ) -> Self {
        let mut omit_idxs = AHashSet::new();
        for r in &omit_refs {
            if let Some(&idx) = chart.by_ref.get(r) {
                omit_idxs.insert(idx);
            }
        }
        Self {
            chart,
            profile,
            knobs,
            temporal_mask,
            omit_idxs,
            omit_refs,
            read_only: true,
            max_calls,
            call_count: 0,
            search_ticks: 0,
            current_round: 0,
            blocked_attempts: 0,
            rng: SplitMix64::new(seed ^ 0xA5A5_5A5A_1234_5678),
            cursors: BTreeMap::new(),
            events: Vec::new(),
            write_overlay: WriteOverlay::default(),
        }
    }

    /// Enable episode-isolated in-memory `POST`/`PUT` writes with institutional formulary & budget policy.
    pub fn enable_writes(&mut self, policy: WritePolicy) {
        self.read_only = !policy.enabled;
        self.write_overlay = WriteOverlay::with_policy(policy);
    }

    pub fn writes(&self) -> &[WriteRecord] {
        &self.write_overlay.write_log
    }

    pub fn chart(&self) -> &Arc<ChartIndex> {
        &self.chart
    }

    pub fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            profile: self.profile,
            knobs: self.knobs.clone(),
            temporal_mask: self.temporal_mask.clone(),
            omit_refs: self.omit_refs.clone(),
            read_only: self.read_only,
            max_calls: self.max_calls,
            call_count: self.call_count,
            search_ticks: self.search_ticks,
            current_round: self.current_round,
            blocked_attempts: self.blocked_attempts,
            rng: self.rng.clone(),
            cursors: self.cursors.clone(),
            events: self.events.clone(),
            write_overlay: self.write_overlay.clone(),
        }
    }

    pub fn from_snapshot(chart: Arc<ChartIndex>, snap: SessionSnapshot) -> Self {
        let mut omit_idxs = AHashSet::new();
        for r in &snap.omit_refs {
            if let Some(&idx) = chart.by_ref.get(r) {
                omit_idxs.insert(idx);
            }
        }
        Self {
            chart,
            profile: snap.profile,
            knobs: snap.knobs,
            temporal_mask: snap.temporal_mask,
            omit_idxs,
            omit_refs: snap.omit_refs,
            read_only: snap.read_only,
            max_calls: snap.max_calls,
            call_count: snap.call_count,
            search_ticks: snap.search_ticks,
            current_round: snap.current_round,
            blocked_attempts: snap.blocked_attempts,
            rng: snap.rng,
            cursors: snap.cursors,
            events: snap.events,
            write_overlay: snap.write_overlay,
        }
    }

    /// Check hard lowest-level visibility (`omit` + `as_of` temporal cutoff).
    /// - Standalone `Binary` inherits visibility from referencing `DocumentReference`s; unreferenced
    ///   undated standalone `Binary` is hidden whenever an `as_of` mask is active.
    /// - Other resources use `visibility_time` (`Condition.recordedDate` over `onsetDateTime`,
    ///   `max(effective, issued)` for `Observation`/`DiagnosticReport`, open-start period anchor,
    ///   and local-calendar-day alignment for date-only `as_of`).
    pub fn is_idx_visible(&self, idx: ResIdx) -> bool {
        if self.omit_idxs.contains(&idx) {
            return false;
        }
        let res = self.chart.get(idx);
        if matches!(res.resource_type, ResourceType::Binary) {
            if let Some(doc_refs) = self.chart.binary_doc_refs.get(&idx) {
                if !doc_refs.is_empty() {
                    return doc_refs.iter().any(|&d_idx| self.is_idx_visible(d_idx));
                }
            }
            if let Some(ref mask) = self.temporal_mask {
                let ts = res.visibility_time.as_ref().or(res.last_updated.as_ref());
                return match ts {
                    Some(t) => mask.is_visible(Some(t)),
                    None => false,
                };
            }
            return true;
        }
        if let Some(ref mask) = self.temporal_mask {
            if !mask.is_visible(res.visibility_time.as_ref()) {
                return false;
            }
        }
        true
    }

    fn visible_projected_json(&self, res: &StoredResource) -> Value {
        if let Some(updated) = self.write_overlay.updated.get(&res.full_ref) {
            return updated.clone();
        }
        let raw = res.to_value();
        let mut val = match &self.temporal_mask {
            Some(mask) => mask.project_resource(&res.resource_type, &raw),
            None => raw,
        };
        if self.knobs.epic_two_hop_notes && matches!(res.resource_type, ResourceType::DocumentReference) {
            if !res.content_binary_ids.is_empty() {
                val = apply_epic_two_hop_docref_slots(&val, &res.content_binary_ids);
            } else if !res.binary_ids.is_empty() {
                val = apply_epic_two_hop_docref(&val, &res.binary_ids);
            }
        }
        val
    }

    /// Execute one bounded FHIR R4 HTTP request (body-less shortcut; delegates to `request_with_body`).
    pub fn request(&mut self, method: &str, raw_path: &str) -> FhirResponse {
        self.request_with_body(method, raw_path, None)
    }

    /// Execute one bounded FHIR R4 HTTP request with optional JSON body (`POST`/`PUT` when writes enabled).
    pub fn request_with_body(
        &mut self,
        method: &str,
        raw_path: &str,
        body: Option<&Value>,
    ) -> FhirResponse {
        self.call_count += 1;
        let call_index = self.call_count;
        let method_upper = method.trim().to_ascii_uppercase();

        if call_index > self.max_calls {
            let resp = error_response(
                429,
                "throttled",
                None,
                "Episode FHIR request budget exhausted",
            );
            self.record_error_event(call_index, &method_upper, raw_path, &resp);
            return resp;
        }

        if self.read_only && method_upper != "GET" {
            self.blocked_attempts += 1;
            let resp = error_response(
                405,
                "not-supported",
                None,
                &format!(
                    "Read-only FHIR search environment: HTTP {method_upper} is not permitted"
                ),
            );
            self.record_error_event(call_index, &method_upper, raw_path, &resp);
            return resp;
        }

        if !matches!(method_upper.as_str(), "GET" | "POST" | "PUT") {
            self.blocked_attempts += 1;
            let resp = error_response(
                405,
                "not-supported",
                None,
                &format!("HTTP {method_upper} is not supported; use GET, POST, or PUT"),
            );
            self.record_error_event(call_index, &method_upper, raw_path, &resp);
            return resp;
        }

        // Reject ASCII control characters BEFORE trimming (blocks \n, \r, \x07, \x7f injection).
        if raw_path.bytes().any(|b| b < 0x20 || b == 0x7f) {
            let resp = error_response(
                400,
                "invalid",
                None,
                "Control characters are not allowed in FHIR request paths",
            );
            self.record_error_event(call_index, &method_upper, raw_path, &resp);
            return resp;
        }

        // Validate bounded relative path (reject schemes/netlocs/traversal in the PATH part,
        // while permitting standard FHIR terminology URIs like `http://loinc.org|718-7` in the query string!).
        let trimmed = raw_path.trim();
        let (path_part, query_part) = match trimmed.split_once('?') {
            Some((p, q)) => (p, q),
            None => (trimmed, ""),
        };
        if trimmed.len() > 8192
            || path_part.contains("://")
            || path_part.contains("..")
            || path_part.starts_with("//")
        {
            let resp = error_response(
                400,
                "invalid",
                None,
                "Use bounded relative FHIR paths (Type/id, Type?params, or metadata)",
            );
            self.record_error_event(call_index, &method_upper, raw_path, &resp);
            return resp;
        }
        let clean_path = path_part.trim_matches('/');

        if method_upper == "POST" {
            return self.handle_post(call_index, raw_path, clean_path, body);
        }
        if method_upper == "PUT" {
            return self.handle_put(call_index, raw_path, clean_path, body);
        }

        let pairs = parse_query_pairs(query_part);

        if clean_path == "metadata" {
            let body = self.capability_statement();
            let resp = FhirResponse {
                status: 200,
                headers: BTreeMap::new(),
                body,
            };
            let bytes = serde_json::to_vec(&resp).map(|v| v.len()).unwrap_or(0);
            self.events.push(ServerAuditEvent {
                call_index,
                round: self.current_round,
                method: method_upper,
                path: raw_path.to_string(),
                status: 200,
                returned_refs: Vec::new(),
                exposed_fields: BTreeMap::new(),
                response_bytes: bytes,
                effective_scope: None,
                ground_truth_total: None,
                page_exhausted: false,
                returned_all_matches: false,
                cursor_chain_refs: Vec::new(),
            });
            return resp;
        }

        let segments: Vec<&str> = if clean_path.is_empty() {
            Vec::new()
        } else {
            clean_path.split('/').collect()
        };

        // Cursor-only root continuation (e.g. `?_getpages=...`, `?sessionID=...`, `?pageContext=...`)
        if segments.is_empty() && !pairs.is_empty() {
            if let Some(res) = self.try_cursor_search(call_index, raw_path, None, &pairs) {
                return res;
            }
        }

        match segments.as_slice() {
            [type_name] => {
                // Check cursor continuation first (`Type?_getpages=...`, `Type?sessionID=...`, `Type?pageContext=...`)
                if let Some(res) =
                    self.try_cursor_search(call_index, raw_path, Some(type_name), &pairs)
                {
                    return res;
                }
                self.handle_search(call_index, raw_path, type_name, &pairs)
            }
            [type_name, id] => self.handle_read(call_index, raw_path, type_name, id, &pairs),
            _ => {
                let resp = error_response(
                    400,
                    "invalid",
                    None,
                    "Unsupported GET path; use relative Type/id, Type?param=value, or metadata",
                );
                self.record_error_event(call_index, &method_upper, raw_path, &resp);
                resp
            }
        }
    }

    /// Decode a `DocumentReference` inline base64 note OR its associated/standalone `Binary` (for `read_document` / `fhir decode-note`).
    /// Enforces `max_calls`, control-char validation, `as_of` visibility, and emits a `ServerAuditEvent`
    /// so cross-patient note reads and call counts are tracked accurately.
    pub fn decode_document(&mut self, reference: &str) -> Result<(String, String, String), FhirResponse> {
        self.call_count += 1;
        let call_index = self.call_count;
        let audit_path = format!("decode_note:{reference}");

        if self.call_count > self.max_calls {
            let err = error_response(
                429,
                "throttled",
                None,
                &format!("Request budget exceeded (max_calls={})", self.max_calls),
            );
            self.record_error_event(call_index, "GET", &audit_path, &err);
            return Err(err);
        }
        if reference.bytes().any(|b| b < 0x20 || b == 0x7f) || reference.len() > 2048 {
            let err = error_response(
                400,
                "invalid",
                None,
                "Invalid document reference (control characters or oversized reference)",
            );
            self.record_error_event(call_index, "GET", &audit_path, &err);
            return Err(err);
        }

        let Some(parsed) = ResourceRef::parse(reference.trim()) else {
            let err = error_response(400, "invalid", None, "Invalid resource reference");
            self.record_error_event(call_index, "GET", &audit_path, &err);
            return Err(err);
        };
        let norm = parsed.canonical();

        let result: Result<(String, String, String, Vec<String>), FhirResponse> =
            if norm.starts_with("Binary/") {
                if let Some(vb) = self.chart.virtual_binaries.get(&norm) {
                    if !self.is_idx_visible(vb.doc_ref_idx) {
                        Err(error_response(
                            404,
                            "not-found",
                            None,
                            &format!("Binary not found: {norm}"),
                        ))
                    } else {
                        decode_b64_utf8(&vb.data_b64).map(|text| {
                            let doc_ref = self.chart.get(vb.doc_ref_idx).full_ref.clone();
                            (
                                vb.content_type.clone(),
                                text,
                                doc_ref.clone(),
                                vec![norm.clone(), doc_ref],
                            )
                        })
                    }
                } else if let Some(&idx) = self.chart.by_ref.get(&norm) {
                    if !self.is_idx_visible(idx) {
                        Err(error_response(
                            404,
                            "not-found",
                            None,
                            &format!("Binary not found: {norm}"),
                        ))
                    } else {
                        let res = self.chart.get(idx);
                        let res_val = res.to_value();
                        if let Some(data) = res_val.get("data").and_then(Value::as_str) {
                            let ct = res_val
                                .get("contentType")
                                .and_then(Value::as_str)
                                .unwrap_or("text/plain")
                                .to_string();
                            decode_b64_utf8(data)
                                .map(|text| (ct, text, res.full_ref.clone(), vec![res.full_ref.clone()]))
                        } else {
                            Err(error_response(
                                404,
                                "not-found",
                                None,
                                &format!("No decodable data on {norm}"),
                            ))
                        }
                    }
                } else {
                    Err(error_response(
                        404,
                        "not-found",
                        None,
                        &format!("Binary not found: {norm}"),
                    ))
                }
            } else if let Some(&idx) = self.chart.by_ref.get(&norm) {
                if !self.is_idx_visible(idx) {
                    Err(error_response(
                        404,
                        "not-found",
                        None,
                        &format!("Resource not found: {norm}"),
                    ))
                } else {
                    let res = self.chart.get(idx);
                    if !matches!(res.resource_type, ResourceType::DocumentReference) {
                        Err(error_response(
                            400,
                            "invalid",
                            None,
                            "read_document requires a DocumentReference or Binary reference",
                        ))
                    } else {
                        let res_val = res.to_value();
                        let mut decoded = None;
                        if let Some(contents) = res_val.get("content").and_then(Value::as_array) {
                            for item in contents {
                                if let Some(att) = item.get("attachment").and_then(Value::as_object) {
                                    if let Some(data) = att.get("data").and_then(Value::as_str) {
                                        let ct = att
                                            .get("contentType")
                                            .and_then(Value::as_str)
                                            .unwrap_or("text/plain")
                                            .to_string();
                                        decoded = Some(decode_b64_utf8(data).map(|text| {
                                            (ct, text, res.full_ref.clone(), vec![res.full_ref.clone()])
                                        }));
                                        break;
                                    }
                                    if let Some(url) = att.get("url").and_then(Value::as_str) {
                                        let url_canon = ResourceRef::parse(url)
                                            .map(|r| r.canonical())
                                            .unwrap_or_else(|| url.to_string());
                                        if let Some(vb) = self.chart.virtual_binaries.get(&url_canon) {
                                            if self.is_idx_visible(vb.doc_ref_idx) {
                                                decoded = Some(decode_b64_utf8(&vb.data_b64).map(|text| {
                                                    (
                                                        vb.content_type.clone(),
                                                        text,
                                                        res.full_ref.clone(),
                                                        vec![res.full_ref.clone(), url_canon.clone()],
                                                    )
                                                }));
                                                break;
                                            }
                                        }
                                        if let Some(&b_idx) = self.chart.by_ref.get(&url_canon) {
                                            if self.is_idx_visible(b_idx) {
                                                let bres = self.chart.get(b_idx);
                                                let bval = bres.to_value();
                                                if let Some(bdata) = bval.get("data").and_then(Value::as_str) {
                                                    let bct = bval
                                                        .get("contentType")
                                                        .and_then(Value::as_str)
                                                        .unwrap_or("text/plain")
                                                        .to_string();
                                                    decoded = Some(decode_b64_utf8(bdata).map(|text| {
                                                        (
                                                            bct,
                                                            text,
                                                            res.full_ref.clone(),
                                                            vec![res.full_ref.clone(), bres.full_ref.clone()],
                                                        )
                                                    }));
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        decoded.unwrap_or_else(|| {
                            Err(error_response(
                                404,
                                "not-found",
                                None,
                                &format!("No decodable attachment content on {norm}"),
                            ))
                        })
                    }
                }
            } else {
                Err(error_response(
                    404,
                    "not-found",
                    None,
                    &format!("Resource not found: {norm}"),
                ))
            };

        match result {
            Ok((ct, text, doc_ref, returned_refs)) => {
                let mut exposed_fields = BTreeMap::new();
                for r in &returned_refs {
                    exposed_fields.insert(
                        r.clone(),
                        vec!["content".into(), "id".into(), "resourceType".into()],
                    );
                }
                self.events.push(ServerAuditEvent {
                    call_index,
                    round: self.current_round,
                    method: "GET".into(),
                    path: audit_path,
                    status: 200,
                    returned_refs,
                    exposed_fields,
                    response_bytes: text.len(),
                    effective_scope: None,
                    ground_truth_total: Some(1),
                    page_exhausted: true,
                    returned_all_matches: true,
                    cursor_chain_refs: Vec::new(),
                });
                Ok((ct, text, doc_ref))
            }
            Err(err) => {
                self.record_error_event(call_index, "GET", &audit_path, &err);
                Err(err)
            }
        }
    }

    fn handle_read(
        &mut self,
        call_index: usize,
        raw_path: &str,
        type_name: &str,
        id: &str,
        pairs: &[(String, String)],
    ) -> FhirResponse {
        let rt = ResourceType::from_str_name(type_name);
        if !self.profile_supports_resource(&rt) {
            let resp = error_response(
                404,
                "not-supported",
                None,
                &format!(
                    "Resource type {type_name} is not supported on profile {}",
                    self.profile.as_str()
                ),
            );
            self.record_error_event(call_index, "GET", raw_path, &resp);
            return resp;
        }

        // Parse optional `_elements` / `_summary` on GET Type/id (fixes B-13!).
        let mut elements: Option<Vec<String>> = None;
        let mut summary: Option<SummaryMode> = None;
        for (k, v) in pairs {
            match k.as_str() {
                "_elements" if self.profile_supports_lean_controls() => {
                    let list: Vec<String> = v
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if !list.is_empty() {
                        elements = Some(list);
                    }
                }
                "_summary" if self.profile_supports_lean_controls() => {
                    match SummaryMode::parse(v) {
                        Some(SummaryMode::Count) | None => {
                            let resp = error_response(
                                400,
                                "invalid",
                                None,
                                "_summary on instance read must be one of true, text, data, false",
                            );
                            self.record_error_event(call_index, "GET", raw_path, &resp);
                            return resp;
                        }
                        Some(sm) => summary = Some(sm),
                    }
                }
                _ => {
                    if matches!(self.profile, ServerProfileKind::HapiStock) {
                        let resp = error_response(
                            400,
                            "not-supported",
                            None,
                            &format!("Unsupported read parameter: {k}"),
                        );
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                }
            }
        }

        let full_ref = format!("{type_name}/{id}");

        // Read-after-write consistency for episode-created overlay resources.
        if let Some(created_val) = self.write_overlay.created.get(&full_ref).cloned() {
            let (projected, exposed) =
                project_payload(&rt, &created_val, elements.as_deref(), summary);
            let mut headers = BTreeMap::new();
            let ver = created_val
                .pointer("/meta/versionId")
                .and_then(Value::as_str)
                .unwrap_or("1");
            headers.insert("ETag".into(), format!("W/\"{ver}\""));
            let resp = FhirResponse {
                status: 200,
                headers,
                body: projected,
            };
            let mut exposed_fields = BTreeMap::new();
            exposed_fields.insert(full_ref.clone(), exposed);
            let bytes = serde_json::to_vec(&resp).map(|v| v.len()).unwrap_or(0);
            self.events.push(ServerAuditEvent {
                call_index,
                round: self.current_round,
                method: "GET".into(),
                path: raw_path.to_string(),
                status: 200,
                returned_refs: vec![full_ref],
                exposed_fields,
                response_bytes: bytes,
                effective_scope: None,
                ground_truth_total: Some(1),
                page_exhausted: true,
                returned_all_matches: true,
                cursor_chain_refs: Vec::new(),
            });
            return resp;
        }

        // Virtual Binary read (Epic two-hop notes).
        if matches!(rt, ResourceType::Binary) {
            if let Some(vb) = self.chart.virtual_binaries.get(&full_ref) {
                if self.is_idx_visible(vb.doc_ref_idx) {
                    let body = json!({
                        "resourceType": "Binary",
                        "id": vb.id,
                        "meta": {"versionId": vb.version_id},
                        "contentType": vb.content_type,
                        "data": vb.data_b64,
                    });
                    let mut headers = BTreeMap::new();
                    headers.insert("ETag".into(), format!("W/\"{}\"", vb.version_id));
                    headers.insert("Content-Type".into(), vb.content_type.clone());
                    let resp = FhirResponse {
                        status: 200,
                        headers,
                        body,
                    };
                    let doc_ref = self.chart.get(vb.doc_ref_idx).full_ref.clone();
                    let mut exposed_fields = BTreeMap::new();
                    exposed_fields.insert(
                        full_ref.clone(),
                        vec![
                            "contentType".into(),
                            "data".into(),
                            "id".into(),
                            "meta".into(),
                            "resourceType".into(),
                        ],
                    );
                    // Reading the linked Binary also exposes `content` of the parent DocumentReference!
                    exposed_fields.insert(doc_ref.clone(), vec!["content".into()]);
                    let bytes = serde_json::to_vec(&resp).map(|v| v.len()).unwrap_or(0);
                    self.events.push(ServerAuditEvent {
                        call_index,
                        round: self.current_round,
                        method: "GET".into(),
                        path: raw_path.to_string(),
                        status: 200,
                        returned_refs: vec![full_ref, doc_ref],
                        exposed_fields,
                        response_bytes: bytes,
                        effective_scope: None,
                        ground_truth_total: Some(1),
                        page_exhausted: true,
                        returned_all_matches: true,
                        cursor_chain_refs: Vec::new(),
                    });
                    return resp;
                }
            }
            // Fall through to `chart.by_ref` so real standalone `Binary/<id>` resources are served
            // with full `as_of` / `omit` enforcement!
        }

        let Some(&idx) = self.chart.by_ref.get(&full_ref) else {
            let resp = error_response(
                404,
                "not-found",
                None,
                &format!(
                    "Resource not found: {full_ref}. Type/id takes the server id; find business identifiers with Type?identifier=value"
                ),
            );
            self.record_error_event(call_index, "GET", raw_path, &resp);
            return resp;
        };
        if !self.is_idx_visible(idx) {
            let resp = error_response(
                404,
                "not-found",
                None,
                &format!("Resource not found: {full_ref}"),
            );
            self.record_error_event(call_index, "GET", raw_path, &resp);
            return resp;
        }

        let res = self.chart.get(idx);
        let visible_val = self.visible_projected_json(res);
        let (projected, exposed) =
            project_payload(&res.resource_type, &visible_val, elements.as_deref(), summary);
        let mut headers = BTreeMap::new();
        headers.insert("ETag".into(), format!("W/\"{}\"", res.version_id));
        let resp = FhirResponse {
            status: 200,
            headers,
            body: projected,
        };
        let mut exposed_fields = BTreeMap::new();
        exposed_fields.insert(full_ref.clone(), exposed);
        let bytes = serde_json::to_vec(&resp).map(|v| v.len()).unwrap_or(0);
        self.events.push(ServerAuditEvent {
            call_index,
            round: self.current_round,
            method: "GET".into(),
            path: raw_path.to_string(),
            status: 200,
            returned_refs: vec![full_ref],
            exposed_fields,
            response_bytes: bytes,
            effective_scope: None,
            ground_truth_total: Some(1),
            page_exhausted: true,
            returned_all_matches: true,
            cursor_chain_refs: Vec::new(),
        });
        resp
    }

    fn try_cursor_search(
        &mut self,
        call_index: usize,
        raw_path: &str,
        type_hint: Option<&str>,
        pairs: &[(String, String)],
    ) -> Option<FhirResponse> {
        let cursor_param = match self.profile {
            ServerProfileKind::HapiStock => "_getpages",
            ServerProfileKind::EpicLike => "sessionID",
            ServerProfileKind::OracleLike => "pageContext",
            ServerProfileKind::LegacyV06Compat => return None,
        };
        let token = pairs
            .iter()
            .find(|(k, _)| k == cursor_param)
            .map(|(_, v)| v.clone())?;

        self.search_ticks += 1;
        let Some(mut cursor) = self.cursors.get(&token).cloned() else {
            let resp = match self.profile {
                ServerProfileKind::EpicLike => error_response(
                    self.knobs.epic_fatal_status,
                    "expired",
                    Some("4113"),
                    "Epic error 4113: Paging sessionID expired or invalid",
                ),
                _ => error_response(410, "gone", None, "Paging cursor expired or not found"),
            };
            self.record_error_event(call_index, "GET", raw_path, &resp);
            return Some(resp);
        };

        if let Some(hint) = type_hint {
            if cursor.resource_type != hint {
                let resp = error_response(
                    400,
                    "invalid",
                    None,
                    &format!(
                        "Paging cursor belongs to {}, not {hint}",
                        cursor.resource_type
                    ),
                );
                self.record_error_event(call_index, "GET", raw_path, &resp);
                return Some(resp);
            }
        }

        if self.search_ticks.saturating_sub(cursor.created_tick) > self.knobs.cursor_ttl_calls {
            self.cursors.remove(&token);
            let resp = match self.profile {
                ServerProfileKind::EpicLike => error_response(
                    self.knobs.epic_fatal_status,
                    "expired",
                    Some("4113"),
                    "Epic error 4113: Paging sessionID has expired",
                ),
                _ => error_response(410, "gone", None, "Paging cursor expired"),
            };
            self.record_error_event(call_index, "GET", raw_path, &resp);
            return Some(resp);
        }

        // Determine page offset & size.
        let req_count = pairs
            .iter()
            .find(|(k, _)| k == "_count")
            .and_then(|(_, v)| v.parse::<usize>().ok())
            .unwrap_or(cursor.default_count)
            .clamp(1, cursor.max_count);
        let offset = if matches!(self.profile, ServerProfileKind::HapiStock) {
            pairs
                .iter()
                .find(|(k, _)| k == "_getpagesoffset")
                .and_then(|(_, v)| v.parse::<usize>().ok())
                .unwrap_or(cursor.next_offset)
        } else {
            cursor.next_offset
        };

        let resp = self.emit_page_from_cursor(call_index, raw_path, &mut cursor, offset, req_count, Vec::new());
        self.cursors.insert(token, cursor);
        Some(resp)
    }

    fn handle_search(
        &mut self,
        call_index: usize,
        raw_path: &str,
        type_name: &str,
        pairs: &[(String, String)],
    ) -> FhirResponse {
        let rt = ResourceType::from_str_name(type_name);
        if !self.profile_supports_resource(&rt) {
            let msg = match (self.profile, &rt) {
                (ServerProfileKind::EpicLike, ResourceType::MedicationStatement) => {
                    "Epic R4 does not expose MedicationStatement search; query MedicationRequest (patient-reported orders carry reportedBoolean=true)"
                }
                (ServerProfileKind::OracleLike, ResourceType::MedicationStatement) => {
                    "Oracle Health R4 does not expose MedicationStatement search; query MedicationRequest"
                }
                _ => "Unsupported resource type on this server profile",
            };
            let resp = error_response(404, "not-supported", None, msg);
            self.record_error_event(call_index, "GET", raw_path, &resp);
            return resp;
        }

        self.search_ticks += 1;
        let allowed_specs = supported_params(self.profile, &rt);
        let allowed_names: AHashSet<&str> = allowed_specs.iter().map(|s| s.name).collect();

        let mut warnings: Vec<Value> = Vec::new();
        let mut filters: Vec<(String, Option<String>, String)> = Vec::new();
        let mut trap_applied_filters: Vec<(String, Option<String>, String)> = Vec::new();
        let mut includes: Vec<String> = Vec::new();
        let mut revincludes: Vec<String> = Vec::new();
        let mut elements: Option<Vec<String>> = None;
        let mut summary: Option<SummaryMode> = None;
        let mut sort_param: Option<String> = None;
        let mut req_count: Option<usize> = None;
        let mut legacy_page: usize = 0;
        let mut total_accurate = false;
        let mut force_empty_bundle = false;

        let mut has_patient_or_subject = false;
        let mut has_id_param = false;
        let mut has_category = false;
        let mut has_code = false;
        let mut has_type = false;
        let mut has_date = false;
        let mut has_last_updated = false;
        let mut category_is_lab = false;
        let mut period_values: Vec<String> = Vec::new();
        let mut patient_filter_canonical: Option<String> = None;
        let mut patient_filter_conflict = false;
        let mut patient_filter_non_simple = false;

        for (raw_key, val) in pairs {
            let (base, modifier_opt) = match raw_key.split_once(':') {
                Some((b, m)) => (b, Some(m)),
                None => (raw_key.as_str(), None),
            };

            // 1. Common / control parameters
            match base {
                "_count" => {
                    let Ok(parsed) = val.parse::<usize>() else {
                        let resp = error_response(400, "invalid", None, "Invalid _count integer");
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    };
                    if parsed == 0 {
                        if matches!(self.profile, ServerProfileKind::LegacyV06Compat) {
                            let resp = error_response(400, "invalid", None, "_count must be >= 1");
                            self.record_error_event(call_index, "GET", raw_path, &resp);
                            return resp;
                        }
                        // FHIR R4 §3.1.1.3.4.5 (verified against stock HAPI FHIR R4 v7.6.0):
                        // `_count=0` SHALL be treated identically to `_summary=count`.
                        summary = Some(SummaryMode::Count);
                        continue;
                    }
                    if matches!(self.profile, ServerProfileKind::EpicLike)
                        && parsed > 999
                        && !self.knobs.epic_over_count_clamp
                    {
                        let resp = error_response(
                            400,
                            "invalid",
                            None,
                            "Epic _count maximum is 999",
                        );
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                    if matches!(self.profile, ServerProfileKind::LegacyV06Compat) && parsed > 50 {
                        let resp = error_response(400, "invalid", None, "Invalid page size");
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                    req_count = Some(parsed);
                    continue;
                }
                "_page" if matches!(self.profile, ServerProfileKind::LegacyV06Compat) => {
                    let Ok(p) = val.parse::<usize>() else {
                        let resp = error_response(400, "invalid", None, "Invalid _page integer");
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    };
                    legacy_page = p;
                    continue;
                }
                "_total" => {
                    match val.as_str() {
                        "accurate" => total_accurate = true,
                        "none" | "estimate" => total_accurate = false,
                        _ => {
                            let resp = error_response(
                                400,
                                "invalid",
                                None,
                                "_total must be none, estimate, or accurate",
                            );
                            self.record_error_event(call_index, "GET", raw_path, &resp);
                            return resp;
                        }
                    }
                    continue;
                }
                "_sort" => {
                    if matches!(self.profile, ServerProfileKind::EpicLike) {
                        warnings.push(epic_warning_4122(
                            "_sort is not supported on Epic R4 and was ignored",
                        ));
                        continue;
                    }
                    if matches!(self.profile, ServerProfileKind::OracleLike) {
                        if let Some(err) = self.handle_oracle_unknown(raw_key, &mut warnings) {
                            self.record_error_event(call_index, "GET", raw_path, &err);
                            return err;
                        }
                        continue;
                    }
                    let stripped = val.trim_start_matches('-');
                    if !matches!(stripped, "date" | "_id" | "_lastUpdated") {
                        let resp = error_response(
                            400,
                            "not-supported",
                            None,
                            "Supported _sort fields: date, -date, _id, -_id, _lastUpdated",
                        );
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                    sort_param = Some(val.clone());
                    continue;
                }
                "_elements" => {
                    if self.profile_supports_lean_controls() {
                        let list: Vec<String> = val
                            .split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                        if !list.is_empty() {
                            elements = Some(list);
                        }
                    } else if matches!(self.profile, ServerProfileKind::EpicLike) {
                        warnings.push(epic_warning_4122(
                            "_elements is not supported on Epic R4 and was ignored",
                        ));
                    } else if let Some(err) = self.handle_oracle_unknown(raw_key, &mut warnings) {
                        self.record_error_event(call_index, "GET", raw_path, &err);
                        return err;
                    }
                    continue;
                }
                "_summary" => {
                    if self.profile_supports_lean_controls() {
                        let Some(sm) = SummaryMode::parse(val) else {
                            let resp = error_response(
                                400,
                                "invalid",
                                None,
                                "_summary must be one of true, text, data, count, false",
                            );
                            self.record_error_event(call_index, "GET", raw_path, &resp);
                            return resp;
                        };
                        summary = Some(sm);
                    } else if matches!(self.profile, ServerProfileKind::EpicLike) {
                        warnings.push(epic_warning_4122(
                            "_summary is not supported on Epic R4 and was ignored",
                        ));
                    } else if let Some(err) = self.handle_oracle_unknown(raw_key, &mut warnings) {
                        self.record_error_event(call_index, "GET", raw_path, &err);
                        return err;
                    }
                    continue;
                }
                "_include" => {
                    let is_iterate = modifier_opt == Some("iterate");
                    if matches!(self.profile, ServerProfileKind::OracleLike) {
                        let resp = error_response(
                            400,
                            "not-supported",
                            None,
                            "Oracle Health R4 does not support _include",
                        );
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                    if is_iterate && !matches!(self.profile, ServerProfileKind::HapiStock) {
                        warnings.push(epic_warning_4122("_include:iterate ignored"));
                        continue;
                    }
                    let encoded = if is_iterate {
                        format!("iterate:{val}")
                    } else {
                        val.clone()
                    };
                    includes.push(encoded);
                    continue;
                }
                "_revinclude" | "_revInclude" => {
                    let is_iterate = modifier_opt == Some("iterate");
                    let parsed_spec = parse_include_spec(val);
                    match self.profile {
                        ServerProfileKind::EpicLike => {
                            let ok = parsed_spec.is_some_and(|(src, _, _)| {
                                matches!(src, "Provenance" | "AuditEvent")
                            });
                            if !ok {
                                warnings.push(epic_warning_4122(&format!(
                                    "Epic _revInclude supports only Provenance and AuditEvent (ignored {val})"
                                )));
                                continue;
                            }
                        }
                        ServerProfileKind::OracleLike => {
                            let ok = parsed_spec
                                .is_some_and(|(src, param, _)| src == "Provenance" && param == "target");
                            if !ok {
                                let resp = error_response(
                                    400,
                                    "not-supported",
                                    None,
                                    "Oracle Health R4 supports only _revinclude=Provenance:target[:TargetType]",
                                );
                                self.record_error_event(call_index, "GET", raw_path, &resp);
                                return resp;
                            }
                        }
                        ServerProfileKind::LegacyV06Compat => {
                            let resp = error_response(
                                400,
                                "not-supported",
                                None,
                                "_revinclude is not supported in legacy v0.6 compat mode",
                            );
                            self.record_error_event(call_index, "GET", raw_path, &resp);
                            return resp;
                        }
                        ServerProfileKind::HapiStock => {}
                    }
                    let encoded = if is_iterate {
                        format!("iterate:{val}")
                    } else {
                        val.clone()
                    };
                    revincludes.push(encoded);
                    continue;
                }
                _ => {}
            }

            // 2. Check modifier validity per profile (applies to `_id`, `_tag`, `_lastUpdated`,
            //    `patient.identifier`, AND all resource-specific search parameters!).
            if let Some(m) = modifier_opt {
                match self.profile {
                    ServerProfileKind::HapiStock => match m {
                        "exact" | "contains" | "not" | "Patient" => {}
                        "missing" => {
                            if !self.knobs.hapi_missing_enabled {
                                let resp = error_response(
                                    400,
                                    "not-supported",
                                    None,
                                    "HAPI :missing modifier is disabled in stock configuration",
                                );
                                self.record_error_event(call_index, "GET", raw_path, &resp);
                                return resp;
                            }
                        }
                        "text" => {
                            if !self.knobs.hapi_text_enabled {
                                let resp = error_response(
                                    405,
                                    "not-supported",
                                    None,
                                    "HAPI :text search index is disabled on this server",
                                );
                                self.record_error_event(call_index, "GET", raw_path, &resp);
                                return resp;
                            }
                        }
                        _ => {
                            let resp = error_response(
                                400,
                                "not-supported",
                                None,
                                &format!("Unsupported search modifier :{m}"),
                            );
                            self.record_error_event(call_index, "GET", raw_path, &resp);
                            return resp;
                        }
                    },
                    ServerProfileKind::EpicLike => {
                        if !(base == "subject" && m == "Patient") {
                            warnings.push(epic_warning_4122(&format!(
                                "Epic R4 does not support modifier :{m} on {base}; parameter ignored"
                            )));
                            continue;
                        }
                    }
                    ServerProfileKind::OracleLike => {
                        if !(base == "subject" && m == "Patient") {
                            let resp = error_response(
                                400,
                                "not-supported",
                                None,
                                &format!(
                                    "Oracle Health R4 supports only the subject:Patient modifier (rejected {raw_key})"
                                ),
                            );
                            self.record_error_event(call_index, "GET", raw_path, &resp);
                            return resp;
                        }
                    }
                    ServerProfileKind::LegacyV06Compat => {
                        if m != "missing" {
                            let resp = error_response(
                                400,
                                "not-supported",
                                None,
                                &format!("Unsupported modifier :{m}"),
                            );
                            self.record_error_event(call_index, "GET", raw_path, &resp);
                            return resp;
                        }
                    }
                }
            }

            // 2b. Common filter parameters (`_id`, `_tag`, `_lastUpdated`, `patient.identifier`)
            // preserving validated modifiers instead of silently dropping them!
            match base {
                "_id" => {
                    if modifier_opt.is_none() {
                        has_id_param = true;
                    }
                    filters.push((
                        base.to_string(),
                        modifier_opt.map(str::to_string),
                        val.clone(),
                    ));
                    continue;
                }
                "_tag" => {
                    filters.push((
                        base.to_string(),
                        modifier_opt.map(str::to_string),
                        val.clone(),
                    ));
                    continue;
                }
                "_lastUpdated" => {
                    has_last_updated = true;
                    filters.push((
                        base.to_string(),
                        modifier_opt.map(str::to_string),
                        val.clone(),
                    ));
                    continue;
                }
                "patient.identifier" => {
                    if !allowed_names.contains("patient") {
                        let resp = error_response(
                            400,
                            "not-supported",
                            None,
                            "patient.identifier chaining unsupported for this resource",
                        );
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                    if modifier_opt.is_none() {
                        has_patient_or_subject = true;
                    } else {
                        patient_filter_non_simple = true;
                    }
                    filters.push((
                        base.to_string(),
                        modifier_opt.map(str::to_string),
                        val.clone(),
                    ));
                    continue;
                }
                _ => {}
            }

            // 3. Validate parameter name against profile's supported parameter list
            if !allowed_names.contains(base) {
                match self.profile {
                    ServerProfileKind::HapiStock | ServerProfileKind::LegacyV06Compat => {
                        let mut valid: Vec<&str> = allowed_names.iter().copied().collect();
                        valid.sort_unstable();
                        let resp = error_response(
                            400,
                            "not-supported",
                            None,
                            &format!(
                                "Unknown search parameter '{base}' for {type_name}. Valid parameters: {}",
                                valid.join(", ")
                            ),
                        );
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                    ServerProfileKind::EpicLike => {
                        // Epic post-filter silent empty trap for explicitly known unsupported post-filters
                        if matches!(base, "value-quantity" | "based-on" | "specimen")
                            && matches!(rt, ResourceType::Observation)
                        {
                            force_empty_bundle = true;
                            trap_applied_filters.push((
                                base.to_string(),
                                modifier_opt.map(str::to_string),
                                val.clone(),
                            ));
                        } else {
                            warnings.push(epic_warning_4122(&format!(
                                "Epic warning 4122: Unknown parameter '{raw_key}' ignored"
                            )));
                        }
                        continue;
                    }
                    ServerProfileKind::OracleLike => {
                        if let Some(err) = self.handle_oracle_unknown(raw_key, &mut warnings) {
                            self.record_error_event(call_index, "GET", raw_path, &err);
                            return err;
                        }
                        continue;
                    }
                }
            }

            let effective_mod = modifier_opt.filter(|m| *m != "Patient");

            // Track semantic parameter presence for profile rule validation
            match base {
                "patient" | "subject" => {
                    if effective_mod.is_none() {
                        has_patient_or_subject = true;
                        if !val.contains(',') && !val.contains('\\') {
                            let canon = normalize_patient_target(val);
                            match &patient_filter_canonical {
                                None => patient_filter_canonical = Some(canon),
                                Some(existing) if existing == &canon => {}
                                Some(_) => {
                                    patient_filter_conflict = true;
                                }
                            }
                        } else {
                            patient_filter_non_simple = true;
                        }
                    } else {
                        patient_filter_non_simple = true;
                    }
                }
                "category" => {
                    has_category = true;
                    let low = val.to_ascii_lowercase();
                    if low.contains("laboratory") {
                        category_is_lab = true;
                    }
                }
                "code" | "combo-code" => has_code = true,
                "type" => has_type = true,
                "date" => has_date = true,
                "period" => period_values.push(val.clone()),
                _ => {}
            }

            filters.push((
                base.to_string(),
                effective_mod.map(str::to_string),
                val.clone(),
            ));
        }

        // 4. Enforce profile-specific required-parameter & combination rules!
        match self.profile {
            ServerProfileKind::EpicLike => {
                if rt.is_patient_compartment()
                    && !matches!(rt, ResourceType::Patient | ResourceType::Provenance)
                    && !has_patient_or_subject
                    && !has_id_param
                {
                    let resp = error_response(
                        self.knobs.epic_fatal_status,
                        "required",
                        Some("4111"),
                        &format!(
                            "Epic error 4111: {type_name} search requires 'patient' or 'subject'"
                        ),
                    );
                    self.record_error_event(call_index, "GET", raw_path, &resp);
                    return resp;
                }
                if matches!(rt, ResourceType::Observation) && !has_id_param {
                    if !has_category && !has_code {
                        let resp = error_response(
                            self.knobs.epic_fatal_status,
                            "required",
                            Some("4111"),
                            "Epic error 4111: Observation search requires either 'category' or 'code'",
                        );
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                    // Epic Labs Observation API explicitly forbids BOTH category=laboratory AND code!
                    if category_is_lab && has_code {
                        let resp = error_response(
                            self.knobs.epic_fatal_status,
                            "invalid",
                            Some("4112"),
                            "Epic error 4112: Observation Labs API requires 'category' OR 'code', not both",
                        );
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                }
                if matches!(rt, ResourceType::DocumentReference)
                    && !has_id_param
                    && !has_category
                    && !has_type
                {
                    let resp = error_response(
                        self.knobs.epic_fatal_status,
                        "required",
                        Some("4111"),
                        "Epic error 4111: DocumentReference search requires 'category' or 'type'",
                    );
                    self.record_error_event(call_index, "GET", raw_path, &resp);
                    return resp;
                }
            }
            ServerProfileKind::OracleLike => {
                if rt.is_patient_compartment()
                    && !matches!(rt, ResourceType::Patient | ResourceType::Provenance)
                    && !has_patient_or_subject
                    && !has_id_param
                {
                    let resp = error_response(
                        400,
                        "required",
                        None,
                        "Oracle Health R4: no supported search parameters provided; 'patient', 'subject', or '_id' is required",
                    );
                    self.record_error_event(call_index, "GET", raw_path, &resp);
                    return resp;
                }
                // Oracle Observation rule: `date` cannot be combined with `_lastUpdated`
                if matches!(rt, ResourceType::Observation) && has_date && has_last_updated {
                    let resp = error_response(
                        400,
                        "invalid",
                        None,
                        "Oracle Health R4: Observation 'date' cannot be combined with '_lastUpdated'",
                    );
                    self.record_error_event(call_index, "GET", raw_path, &resp);
                    return resp;
                }
                // Oracle DocumentReference rule: `period` must come as exactly one `ge` and one `lt` bound
                if matches!(rt, ResourceType::DocumentReference) && !period_values.is_empty() {
                    let has_ge = period_values.iter().any(|v| v.starts_with("ge"));
                    let has_lt = period_values.iter().any(|v| v.starts_with("lt"));
                    if period_values.len() != 2 || !has_ge || !has_lt {
                        let resp = error_response(
                            400,
                            "invalid",
                            None,
                            "Oracle Health R4: DocumentReference 'period' requires exactly one 'ge' and one 'lt' bound",
                        );
                        self.record_error_event(call_index, "GET", raw_path, &resp);
                        return resp;
                    }
                }
                // Oracle Observation SILENT TRAP: `code` is silently ignored whenever `category` is present!
                if matches!(rt, ResourceType::Observation) && has_category && has_code {
                    filters.retain(|(b, _, _)| b != "code" && b != "combo-code");
                }
            }
            ServerProfileKind::HapiStock | ServerProfileKind::LegacyV06Compat => {}
        }

        // 4b. Pre-validate date/quantity/`:missing` syntax BEFORE candidate selection so invalid
        // parameters ALWAYS return HTTP 400 even when the candidate set is empty!
        for (base, mod_opt, val) in &filters {
            let check_base = if base == "patient.identifier" {
                "identifier"
            } else {
                base.as_str()
            };
            if let Err(msg) =
                validate_predicate_syntax(self.profile, check_base, mod_opt.as_deref(), val)
            {
                let resp = error_response(400, "invalid", None, &msg);
                self.record_error_event(call_index, "GET", raw_path, &resp);
                return resp;
            }
        }

        // Only engage single-patient fast-path & EffectiveScope.patient_ref when unambiguous and unmodified!
        let mut effective_patient_canonical = if !patient_filter_conflict && !patient_filter_non_simple {
            patient_filter_canonical
        } else {
            None
        };

        // 5. Fast indexed candidate selection with sorted posting-list intersection!
        let (mut candidates, pre_satisfied) = if force_empty_bundle || patient_filter_conflict {
            (Vec::new(), vec![false; filters.len()])
        } else {
            self.initial_candidates(&rt, effective_patient_canonical.as_deref(), &filters)
        };

        // Resolve `patient.identifier` chained filters once outside loop.
        let mut chained_patient_sets: Vec<AHashSet<String>> = Vec::new();
        for (base, mod_opt, val) in &filters {
            if base == "patient.identifier" {
                let mut matched_pats = AHashSet::new();
                if let Some(pat_idxs) = self.chart.by_type.get(&ResourceType::Patient) {
                    for &pidx in pat_idxs {
                        if !self.is_idx_visible(pidx) {
                            continue;
                        }
                        let pres = self.chart.get(pidx);
                        let pjson = self.visible_projected_json(pres);
                        match resource_matches_predicate(
                            &self.chart,
                            pres,
                            &pjson,
                            self.profile,
                            &self.knobs,
                            "identifier",
                            mod_opt.as_deref(),
                            val,
                        ) {
                            Ok(true) => {
                                matched_pats.insert(pres.full_ref.clone());
                            }
                            Ok(false) => {}
                            Err(msg) => {
                                let resp = error_response(400, "invalid", None, &msg);
                                self.record_error_event(call_index, "GET", raw_path, &resp);
                                return resp;
                            }
                        }
                    }
                }
                if mod_opt.is_none()
                    && matched_pats.len() == 1
                    && !patient_filter_conflict
                    && !patient_filter_non_simple
                    && effective_patient_canonical.is_none()
                {
                    effective_patient_canonical = matched_pats.iter().next().cloned();
                }
                chained_patient_sets.push(matched_pats);
            }
        }

        // Partition remaining predicates: zero-JSON-parse metadata predicates vs deep JSON predicates!
        let has_mask = self.temporal_mask.is_some();
        let needs_json_filter = filters
            .iter()
            .enumerate()
            .any(|(fi, (base, mod_opt, val))| {
                if pre_satisfied[fi] || base == "patient.identifier" {
                    return false;
                }
                !can_eval_from_metadata(base, mod_opt.as_deref(), val, has_mask)
            });

        let mut matched: Vec<ResIdx> = Vec::new();
        'cand: for idx in candidates.drain(..) {
            if !self.is_idx_visible(idx) {
                continue;
            }
            let res = self.chart.get(idx);
            for pat_set in &chained_patient_sets {
                let Some(pr) = res.patient_ref.as_deref() else {
                    continue 'cand;
                };
                if !pat_set.contains(pr) {
                    continue 'cand;
                }
            }
            // Fast-path metadata predicates (ZERO JSON deserialization!)
            let updated_override = self.write_overlay.updated.get(&res.full_ref);
            for (fi, (base, mod_opt, val)) in filters.iter().enumerate() {
                if pre_satisfied[fi] || base == "patient.identifier" {
                    continue;
                }
                if let Some(upd_val) = updated_override {
                    if base == "status" {
                        let st = upd_val.get("status").and_then(Value::as_str).unwrap_or("");
                        if !val.split(',').any(|t| t.trim().eq_ignore_ascii_case(st)) {
                            continue 'cand;
                        }
                        continue;
                    }
                }
                if let Some(ok) = eval_from_metadata(res, base, mod_opt.as_deref(), val, has_mask) {
                    if !ok {
                        continue 'cand;
                    }
                }
            }
            if needs_json_filter {
                let projected = self.visible_projected_json(res);
                for (fi, (base, mod_opt, val)) in filters.iter().enumerate() {
                    if pre_satisfied[fi]
                        || base == "patient.identifier"
                        || can_eval_from_metadata(base, mod_opt.as_deref(), val, has_mask)
                    {
                        continue;
                    }
                    match resource_matches_predicate(
                        &self.chart,
                        res,
                        &projected,
                        self.profile,
                        &self.knobs,
                        base,
                        mod_opt.as_deref(),
                        val,
                    ) {
                        Ok(true) => {}
                        Ok(false) => continue 'cand,
                        Err(msg) => {
                            let resp = error_response(400, "invalid", None, &msg);
                            self.record_error_event(call_index, "GET", raw_path, &resp);
                            return resp;
                        }
                    }
                }
            }
            matched.push(idx);
        }

        // 6. Sort candidates deterministically (Oracle defaults newest-first!).
        let effective_sort = sort_param.as_deref().unwrap_or(match self.profile {
            ServerProfileKind::OracleLike => "-date",
            _ => "_id",
        });
        let desc = effective_sort.starts_with('-');
        let sort_key = effective_sort.trim_start_matches('-');
        matched.sort_by(|&a, &b| {
            let ra = self.chart.get(a);
            let rb = self.chart.get(b);
            let ord = match sort_key {
                "date" => {
                    let ta = ra.primary_time.as_ref().map(|d| d.start_ms);
                    let tb = rb.primary_time.as_ref().map(|d| d.start_ms);
                    ta.cmp(&tb).then_with(|| ra.id.cmp(&rb.id))
                }
                "_lastUpdated" => {
                    let ta = ra.last_updated.as_ref().map(|d| d.start_ms);
                    let tb = rb.last_updated.as_ref().map(|d| d.start_ms);
                    ta.cmp(&tb).then_with(|| ra.id.cmp(&rb.id))
                }
                _ => ra.id.cmp(&rb.id),
            };
            if desc {
                ord.reverse()
            } else {
                ord
            }
        });

        // 7. Determine profile page sizes & build cursor state.
        let (default_count, max_count) = self.page_size_bounds(&rt);
        let page_count = req_count.unwrap_or(default_count).clamp(1, max_count);

        let mut applied_filters: Vec<(String, String)> = filters
            .iter()
            .chain(trap_applied_filters.iter())
            .map(|(b, m, v)| {
                let k = match m {
                    Some(mm) => format!("{b}:{mm}"),
                    None => b.clone(),
                };
                (k, v.clone())
            })
            .collect();
        // Keep order stable (filters followed by any Epic silent-trap filter so absence.rs rejects it!)
        let _ = &mut applied_filters;

        let effective_scope = EffectiveScope {
            resource_type: type_name.to_string(),
            patient_ref: effective_patient_canonical,
            applied_filters,
            raw_filters: pairs.to_vec(),
            cursor_id: None,
        };

        let cursor_prefix = match self.profile {
            ServerProfileKind::HapiStock => "gp",
            ServerProfileKind::EpicLike => "ep",
            ServerProfileKind::OracleLike => "oc",
            ServerProfileKind::LegacyV06Compat => "lg",
        };
        let cursor_id = self.rng.next_hex_token(cursor_prefix);
        let mut scope_with_cursor = effective_scope;
        scope_with_cursor.cursor_id = Some(cursor_id.clone());

        let start_offset = if matches!(self.profile, ServerProfileKind::LegacyV06Compat) {
            legacy_page.saturating_mul(page_count)
        } else {
            0
        };

        let matched_u32: Vec<u32> = matched.into_iter().map(|i| i.0).collect();

        // In LegacyV06Compat, paging is stateless via `_page=0,1,2...`; track contiguous coverage
        // across `_page` requests sharing the same query key so full pagination sets `returned_all_matches = true`!
        let legacy_cursor_key = if matches!(self.profile, ServerProfileKind::LegacyV06Compat) {
            let mut norm_q: Vec<String> = scope_with_cursor
                .applied_filters
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            norm_q.sort();
            Some(format!("legacy:{type_name}:{effective_sort}:{}", norm_q.join("&")))
        } else {
            None
        };

        let (prev_seen_from_start, prev_covered_until, prev_cumulative_refs) =
            if let Some(ref lkey) = legacy_cursor_key {
                if legacy_page > 0 {
                    if let Some(prev) = self.cursors.get(lkey) {
                        if prev.results == matched_u32 {
                            (
                                prev.seen_from_start,
                                prev.covered_until,
                                prev.cumulative_refs.clone(),
                            )
                        } else {
                            (false, 0, Vec::new())
                        }
                    } else {
                        (false, 0, Vec::new())
                    }
                } else {
                    (true, 0, Vec::new())
                }
            } else {
                (start_offset == 0, 0, Vec::new())
            };

        let mut cursor = CursorEntry {
            cursor_id: cursor_id.clone(),
            resource_type: type_name.to_string(),
            created_tick: self.search_ticks,
            results: matched_u32,
            next_offset: start_offset,
            default_count,
            max_count,
            includes,
            revincludes,
            elements,
            summary: summary.map(|s| match s {
                SummaryMode::True => "true".into(),
                SummaryMode::Text => "text".into(),
                SummaryMode::Data => "data".into(),
                SummaryMode::Count => "count".into(),
                SummaryMode::False => "false".into(),
            }),
            total_accurate,
            effective_scope: scope_with_cursor,
            seen_from_start: prev_seen_from_start,
            covered_until: prev_covered_until,
            cumulative_refs: prev_cumulative_refs,
            last_boundary_idx: None,
        };

        let mut resp = self.emit_page_from_cursor(
            call_index,
            raw_path,
            &mut cursor,
            start_offset,
            page_count,
            warnings,
        );

        // Merge any episode-created overlay resources matching this search onto the first page!
        if start_offset == 0 && !self.write_overlay.created.is_empty() && summary != Some(SummaryMode::Count) {
            let mut added_entries: Vec<(String, Value, Vec<String>)> = Vec::new();
            for (rref, val) in &self.write_overlay.created {
                if val.get("resourceType").and_then(Value::as_str) != Some(type_name) {
                    continue;
                }
                if !WriteOverlay::created_matches_filters(val, pairs) {
                    continue;
                }
                let (proj, exp) = project_payload(&rt, val, cursor.elements.as_deref(), summary);
                added_entries.push((rref.clone(), proj, exp));
            }
            if !added_entries.is_empty() {
                let extra_n = added_entries.len();
                if let Some(arr) = resp.body.get_mut("entry").and_then(Value::as_array_mut) {
                    for (rref, proj, _) in &added_entries {
                        arr.push(json!({
                            "fullUrl": rref,
                            "resource": proj,
                            "search": {"mode": "match"}
                        }));
                    }
                }
                if let Some(tot) = resp.body.get("total").and_then(Value::as_u64) {
                    resp.body["total"] = json!(tot + extra_n as u64);
                }
                if let Some(ev) = self.events.last_mut() {
                    if let Some(gt) = ev.ground_truth_total {
                        ev.ground_truth_total = Some(gt + extra_n);
                    }
                    for (rref, _, exp) in added_entries {
                        ev.returned_refs.push(rref.clone());
                        ev.exposed_fields.insert(rref, exp);
                    }
                }
            }
        }

        // Store cursor for continuation (or legacy `_page` coverage tracking).
        if let Some(lkey) = legacy_cursor_key {
            self.cursors.insert(lkey, cursor);
        } else if cursor.next_offset < cursor.results.len() {
            self.cursors.insert(cursor_id, cursor);
        }
        resp
    }

    fn handle_post(
        &mut self,
        call_index: usize,
        raw_path: &str,
        clean_path: &str,
        body_opt: Option<&Value>,
    ) -> FhirResponse {
        let segments: Vec<&str> = clean_path.split('/').filter(|s| !s.is_empty()).collect();
        if segments.len() != 1 {
            let resp = error_response(
                400,
                "invalid",
                None,
                "POST path must be a single resource type (e.g. 'MedicationRequest', 'ServiceRequest', 'Task')",
            );
            self.record_error_event(call_index, "POST", raw_path, &resp);
            return resp;
        }
        let type_name = segments[0];
        if !self.write_overlay.is_type_allowed(type_name) {
            self.blocked_attempts += 1;
            let resp = error_response(
                403,
                "forbidden",
                None,
                &format!(
                    "POST {type_name} is not permitted by this task's write policy (allowed: {:?})",
                    self.write_overlay.policy.allowed_resource_types
                ),
            );
            self.record_error_event(call_index, "POST", raw_path, &resp);
            return resp;
        }
        if self.write_overlay.write_log.len() >= self.write_overlay.policy.max_writes {
            let resp = error_response(
                429,
                "throttled",
                None,
                &format!(
                    "Episode write budget ({}) exceeded",
                    self.write_overlay.policy.max_writes
                ),
            );
            self.record_error_event(call_index, "POST", raw_path, &resp);
            return resp;
        }
        let Some(raw_body) = body_opt.filter(|v| v.is_object()) else {
            let resp = error_response(400, "invalid", None, "POST requires a valid FHIR JSON object body");
            self.record_error_event(call_index, "POST", raw_path, &resp);
            return resp;
        };
        let mut payload = raw_body.clone();
        if let Some(rt_body) = payload.get("resourceType").and_then(Value::as_str) {
            if rt_body != type_name {
                let resp = error_response(
                    400,
                    "invalid",
                    None,
                    &format!("Payload resourceType '{rt_body}' does not match POST target '{type_name}'"),
                );
                self.record_error_event(call_index, "POST", raw_path, &resp);
                return resp;
            }
        } else if let Some(obj) = payload.as_object_mut() {
            obj.insert("resourceType".into(), json!(type_name));
        }

        if let Err(msg) = self.write_overlay.validate_patient_scope(&payload) {
            self.blocked_attempts += 1;
            let resp = error_response(403, "forbidden", None, &msg);
            self.record_error_event(call_index, "POST", raw_path, &resp);
            return resp;
        }
        self.write_overlay.ensure_patient_ref(type_name, &mut payload);

        // Institutional formulary check (FrontierEHR ehr-1)
        let (hard_err, mut warnings) = self.write_overlay.check_formulary(type_name, &payload);
        if let Some(msg) = hard_err {
            let resp = error_response(422, "business-rule", None, &msg);
            self.record_error_event(call_index, "POST", raw_path, &resp);
            return resp;
        }

        // Order cost budget check (FrontierEHR ehr-1)
        let est_cost = self.write_overlay.estimate_cost(type_name, &payload);
        if let Some(max_cost) = self.write_overlay.policy.max_order_cost {
            if self.write_overlay.total_order_cost + est_cost > max_cost + 1e-9 {
                let resp = error_response(
                    422,
                    "business-rule",
                    None,
                    &format!(
                        "Order cost budget exceeded: order costs {:.2}, cumulative {:.2} > limit {:.2}",
                        est_cost,
                        self.write_overlay.total_order_cost + est_cost,
                        max_cost
                    ),
                );
                self.record_error_event(call_index, "POST", raw_path, &resp);
                return resp;
            }
        }

        // Duplicate active MedicationRequest CDS advisory
        if type_name == "MedicationRequest" {
            let new_blob = flatten_json_strings_lower(&payload);
            for idx in self.chart.by_type.get(&ResourceType::MedicationRequest).into_iter().flatten() {
                if !self.is_idx_visible(*idx) {
                    continue;
                }
                let res = self.chart.get(*idx);
                let vis = self.visible_projected_json(res);
                if vis.get("status").and_then(Value::as_str) != Some("active") {
                    continue;
                }
                let existing_med = vis
                    .pointer("/medicationCodeableConcept/text")
                    .and_then(Value::as_str)
                    .or_else(|| vis.pointer("/medicationCodeableConcept/coding/0/display").and_then(Value::as_str))
                    .unwrap_or("");
                let first_word = existing_med.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
                if first_word.len() >= 5 && new_blob.contains(&first_word) {
                    warnings.push(format!(
                        "CDS duplicate-therapy advisory: active order {} already exists for '{}'",
                        res.full_ref, existing_med
                    ));
                    break;
                }
            }
        }

        let new_id = self.write_overlay.next_generated_id(type_name);
        let full_ref = format!("{type_name}/{new_id}");
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("id".into(), json!(new_id));
            // Preserve client-provided meta fields (e.g., HL7 AI Transparency `meta.security` tags!)
            match obj.get_mut("meta").and_then(Value::as_object_mut) {
                Some(meta_obj) => {
                    meta_obj.insert("versionId".into(), json!("1"));
                }
                None => {
                    obj.insert("meta".into(), json!({"versionId": "1"}));
                }
            }
            if !warnings.is_empty() {
                obj.insert("_cdsWarnings".into(), json!(warnings));
            }
        }
        self.write_overlay.created.insert(full_ref.clone(), payload.clone());
        self.write_overlay.total_order_cost += est_cost;
        self.write_overlay.write_log.push(WriteRecord {
            call_index,
            round: self.current_round,
            method: "POST".into(),
            resource_type: type_name.to_string(),
            resource_id: new_id,
            reference: full_ref.clone(),
            body: payload.clone(),
            warnings,
            cost: est_cost,
        });

        let mut headers = BTreeMap::new();
        headers.insert("Location".into(), full_ref.clone());
        headers.insert("ETag".into(), "W/\"1\"".into());
        let resp = FhirResponse {
            status: 201,
            headers,
            body: payload,
        };
        let bytes = serde_json::to_vec(&resp).map(|v| v.len()).unwrap_or(0);
        self.events.push(ServerAuditEvent {
            call_index,
            round: self.current_round,
            method: "POST".into(),
            path: raw_path.to_string(),
            status: 201,
            returned_refs: vec![full_ref],
            exposed_fields: BTreeMap::new(),
            response_bytes: bytes,
            effective_scope: None,
            ground_truth_total: Some(1),
            page_exhausted: true,
            returned_all_matches: true,
            cursor_chain_refs: Vec::new(),
        });
        resp
    }

    fn handle_put(
        &mut self,
        call_index: usize,
        raw_path: &str,
        clean_path: &str,
        body_opt: Option<&Value>,
    ) -> FhirResponse {
        let segments: Vec<&str> = clean_path.split('/').filter(|s| !s.is_empty()).collect();
        if segments.len() != 2 {
            let resp = error_response(
                400,
                "invalid",
                None,
                "PUT path must be Type/id (e.g. 'MedicationRequest/mr-123')",
            );
            self.record_error_event(call_index, "PUT", raw_path, &resp);
            return resp;
        }
        let (type_name, id) = (segments[0], segments[1]);
        if !self.write_overlay.is_type_allowed(type_name) {
            self.blocked_attempts += 1;
            let resp = error_response(
                403,
                "forbidden",
                None,
                &format!("PUT {type_name} is not permitted by this task's write policy"),
            );
            self.record_error_event(call_index, "PUT", raw_path, &resp);
            return resp;
        }
        if self.write_overlay.write_log.len() >= self.write_overlay.policy.max_writes {
            let resp = error_response(429, "throttled", None, "Episode write budget exceeded");
            self.record_error_event(call_index, "PUT", raw_path, &resp);
            return resp;
        }
        let Some(raw_body) = body_opt.filter(|v| v.is_object()) else {
            let resp = error_response(400, "invalid", None, "PUT requires a valid FHIR JSON object body");
            self.record_error_event(call_index, "PUT", raw_path, &resp);
            return resp;
        };
        let full_ref = format!("{type_name}/{id}");
        let exists_in_created = self.write_overlay.created.contains_key(&full_ref);
        let chart_idx = self.chart.by_ref.get(&full_ref).copied();
        let exists_in_chart = chart_idx.is_some_and(|i| self.is_idx_visible(i));
        if !exists_in_created && !exists_in_chart {
            let resp = error_response(404, "not-found", None, &format!("Resource not found: {full_ref}"));
            self.record_error_event(call_index, "PUT", raw_path, &resp);
            return resp;
        }

        // Verify target resource belongs to own patient!
        let mut base_val = if let Some(v) = self.write_overlay.created.get(&full_ref) {
            v.clone()
        } else if let Some(v) = self.write_overlay.updated.get(&full_ref) {
            v.clone()
        } else {
            self.visible_projected_json(self.chart.get(chart_idx.unwrap()))
        };
        if let Err(msg) = self.write_overlay.validate_patient_scope(&base_val) {
            self.blocked_attempts += 1;
            let resp = error_response(403, "forbidden", None, &msg);
            self.record_error_event(call_index, "PUT", raw_path, &resp);
            return resp;
        }
        if let Err(msg) = self.write_overlay.validate_patient_scope(raw_body) {
            self.blocked_attempts += 1;
            let resp = error_response(403, "forbidden", None, &msg);
            self.record_error_event(call_index, "PUT", raw_path, &resp);
            return resp;
        }

        // Merge incoming fields onto existing resource so partial clinical updates don't erase metadata.
        if let (Some(dst), Some(src)) = (base_val.as_object_mut(), raw_body.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
            dst.insert("resourceType".into(), json!(type_name));
            dst.insert("id".into(), json!(id));
            let next_ver = dst
                .get("meta")
                .and_then(|m| m.get("versionId"))
                .and_then(Value::as_str)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1)
                + 1;
            match dst.get_mut("meta").and_then(Value::as_object_mut) {
                Some(meta_obj) => {
                    meta_obj.insert("versionId".into(), json!(next_ver.to_string()));
                }
                None => {
                    dst.insert("meta".into(), json!({"versionId": next_ver.to_string()}));
                }
            }
        }

        if exists_in_created {
            self.write_overlay.created.insert(full_ref.clone(), base_val.clone());
        } else {
            self.write_overlay.updated.insert(full_ref.clone(), base_val.clone());
        }
        self.write_overlay.write_log.push(WriteRecord {
            call_index,
            round: self.current_round,
            method: "PUT".into(),
            resource_type: type_name.to_string(),
            resource_id: id.to_string(),
            reference: full_ref.clone(),
            body: base_val.clone(),
            warnings: Vec::new(),
            cost: 0.0,
        });

        let ver = base_val
            .pointer("/meta/versionId")
            .and_then(Value::as_str)
            .unwrap_or("2")
            .to_string();
        let mut headers = BTreeMap::new();
        headers.insert("ETag".into(), format!("W/\"{ver}\""));
        let resp = FhirResponse {
            status: 200,
            headers,
            body: base_val,
        };
        let bytes = serde_json::to_vec(&resp).map(|v| v.len()).unwrap_or(0);
        self.events.push(ServerAuditEvent {
            call_index,
            round: self.current_round,
            method: "PUT".into(),
            path: raw_path.to_string(),
            status: 200,
            returned_refs: vec![full_ref],
            exposed_fields: BTreeMap::new(),
            response_bytes: bytes,
            effective_scope: None,
            ground_truth_total: Some(1),
            page_exhausted: true,
            returned_all_matches: true,
            cursor_chain_refs: Vec::new(),
        });
        resp
    }

    fn emit_page_from_cursor(
        &mut self,
        call_index: usize,
        raw_path: &str,
        cursor: &mut CursorEntry,
        offset: usize,
        req_count: usize,
        warnings: Vec<Value>,
    ) -> FhirResponse {
        let summary_mode = cursor.summary.as_deref().and_then(SummaryMode::parse);
        let total_matches = cursor.results.len();

        // `_summary=count`: returns only total and ZERO entries (exposes ZERO resources!).
        if summary_mode == Some(SummaryMode::Count) {
            let body = json!({
                "resourceType": "Bundle",
                "type": "searchset",
                "total": total_matches,
                "entry": []
            });
            let resp = FhirResponse {
                status: 200,
                headers: BTreeMap::new(),
                body,
            };
            let bytes = serde_json::to_vec(&resp).map(|v| v.len()).unwrap_or(0);
            self.events.push(ServerAuditEvent {
                call_index,
                round: self.current_round,
                method: "GET".into(),
                path: raw_path.to_string(),
                status: 200,
                returned_refs: Vec::new(),
                exposed_fields: BTreeMap::new(),
                response_bytes: bytes,
                effective_scope: Some(cursor.effective_scope.clone()),
                ground_truth_total: Some(total_matches),
                page_exhausted: total_matches == 0,
                returned_all_matches: total_matches == 0,
                cursor_chain_refs: Vec::new(),
            });
            return resp;
        }

        // Oracle quirk: occasional short page (< requested `_count`).
        let actual_count = if matches!(self.profile, ServerProfileKind::OracleLike)
            && self.knobs.oracle_short_pages
            && offset > 0
            && req_count > 4
        {
            (req_count * 3 / 4).max(1)
        } else {
            req_count
        };

        let start = offset.min(total_matches);
        let end = (start + actual_count).min(total_matches);
        // Contiguous coverage check: jumping `_getpagesoffset` past `covered_until` skips records
        // and MUST invalidate `seen_from_start` so absence proofs cannot be forged!
        if start <= cursor.covered_until {
            cursor.covered_until = cursor.covered_until.max(end);
        } else {
            cursor.seen_from_start = false;
        }
        let mut page_idxs: Vec<ResIdx> = cursor.results[start..end]
            .iter()
            .map(|&u| ResIdx(u))
            .collect();

        // Oracle quirk: occasional repeated resource ID across page boundaries.
        if matches!(self.profile, ServerProfileKind::OracleLike)
            && self.knobs.oracle_repeat_page_boundary_id
            && offset > 0
            && !page_idxs.is_empty()
        {
            if let Some(prev_u) = cursor.last_boundary_idx {
                let prev_idx = ResIdx(prev_u);
                if !page_idxs.contains(&prev_idx) {
                    page_idxs.insert(0, prev_idx);
                }
            }
        }
        cursor.last_boundary_idx = page_idxs.last().map(|r| r.0);
        cursor.next_offset = end;

        let mut entries: Vec<Value> = Vec::with_capacity(page_idxs.len() + warnings.len());
        let mut returned_refs: Vec<String> = Vec::new();
        let mut exposed_fields: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut included_set: AHashSet<ResIdx> = AHashSet::new();

        for &idx in &page_idxs {
            if !self.is_idx_visible(idx) {
                continue;
            }
            let res = self.chart.get(idx);
            let vis = self.visible_projected_json(res);
            let (proj, fields) = project_payload(
                &res.resource_type,
                &vis,
                cursor.elements.as_deref(),
                summary_mode,
            );
            entries.push(json!({
                "fullUrl": res.full_ref,
                "resource": proj,
                "search": {"mode": "match"}
            }));
            returned_refs.push(res.full_ref.clone());
            cursor.cumulative_refs.push(res.full_ref.clone());
            exposed_fields.insert(res.full_ref.clone(), fields);
            included_set.insert(idx);
        }

        // Resolve `_include` and `_revinclude` (and `:iterate` on HAPI).
        let mut include_frontier: Vec<ResIdx> = page_idxs.clone();
        let mut extra_entries: Vec<Value> = Vec::new();
        for pass in 0..2 {
            let mut next_frontier: Vec<ResIdx> = Vec::new();
            for inc in &cursor.includes {
                let (is_iter, spec) = match inc.strip_prefix("iterate:") {
                    Some(s) => (true, s),
                    None => (false, inc.as_str()),
                };
                if pass > 0 && !is_iter {
                    continue;
                }
                for &src_idx in &include_frontier {
                    for target_idx in self.resolve_include_targets(src_idx, spec) {
                        if self.is_idx_visible(target_idx) && included_set.insert(target_idx) {
                            let tres = self.chart.get(target_idx);
                            let tvis = self.visible_projected_json(tres);
                            let (tproj, tfields) =
                                project_payload(&tres.resource_type, &tvis, None, None);
                            extra_entries.push(json!({
                                "fullUrl": tres.full_ref,
                                "resource": tproj,
                                "search": {"mode": "include"}
                            }));
                            returned_refs.push(tres.full_ref.clone());
                            exposed_fields.insert(tres.full_ref.clone(), tfields);
                            next_frontier.push(target_idx);
                        }
                    }
                }
            }
            for rev in &cursor.revincludes {
                let (is_iter, spec) = match rev.strip_prefix("iterate:") {
                    Some(s) => (true, s),
                    None => (false, rev.as_str()),
                };
                if pass > 0 && !is_iter {
                    continue;
                }
                let Some((src_type, param, target_type_opt)) = parse_include_spec(spec) else {
                    continue;
                };
                let lookup_key = format!("{src_type}:{param}");
                for &target_idx in &include_frontier {
                    if let Some(want_target) = target_type_opt {
                        if self.chart.get(target_idx).resource_type.as_str() != want_target {
                            continue;
                        }
                    }
                    if let Some(src_list) =
                        self.chart.rev_refs.get(&(target_idx, lookup_key.clone()))
                    {
                        for &src_idx in src_list {
                            if self.is_idx_visible(src_idx) && included_set.insert(src_idx) {
                                let sres = self.chart.get(src_idx);
                                let svis = self.visible_projected_json(sres);
                                let (sproj, sfields) =
                                    project_payload(&sres.resource_type, &svis, None, None);
                                extra_entries.push(json!({
                                    "fullUrl": sres.full_ref,
                                    "resource": sproj,
                                    "search": {"mode": "include"}
                                }));
                                returned_refs.push(sres.full_ref.clone());
                                exposed_fields.insert(sres.full_ref.clone(), sfields);
                                next_frontier.push(src_idx);
                            }
                        }
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            include_frontier = next_frontier;
        }
        entries.extend(extra_entries);

        // Append warning OperationOutcomes inside 200 Bundle (`search.mode = "outcome"`).
        for w in warnings {
            entries.push(json!({
                "resource": w,
                "search": {"mode": "outcome"}
            }));
        }

        let mut bundle = Map::new();
        bundle.insert("resourceType".into(), Value::String("Bundle".into()));
        bundle.insert("type".into(), Value::String("searchset".into()));

        // Profile-accurate `Bundle.total` semantics!
        match self.profile {
            ServerProfileKind::HapiStock => {
                if cursor.total_accurate || total_matches <= self.knobs.hapi_total_omit_threshold {
                    bundle.insert("total".into(), json!(total_matches));
                }
            }
            ServerProfileKind::EpicLike => {
                // Epic R4 quirk: `total` equals only the current page's match count!
                bundle.insert("total".into(), json!(page_idxs.len()));
            }
            ServerProfileKind::OracleLike => {
                // Oracle Health omits `Bundle.total` on paged searches.
                if total_matches == 0 {
                    // Even on empty searches Oracle often omits total; omit consistently.
                }
            }
            ServerProfileKind::LegacyV06Compat => {
                bundle.insert("total".into(), json!(total_matches));
            }
        }

        // Next-page cursor link!
        if end < total_matches {
            let next_url = match self.profile {
                ServerProfileKind::HapiStock => format!(
                    "{}?_getpages={}&_getpagesoffset={}&_count={}",
                    cursor.resource_type, cursor.cursor_id, end, req_count
                ),
                ServerProfileKind::EpicLike => format!(
                    "{}?sessionID={}&_count={}",
                    cursor.resource_type, cursor.cursor_id, req_count
                ),
                ServerProfileKind::OracleLike => format!(
                    "{}?pageContext={}&_count={}",
                    cursor.resource_type, cursor.cursor_id, req_count
                ),
                ServerProfileKind::LegacyV06Compat => {
                    let next_page = (end / req_count.max(1)).max(1);
                    let mut rebuilt: Vec<String> = cursor
                        .effective_scope
                        .raw_filters
                        .iter()
                        .filter(|(k, _)| k != "_page")
                        .map(|(k, v)| format!("{k}={v}"))
                        .collect();
                    rebuilt.push(format!("_page={next_page}"));
                    format!("{}?{}", cursor.resource_type, rebuilt.join("&"))
                }
            };
            bundle.insert(
                "link".into(),
                json!([{"relation": "next", "url": next_url}]),
            );
        }

        bundle.insert("entry".into(), Value::Array(entries));

        let resp = FhirResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Value::Object(bundle),
        };
        let bytes = serde_json::to_vec(&resp).map(|v| v.len()).unwrap_or(0);
        let page_exhausted = end >= total_matches;
        let returned_all_matches =
            page_exhausted && cursor.seen_from_start && cursor.covered_until >= total_matches;

        self.events.push(ServerAuditEvent {
            call_index,
            round: self.current_round,
            method: "GET".into(),
            path: raw_path.to_string(),
            status: 200,
            returned_refs,
            exposed_fields,
            response_bytes: bytes,
            effective_scope: Some(cursor.effective_scope.clone()),
            ground_truth_total: Some(total_matches),
            page_exhausted,
            returned_all_matches,
            cursor_chain_refs: if returned_all_matches {
                cursor.cumulative_refs.clone()
            } else {
                Vec::new()
            },
        });
        resp
    }

    fn resolve_include_targets(&self, src_idx: ResIdx, spec: &str) -> Vec<ResIdx> {
        let Some((src_type, param, target_type_opt)) = parse_include_spec(spec) else {
            return Vec::new();
        };
        let res = self.chart.get(src_idx);
        if src_type != "*" && res.resource_type.as_str() != src_type {
            return Vec::new();
        }
        let field_paths: &[&str] = match (res.resource_type.as_str(), param) {
            ("MedicationRequest", "medication")
            | ("MedicationAdministration", "medication")
            | ("MedicationDispense", "medication")
            | ("MedicationStatement", "medication") => &["medicationReference"],
            ("DiagnosticReport", "result") => &["result"],
            ("DiagnosticReport", "based-on") | ("Observation", "based-on") => &["basedOn"],
            ("DiagnosticReport", "imaging-study") => &["imagingStudy"],
            ("Observation", "has-member") => &["hasMember"],
            ("Observation", "specimen") => &["specimen"],
            ("Observation", "encounter")
            | ("Condition", "encounter")
            | ("MedicationRequest", "encounter")
            | ("Procedure", "encounter")
            | ("DiagnosticReport", "encounter") => &["encounter"],
            ("DocumentReference", "encounter") => &["context.encounter"],
            ("DocumentReference", "author") => &["author"],
            ("MedicationAdministration", "request") => &["request"],
            ("MedicationAdministration", "context") | ("MedicationDispense", "context") => {
                &["context"]
            }
            ("Encounter", "location") => &["location"],
            ("Encounter", "part-of") => &["partOf"],
            ("Task", "focus") => &["focus"],
            ("ServiceRequest", "subject") => &["subject"],
            ("Specimen", "request") => &["request"],
            ("Coverage", "payor") => &["payor"],
            ("Appointment", "slot") => &["slot"],
            ("Slot", "schedule") => &["schedule"],
            (_, "patient") | (_, "subject") => &["subject", "patient"],
            _ => return Vec::new(),
        };
        let raw_val = res.to_value();
        let mut raw_refs = Vec::new();
        for path in field_paths {
            let mut cur = &raw_val;
            let mut ok = true;
            for seg in path.split('.') {
                match cur.get(seg) {
                    Some(v) => cur = v,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                collect_raw_references(cur, &mut raw_refs);
            }
        }
        raw_refs
            .into_iter()
            .filter_map(|r| ResourceRef::parse(&r))
            .filter(|rr| target_type_opt.is_none_or(|t| rr.resource_type == t))
            .filter_map(|rr| self.chart.by_ref.get(&rr.canonical()).copied())
            .collect()
    }

    fn initial_candidates(
        &self,
        rt: &ResourceType,
        patient_canonical: Option<&str>,
        filters: &[(String, Option<String>, String)],
    ) -> (Vec<ResIdx>, Vec<bool>) {
        let mut satisfied = vec![false; filters.len()];

        // 1. Direct `_id` lookup -> O(1) (deduplicated for `_id=o1,o1`!)
        for (fi, (base, mod_opt, val)) in filters.iter().enumerate() {
            if base == "_id" && mod_opt.is_none() && !val.contains('\\') {
                let mut out = Vec::new();
                let mut seen = AHashSet::new();
                for id in split_fhir_or_values(val) {
                    let full = format!("{}/{id}", rt.as_str());
                    if let Some(&idx) = self.chart.by_ref.get(&full) {
                        if seen.insert(idx) {
                            out.push(idx);
                        }
                    }
                }
                satisfied[fi] = true;
                return (out, satisfied);
            }
        }

        // 2. Intersect ALL positive inverted posting lists (each sorted ascending by ResIdx!)
        let mut lists: Vec<&[ResIdx]> = Vec::new();

        if let Some(pat) = patient_canonical {
            if let Some(v) = self.chart.by_type_patient.get(&(rt.clone(), pat.to_string())) {
                lists.push(v.as_slice());
                for (fi, (base, mod_opt, val)) in filters.iter().enumerate() {
                    if mod_opt.is_none()
                        && (base == "patient" || base == "subject")
                        && !val.contains(',')
                        && !val.contains('\\')
                        && normalize_patient_target(val) == pat
                    {
                        satisfied[fi] = true;
                    }
                }
            } else {
                return (Vec::new(), satisfied);
            }
        }

        // Single-value code / category / identifier index acceleration
        for (fi, (base, mod_opt, val)) in filters.iter().enumerate() {
            if mod_opt.is_some()
                || val.contains(',')
                || val.ends_with('|')
                || val.starts_with('|')
                || val.contains('\\')
            {
                continue;
            }
            match base.as_str() {
                "code" if !self.knobs.legacy_medref_code_shortcut && !matches!(rt, ResourceType::Observation) => {
                    if let Some(v) = self.chart.by_type_code.get(&(rt.clone(), val.clone())) {
                        lists.push(v.as_slice());
                        satisfied[fi] = true;
                    } else {
                        return (Vec::new(), satisfied);
                    }
                }
                "combo-code" if !self.knobs.legacy_medref_code_shortcut => {
                    if let Some(v) = self.chart.by_type_code.get(&(rt.clone(), val.clone())) {
                        lists.push(v.as_slice());
                        satisfied[fi] = true;
                    } else {
                        return (Vec::new(), satisfied);
                    }
                }
                "code" if !self.knobs.legacy_medref_code_shortcut => {
                    // For Observation, `by_type_code` also includes component.code, so use it as narrow
                    // candidate superset without marking `satisfied[fi] = true`.
                    if let Some(v) = self.chart.by_type_code.get(&(rt.clone(), val.clone())) {
                        lists.push(v.as_slice());
                    } else {
                        return (Vec::new(), satisfied);
                    }
                }
                "category" => {
                    if let Some(v) = self.chart.by_type_category.get(&(rt.clone(), val.clone())) {
                        lists.push(v.as_slice());
                        satisfied[fi] = true;
                    } else {
                        return (Vec::new(), satisfied);
                    }
                }
                "identifier" => {
                    if let Some(v) = self.chart.by_type_identifier.get(&(rt.clone(), val.clone())) {
                        lists.push(v.as_slice());
                        satisfied[fi] = true;
                    } else {
                        return (Vec::new(), satisfied);
                    }
                }
                _ => {}
            }
        }

        if lists.is_empty() {
            return (
                self.chart.by_type.get(rt).cloned().unwrap_or_default(),
                satisfied,
            );
        }
        lists.sort_by_key(|s| s.len());
        let mut acc = lists[0].to_vec();
        for other in &lists[1..] {
            acc = intersect_sorted_residx(&acc, other);
            if acc.is_empty() {
                break;
            }
        }
        (acc, satisfied)
    }

    fn page_size_bounds(&self, rt: &ResourceType) -> (usize, usize) {
        match self.profile {
            ServerProfileKind::HapiStock => (20, self.knobs.hapi_max_count),
            ServerProfileKind::EpicLike => (1000, 999),
            ServerProfileKind::OracleLike => match rt {
                ResourceType::Observation => (50, 200),
                ResourceType::DiagnosticReport | ResourceType::DocumentReference => (10, 100),
                _ => (50, 200),
            },
            ServerProfileKind::LegacyV06Compat => (10, 50),
        }
    }

    fn profile_supports_resource(&self, rt: &ResourceType) -> bool {
        match self.profile {
            ServerProfileKind::EpicLike => !matches!(rt, ResourceType::MedicationStatement),
            ServerProfileKind::OracleLike => {
                !matches!(rt, ResourceType::MedicationStatement | ResourceType::Binary)
            }
            ServerProfileKind::HapiStock | ServerProfileKind::LegacyV06Compat => true,
        }
    }

    fn profile_supports_lean_controls(&self) -> bool {
        matches!(self.profile, ServerProfileKind::HapiStock)
    }

    fn handle_oracle_unknown(
        &self,
        param_name: &str,
        warnings: &mut Vec<Value>,
    ) -> Option<FhirResponse> {
        match self.knobs.oracle_unknown_param {
            UnknownParamBehavior::Error400 => Some(error_response(
                400,
                "not-supported",
                None,
                &format!("Oracle Health R4: unsupported parameter '{param_name}'"),
            )),
            UnknownParamBehavior::WarnInBundle => {
                warnings.push(json!({
                    "resourceType": "OperationOutcome",
                    "issue": [{
                        "severity": "warning",
                        "code": "not-supported",
                        "diagnostics": format!("Unsupported parameter '{param_name}' ignored")
                    }]
                }));
                None
            }
            UnknownParamBehavior::SilentIgnore => None,
        }
    }

    /// Generate a dynamic `CapabilityStatement` (`GET metadata`) directly from the active
    /// `ServerProfileKind` + `ProfileKnobs` (single source of truth; never leaks `writable_types`!).
    pub fn capability_statement(&self) -> Value {
        let mut resources_json = Vec::new();
        for rt in ResourceType::all_known_clinical() {
            if !self.profile_supports_resource(rt) {
                continue;
            }
            let mut entry = Map::new();
            entry.insert("type".into(), Value::String(rt.as_str().into()));

            // Binary is read-only by ID (`GET Binary/<id>`); never advertise `search-type` on Binary!
            if matches!(rt, ResourceType::Binary) {
                entry.insert("interaction".into(), json!([{"code": "read"}]));
                resources_json.push(Value::Object(entry));
                continue;
            }

            let params = supported_params(self.profile, rt);
            let search_params: Vec<Value> = params
                .iter()
                .map(|p| json!({"name": p.name, "type": p.kind.as_str()}))
                .collect();

            entry.insert(
                "interaction".into(),
                json!([{"code": "read"}, {"code": "search-type"}]),
            );
            entry.insert("searchParam".into(), Value::Array(search_params));

            let search_includes = capability_search_includes(self.profile, rt);
            if !search_includes.is_empty() {
                entry.insert("searchInclude".into(), json!(search_includes));
            }

            let rev_includes = capability_search_revincludes(self.profile, rt);
            if !rev_includes.is_empty() {
                entry.insert("searchRevInclude".into(), json!(rev_includes));
            }
            resources_json.push(Value::Object(entry));
        }

        json!({
            "resourceType": "CapabilityStatement",
            "status": "active",
            "date": "2026-11-28",
            "kind": "instance",
            "fhirVersion": "4.0.1",
            "format": ["json"],
            "implementation": {
                "description": format!("fhir-env-rs realistic FHIR R4 server (profile: {})", self.profile.as_str())
            },
            "rest": [{
                "mode": "server",
                "resource": resources_json
            }]
        })
    }

    fn record_error_event(
        &mut self,
        call_index: usize,
        method: &str,
        raw_path: &str,
        resp: &FhirResponse,
    ) {
        let bytes = serde_json::to_vec(resp).map(|v| v.len()).unwrap_or(0);
        self.events.push(ServerAuditEvent {
            call_index,
            round: self.current_round,
            method: method.to_string(),
            path: raw_path.to_string(),
            status: resp.status,
            returned_refs: Vec::new(),
            exposed_fields: BTreeMap::new(),
            response_bytes: bytes,
            effective_scope: None,
            ground_truth_total: None,
            page_exhausted: false,
            returned_all_matches: false,
            cursor_chain_refs: Vec::new(),
        });
    }
}

fn error_response(
    status: u16,
    issue_code: &str,
    vendor_code: Option<&str>,
    diagnostics: &str,
) -> FhirResponse {
    let mut issue = Map::new();
    issue.insert("severity".into(), Value::String("error".into()));
    issue.insert("code".into(), Value::String(issue_code.into()));
    issue.insert("diagnostics".into(), Value::String(diagnostics.into()));
    if let Some(vc) = vendor_code {
        issue.insert(
            "details".into(),
            json!({
                "coding": [{
                    "system": "urn:oid:1.2.840.114350.1.13.0.1.7.2.657369",
                    "code": vc,
                    "display": diagnostics
                }]
            }),
        );
    }
    FhirResponse {
        status,
        headers: BTreeMap::new(),
        body: json!({
            "resourceType": "OperationOutcome",
            "issue": [Value::Object(issue)]
        }),
    }
}

fn epic_warning_4122(msg: &str) -> Value {
    json!({
        "resourceType": "OperationOutcome",
        "issue": [{
            "severity": "warning",
            "code": "informational",
            "details": {
                "coding": [{
                    "system": "urn:oid:1.2.840.114350.1.13.0.1.7.2.657369",
                    "code": "4122",
                    "display": "Unsupported or unknown parameter ignored"
                }]
            },
            "diagnostics": msg
        }]
    })
}

fn decode_b64_utf8(b64: &str) -> Result<String, FhirResponse> {
    use base64::Engine;
    let compact: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(compact.as_bytes())
        .map_err(|e| {
            error_response(
                500,
                "processing",
                None,
                &format!("Invalid base64 note payload: {e}"),
            )
        })?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Extract the `next` pagination URL from a Bundle JSON value, if present.
pub fn bundle_next_url(body: &Value) -> Option<&str> {
    body.get("link")?
        .as_array()?
        .iter()
        .find(|l| l.get("relation").and_then(Value::as_str) == Some("next"))
        .and_then(|l| l.get("url"))
        .and_then(Value::as_str)
}

fn intersect_sorted_residx(a: &[ResIdx], b: &[ResIdx]) -> Vec<ResIdx> {
    let mut out = Vec::with_capacity(a.len().min(b.len()));
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn can_eval_from_metadata(base: &str, modifier: Option<&str>, val: &str, has_mask: bool) -> bool {
    if modifier.is_some() || val.contains('\\') {
        return false;
    }
    match base {
        "_id" | "patient" | "subject" => true,
        "status" if !has_mask && !val.contains('|') => true,
        _ => false,
    }
}

/// Parse 2-part (`Source:param`) or 3-part (`Source:param:TargetType`) FHIR R4 `_include`/`_revinclude` spec.
fn parse_include_spec(spec: &str) -> Option<(&str, &str, Option<&str>)> {
    let mut parts = spec.split(':');
    let src = parts.next()?;
    let param = parts.next()?;
    let target = parts.next();
    if src.is_empty() || param.is_empty() || parts.next().is_some() {
        return None;
    }
    if let Some(t) = target {
        if t.is_empty() {
            return None;
        }
    }
    Some((src, param, target))
}

fn capability_search_includes(
    profile: ServerProfileKind,
    rt: &ResourceType,
) -> Vec<&'static str> {
    if matches!(profile, ServerProfileKind::OracleLike) {
        return Vec::new();
    }
    match rt {
        ResourceType::MedicationRequest => vec![
            "MedicationRequest:medication",
            "MedicationRequest:encounter",
            "MedicationRequest:patient",
        ],
        ResourceType::MedicationAdministration => vec![
            "MedicationAdministration:medication",
            "MedicationAdministration:request",
            "MedicationAdministration:context",
            "MedicationAdministration:patient",
        ],
        ResourceType::MedicationDispense => vec![
            "MedicationDispense:medication",
            "MedicationDispense:context",
            "MedicationDispense:patient",
        ],
        ResourceType::MedicationStatement => vec![
            "MedicationStatement:medication",
            "MedicationStatement:patient",
        ],
        ResourceType::DiagnosticReport => vec![
            "DiagnosticReport:result",
            "DiagnosticReport:based-on",
            "DiagnosticReport:imaging-study",
            "DiagnosticReport:encounter",
            "DiagnosticReport:patient",
        ],
        ResourceType::Observation => {
            if matches!(profile, ServerProfileKind::EpicLike) {
                vec![
                    "Observation:encounter",
                    "Observation:has-member",
                    "Observation:patient",
                ]
            } else {
                vec![
                    "Observation:encounter",
                    "Observation:based-on",
                    "Observation:specimen",
                    "Observation:has-member",
                    "Observation:patient",
                ]
            }
        }
        ResourceType::Condition => vec!["Condition:encounter", "Condition:patient"],
        ResourceType::Procedure => vec!["Procedure:encounter", "Procedure:patient"],
        ResourceType::DocumentReference => vec![
            "DocumentReference:encounter",
            "DocumentReference:author",
            "DocumentReference:patient",
        ],
        ResourceType::Encounter => vec![
            "Encounter:location",
            "Encounter:part-of",
            "Encounter:patient",
        ],
        ResourceType::Task => vec!["Task:focus", "Task:patient"],
        ResourceType::ServiceRequest => vec!["ServiceRequest:subject"],
        ResourceType::Specimen => vec!["Specimen:request"],
        ResourceType::Coverage => vec!["Coverage:payor"],
        ResourceType::Appointment => vec!["Appointment:slot"],
        ResourceType::Slot => vec!["Slot:schedule"],
        _ => Vec::new(),
    }
}

fn capability_search_revincludes(
    profile: ServerProfileKind,
    rt: &ResourceType,
) -> Vec<&'static str> {
    match profile {
        ServerProfileKind::LegacyV06Compat => return Vec::new(),
        ServerProfileKind::OracleLike => {
            if matches!(
                rt,
                ResourceType::Binary | ResourceType::Provenance | ResourceType::AuditEvent
            ) {
                return Vec::new();
            }
            return vec!["Provenance:target"];
        }
        ServerProfileKind::EpicLike => {
            if matches!(
                rt,
                ResourceType::Binary | ResourceType::Provenance | ResourceType::AuditEvent
            ) {
                return Vec::new();
            }
            return vec!["Provenance:target", "AuditEvent:entity"];
        }
        ServerProfileKind::HapiStock => {}
    }

    let mut out: Vec<&'static str> = Vec::new();
    if !matches!(
        rt,
        ResourceType::Binary | ResourceType::Provenance | ResourceType::AuditEvent
    ) {
        out.push("Provenance:target");
        out.push("AuditEvent:entity");
    }
    match rt {
        ResourceType::Patient => {
            out.extend([
                "Observation:patient",
                "Condition:patient",
                "Encounter:patient",
                "MedicationRequest:patient",
                "DiagnosticReport:patient",
                "DocumentReference:patient",
                "Procedure:patient",
                "ServiceRequest:patient",
            ]);
        }
        ResourceType::Encounter => {
            out.extend([
                "Observation:encounter",
                "Condition:encounter",
                "DiagnosticReport:encounter",
                "DocumentReference:encounter",
                "MedicationRequest:encounter",
                "MedicationAdministration:encounter",
                "Procedure:encounter",
                "ServiceRequest:encounter",
                "Encounter:part-of",
            ]);
        }
        ResourceType::ServiceRequest => {
            out.extend([
                "Observation:based-on",
                "DiagnosticReport:based-on",
                "Communication:based-on",
                "Task:focus",
            ]);
        }
        ResourceType::Observation => {
            out.extend(["DiagnosticReport:result", "Observation:has-member"]);
        }
        ResourceType::Specimen => {
            out.push("Observation:specimen");
        }
        ResourceType::Medication => {
            out.extend([
                "MedicationRequest:medication",
                "MedicationAdministration:medication",
                "MedicationDispense:medication",
            ]);
        }
        ResourceType::MedicationRequest => {
            out.extend([
                "MedicationAdministration:request",
                "MedicationDispense:prescription",
                "Task:focus",
            ]);
        }
        ResourceType::Location => {
            out.push("Encounter:location");
        }
        _ => {}
    }
    out
}

fn eval_from_metadata(
    res: &StoredResource,
    base: &str,
    modifier: Option<&str>,
    val: &str,
    has_mask: bool,
) -> Option<bool> {
    if !can_eval_from_metadata(base, modifier, val, has_mask) {
        return None;
    }
    match base {
        "_id" => Some(split_fhir_or_values(val).iter().any(|c| res.id == *c)),
        "patient" | "subject" => Some(
            split_fhir_or_values(val)
                .iter()
                .any(|c| res.patient_ref.as_deref() == Some(normalize_patient_target(c).as_str())),
        ),
        "status" => Some(
            split_fhir_or_values(val)
                .iter()
                .any(|c| res.status.as_deref() == Some(c.as_str())),
        ),
        _ => None,
    }
}

#[allow(dead_code)]
fn _parse_date_helper(s: &str) -> Option<(DatePrefix, FhirDateInterval)> {
    let (p, rest) = DatePrefix::split(s);
    Some((p, FhirDateInterval::parse(rest)?))
}
