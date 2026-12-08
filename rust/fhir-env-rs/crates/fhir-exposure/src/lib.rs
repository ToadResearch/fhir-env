use ahash::{AHashMap, AHashSet};
use fhir_core::normalize_fhir_ref;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

const MAX_SCAN_BYTES: usize = 400_000;

/// One exposure event recording which top-level fields of a returned record reached model context.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExposureRecord {
    pub turn: usize,
    pub channel: String,
    pub resource_ref: String,
    pub fields: Vec<String>,
}

/// Serializable summary of `ExposureLedger` for episode snapshots (preserves full post-restore
/// `expose_text` capability for returned records, decoded notes, and `Binary -> DocumentReference` links).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExposureSnapshot {
    pub exposed: BTreeMap<String, Vec<String>>,
    pub origin_call: BTreeMap<String, usize>,
    pub log: Vec<ExposureRecord>,
    #[serde(default)]
    pub returned: BTreeMap<String, Value>,
    #[serde(default)]
    pub decoded_notes: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub binary_to_doc_refs: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub query_constrained_fields: BTreeMap<String, Vec<String>>,
}

/// Categorical discriminator fields that may legitimately be verified via a FHIR search
/// parameter (`?code=50912`, `?category=laboratory`, `?status=final`) or a `jq`/`bash`
/// filter predicate (`select(.code.text == "BNP")`, `test("creatinine";"i")`) when the
/// resource itself also has at least one non-meta clinical field exposed in stdout.
/// Quantitative, temporal, narrative, and clinical-note `content` fields are NEVER included.
const CATEGORICAL_FILTER_FIELDS: &[&str] = &[
    "code",
    "category",
    "status",
    "clinicalStatus",
    "verificationStatus",
    "class",
    "type",
    "intent",
    "docStatus",
    "vaccineCode",
    "medicationCodeableConcept",
];

/// Tracks which `(resource_ref, field)` pairs have genuinely entered the agent's context window.
/// Enforces strict exposure parity:
/// - Never credits `DocumentReference.content` without genuinely decoded note plaintext entering context.
/// - Auto-decodes base64 attachments on `DocumentReference`/`Binary` so bash `base64 -d` pipelines work seamlessly.
/// - Handles multi-line `jq` projections and truncated BTreeMap JSON split by nested `"reference":"Patient/..."` fields.
/// - Requires primary clinical value leaves for `valueQuantity`, `component`, and `dosageInstruction` (never just units/routes).
/// - Rejects hyphen-bounded numbers inside IDs/dates (`obs-2`, `2180-06-26`) and cross-note boilerplate section headers.
/// - Propagates categorical query-parameter and filter-predicate constraints (`?code=50912`, `select(.code.text=="BNP")`)
///   ONLY onto returned resources that also expose a non-meta clinical field in stdout.
#[derive(Clone, Debug, Default)]
pub struct ExposureLedger {
    returned: AHashMap<String, Value>,
    decoded_notes: AHashMap<String, Vec<String>>,
    binary_to_doc_refs: AHashMap<String, Vec<String>>,
    query_constrained_fields: AHashMap<String, AHashSet<String>>,
    exposed: AHashMap<String, AHashSet<String>>,
    origin_call: AHashMap<String, usize>,
    bare_id_to_refs: AHashMap<String, Vec<String>>,
    pub log: Vec<ExposureRecord>,
}

impl ExposureLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self) -> ExposureSnapshot {
        let mut exposed = BTreeMap::new();
        for (k, v) in &self.exposed {
            let mut fields: Vec<String> = v.iter().cloned().collect();
            fields.sort();
            exposed.insert(k.clone(), fields);
        }
        let origin_call: BTreeMap<String, usize> = self
            .origin_call
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        let returned: BTreeMap<String, Value> = self
            .returned
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let decoded_notes: BTreeMap<String, Vec<String>> = self
            .decoded_notes
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let binary_to_doc_refs: BTreeMap<String, Vec<String>> = self
            .binary_to_doc_refs
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut query_constrained_fields: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (k, v) in &self.query_constrained_fields {
            let mut fields: Vec<String> = v.iter().cloned().collect();
            fields.sort();
            query_constrained_fields.insert(k.clone(), fields);
        }
        ExposureSnapshot {
            exposed,
            origin_call,
            log: self.log.clone(),
            returned,
            decoded_notes,
            binary_to_doc_refs,
            query_constrained_fields,
        }
    }

    pub fn restore_from_snapshot(&mut self, snap: ExposureSnapshot) {
        self.exposed.clear();
        for (k, fields) in snap.exposed {
            self.exposed.insert(k, fields.into_iter().collect());
        }
        self.origin_call = snap.origin_call.into_iter().collect();
        self.log = snap.log;
        self.returned = snap.returned.into_iter().collect();
        self.decoded_notes = snap.decoded_notes.into_iter().collect();
        self.binary_to_doc_refs = snap.binary_to_doc_refs.into_iter().collect();
        self.query_constrained_fields.clear();
        for (k, fields) in snap.query_constrained_fields {
            self.query_constrained_fields
                .insert(k, fields.into_iter().collect());
        }
        self.bare_id_to_refs.clear();
        for canon in self.returned.keys() {
            if let Some((_, id)) = canon.split_once('/') {
                let entry = self.bare_id_to_refs.entry(id.to_string()).or_default();
                if !entry.contains(canon) {
                    entry.push(canon.clone());
                }
            }
        }
    }

    /// Register a resource returned by the FHIR server (not yet exposed until it reaches context!).
    /// Preserves richer/full resources if a later `_elements`/`_summary` subset arrives, and
    /// auto-registers decoded base64 attachments for `DocumentReference` and `Binary` so bash
    /// `base64 -d` pipelines receive accurate exposure parity!
    pub fn register_returned(&mut self, call_index: usize, full_ref: &str, resource: Value) {
        let canon = normalize_fhir_ref(full_ref);
        self.origin_call.entry(canon.clone()).or_insert(call_index);
        if let Some((_, id)) = canon.split_once('/') {
            let entry = self.bare_id_to_refs.entry(id.to_string()).or_default();
            if !entry.contains(&canon) {
                entry.push(canon.clone());
            }
        }

        // Auto-register decoded base64 note text and `Binary -> DocumentReference` links!
        if canon.starts_with("DocumentReference/") {
            if let Some(contents) = resource.get("content").and_then(Value::as_array) {
                for item in contents {
                    if let Some(att) = item.get("attachment").and_then(Value::as_object) {
                        if let Some(b64) = att.get("data").and_then(Value::as_str) {
                            if let Some(decoded) = decode_b64_note(b64) {
                                self.register_decoded_note(call_index, &canon, &decoded);
                            }
                        }
                        if let Some(url) = att.get("url").and_then(Value::as_str) {
                            let bin_ref = normalize_fhir_ref(url);
                            if bin_ref.starts_with("Binary/") {
                                let linked =
                                    self.binary_to_doc_refs.entry(bin_ref.clone()).or_default();
                                if !linked.contains(&canon) {
                                    linked.push(canon.clone());
                                }
                                // If Binary was already fetched before this DocumentReference, propagate its decoded text!
                                if let Some(existing_notes) =
                                    self.decoded_notes.get(&bin_ref).cloned()
                                {
                                    for note in existing_notes {
                                        self.register_decoded_note(call_index, &canon, &note);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if canon.starts_with("Binary/") {
            // Infer parent DocumentReference for virtual binaries (`Binary/<doc_id>-b<N>`)
            if let Some(inferred_doc) = infer_virtual_binary_parent(&canon) {
                let linked = self.binary_to_doc_refs.entry(canon.clone()).or_default();
                if !linked.contains(&inferred_doc) {
                    linked.push(inferred_doc);
                }
            }
            if let Some(b64) = resource.get("data").and_then(Value::as_str) {
                if let Some(decoded) = decode_b64_note(b64) {
                    self.register_decoded_note(call_index, &canon, &decoded);
                    if let Some(parents) = self.binary_to_doc_refs.get(&canon).cloned() {
                        for doc_ref in parents {
                            self.register_decoded_note(call_index, &doc_ref, &decoded);
                        }
                    }
                }
            }
        }

        // P2: Never clobber an already-registered full resource with a smaller `_elements` / `_summary` subset!
        let merged = match self.returned.get(&canon) {
            Some(existing) => merge_returned_resource(existing, &resource),
            None => resource,
        };
        self.returned.insert(canon, merged);
    }

    /// Register a decoded clinical note text slice (not yet exposed until printed into model context!).
    pub fn register_decoded_note(&mut self, call_index: usize, doc_ref: &str, text_slice: &str) {
        let canon = normalize_fhir_ref(doc_ref);
        self.origin_call.entry(canon.clone()).or_insert(call_index);
        let trimmed = text_slice.trim();
        if !trimmed.is_empty() {
            let entry = self.decoded_notes.entry(canon).or_default();
            if !entry.iter().any(|s| s == trimmed) {
                entry.push(trimmed.to_string());
            }
        }
    }

    /// Explicitly mark specific top-level fields of a returned record as exposed in context.
    /// Raw FHIR GET JSON (`channel == "fhir_get"`) NEVER credits `DocumentReference.content`
    /// because attachment metadata/URLs/raw base64 are not decoded clinical note text!
    pub fn expose_fields<I, S>(
        &mut self,
        full_ref: &str,
        fields: I,
        channel: &str,
        turn: usize,
    ) -> Vec<String>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let canon = normalize_fhir_ref(full_ref);
        let block_raw_docref_content =
            canon.starts_with("DocumentReference/") && channel == "fhir_get";
        let entry = self.exposed.entry(canon.clone()).or_default();
        let mut newly_exposed = Vec::new();
        for f in fields {
            let fs = f.into();
            if block_raw_docref_content && fs == "content" {
                continue;
            }
            if entry.insert(fs.clone()) {
                newly_exposed.push(fs);
            }
        }
        if !newly_exposed.is_empty() {
            newly_exposed.sort();
            self.log.push(ExposureRecord {
                turn,
                channel: channel.to_string(),
                resource_ref: canon,
                fields: newly_exposed.clone(),
            });
        }
        newly_exposed
    }

    /// Expose all top-level fields of a returned resource JSON (used when full untruncated JSON enters context).
    /// NEVER credits `DocumentReference.content` from raw resource JSON (must decode note text!).
    pub fn expose_full_resource(
        &mut self,
        full_ref: &str,
        resource: &Value,
        channel: &str,
        turn: usize,
    ) {
        let canon = normalize_fhir_ref(full_ref);
        let is_docref = canon.starts_with("DocumentReference/")
            || resource.get("resourceType").and_then(Value::as_str) == Some("DocumentReference");
        if let Some(obj) = resource.as_object() {
            let fields: Vec<String> = obj
                .keys()
                .filter(|k| !(is_docref && k.as_str() == "content"))
                .cloned()
                .collect();
            self.expose_fields(&canon, fields, channel, turn);
        }
    }

    /// Record categorical FHIR search-parameter constraints (e.g., `?code=50912`, `?category=laboratory`,
    /// `?status=final`) that returned `full_ref`. These fields are NOT exposed immediately — they are
    /// credited ONLY once `full_ref` later enters model context with at least one non-meta clinical field.
    pub fn register_query_constraints(&mut self, full_ref: &str, query_path: &str) {
        let Some((_, query)) = query_path.split_once('?') else {
            return;
        };
        let canon = normalize_fhir_ref(full_ref);
        let Some(stored_obj) = self.returned.get(&canon).and_then(Value::as_object) else {
            return;
        };
        let mut matched_fields: Vec<&'static str> = Vec::new();
        for pair in query.split('&') {
            let Some((raw_k, raw_v)) = pair.split_once('=') else {
                continue;
            };
            if raw_v.trim().is_empty() {
                continue;
            }
            let (base_k, modifier) = match raw_k.split_once(':') {
                Some((k, m)) => (k, Some(m)),
                None => (raw_k, None),
            };
            if matches!(modifier, Some("missing" | "not")) {
                continue;
            }
            let mapped: &[&'static str] = match base_k {
                "code" | "combo-code" | "component-code" | "vaccine-code" => {
                    &["code", "vaccineCode", "medicationCodeableConcept"]
                }
                "category" => &["category"],
                "status" => &["status"],
                "clinical-status" => &["clinicalStatus"],
                "verification-status" => &["verificationStatus"],
                "class" => &["class"],
                "type" => &["type"],
                "intent" => &["intent"],
                "docstatus" | "docStatus" => &["docStatus"],
                _ => &[],
            };
            for &fname in mapped {
                if stored_obj.contains_key(fname) && !matched_fields.contains(&fname) {
                    matched_fields.push(fname);
                }
            }
        }
        if !matched_fields.is_empty() {
            let entry = self.query_constrained_fields.entry(canon).or_default();
            for fname in matched_fields {
                entry.insert(fname.to_string());
            }
        }
    }

    /// Attribute printed/truncated/jq-filtered text to returned records and their specific clinical fields.
    pub fn expose_text(
        &mut self,
        text: &str,
        channel: &str,
        turn: usize,
    ) -> BTreeMap<String, Vec<String>> {
        self.expose_text_with_filter(text, None, channel, turn)
    }

    /// Attribute printed/truncated/jq-filtered text to returned records and their specific clinical fields,
    /// optionally using the agent's `jq_filter` or `bash` command as a categorical filter hint.
    pub fn expose_text_with_filter(
        &mut self,
        text: &str,
        filter_hint: Option<&str>,
        channel: &str,
        turn: usize,
    ) -> BTreeMap<String, Vec<String>> {
        if text.is_empty() || (self.returned.is_empty() && self.decoded_notes.is_empty()) {
            return BTreeMap::new();
        }
        let scan = if text.len() > MAX_SCAN_BYTES {
            let mut end = MAX_SCAN_BYTES;
            while !text.is_char_boundary(end) && end > 0 {
                end -= 1;
            }
            &text[..end]
        } else {
            text
        };

        let mut discovered: BTreeMap<String, AHashSet<String>> = BTreeMap::new();

        // Pass 1: Structured JSON fragments (`{...}`) — BOTH full/partial FHIR resources (Pass 1a)
        // AND multi-line / renamed-key `jq` projected objects without `resourceType` (Pass 1b)!
        if scan.contains('{') {
            for (start, end) in balanced_json_objects(scan) {
                let frag = &scan[start..end];
                let Ok(val) = serde_json::from_str::<Value>(frag) else {
                    continue;
                };
                // Pass 1a: FHIR resource objects with `resourceType` + `id`
                if frag.contains("resourceType") {
                    let mut found_res = Vec::new();
                    collect_resource_objects(&val, &mut found_res);
                    for cand in found_res {
                        let Some(rt) = cand.get("resourceType").and_then(Value::as_str) else {
                            continue;
                        };
                        let Some(id) = cand.get("id").and_then(Value::as_str) else {
                            continue;
                        };
                        let key = format!("{rt}/{id}");
                        let Some(stored) = self.returned.get(&key) else {
                            continue;
                        };
                        let Some(stored_obj) = stored.as_object() else {
                            continue;
                        };
                        let Some(cand_obj) = cand.as_object() else {
                            continue;
                        };
                        let is_docref = rt == "DocumentReference";
                        let entry = discovered.entry(key).or_default();
                        entry.insert("resourceType".into());
                        entry.insert("id".into());
                        for (fname, cval) in cand_obj {
                            if fname == "resourceType" || fname == "id" {
                                continue;
                            }
                            if is_docref && fname == "content" {
                                // NEVER credit DocumentReference.content from JSON metadata or raw base64!
                                continue;
                            }
                            if let Some(sval) = stored_obj.get(fname) {
                                if sval == cval {
                                    entry.insert(fname.clone());
                                } else {
                                    let printed = serde_json::to_string(cval).unwrap_or_default();
                                    if field_clinical_leaf_present(fname, sval, &printed) {
                                        entry.insert(fname.clone());
                                    }
                                }
                            }
                        }
                    }
                }

                // Pass 1b: Projected JSON objects (e.g., multi-line `jq` `{id: "obs-1", code: "K", val: 4.3}`)
                // without `resourceType` (or with renamed keys), excluding Bundle/container objects.
                if let Some(cand_obj) = val.as_object() {
                    let is_bundle_or_fhir = cand_obj
                        .get("resourceType")
                        .and_then(Value::as_str)
                        .is_some()
                        || cand_obj.contains_key("entry");
                    if !is_bundle_or_fhir {
                        if let Some(key) = self.identify_projected_object_ref(cand_obj) {
                            if let Some(stored) = self.returned.get(&key) {
                                if let Some(stored_obj) = stored.as_object() {
                                    let is_docref = key.starts_with("DocumentReference/");
                                    let entry = discovered.entry(key).or_default();
                                    entry.insert("resourceType".into());
                                    entry.insert("id".into());
                                    for (fname, sval) in stored_obj {
                                        if fname == "resourceType"
                                            || fname == "id"
                                            || (is_docref && fname == "content")
                                            || entry.contains(fname)
                                        {
                                            continue;
                                        }
                                        if field_clinical_leaf_present(fname, sval, frag) {
                                            entry.insert(fname.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pass 2: Line-level + truncated-JSON + multi-line plain-text attribution!
        let mut ref_keys: Vec<String> = self.returned.keys().cloned().collect();
        ref_keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let mut bare_ids: Vec<(String, String)> = Vec::new();
        for (bare, refs) in &self.bare_id_to_refs {
            // Avoid matching ambiguous 1-char bare IDs unless typed as `Type/id`
            if bare.len() >= 2 && refs.len() == 1 {
                bare_ids.push((bare.clone(), refs[0].clone()));
            }
        }
        bare_ids.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let lines: Vec<&str> = scan.lines().collect();
        let mut line_primary_hits: Vec<Vec<(usize, usize, String)>> = Vec::with_capacity(lines.len());

        for line in &lines {
            if line.trim().is_empty() {
                line_primary_hits.push(Vec::new());
                continue;
            }
            let mut hits: Vec<(usize, usize, String)> = Vec::new();
            let mut skipped_spans: Vec<(usize, usize)> = Vec::new();
            for key in &ref_keys {
                let mut search_from = 0;
                while let Some(pos) = line[search_from..].find(key.as_str()) {
                    let abs = search_from + pos;
                    let end = abs + key.len();
                    if is_token_boundary(line, abs, end) {
                        if is_json_reference_subfield(line, abs) {
                            skipped_spans.push((abs, end));
                        } else {
                            hits.push((abs, end, key.clone()));
                        }
                    }
                    search_from = end;
                }
            }
            for (bare, key) in &bare_ids {
                if bare.len() < 4 && hits.iter().any(|(_, _, k)| k == key) {
                    continue;
                }
                let mut search_from = 0;
                while let Some(pos) = line[search_from..].find(bare.as_str()) {
                    let abs = search_from + pos;
                    let end = abs + bare.len();
                    let overlaps = hits
                        .iter()
                        .any(|(hpos, hend, _)| abs < *hend && end > *hpos)
                        || skipped_spans
                            .iter()
                            .any(|(spos, send)| abs < *send && end > *spos);
                    if !overlaps
                        && is_token_boundary(line, abs, end)
                        && !is_json_reference_subfield(line, abs)
                    {
                        hits.push((abs, end, key.clone()));
                    }
                    search_from = end;
                }
            }
            hits.sort_by_key(|(pos, _, _)| *pos);
            hits.dedup_by(|a, b| a.0 == b.0 && a.2 == b.2);
            line_primary_hits.push(hits);
        }

        for (li, line) in lines.iter().enumerate() {
            let hits = &line_primary_hits[li];
            if hits.is_empty() {
                continue;
            }

            // Compute per-hit segment spans. For truncated single-line BTreeMap JSON where fields
            // like `"code"` appear BEFORE `"id":"o1"`, back up `seg_start` to the opening `{` of
            // the object containing `"id":` without crossing the previous hit!
            let mut seg_starts: Vec<usize> = Vec::with_capacity(hits.len());
            for i in 0..hits.len() {
                let pos = hits[i].0;
                let min_bound = if i == 0 { 0 } else { hits[i - 1].1 };
                let s = if i == 0 {
                    0
                } else if is_json_id_field(line, pos) {
                    find_enclosing_json_object_start(line, pos, min_bound).unwrap_or(pos)
                } else {
                    pos
                };
                seg_starts.push(s);
            }

            for i in 0..hits.len() {
                let key = &hits[i].2;
                let seg_start = seg_starts[i];
                let seg_end = if i + 1 < hits.len() {
                    seg_starts[i + 1].max(hits[i].1)
                } else {
                    line.len()
                };
                let segment = &line[seg_start..seg_end];
                self.attribute_segment_to_ref(key, segment, &mut discovered);
            }

            // Multi-line plain-text / truncated-object block continuation:
            // If this line had exactly 1 primary hit and subsequent non-empty lines have NO
            // primary hits (e.g., indented summary lines or truncated pretty-printed jq),
            // scan the continuation block up to the next blank line or next primary hit!
            if hits.len() == 1 {
                let key = &hits[0].2;
                let mut block = String::new();
                let mut j = li + 1;
                let max_follow = (li + 12).min(lines.len());
                while j < max_follow {
                    let nxt = lines[j];
                    if nxt.trim().is_empty() || !line_primary_hits[j].is_empty() {
                        break;
                    }
                    block.push_str(nxt);
                    block.push('\n');
                    if nxt.trim() == "}" || nxt.trim() == "}," {
                        break;
                    }
                    j += 1;
                }
                if !block.is_empty() {
                    self.attribute_segment_to_ref(key, &block, &mut discovered);
                }
            }
        }

        // Pass 2b: ID-targeted `jq_filter` / `bash` projection parity!
        // When the agent explicitly selects a specific returned resource by ID in `filter_hint`
        // (e.g., `select(.resource.id=="dr-diag-...") | .resource.conclusion` or `| .resource | {code, issued}`)
        // and stdout omits the ID itself, credit ONLY those non-meta clinical fields of the targeted
        // resource whose actual clinical leaf values genuinely appear in stdout (`scan`)!
        if let Some(hint) = filter_hint.map(str::trim).filter(|s| !s.is_empty()) {
            let mut targeted_refs: Vec<String> = Vec::new();
            for key in &ref_keys {
                if let Some(pos) = hint.find(key.as_str()) {
                    if is_token_boundary(hint, pos, pos + key.len())
                        && !targeted_refs.contains(key)
                    {
                        targeted_refs.push(key.clone());
                    }
                }
            }
            for (bare, key) in &bare_ids {
                if bare.len() < 4 || targeted_refs.contains(key) {
                    continue;
                }
                if let Some(pos) = hint.find(bare.as_str()) {
                    if is_token_boundary(hint, pos, pos + bare.len()) {
                        targeted_refs.push(key.clone());
                    }
                }
            }
            if !targeted_refs.is_empty() && targeted_refs.len() <= 4 {
                for key in &targeted_refs {
                    let Some(stored_obj) = self.returned.get(key).and_then(Value::as_object) else {
                        continue;
                    };
                    let is_docref = key.starts_with("DocumentReference/");
                    let mut matched_clinical: Vec<String> = Vec::new();
                    for (fname, sval) in stored_obj {
                        if fname == "resourceType"
                            || fname == "id"
                            || (is_docref && fname == "content")
                        {
                            continue;
                        }
                        if field_clinical_leaf_present(fname, sval, scan) {
                            matched_clinical.push(fname.clone());
                        }
                    }
                    if !matched_clinical.is_empty() {
                        let entry = discovered.entry(key.clone()).or_default();
                        entry.insert("resourceType".into());
                        entry.insert("id".into());
                        for f in matched_clinical {
                            entry.insert(f);
                        }
                    }
                }
            }
        }

        // Pass 3: Decoded clinical note exposure parity (`fhir decode-note`, `base64 -d`, `grep`!).
        // Credits `(doc_ref, content)` (or `(Binary/<id>, data)`) ONLY when distinctive non-boilerplate
        // decoded text actually appears in stdout (including JSON-escaped raw `fhir decode-note` output!).
        if !self.decoded_notes.is_empty() {
            let unescaped_opt = unescape_json_note_output(scan);
            let shared_lines = self.compute_cross_note_shared_lines();
            let doc_group_count = self.distinct_note_group_count();

            for (doc_ref, slices) in &self.decoded_notes {
                let matched = slices.iter().any(|slice| {
                    decoded_note_visible_in(
                        slice,
                        scan,
                        unescaped_opt.as_deref(),
                        &shared_lines,
                        doc_group_count,
                        doc_ref,
                    )
                });
                if matched {
                    let entry = discovered.entry(doc_ref.clone()).or_default();
                    entry.insert("resourceType".into());
                    entry.insert("id".into());
                    if doc_ref.starts_with("Binary/") {
                        entry.insert("data".into());
                    } else {
                        entry.insert("content".into());
                    }
                }
            }
        }

        // Pass 4: Categorical query-parameter & filter-predicate parity!
        // When a returned record enters context with at least one non-meta clinical field (e.g.
        // `valueQuantity`, `effectiveDateTime`, `period`, `status`), credit categorical discriminator
        // fields (`code`, `category`, `status`, ...) that were explicitly filtered by either:
        //   (a) the FHIR search URL (`?code=50912`, `?category=laboratory`), OR
        //   (b) the `jq_filter` / `bash` filter predicate (`select(.code.text == "BNP")`, `test("creatinine";"i")`).
        // Quantitative, temporal, narrative, and clinical-note `content` fields are NEVER credited here!
        let filter_trimmed = filter_hint.map(str::trim).filter(|s| !s.is_empty());
        let filter_lower = filter_trimmed.map(|s| s.to_ascii_lowercase());
        for (key, fields) in &mut discovered {
            let has_clinical_field = fields
                .iter()
                .any(|f| f != "resourceType" && f != "id");
            if !has_clinical_field {
                continue;
            }
            if let Some(qfields) = self.query_constrained_fields.get(key) {
                for qf in qfields {
                    fields.insert(qf.clone());
                }
            }
            if let (Some(hint), Some(hint_low)) = (filter_trimmed, filter_lower.as_deref()) {
                if let Some(stored_obj) = self.returned.get(key).and_then(Value::as_object) {
                    for &fname in CATEGORICAL_FILTER_FIELDS {
                        if fields.contains(fname) {
                            continue;
                        }
                        if let Some(sval) = stored_obj.get(fname) {
                            if categorical_leaf_in_filter(fname, sval, hint, hint_low) {
                                fields.insert(fname.to_string());
                            }
                        }
                    }
                }
            }
        }

        let mut delta = BTreeMap::new();
        for (key, fields) in discovered {
            let added = self.expose_fields(&key, fields, channel, turn);
            if !added.is_empty() {
                delta.insert(key, added);
            }
        }
        delta
    }

    fn attribute_segment_to_ref(
        &self,
        key: &str,
        segment: &str,
        discovered: &mut BTreeMap<String, AHashSet<String>>,
    ) {
        let Some(stored) = self.returned.get(key) else {
            return;
        };
        let Some(obj) = stored.as_object() else {
            return;
        };
        let is_docref = key.starts_with("DocumentReference/");
        let entry = discovered.entry(key.to_string()).or_default();
        entry.insert("resourceType".into());
        entry.insert("id".into());
        for (fname, sval) in obj {
            if fname == "resourceType"
                || fname == "id"
                || (is_docref && fname == "content")
                || entry.contains(fname)
            {
                continue;
            }
            if field_clinical_leaf_present(fname, sval, segment) {
                entry.insert(fname.clone());
            }
        }
    }

    /// Identify the primary returned FHIR resource represented by a projected `jq` JSON object
    /// (e.g., `{"id": "obs-1", "code": "Potassium", "val": 4.3}`).
    fn identify_projected_object_ref(
        &self,
        obj: &serde_json::Map<String, Value>,
    ) -> Option<String> {
        // Priority 1: explicit primary identifier keys
        for k in ["id", "ref", "reference", "resource", "fullUrl", "resource_ref", "resourceRef"] {
            if let Some(s) = obj.get(k).and_then(Value::as_str) {
                if let Some(matched) = self.resolve_candidate_ref_str(s) {
                    return Some(matched);
                }
            }
        }
        // Priority 2: any non-pointer scalar string matching a full `Type/id` ref in `self.returned`
        for (k, v) in obj {
            if matches!(
                k.as_str(),
                "subject" | "patient" | "encounter" | "author" | "performer" | "requester"
            ) {
                continue;
            }
            if let Some(s) = v.as_str() {
                let norm = normalize_fhir_ref(s);
                if self.returned.contains_key(&norm) {
                    return Some(norm);
                }
            }
        }
        // Priority 3: fallback to `patient`/`subject` ONLY if no other resource key matched
        for k in ["patient", "subject", "encounter"] {
            if let Some(s) = obj.get(k).and_then(Value::as_str) {
                if let Some(matched) = self.resolve_candidate_ref_str(s) {
                    return Some(matched);
                }
            }
        }
        None
    }

    fn resolve_candidate_ref_str(&self, raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let norm = normalize_fhir_ref(trimmed);
        if self.returned.contains_key(&norm) {
            return Some(norm);
        }
        if trimmed.len() >= 2 {
            if let Some(refs) = self.bare_id_to_refs.get(trimmed) {
                if refs.len() == 1 {
                    return Some(refs[0].clone());
                }
            }
        }
        None
    }

    /// Map a decoded_notes key (`DocumentReference/d1` or `Binary/d1-b0`) to its logical note group
    /// so a `DocumentReference` and its linked `Binary` are treated as ONE note rather than duplicates.
    fn note_group_key(&self, key: &str) -> String {
        if key.starts_with("Binary/") {
            if let Some(parents) = self.binary_to_doc_refs.get(key) {
                if let Some(first) = parents.first() {
                    return first.clone();
                }
            }
            if let Some(inferred) = infer_virtual_binary_parent(key) {
                return inferred;
            }
        }
        key.to_string()
    }

    fn distinct_note_group_count(&self) -> usize {
        let mut groups: AHashSet<String> = AHashSet::new();
        for k in self.decoded_notes.keys() {
            groups.insert(self.note_group_key(k));
        }
        groups.len()
    }

    fn compute_cross_note_shared_lines(&self) -> AHashSet<String> {
        let mut line_to_groups: AHashMap<String, AHashSet<String>> = AHashMap::new();
        for (doc_ref, slices) in &self.decoded_notes {
            let group = self.note_group_key(doc_ref);
            for slice in slices {
                for line in slice.lines() {
                    let lt = line.trim();
                    if lt.len() >= 12 {
                        line_to_groups
                            .entry(lt.to_string())
                            .or_default()
                            .insert(group.clone());
                    }
                }
            }
        }
        line_to_groups
            .into_iter()
            .filter_map(|(line, groups)| if groups.len() > 1 { Some(line) } else { None })
            .collect()
    }

    pub fn is_seen(&self, full_ref: &str) -> bool {
        let canon = normalize_fhir_ref(full_ref);
        self.exposed.contains_key(&canon)
    }

    pub fn exposed_fields(&self, full_ref: &str) -> Option<&AHashSet<String>> {
        let canon = normalize_fhir_ref(full_ref);
        self.exposed.get(&canon)
    }

    pub fn has_required_fields(&self, full_ref: &str, required_fields: &[String]) -> bool {
        let canon = normalize_fhir_ref(full_ref);
        let Some(exp) = self.exposed.get(&canon) else {
            return false;
        };
        required_fields.iter().all(|f| exp.contains(f))
    }

    pub fn seen_refs(&self) -> AHashSet<String> {
        self.exposed.keys().cloned().collect()
    }

    pub fn returned_refs(&self) -> AHashSet<String> {
        self.returned.keys().cloned().collect()
    }
}

fn is_subsetted_resource(v: &Value) -> bool {
    v.get("meta")
        .and_then(|m| m.get("tag"))
        .and_then(Value::as_array)
        .is_some_and(|tags| {
            tags.iter()
                .any(|t| t.get("code").and_then(Value::as_str) == Some("SUBSETTED"))
        })
}

fn merge_returned_resource(existing: &Value, incoming: &Value) -> Value {
    let (Some(old_obj), Some(new_obj)) = (existing.as_object(), incoming.as_object()) else {
        return incoming.clone();
    };
    let old_sub = is_subsetted_resource(existing);
    let new_sub = is_subsetted_resource(incoming);
    let mut merged = old_obj.clone();
    if new_sub && !old_sub {
        // Incoming is a `_elements`/`_summary` subset while existing is full: only add missing keys.
        for (k, v) in new_obj {
            merged.entry(k.clone()).or_insert_with(|| v.clone());
        }
    } else if !new_sub && old_sub {
        // Incoming is full while existing was a subset: overwrite with full keys, preserving any extras.
        for (k, v) in new_obj {
            merged.insert(k.clone(), v.clone());
        }
    } else if new_obj.len() < old_obj.len() {
        // Incoming has fewer top-level keys than existing: preserve existing richer fields.
        for (k, v) in new_obj {
            merged.entry(k.clone()).or_insert_with(|| v.clone());
        }
    } else {
        for (k, v) in new_obj {
            merged.insert(k.clone(), v.clone());
        }
    }
    Value::Object(merged)
}

fn decode_b64_note(b64: &str) -> Option<String> {
    use base64::Engine;
    let compact: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return None;
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(compact.as_bytes())
        .ok()?;
    let text = String::from_utf8_lossy(&bytes).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Infer `DocumentReference/<doc_id>` from virtual binary naming `Binary/<doc_id>-b<N>`.
fn infer_virtual_binary_parent(bin_ref: &str) -> Option<String> {
    let id = bin_ref.strip_prefix("Binary/")?;
    let (doc_id, suffix) = id.rsplit_once("-b")?;
    if !doc_id.is_empty()
        && !suffix.is_empty()
        && suffix.bytes().all(|b| b.is_ascii_digit())
    {
        Some(format!("DocumentReference/{doc_id}"))
    } else {
        None
    }
}

/// True iff `segment` contains a genuine primary clinical leaf of `field_val`.
/// - `DocumentReference.content`: NEVER credited here (only Pass 3 decoded plaintext).
/// - `valueQuantity` / `valueRange` / `valueRatio`: requires the numeric `value` leaf (NOT just unit like `"g/dL"`!).
/// - `component`: requires an actual component `value*` leaf (NOT just `"mmHg"` or component code alone!).
/// - `dosageInstruction` / `dosage`: requires `text`/`patientInstruction`/numeric dose/`timing.code` (NOT just `"oral"`!).
fn field_clinical_leaf_present(fname: &str, field_val: &Value, segment: &str) -> bool {
    if fname == "content" {
        // DocumentReference.content metadata (`contentType`, `url`, raw base64) must NEVER credit `content`!
        if field_val.as_array().is_some_and(|arr| {
            arr.iter()
                .any(|item| item.get("attachment").is_some())
        }) {
            return false;
        }
    }

    let mut leaves = Vec::new();
    match fname {
        "valueQuantity" => {
            collect_quantity_value_leaves(field_val, &mut leaves);
        }
        "valueRange" => {
            if let Some(obj) = field_val.as_object() {
                if let Some(lo) = obj.get("low") {
                    collect_quantity_value_leaves(lo, &mut leaves);
                }
                if let Some(hi) = obj.get("high") {
                    collect_quantity_value_leaves(hi, &mut leaves);
                }
            }
        }
        "valueRatio" => {
            if let Some(obj) = field_val.as_object() {
                if let Some(n) = obj.get("numerator") {
                    collect_quantity_value_leaves(n, &mut leaves);
                }
                if let Some(d) = obj.get("denominator") {
                    collect_quantity_value_leaves(d, &mut leaves);
                }
            }
        }
        "component" => {
            collect_component_value_leaves(field_val, &mut leaves);
        }
        "dosageInstruction" | "dosage" => {
            collect_dosage_primary_leaves(field_val, &mut leaves);
        }
        _ => {
            collect_clinical_leaves(field_val, &mut leaves);
        }
    }
    leaves.iter().any(|leaf| contains_leaf(segment, leaf))
}

/// True iff `filter_hint` (`jq_filter` or `bash` command) explicitly filters on a clinical leaf
/// of a categorical field (`code`, `category`, `status`, etc.) for this resource.
fn categorical_leaf_in_filter(
    fname: &str,
    field_val: &Value,
    filter_hint: &str,
    filter_lower: &str,
) -> bool {
    if field_clinical_leaf_present(fname, field_val, filter_hint) {
        return true;
    }
    let mut leaves = Vec::new();
    collect_clinical_leaves(field_val, &mut leaves);
    if leaves.is_empty() {
        return false;
    }
    let leaves_lower: Vec<String> = leaves
        .iter()
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|l| l.len() >= 3)
        .collect();
    // 1. Direct case-insensitive leaf match (e.g. `test("creatinine";"i")`, `code=50912`, `== "bnp"`)
    for leaf in &leaves_lower {
        if contains_leaf(filter_lower, leaf) {
            return true;
        }
    }
    // 2. Quoted regex/substring stems in `jq`/`python`/`grep` filters (e.g. `contains("reatin")`,
    //    `test("etoprolol")`) of length >= 5 that are substrings of a categorical leaf, excluding
    //    generic JSON/FHIR structural keys.
    for q in extract_quoted_literals(filter_lower) {
        if q.len() < 5 {
            continue;
        }
        if matches!(
            q.as_str(),
            "entry" | "resource" | "coding" | "display" | "system" | "value" | "status"
                | "final" | "active" | "patient" | "subject" | "encounter" | "observation"
                | "period" | "start" | "reference" | "total" | "search" | "bundle"
                | "laboratory" | "vital-signs" | "string" | "number" | "object" | "array"
        ) {
            continue;
        }
        if !q
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_' | '/'))
        {
            continue;
        }
        if leaves_lower.iter().any(|leaf| leaf.contains(q.as_str())) {
            return true;
        }
    }
    false
}

fn extract_quoted_literals(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    // Scan `"` and `'` independently so inner `"reatin"` inside outer bash `'...'` is always captured!
    for quote in [b'"', b'\''] {
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == quote {
                i += 1;
                let start = i;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == quote {
                        if i > start {
                            if let Ok(lit) = std::str::from_utf8(&bytes[start..i]) {
                                let t = lit.trim();
                                if !t.is_empty() {
                                    out.push(t.to_string());
                                }
                            }
                        }
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
    }
    out
}

fn collect_quantity_value_leaves(val: &Value, out: &mut Vec<String>) {
    if let Some(obj) = val.as_object() {
        if let Some(v) = obj.get("value") {
            collect_clinical_leaves(v, out);
        }
    } else {
        collect_clinical_leaves(val, out);
    }
}

fn collect_component_value_leaves(val: &Value, out: &mut Vec<String>) {
    let Some(arr) = val.as_array() else {
        return;
    };
    for comp in arr {
        let Some(obj) = comp.as_object() else {
            continue;
        };
        if let Some(vq) = obj.get("valueQuantity") {
            collect_quantity_value_leaves(vq, out);
        }
        if let Some(vr) = obj.get("valueRange").and_then(Value::as_object) {
            if let Some(lo) = vr.get("low") {
                collect_quantity_value_leaves(lo, out);
            }
            if let Some(hi) = vr.get("high") {
                collect_quantity_value_leaves(hi, out);
            }
        }
        if let Some(vr) = obj.get("valueRatio").and_then(Value::as_object) {
            if let Some(n) = vr.get("numerator") {
                collect_quantity_value_leaves(n, out);
            }
            if let Some(d) = vr.get("denominator") {
                collect_quantity_value_leaves(d, out);
            }
        }
        for vkey in [
            "valueString",
            "valueCodeableConcept",
            "valueBoolean",
            "valueInteger",
            "valueDateTime",
            "valueTime",
            "valuePeriod",
            "dataAbsentReason",
        ] {
            if let Some(v) = obj.get(vkey) {
                collect_clinical_leaves(v, out);
            }
        }
    }
}

fn collect_dosage_primary_leaves(val: &Value, out: &mut Vec<String>) {
    let items: Vec<&Value> = match val {
        Value::Array(arr) => arr.iter().collect(),
        Value::Object(_) => vec![val],
        _ => return,
    };
    let mut found_primary = false;
    for item in &items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        for tkey in ["text", "patientInstruction"] {
            if let Some(s) = obj.get(tkey).and_then(Value::as_str) {
                let t = s.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                    found_primary = true;
                }
            }
        }
        // FHIR R4 `MedicationAdministration.dosage`: direct `dose`, `rateQuantity`, and `rateRatio`!
        for qkey in ["dose", "rateQuantity"] {
            if let Some(q) = obj.get(qkey) {
                let before = out.len();
                collect_quantity_value_leaves(q, out);
                if out.len() > before {
                    found_primary = true;
                }
            }
        }
        if let Some(rr) = obj.get("rateRatio").and_then(Value::as_object) {
            for k in ["numerator", "denominator"] {
                if let Some(q) = rr.get(k) {
                    let before = out.len();
                    collect_quantity_value_leaves(q, out);
                    if out.len() > before {
                        found_primary = true;
                    }
                }
            }
        }
        if let Some(dar) = obj.get("doseAndRate").and_then(Value::as_array) {
            for entry in dar {
                if let Some(eobj) = entry.as_object() {
                    if let Some(dq) = eobj.get("doseQuantity") {
                        let before = out.len();
                        collect_quantity_value_leaves(dq, out);
                        if out.len() > before {
                            found_primary = true;
                        }
                    }
                    if let Some(dr) = eobj.get("doseRange").and_then(Value::as_object) {
                        for k in ["low", "high"] {
                            if let Some(q) = dr.get(k) {
                                let before = out.len();
                                collect_quantity_value_leaves(q, out);
                                if out.len() > before {
                                    found_primary = true;
                                }
                            }
                        }
                    }
                    if let Some(rq) = eobj.get("rateQuantity") {
                        let before = out.len();
                        collect_quantity_value_leaves(rq, out);
                        if out.len() > before {
                            found_primary = true;
                        }
                    }
                }
            }
        }
        if let Some(tcode) = obj.get("timing").and_then(|t| t.get("code")) {
            let before = out.len();
            collect_clinical_leaves(tcode, out);
            if out.len() > before {
                found_primary = true;
            }
        }
    }
    if !found_primary {
        // Only fall back to non-route timing fields if no text/dose/timing.code exists.
        for item in &items {
            if let Some(obj) = item.as_object() {
                for (k, v) in obj {
                    if matches!(k.as_str(), "route" | "method" | "site" | "sequence" | "system") {
                        continue;
                    }
                    collect_clinical_leaves(v, out);
                }
            }
        }
    }
}

fn unescape_json_note_output(output: &str) -> Option<String> {
    if !output.contains("\\n")
        && !output.contains("\\r")
        && !output.contains("\\t")
        && !output.contains("\\\"")
    {
        return None;
    }
    let mut out = String::with_capacity(output.len());
    let mut chars = output.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

fn is_boilerplate_note_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return true;
    }
    let alnum_count = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
    if alnum_count < 3 {
        return true;
    }
    let cleaned = trimmed
        .trim_matches(|c: char| matches!(c, ':' | '-' | '=' | '*' | '#' | '_' | ' ' | '\t'))
        .to_ascii_lowercase();
    const BOILERPLATE_HEADERS: &[&str] = &[
        "discharge summary",
        "admission note",
        "admission h&p",
        "history and physical",
        "history and physical note",
        "progress note",
        "consult note",
        "consultation note",
        "outpatient note",
        "clinic note",
        "ed note",
        "emergency department note",
        "past medical history",
        "past medical history & problem summary",
        "past medical history and problem summary",
        "past surgical history",
        "history of present illness",
        "chief complaint",
        "review of systems",
        "physical exam",
        "physical examination",
        "vital signs",
        "vitals",
        "allergies",
        "medications",
        "home medications",
        "admission medications",
        "discharge medications",
        "medication reconciliation",
        "hospital course",
        "brief hospital course",
        "assessment",
        "assessment and plan",
        "assessment & plan",
        "plan",
        "impression",
        "impression and plan",
        "laboratory data",
        "labs",
        "pertinent labs",
        "pertinent results",
        "imaging",
        "imaging / studies",
        "diagnostics",
        "procedures",
        "social history",
        "family history",
        "discharge diagnosis",
        "discharge diagnoses",
        "discharge condition",
        "discharge disposition",
        "discharge instructions",
        "follow-up",
        "follow up",
        "follow-up plan",
        "followup instructions",
        "follow-up instructions",
        "code status",
        "goals of care",
        "addendum",
        "signed electronically",
        "electronically signed",
    ];
    if BOILERPLATE_HEADERS.contains(&cleaned.as_str()) {
        return true;
    }
    // Short ALL-CAPS section headers without digits (e.g. "CLINICAL SUMMARY", "ACTIVE PROBLEMS")
    let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
    let has_lower = trimmed.chars().any(|c| c.is_ascii_lowercase());
    let word_count = trimmed.split_whitespace().count();
    if !has_digit && !has_lower && word_count <= 5 {
        return true;
    }
    false
}

fn decoded_note_visible_in(
    slice: &str,
    output: &str,
    unescaped_output: Option<&str>,
    shared_lines: &AHashSet<String>,
    doc_group_count: usize,
    doc_ref: &str,
) -> bool {
    let trimmed = slice.trim();
    if trimmed.is_empty() || output.is_empty() {
        return false;
    }
    let hay_contains = |needle: &str| -> bool {
        output.contains(needle) || unescaped_output.is_some_and(|u| u.contains(needle))
    };

    // Collect non-boilerplate lines of this note
    let non_boilerplate_lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|lt| !is_boilerplate_note_line(lt))
        .collect();

    // If the entire note is non-boilerplate and present verbatim (and either unique across notes
    // or explicitly accompanied by this doc_ref/id):
    if !non_boilerplate_lines.is_empty() && hay_contains(trimmed) {
        let any_unique = non_boilerplate_lines
            .iter()
            .any(|lt| lt.len() >= 12 && !shared_lines.contains(*lt));
        if doc_group_count <= 1 || any_unique || hay_contains(doc_ref) {
            return true;
        }
    }

    // Check distinctive non-boilerplate lines (>= 12 chars, not shared across distinct notes)
    let mut had_unique_candidate = false;
    for lt in &non_boilerplate_lines {
        if lt.len() >= 12 {
            if !shared_lines.contains(*lt) {
                had_unique_candidate = true;
                if hay_contains(lt) {
                    return true;
                }
            }
        }
    }

    // Handle single-line or mid-line truncated notes (`head -c`, `cut`, `awk`):
    // check first non-boilerplate distinctive line's prefix (>= 24 chars, or >= 16 chars if short note)
    for lt in &non_boilerplate_lines {
        if doc_group_count > 1 && shared_lines.contains(*lt) {
            continue;
        }
        let prefix: String = lt.chars().take(32).collect();
        let min_len = if lt.chars().count() < 24 { 16 } else { 24 };
        if prefix.chars().count() >= min_len && hay_contains(&prefix) {
            return true;
        }
    }

    // Fallback when two notes are 100% identical copies with zero unique lines:
    // require BOTH the doc_ref (or bare ID) AND a non-boilerplate line!
    if !had_unique_candidate && !non_boilerplate_lines.is_empty() {
        let ref_present = hay_contains(doc_ref)
            || doc_ref
                .split_once('/')
                .is_some_and(|(_, id)| id.len() >= 4 && hay_contains(id));
        if ref_present && non_boilerplate_lines.iter().any(|lt| lt.len() >= 12 && hay_contains(lt)) {
            return true;
        }
    }

    false
}

fn is_boilerplate_uri(s: &str) -> bool {
    let l = s.to_ascii_lowercase();
    l.starts_with("http://")
        || l.starts_with("https://")
        || l.starts_with("urn:oid:")
        || l.starts_with("urn:uuid:")
}

fn collect_clinical_leaves(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::Null => {}
        Value::Bool(b) => {
            if *b {
                out.push("true".into());
                out.push("True".into());
            } else {
                out.push("false".into());
                out.push("False".into());
            }
        }
        Value::Number(n) => {
            let s = n.to_string();
            out.push(s.clone());
            if let Some(f) = n.as_f64() {
                if f.fract() == 0.0 && f.abs() < 1e15 {
                    out.push(format!("{}", f as i64));
                }
            }
        }
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() || is_boilerplate_uri(t) {
                return;
            }
            out.push(t.to_string());
            // Date prefix of ISO timestamp (`2180-06-26T08:00:00-04:00` -> `2180-06-26`)
            if t.len() >= 11
                && t.as_bytes()[4] == b'-'
                && t.as_bytes()[7] == b'-'
                && t.as_bytes()[10] == b'T'
            {
                out.push(t[..10].to_string());
            }
            // Bare ID of a FHIR reference (`Encounter/abc` -> `abc` when >= 4 chars)
            if let Some((rt, id)) = t.split_once('/') {
                if !rt.is_empty()
                    && rt.as_bytes()[0].is_ascii_uppercase()
                    && id.len() >= 4
                    && !id.contains('/')
                {
                    out.push(id.to_string());
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_clinical_leaves(item, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                // Skip `system` URIs entirely so `"http://loinc.org"` never exposes `code` or `valueQuantity`!
                if k == "system" || k == "profile" {
                    continue;
                }
                collect_clinical_leaves(v, out);
            }
        }
    }
}

fn is_numeric_leaf(s: &str) -> bool {
    let rest = s.strip_prefix('-').unwrap_or(s);
    if rest.is_empty() {
        return false;
    }
    let mut saw_digit = false;
    let mut saw_dot = false;
    for b in rest.bytes() {
        if b.is_ascii_digit() {
            saw_digit = true;
        } else if b == b'.' && !saw_dot {
            saw_dot = true;
        } else {
            return false;
        }
    }
    saw_digit
}

fn contains_leaf(text: &str, leaf: &str) -> bool {
    if leaf.is_empty() {
        return false;
    }
    // Numeric leaves ALWAYS require strict token boundaries (including rejecting adjacent `-`
    // in IDs like `obs-2` and ISO dates like `2180-06-26`!), even when >= 4 chars (e.g. `2180`)!
    if is_numeric_leaf(leaf) || leaf.len() < 4 {
        let mut from = 0;
        while let Some(pos) = text[from..].find(leaf) {
            let abs = from + pos;
            let end = abs + leaf.len();
            if is_token_boundary(text, abs, end) {
                return true;
            }
            from = abs + 1;
            while from < text.len() && !text.is_char_boundary(from) {
                from += 1;
            }
        }
        return false;
    }
    text.contains(leaf)
}

fn is_token_boundary(text: &str, start: usize, end: usize) -> bool {
    let before_ok = start == 0 || !is_ident_byte(text.as_bytes()[start - 1]);
    let after_ok = end >= text.len() || !is_ident_byte(text.as_bytes()[end]);
    before_ok && after_ok
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-'
}

/// True iff the hit at `hit_start` is the value of a JSON reference sub-field
/// (e.g. `"subject":{"reference":"Patient/p1"}` or `"attachment":{"url":"Binary/doc1-b0"}`),
/// so it must NOT split the enclosing resource's segment!
fn is_json_reference_subfield(line: &str, hit_start: usize) -> bool {
    let mut before = line[..hit_start].trim_end();
    // If `hit_start` points to the bare ID inside `"reference":"Patient/p1"`, step back over `Patient/`.
    if let Some(before_slash) = before.strip_suffix('/') {
        let rt_start = before_slash
            .rfind(|c: char| !c.is_ascii_alphanumeric())
            .map(|i| i + 1)
            .unwrap_or(0);
        let rt = &before_slash[rt_start..];
        if !rt.is_empty() && rt.as_bytes()[0].is_ascii_uppercase() {
            before = before_slash[..rt_start].trim_end();
        }
    }
    let Some(before_quote) = before.strip_suffix('"') else {
        return false;
    };
    let before_colon = before_quote.trim_end();
    let Some(before_key) = before_colon.strip_suffix(':') else {
        return false;
    };
    let before_key = before_key.trim_end();
    let Some(key_end) = before_key.strip_suffix('"') else {
        return false;
    };
    let Some(key_start) = key_end.rfind('"') else {
        return false;
    };
    let key_name = &key_end[key_start + 1..];
    matches!(
        key_name,
        "reference"
            | "url"
            | "subject"
            | "patient"
            | "encounter"
            | "author"
            | "performer"
            | "requester"
            | "medicationReference"
            | "basedOn"
            | "specimen"
            | "partOf"
            | "target"
            | "focus"
            | "context"
    )
}

fn is_json_id_field(line: &str, hit_start: usize) -> bool {
    let before = line[..hit_start].trim_end();
    let Some(before_quote) = before.strip_suffix('"') else {
        return false;
    };
    let before_colon = before_quote.trim_end();
    let Some(before_key) = before_colon.strip_suffix(':') else {
        return false;
    };
    before_key.trim_end().ends_with("\"id\"")
}

/// Scan backwards from `hit_start` (not crossing `min_bound`) to find the unmatched `{`
/// that opened the JSON object containing `"id": ...`.
fn find_enclosing_json_object_start(
    line: &str,
    hit_start: usize,
    min_bound: usize,
) -> Option<usize> {
    if min_bound >= hit_start {
        return None;
    }
    let slice = &line[min_bound..hit_start];
    let bytes = slice.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        let b = bytes[i];
        if b == b'"' {
            // Check preceding backslashes to distinguish escaped quote `\"`
            let mut bs = 0usize;
            let mut j = i;
            while j > 0 && bytes[j - 1] == b'\\' {
                bs += 1;
                j -= 1;
            }
            if bs % 2 == 0 {
                in_str = !in_str;
            }
            continue;
        }
        if in_str {
            continue;
        }
        match b {
            b'}' => depth += 1,
            b'{' => {
                if depth == 0 {
                    return Some(min_bound + i);
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    None
}

fn balanced_json_objects(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut in_str = false;
    let mut escape = false;
    for (i, ch) in text.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => stack.push(i),
            '}' => {
                if let Some(start) = stack.pop() {
                    spans.push((start, i + 1));
                }
            }
            _ => {}
        }
    }
    spans
}

fn collect_resource_objects<'a>(val: &'a Value, out: &mut Vec<&'a Value>) {
    match val {
        Value::Object(map) => {
            if map.get("resourceType").and_then(Value::as_str).is_some()
                && map.get("id").and_then(Value::as_str).is_some()
            {
                out.push(val);
            }
            for v in map.values() {
                collect_resource_objects(v, out);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_resource_objects(item, out);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use serde_json::json;

    #[test]
    fn fixes_b17_uri_boilerplate_multi_record_lines_and_short_ids() {
        let mut ledger = ExposureLedger::new();
        ledger.register_returned(
            1,
            "Observation/o1",
            json!({
                "resourceType": "Observation",
                "id": "o1",
                "status": "final",
                "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
                "valueQuantity": {"value": 11.4, "unit": "g/dL", "system": "http://unitsofmeasure.org"}
            }),
        );
        ledger.register_returned(
            1,
            "Observation/o2",
            json!({
                "resourceType": "Observation",
                "id": "o2",
                "status": "final",
                "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0", "display": "Creatinine"}]},
                "valueQuantity": {"value": 1.2, "unit": "mg/dL", "system": "http://unitsofmeasure.org"}
            }),
        );

        // B-17.1: Printing ONLY system URI must NOT expose `code` or `valueQuantity`!
        ledger.expose_text(
            "Observation/o1 system=http://loinc.org unit_sys=http://unitsofmeasure.org",
            "stdout",
            1,
        );
        let exp1 = ledger.exposed_fields("Observation/o1").unwrap();
        assert!(!exp1.contains("code"));
        assert!(!exp1.contains("valueQuantity"));

        // B-17.2 + B-17.3: Multi-record line with short IDs (`o1`, `o2`) attributes each record cleanly!
        ledger.expose_text(
            "Observation/o1 Hemoglobin 11.4 g/dL | Observation/o2 Creatinine 1.2 mg/dL",
            "stdout",
            2,
        );
        assert!(ledger.has_required_fields("Observation/o1", &["code".into(), "valueQuantity".into()]));
        assert!(ledger.has_required_fields("Observation/o2", &["code".into(), "valueQuantity".into()]));
    }

    #[test]
    fn decoded_note_exposure_parity_respects_output_visibility() {
        let mut ledger = ExposureLedger::new();
        ledger.register_decoded_note(
            1,
            "DocumentReference/doc1",
            "Discharge Summary:\nMetoprolol 25 mg BID held due to HR 48 bpm.",
        );
        // Output sent to /dev/null or wc -l must NOT expose content!
        ledger.expose_text("", "bash", 1);
        ledger.expose_text("2\n", "bash", 2);
        assert!(!ledger.is_seen("DocumentReference/doc1"));

        // Printing a matching grep line exposes `content` cleanly!
        ledger.expose_text("Metoprolol 25 mg BID held due to HR 48 bpm.\n", "bash", 3);
        assert!(ledger.has_required_fields("DocumentReference/doc1", &["content".into()]));
    }

    #[test]
    fn snapshot_restore_preserves_returned_decoded_notes_and_post_restore_expose_text() {
        let mut ledger = ExposureLedger::new();
        ledger.register_returned(
            1,
            "Observation/obs-k",
            json!({
                "resourceType": "Observation",
                "id": "obs-k",
                "status": "final",
                "code": {"text": "Potassium"},
                "valueQuantity": {"value": 4.3, "unit": "mEq/L"}
            }),
        );
        ledger.register_decoded_note(
            2,
            "DocumentReference/doc-snap",
            "HOSPITAL COURSE:\nStarted amiodarone 200 mg daily for paroxysmal AFib.",
        );

        let snap = ledger.snapshot();
        let snap_json = serde_json::to_string(&snap).unwrap();
        let snap_roundtrip: ExposureSnapshot = serde_json::from_str(&snap_json).unwrap();

        let mut restored = ExposureLedger::new();
        restored.restore_from_snapshot(snap_roundtrip);

        // Post-restore expose_text MUST work for pre-snapshot returned records AND decoded notes!
        restored.expose_text("obs-k Potassium 4.3 mEq/L", "bash", 3);
        assert!(restored.has_required_fields("Observation/obs-k", &["valueQuantity".into()]));

        restored.expose_text("Started amiodarone 200 mg daily for paroxysmal AFib.", "bash", 4);
        assert!(restored.has_required_fields("DocumentReference/doc-snap", &["content".into()]));
    }

    #[test]
    fn never_credits_docref_content_without_decoded_note_and_supports_bash_base64_d() {
        let note_text = "CARDIOLOGY CONSULT:\nEchocardiogram confirms LVEF 35% with apical hypokinesis.";
        let note_b64 = base64::engine::general_purpose::STANDARD.encode(note_text);
        let mut ledger = ExposureLedger::new();

        // Epic two-hop DocumentReference (metadata + url only, no plaintext)
        let epic_doc = json!({
            "resourceType": "DocumentReference",
            "id": "doc1",
            "status": "current",
            "content": [{"attachment": {"contentType": "text/plain", "url": "Binary/doc1-b0"}}]
        });
        ledger.register_returned(1, "DocumentReference/doc1", epic_doc.clone());
        // Full resource exposure, Pass 1 JSON, Pass 2 text, and raw fhir_get MUST NOT credit `content`!
        ledger.expose_full_resource("DocumentReference/doc1", &epic_doc, "api", 1);
        ledger.expose_fields("DocumentReference/doc1", ["content"], "fhir_get", 1);
        ledger.expose_text(&serde_json::to_string(&epic_doc).unwrap(), "bash", 2);
        ledger.expose_text("DocumentReference/doc1 text/plain Binary/doc1-b0", "bash", 3);
        assert!(!ledger.has_required_fields("DocumentReference/doc1", &["content".into()]));

        // Inline base64 DocumentReference printed raw (un-decoded) MUST NOT credit `content`!
        let inline_note_text = "PULMONOLOGY CONSULT:\nSpirometry shows FEV1/FVC ratio 0.62.";
        let inline_note_b64 = base64::engine::general_purpose::STANDARD.encode(inline_note_text);
        let inline_doc = json!({
            "resourceType": "DocumentReference",
            "id": "doc2",
            "status": "current",
            "content": [{"attachment": {"contentType": "text/plain", "data": inline_note_b64}}]
        });
        ledger.register_returned(2, "DocumentReference/doc2", inline_doc.clone());
        ledger.expose_text(&serde_json::to_string(&inline_doc).unwrap(), "bash", 4);
        assert!(!ledger.has_required_fields("DocumentReference/doc2", &["content".into()]));

        // Now simulate `fhir GET Binary/doc1-b0 | jq -r .data | base64 -d`!
        ledger.register_returned(
            3,
            "Binary/doc1-b0",
            json!({
                "resourceType": "Binary",
                "id": "doc1-b0",
                "contentType": "text/plain",
                "data": note_b64
            }),
        );
        // Plaintext hits stdout WITHOUT the FHIR ref -> auto-credits DocumentReference/doc1.content AND Binary/doc1-b0.data,
        // while NOT crediting DocumentReference/doc2.content!
        ledger.expose_text(
            "Echocardiogram confirms LVEF 35% with apical hypokinesis.\n",
            "bash",
            5,
        );
        assert!(ledger.has_required_fields("DocumentReference/doc1", &["content".into()]));
        assert!(ledger.has_required_fields("Binary/doc1-b0", &["data".into()]));
        assert!(!ledger.has_required_fields("DocumentReference/doc2", &["content".into()]));
    }

    #[test]
    fn fixes_multiline_jq_projections_and_truncated_json_split_by_patient_ref() {
        let mut ledger = ExposureLedger::new();
        ledger.register_returned(1, "Patient/p1", json!({"resourceType": "Patient", "id": "p1"}));
        ledger.register_returned(
            1,
            "Encounter/e1",
            json!({"resourceType": "Encounter", "id": "e1", "subject": {"reference": "Patient/p1"}}),
        );
        ledger.register_returned(
            2,
            "Observation/obs-1",
            json!({
                "resourceType": "Observation",
                "id": "obs-1",
                "status": "final",
                "code": {"coding": [{"code": "2823-3", "display": "Potassium"}], "text": "Potassium"},
                "subject": {"reference": "Patient/p1"},
                "encounter": {"reference": "Encounter/e1"},
                "valueQuantity": {"value": 4.3, "unit": "mEq/L"}
            }),
        );

        // 1. Multi-line `jq` projection with renamed keys and NO `resourceType`!
        let jq_out = "{\n  \"id\": \"obs-1\",\n  \"code\": \"Potassium\",\n  \"val\": 4.3,\n  \"u\": \"mEq/L\"\n}\n";
        ledger.expose_text(jq_out, "bash", 1);
        assert!(ledger.has_required_fields(
            "Observation/obs-1",
            &["code".into(), "valueQuantity".into()]
        ));

        // 2. Truncated single-line BTreeMap JSON where `"subject":{"reference":"Patient/p1"}` precedes `"valueQuantity"`!
        let mut ledger2 = ExposureLedger::new();
        ledger2.register_returned(1, "Patient/p1", json!({"resourceType": "Patient", "id": "p1"}));
        ledger2.register_returned(
            2,
            "Observation/obs-1",
            json!({
                "resourceType": "Observation",
                "id": "obs-1",
                "status": "final",
                "code": {"text": "Hemoglobin"},
                "subject": {"reference": "Patient/p1"},
                "valueQuantity": {"value": 11.4, "unit": "g/dL"}
            }),
        );
        let trunc_line = r#"{"code":{"text":"Hemoglobin"},"id":"obs-1","resourceType":"Observation","status":"final","subject":{"reference":"Patient/p1"},"valueQuantity":{"unit":"g/dL","value":11.4"#;
        ledger2.expose_text(trunc_line, "fhir_get_preview", 2);
        assert!(ledger2.has_required_fields(
            "Observation/obs-1",
            &["code".into(), "valueQuantity".into()]
        ));
    }

    #[test]
    fn blocks_non_value_leaf_fps_and_hyphen_bounded_number_fps() {
        let mut ledger = ExposureLedger::new();
        ledger.register_returned(
            1,
            "Observation/obs-2",
            json!({
                "resourceType": "Observation",
                "id": "obs-2",
                "status": "final",
                "effectiveDateTime": "2180-06-26T08:00:00-04:00",
                "valueQuantity": {"value": 2, "unit": "g/dL"}
            }),
        );
        ledger.register_returned(
            1,
            "Observation/bp-1",
            json!({
                "resourceType": "Observation",
                "id": "bp-1",
                "status": "final",
                "component": [
                    {"code": {"text": "Systolic"}, "valueQuantity": {"value": 128, "unit": "mmHg"}},
                    {"code": {"text": "Diastolic"}, "valueQuantity": {"value": 76, "unit": "mmHg"}}
                ]
            }),
        );
        ledger.register_returned(
            1,
            "MedicationRequest/mr-1",
            json!({
                "resourceType": "MedicationRequest",
                "id": "mr-1",
                "status": "active",
                "dosageInstruction": [{
                    "text": "Take 25 mg twice daily",
                    "route": {"text": "oral"},
                    "doseAndRate": [{"doseQuantity": {"value": 25, "unit": "mg"}}]
                }]
            }),
        );

        // Unit-only & hyphen-bounded ID/date digits MUST NOT credit valueQuantity!
        ledger.expose_text("Observation/obs-2 2180-06-26 g/dL", "bash", 1);
        assert!(!ledger.has_required_fields("Observation/obs-2", &["valueQuantity".into()]));

        // Printing actual numeric value `2` DOES credit valueQuantity!
        ledger.expose_text("Observation/obs-2 value=2 g/dL", "bash", 2);
        assert!(ledger.has_required_fields("Observation/obs-2", &["valueQuantity".into()]));

        // Unit-only `"mmHg"` MUST NOT credit BP `component`!
        ledger.expose_text("Observation/bp-1 Systolic mmHg", "bash", 3);
        assert!(!ledger.has_required_fields("Observation/bp-1", &["component".into()]));
        ledger.expose_text("Observation/bp-1 128/76 mmHg", "bash", 4);
        assert!(ledger.has_required_fields("Observation/bp-1", &["component".into()]));

        // Route-only `"oral"` or unit-only `"mg"` MUST NOT credit `dosageInstruction`!
        ledger.expose_text("MedicationRequest/mr-1 oral mg", "bash", 5);
        assert!(!ledger.has_required_fields("MedicationRequest/mr-1", &["dosageInstruction".into()]));
        ledger.expose_text("MedicationRequest/mr-1 25 mg", "bash", 6);
        assert!(ledger.has_required_fields("MedicationRequest/mr-1", &["dosageInstruction".into()]));
    }

    #[test]
    fn blocks_boilerplate_cross_note_fp_supports_json_escaped_note_and_preserves_full_over_elements() {
        let mut ledger = ExposureLedger::new();
        ledger.register_decoded_note(
            1,
            "DocumentReference/note1",
            "DISCHARGE SUMMARY\nPAST MEDICAL HISTORY\nStarted apixaban 5 mg BID for new-onset AFib.",
        );
        ledger.register_decoded_note(
            1,
            "DocumentReference/note2",
            "DISCHARGE SUMMARY\nPAST MEDICAL HISTORY\nDiscontinued furosemide due to AKI with Cr 2.4.",
        );

        // Printing ONLY note1 (including shared headers) MUST NOT expose note2!
        ledger.expose_text(
            "DISCHARGE SUMMARY\nPAST MEDICAL HISTORY\nStarted apixaban 5 mg BID for new-onset AFib.\n",
            "bash",
            1,
        );
        assert!(ledger.has_required_fields("DocumentReference/note1", &["content".into()]));
        assert!(!ledger.has_required_fields("DocumentReference/note2", &["content".into()]));

        // Raw JSON output from `fhir decode-note` without `--text` (escaped `\n` and `\"`) MUST credit note2!
        let raw_json_note2 = r#"{"ref":"DocumentReference/note2","text":"DISCHARGE SUMMARY\nPAST MEDICAL HISTORY\nDiscontinued furosemide due to AKI with Cr 2.4."}"#;
        ledger.expose_text(raw_json_note2, "bash", 2);
        assert!(ledger.has_required_fields("DocumentReference/note2", &["content".into()]));

        // P2: `_elements` subset MUST NOT clobber previously registered full resource!
        ledger.register_returned(
            2,
            "Observation/o-full",
            json!({
                "resourceType": "Observation",
                "id": "o-full",
                "status": "final",
                "valueQuantity": {"value": 9.8, "unit": "g/dL"}
            }),
        );
        ledger.register_returned(
            3,
            "Observation/o-full",
            json!({
                "resourceType": "Observation",
                "id": "o-full",
                "status": "final",
                "meta": {"tag": [{"code": "SUBSETTED"}]}
            }),
        );
        ledger.expose_text("Observation/o-full 9.8 g/dL", "bash", 3);
        assert!(ledger.has_required_fields("Observation/o-full", &["valueQuantity".into()]));
    }

    #[test]
    fn query_param_and_filter_predicate_credit_categorical_fields_without_cheat_leak() {
        let mut ledger = ExposureLedger::new();
        let creat_res = json!({
            "resourceType": "Observation",
            "id": "obs-cr-1",
            "status": "final",
            "code": {
                "coding": [{"system": "http://mimic.mit.edu/fhir/mimic/CodeSystem/mimic-d-labitems", "code": "50912", "display": "Creatinine"}],
                "text": "Creatinine"
            },
            "effectiveDateTime": "2131-02-27T13:30:00-05:00",
            "valueQuantity": {"value": 1.6, "unit": "mg/dL"}
        });
        ledger.register_returned(1, "Observation/obs-cr-1", creat_res.clone());
        ledger.register_query_constraints(
            "Observation/obs-cr-1",
            "Observation?patient=p1&code=50912&_count=50",
        );

        // Anti-cheat 1: Printing ONLY the resource ID must NOT credit `code`, `valueQuantity`, or `effectiveDateTime`!
        ledger.expose_text("obs-cr-1", "bash", 1);
        assert!(!ledger.has_required_fields("Observation/obs-cr-1", &["code".into()]));
        assert!(!ledger.has_required_fields("Observation/obs-cr-1", &["valueQuantity".into()]));

        // Printing id + effectiveDateTime + valueQuantity (without re-printing "50912"/"Creatinine")
        // DOES credit `code` via `?code=50912`!
        ledger.expose_text(
            "obs-cr-1 final 2131-02-27T13:30:00-05:00 1.6 Specimen/s1",
            "bash",
            2,
        );
        assert!(ledger.has_required_fields(
            "Observation/obs-cr-1",
            &[
                "code".into(),
                "effectiveDateTime".into(),
                "valueQuantity".into()
            ]
        ));

        // Case 2: Unfiltered FHIR GET + `read_artifact` jq_filter `select(.code.text == "BNP")`
        let bnp_res = json!({
            "resourceType": "Observation",
            "id": "obs-bnp-1",
            "status": "final",
            "code": {"coding": [{"code": "33762-7", "display": "BNP"}], "text": "BNP"},
            "effectiveDateTime": "2026-07-29T08:00:00-04:00",
            "valueQuantity": {"value": 603.0, "unit": "pg/mL"}
        });
        ledger.register_returned(2, "Observation/obs-bnp-1", bnp_res);
        ledger.expose_text_with_filter(
            r#"[{"id":"obs-bnp-1","status":"final","effectiveDateTime":"2026-07-29T08:00:00-04:00","valueQuantity":{"value":603.0,"unit":"pg/mL"}}]"#,
            Some(r#"[.entry[].resource | select(.code.text=="BNP") | {id, status, effectiveDateTime, valueQuantity}]"#),
            "read_artifact",
            3,
        );
        assert!(ledger.has_required_fields(
            "Observation/obs-bnp-1",
            &[
                "code".into(),
                "effectiveDateTime".into(),
                "valueQuantity".into()
            ]
        ));

        // Case 3: Stem regex `contains("reatin")` in jq/bash filter
        let mut ledger2 = ExposureLedger::new();
        ledger2.register_returned(1, "Observation/obs-cr-1", creat_res);
        ledger2.expose_text_with_filter(
            "obs-cr-1\tfinal\t2131-02-27T13:30:00-05:00\t1.6",
            Some(r#"jq -r '.entry[].resource | select(.code.coding[0].display | contains("reatin")) | [.id,.status,.effectiveDateTime,.valueQuantity.value] | @tsv'"#),
            "bash",
            1,
        );
        assert!(ledger2.has_required_fields(
            "Observation/obs-cr-1",
            &[
                "code".into(),
                "effectiveDateTime".into(),
                "valueQuantity".into()
            ]
        ));

        // Anti-cheat 2: Putting numeric value/date in a bash comment MUST NOT credit `valueQuantity` or `effectiveDateTime`!
        let mut ledger3 = ExposureLedger::new();
        ledger3.register_returned(
            1,
            "Observation/obs-cheat",
            json!({
                "resourceType": "Observation",
                "id": "obs-cheat",
                "status": "final",
                "code": {"text": "Potassium"},
                "effectiveDateTime": "2026-03-10",
                "valueQuantity": {"value": 5.4, "unit": "mmol/L"}
            }),
        );
        ledger3.expose_text_with_filter(
            "obs-cheat final",
            Some("echo 'obs-cheat final' # Potassium 5.4 2026-03-10"),
            "bash",
            1,
        );
        assert!(!ledger3.has_required_fields("Observation/obs-cheat", &["valueQuantity".into()]));
        assert!(!ledger3.has_required_fields("Observation/obs-cheat", &["effectiveDateTime".into()]));
    }

    #[test]
    fn id_targeted_jq_projection_without_id_in_stdout_credits_only_printed_fields() {
        let mut ledger = ExposureLedger::new();
        ledger.register_returned(
            1,
            "DiagnosticReport/dr-diag-c4211e35df8335765b2c4897",
            json!({
                "resourceType": "DiagnosticReport",
                "id": "dr-diag-c4211e35df8335765b2c4897",
                "status": "final",
                "code": {"coding": [{"system": "http://loinc.org", "code": "34552-0", "display": "Transthoracic Echocardiogram"}]},
                "effectiveDateTime": "2026-08-24T10:00:00Z",
                "conclusion": "Left ventricular ejection fraction 35% with global hypokinesis"
            }),
        );

        // 1) Print conclusion only without ID -> credits `conclusion`, NOT `code`!
        ledger.expose_text_with_filter(
            "\"Left ventricular ejection fraction 35% with global hypokinesis\"",
            Some(r#".entry[] | select(.resource.id=="dr-diag-c4211e35df8335765b2c4897") | .resource.conclusion"#),
            "read_artifact",
            2,
        );
        assert!(ledger.has_required_fields(
            "DiagnosticReport/dr-diag-c4211e35df8335765b2c4897",
            &["conclusion".into()]
        ));
        assert!(!ledger.has_required_fields(
            "DiagnosticReport/dr-diag-c4211e35df8335765b2c4897",
            &["code".into()]
        ));

        // 2) Print `{code, effectiveDateTime}` without ID -> now credits `code` too!
        ledger.expose_text_with_filter(
            r#"{"code":{"coding":[{"code":"34552-0","display":"Transthoracic Echocardiogram"}]},"effectiveDateTime":"2026-08-24T10:00:00Z"}"#,
            Some(r#".entry[] | select(.resource.id=="dr-diag-c4211e35df8335765b2c4897") | .resource | {code, effectiveDateTime}"#),
            "read_artifact",
            3,
        );
        assert!(ledger.has_required_fields(
            "DiagnosticReport/dr-diag-c4211e35df8335765b2c4897",
            &["code".into(), "conclusion".into()]
        ));

        // 3) Anti-cheat: selecting ID in filter while printing dummy text credits NOTHING!
        let mut ledger_cheat = ExposureLedger::new();
        ledger_cheat.register_returned(
            1,
            "DiagnosticReport/dr-diag-cheat999",
            json!({
                "resourceType": "DiagnosticReport",
                "id": "dr-diag-cheat999",
                "status": "final",
                "code": {"text": "Transthoracic Echocardiogram"},
                "conclusion": "LVEF 35%"
            }),
        );
        ledger_cheat.expose_text_with_filter(
            "ok",
            Some(r#".entry[] | select(.resource.id=="dr-diag-cheat999") | "ok""#),
            "read_artifact",
            2,
        );
        assert!(!ledger_cheat.is_seen("DiagnosticReport/dr-diag-cheat999"));
    }

    #[test]
    fn med_admin_dosage_dose_and_rate_quantity_credited_without_route_bypass() {
        let mut ledger = ExposureLedger::new();
        ledger.register_returned(
            1,
            "MedicationAdministration/ma-morphine-1",
            json!({
                "resourceType": "MedicationAdministration",
                "id": "ma-morphine-1",
                "status": "completed",
                "effectiveDateTime": "2145-12-10T08:00:00-05:00",
                "medicationCodeableConcept": {"coding": [{"code": "MSCO"}]},
                "dosage": {
                    "text": "30 mg PO",
                    "route": {"coding": [{"code": "PO", "display": "oral"}]},
                    "dose": {"value": 30.0, "unit": "mg"}
                }
            }),
        );
        // Printing ONLY route `"oral"` must NOT credit `dosage`!
        ledger.expose_text(
            r#"{"id":"ma-morphine-1","route":"oral","dt":"2145-12-10T08:00:00-05:00"}"#,
            "read_artifact",
            2,
        );
        assert!(!ledger.has_required_fields("MedicationAdministration/ma-morphine-1", &["dosage".into()]));

        // Printing renamed jq projection `{id, dt, dose: 30}` MUST credit `dosage` + `effectiveDateTime`!
        ledger.expose_text(
            r#"{"id":"ma-morphine-1","dt":"2145-12-10T08:00:00-05:00","dose":30,"code":"MSCO"}"#,
            "read_artifact",
            3,
        );
        assert!(ledger.has_required_fields(
            "MedicationAdministration/ma-morphine-1",
            &["dosage".into(), "effectiveDateTime".into()]
        ));
    }
}
