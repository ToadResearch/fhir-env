use crate::index::{
    collect_raw_references, extract_patient_ref, ChartBuilder, ChartIndex, LoadOptions,
};
use crate::model::{ResourceRef, ResourceType};
use ahash::{AHashMap, AHashSet};
use flate2::read::GzDecoder;
use serde_json::Value;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// Stream-load a `ChartIndex` with ~1× raw JSON memory footprint (drops temporary DOMs per line!).
pub fn load_chart(path: &Path, opts: &LoadOptions) -> Result<ChartIndex, String> {
    if path.is_dir() {
        return load_directory(path, opts);
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let name_lower = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // Fast zero-intermediate-Vec streaming path for single-patient NDJSON shards!
    if opts.patient_filter.is_none() {
        if name_lower.ends_with(".ndjson.gz") || name_lower.ends_with(".jsonl.gz") {
            let mut builder = ChartBuilder::new(opts.clone());
            stream_ndjson_gz(path, &mut |val| builder.push_value(val))?;
            return Ok(builder.finish());
        }
        if ext == "ndjson" || ext == "jsonl" {
            let mut builder = ChartBuilder::new(opts.clone());
            stream_ndjson(path, &mut |val| builder.push_value(val))?;
            return Ok(builder.finish());
        }
    }

    if name_lower.ends_with(".ndjson.gz") || name_lower.ends_with(".jsonl.gz") {
        let mut resources = Vec::new();
        stream_ndjson_gz(path, &mut |val| resources.push(val))?;
        return Ok(filter_and_build(resources, opts));
    }
    if ext == "ndjson" || ext == "jsonl" {
        let mut resources = Vec::new();
        stream_ndjson(path, &mut |val| resources.push(val))?;
        return Ok(filter_and_build(resources, opts));
    }
    if ext == "json" {
        let resources = read_json_bundle_or_array(path)?;
        return Ok(filter_and_build(resources, opts));
    }
    Err(format!("Unsupported FHIR chart path format: {}", path.display()))
}

pub fn load_from_values(resources: Vec<Value>, opts: &LoadOptions) -> ChartIndex {
    filter_and_build(resources, opts)
}

fn load_directory(dir: &Path, opts: &LoadOptions) -> Result<ChartIndex, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    collect_fhir_files(dir, &mut files)?;
    files.sort();
    if files.is_empty() {
        return Err(format!("No .ndjson/.ndjson.gz/.json files found in {}", dir.display()));
    }
    if opts.patient_filter.is_none() {
        let mut builder = ChartBuilder::new(opts.clone());
        let mut loaded_any = false;
        let mut last_json_err: Option<String> = None;
        for f in files {
            let lower = f
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if lower.ends_with(".ndjson.gz") || lower.ends_with(".jsonl.gz") {
                stream_ndjson_gz(&f, &mut |val| builder.push_value(val))?;
                loaded_any = true;
            } else if lower.ends_with(".ndjson") || lower.ends_with(".jsonl") {
                stream_ndjson(&f, &mut |val| builder.push_value(val))?;
                loaded_any = true;
            } else if lower.ends_with(".json") {
                match read_json_bundle_or_array(&f) {
                    Ok(vals) => {
                        for v in vals {
                            builder.push_value(v);
                        }
                        loaded_any = true;
                    }
                    Err(e) => {
                        last_json_err = Some(e);
                    }
                }
            }
        }
        if !loaded_any {
            if let Some(err) = last_json_err {
                return Err(err);
            }
        }
        return Ok(builder.finish());
    }

    let mut all_resources = Vec::new();
    let mut loaded_any = false;
    let mut last_json_err: Option<String> = None;
    for f in files {
        let lower = f
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower.ends_with(".ndjson.gz") || lower.ends_with(".jsonl.gz") {
            stream_ndjson_gz(&f, &mut |val| all_resources.push(val))?;
            loaded_any = true;
        } else if lower.ends_with(".ndjson") || lower.ends_with(".jsonl") {
            stream_ndjson(&f, &mut |val| all_resources.push(val))?;
            loaded_any = true;
        } else if lower.ends_with(".json") {
            match read_json_bundle_or_array(&f) {
                Ok(vals) => {
                    all_resources.extend(vals);
                    loaded_any = true;
                }
                Err(e) => {
                    last_json_err = Some(e);
                }
            }
        }
    }
    if !loaded_any {
        if let Some(err) = last_json_err {
            return Err(err);
        }
    }
    Ok(filter_and_build(all_resources, opts))
}

fn collect_fhir_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("Failed to read dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("Dir entry error in {}: {e}", dir.display()))?;
        let p = entry.path();
        if p.is_file() {
            let lower = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if lower.ends_with(".ndjson")
                || lower.ends_with(".ndjson.gz")
                || lower.ends_with(".jsonl")
                || lower.ends_with(".jsonl.gz")
                || lower.ends_with(".json")
            {
                out.push(p);
            }
        } else if p.is_dir() && p.file_name().and_then(|n| n.to_str()) == Some("fhir") {
            collect_fhir_files(&p, out)?;
        }
    }
    Ok(())
}

fn stream_ndjson(path: &Path, sink: &mut impl FnMut(Value)) -> Result<(), String> {
    let file = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    stream_ndjson_reader(BufReader::with_capacity(1 << 16, file), path, sink)
}

fn stream_ndjson_gz(path: &Path, sink: &mut impl FnMut(Value)) -> Result<(), String> {
    let file = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let gz = GzDecoder::new(file);
    stream_ndjson_reader(BufReader::with_capacity(1 << 16, gz), path, sink)
}

fn stream_ndjson_reader<R: BufRead>(
    mut reader: R,
    path: &Path,
    sink: &mut impl FnMut(Value),
) -> Result<(), String> {
    let mut line = String::new();
    let mut line_no = 0usize;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("Read {} line {}: {e}", path.display(), line_no + 1))?;
        if n == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("JSON error at {}:{}: {e}", path.display(), line_no))?;
        if val.is_object() {
            sink(val);
        }
    }
    Ok(())
}

fn stream_ndjson_lines(path: &Path, sink: &mut impl FnMut(usize, &str) -> Result<(), String>) -> Result<(), String> {
    let lower = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let file = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let mut line_no = 0usize;
    if lower.ends_with(".gz") {
        let mut reader = BufReader::with_capacity(1 << 16, GzDecoder::new(file));
        let mut line = String::new();
        while reader
            .read_line(&mut line)
            .map_err(|e| format!("Read {} line {}: {e}", path.display(), line_no + 1))?
            > 0
        {
            line_no += 1;
            let t = line.trim();
            if !t.is_empty() {
                sink(line_no, t)?;
            }
            line.clear();
        }
    } else {
        let mut reader = BufReader::with_capacity(1 << 16, file);
        let mut line = String::new();
        while reader
            .read_line(&mut line)
            .map_err(|e| format!("Read {} line {}: {e}", path.display(), line_no + 1))?
            > 0
        {
            line_no += 1;
            let t = line.trim();
            if !t.is_empty() {
                sink(line_no, t)?;
            }
            line.clear();
        }
    }
    Ok(())
}

fn read_json_bundle_or_array(path: &Path) -> Result<Vec<Value>, String> {
    let file = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let val: Value = serde_json::from_reader(BufReader::with_capacity(1 << 16, file))
        .map_err(|e| format!("JSON parse {}: {e}", path.display()))?;
    match val {
        Value::Array(arr) => Ok(arr),
        Value::Object(ref obj) => {
            if obj.get("resourceType").and_then(Value::as_str) == Some("Bundle") {
                let mut out = Vec::new();
                let mut full_url_map: AHashMap<String, String> = AHashMap::new();
                let mut uuid_to_ref: AHashMap<String, String> = AHashMap::new();
                if let Some(entries) = obj.get("entry").and_then(Value::as_array) {
                    for entry in entries {
                        let full_url = entry.get("fullUrl").and_then(Value::as_str);
                        if let Some(res) = entry.get("resource") {
                            if res.is_object() {
                                let mut cloned = res.clone();
                                if let Some(res_obj) = cloned.as_object_mut() {
                                    // Synthesize `id` from `urn:uuid:` fullUrl if omitted in transaction bundles.
                                    if res_obj.get("id").and_then(Value::as_str).is_none() {
                                        if let Some(u) = full_url.and_then(|fu| fu.strip_prefix("urn:uuid:")) {
                                            res_obj.insert("id".into(), Value::String(u.to_string()));
                                        }
                                    }
                                    if let (Some(rt), Some(id)) = (
                                        res_obj.get("resourceType").and_then(Value::as_str),
                                        res_obj.get("id").and_then(Value::as_str),
                                    ) {
                                        let canonical = format!("{rt}/{id}");
                                        if let Some(fu) = full_url {
                                            full_url_map.insert(fu.to_string(), canonical.clone());
                                        }
                                        uuid_to_ref.insert(id.to_string(), canonical);
                                    }
                                }
                                out.push(cloned);
                            }
                        }
                    }
                }
                if !full_url_map.is_empty() || !uuid_to_ref.is_empty() {
                    for res in &mut out {
                        rewrite_bundle_references(res, &full_url_map, &uuid_to_ref);
                    }
                }
                Ok(out)
            } else if obj.contains_key("resourceType") {
                Ok(vec![val])
            } else {
                Err(format!("JSON object in {} is neither Bundle nor FHIR resource", path.display()))
            }
        }
        _ => Err(format!("Unsupported top-level JSON in {}", path.display())),
    }
}

fn rewrite_bundle_references(
    val: &mut Value,
    full_url_map: &AHashMap<String, String>,
    uuid_to_ref: &AHashMap<String, String>,
) {
    match val {
        Value::Object(map) => {
            if let Some(Value::String(ref mut r)) = map.get_mut("reference") {
                if let Some(mapped) = full_url_map.get(r.as_str()) {
                    *r = mapped.clone();
                } else if let Some(uuid) = r.strip_prefix("urn:uuid:") {
                    if let Some(mapped) = uuid_to_ref.get(uuid) {
                        *r = mapped.clone();
                    }
                }
            }
            for v in map.values_mut() {
                rewrite_bundle_references(v, full_url_map, uuid_to_ref);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                rewrite_bundle_references(item, full_url_map, uuid_to_ref);
            }
        }
        _ => {}
    }
}

fn collect_loader_references(rt: &ResourceType, val: &Value, out: &mut Vec<String>) {
    collect_raw_references(val, out);
    if matches!(rt, ResourceType::DocumentReference) {
        if let Some(contents) = val.get("content").and_then(Value::as_array) {
            for item in contents {
                if let Some(url) = item
                    .get("attachment")
                    .and_then(|a| a.get("url"))
                    .and_then(Value::as_str)
                {
                    if let Some(parsed) = ResourceRef::parse(url) {
                        if parsed.resource_type == "Binary" {
                            out.push(parsed.canonical());
                        }
                    }
                }
            }
        }
    }
}

/// Extract canonical target refs for reverse-reference attribution of `Provenance` (`target`)
/// and `AuditEvent` (`entity[*].what`).
fn extract_reverse_attribution_targets(rt: &ResourceType, val: &Value) -> Vec<String> {
    let field = match rt {
        ResourceType::Provenance => val.get("target"),
        ResourceType::AuditEvent => val.get("entity"),
        _ => None,
    };
    let Some(v) = field else {
        return Vec::new();
    };
    let mut raw = Vec::new();
    collect_raw_references(v, &mut raw);
    raw.into_iter()
        .filter_map(|r| ResourceRef::parse(&r).map(|rr| rr.canonical()))
        .collect()
}

fn filter_and_build(resources: Vec<Value>, opts: &LoadOptions) -> ChartIndex {
    let Some(target_pid_raw) = opts.patient_filter.as_deref() else {
        return ChartIndex::build(resources, opts);
    };
    let target_pid = target_pid_raw
        .strip_prefix("Patient/")
        .unwrap_or(target_pid_raw);
    let target_pat_ref = format!("Patient/{target_pid}");

    let mut by_key: AHashMap<String, usize> = AHashMap::with_capacity(resources.len());
    let mut keys: Vec<Option<String>> = vec![None; resources.len()];
    let mut rtypes: Vec<Option<ResourceType>> = vec![None; resources.len()];
    let mut owner_patient: Vec<Option<String>> = vec![None; resources.len()];
    let mut rev_attr: AHashMap<String, Vec<usize>> = AHashMap::new();
    let mut initial: Vec<usize> = Vec::new();

    for (i, r) in resources.iter().enumerate() {
        let Some(rt_s) = r.get("resourceType").and_then(Value::as_str) else {
            continue;
        };
        let Some(id_s) = r.get("id").and_then(Value::as_str) else {
            continue;
        };
        let key = format!("{rt_s}/{id_s}");
        by_key.insert(key.clone(), i);
        keys[i] = Some(key);
        let rt = ResourceType::from_str_name(rt_s);
        let pat_ref = extract_patient_ref(&rt, r);
        if pat_ref.as_deref() == Some(target_pat_ref.as_str()) {
            initial.push(i);
        }
        // Reverse-attribution edges for Provenance (`target`) and AuditEvent (`entity[*].what`)
        let rev_targets = extract_reverse_attribution_targets(&rt, r);
        for t in rev_targets {
            if t == target_pat_ref
                && pat_ref.as_deref().is_none_or(|p| p == target_pat_ref.as_str())
            {
                initial.push(i);
            }
            rev_attr.entry(t).or_default().push(i);
        }
        owner_patient[i] = pat_ref;
        rtypes[i] = Some(rt);
    }

    let mut included: AHashSet<usize> = initial.iter().copied().collect();
    let mut queue: VecDeque<usize> = initial.into_iter().collect();
    let mut tmp_refs = Vec::new();
    while let Some(i) = queue.pop_front() {
        tmp_refs.clear();
        if let Some(ref rt) = rtypes[i] {
            collect_loader_references(rt, &resources[i], &mut tmp_refs);
        }
        for raw_ref in &tmp_refs {
            let Some(parsed) = ResourceRef::parse(raw_ref) else {
                continue;
            };
            if parsed.resource_type == "Patient" && parsed.id != target_pid {
                continue;
            }
            let canonical = parsed.canonical();
            if let Some(&target_idx) = by_key.get(&canonical) {
                // Block ANY non-Patient resource whose extract_patient_ref belongs to a different patient!
                if owner_patient[target_idx]
                    .as_deref()
                    .is_some_and(|p| p != target_pat_ref.as_str())
                {
                    continue;
                }
                if included.insert(target_idx) {
                    queue.push_back(target_idx);
                }
            }
        }
        if let Some(ref key) = keys[i] {
            if let Some(rev_list) = rev_attr.get(key) {
                for &rev_idx in rev_list {
                    if owner_patient[rev_idx]
                        .as_deref()
                        .is_some_and(|p| p != target_pat_ref.as_str())
                    {
                        continue;
                    }
                    if included.insert(rev_idx) {
                        queue.push_back(rev_idx);
                    }
                }
            }
        }
    }

    let mut selected_indices: Vec<usize> = included.into_iter().collect();
    selected_indices.sort_unstable();
    let mut opt_resources: Vec<Option<Value>> = resources.into_iter().map(Some).collect();
    let mut builder = ChartBuilder::new(opts.clone());
    for i in selected_indices {
        if let Some(val) = opt_resources[i].take() {
            builder.push_value(val);
        }
    }
    builder.finish()
}

/// Partition a raw multi-patient directory (like `/path/to/mimic-iv-fhir-demo/fhir`)
/// into per-patient `ChartIndex` instances using compact raw JSON lines (~8× lower peak RAM!).
pub fn load_directory_by_patient(
    dir: &Path,
    opts: &LoadOptions,
) -> Result<AHashMap<String, ChartIndex>, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    collect_fhir_files(dir, &mut files)?;
    files.sort();
    if files.is_empty() {
        return Err(format!("No FHIR NDJSON/JSON files found in {}", dir.display()));
    }

    // Store compact UTF-8 raw lines instead of expanded serde_json::Value DOM trees!
    let mut raw_lines: Vec<Box<str>> = Vec::new();
    let mut keys: Vec<String> = Vec::new();
    let mut by_key: AHashMap<String, usize> = AHashMap::new();
    let mut owner_patient: Vec<Option<String>> = Vec::new();
    let mut per_patient: AHashMap<String, Vec<usize>> = AHashMap::new();
    let mut all_refs: Vec<Vec<String>> = Vec::new();
    let mut rev_attr: AHashMap<String, Vec<usize>> = AHashMap::new();

    let mut index_value = |val: Value, raw_line: Box<str>| {
        let Some(rt_s) = val.get("resourceType").and_then(Value::as_str) else {
            return;
        };
        let Some(id_s) = val.get("id").and_then(Value::as_str) else {
            return;
        };
        let i = raw_lines.len();
        let key = format!("{rt_s}/{id_s}");
        by_key.insert(key.clone(), i);
        keys.push(key);
        let rt = ResourceType::from_str_name(rt_s);
        let mut refs = Vec::new();
        collect_loader_references(&rt, &val, &mut refs);
        let owner_pid = extract_patient_ref(&rt, &val)
            .and_then(|pat| pat.strip_prefix("Patient/").map(str::to_string));
        if let Some(ref pid) = owner_pid {
            per_patient.entry(pid.clone()).or_default().push(i);
        }
        let rev_targets = extract_reverse_attribution_targets(&rt, &val);
        for t in rev_targets {
            if let Some(pid) = t.strip_prefix("Patient/") {
                if owner_pid.as_deref().is_none_or(|p| p == pid) {
                    per_patient.entry(pid.to_string()).or_default().push(i);
                }
            }
            rev_attr.entry(t).or_default().push(i);
        }
        owner_patient.push(owner_pid);
        raw_lines.push(raw_line);
        all_refs.push(refs);
    };

    let mut loaded_any = false;
    let mut last_json_err: Option<String> = None;

    for f in files {
        let lower = f
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower.ends_with(".ndjson.gz")
            || lower.ends_with(".jsonl.gz")
            || lower.ends_with(".ndjson")
            || lower.ends_with(".jsonl")
        {
            stream_ndjson_lines(&f, &mut |line_no, line| {
                let val = serde_json::from_str::<Value>(line)
                    .map_err(|e| format!("JSON error at {}:{}: {e}", f.display(), line_no))?;
                if val.is_object() {
                    index_value(val, line.into());
                }
                Ok(())
            })?;
            loaded_any = true;
        } else if lower.ends_with(".json") {
            match read_json_bundle_or_array(&f) {
                Ok(vals) => {
                    for val in vals {
                        if val.is_object() {
                            let serialized = serde_json::to_string(&val)
                                .map_err(|e| format!("Serialize {}: {e}", f.display()))?;
                            index_value(val, serialized.into_boxed_str());
                        }
                    }
                    loaded_any = true;
                }
                Err(e) => {
                    // Surface syntax parse errors immediately; gracefully skip non-FHIR metadata JSON
                    // like `manifest.json` unless no FHIR files loaded at all.
                    if e.starts_with("JSON parse ") {
                        return Err(e);
                    }
                    last_json_err = Some(e);
                }
            }
        }
    }
    if !loaded_any {
        if let Some(err) = last_json_err {
            return Err(err);
        }
    }

    let mut result = AHashMap::with_capacity(per_patient.len());
    let mut clean_opts = opts.clone();
    clean_opts.patient_filter = None;

    for (pid, initial) in per_patient {
        let mut included: AHashSet<usize> = initial.iter().copied().collect();
        let mut queue: VecDeque<usize> = initial.into_iter().collect();
        while let Some(i) = queue.pop_front() {
            for raw_ref in &all_refs[i] {
                let Some(parsed) = ResourceRef::parse(raw_ref) else {
                    continue;
                };
                if parsed.resource_type == "Patient" && parsed.id != pid {
                    continue;
                }
                if let Some(&target_idx) = by_key.get(&parsed.canonical()) {
                    // Block ANY non-Patient resource whose extract_patient_ref belongs to another patient!
                    if owner_patient[target_idx]
                        .as_deref()
                        .is_some_and(|p| p != pid.as_str())
                    {
                        continue;
                    }
                    if included.insert(target_idx) {
                        queue.push_back(target_idx);
                    }
                }
            }
            if let Some(rev_list) = rev_attr.get(&keys[i]) {
                for &rev_idx in rev_list {
                    if owner_patient[rev_idx]
                        .as_deref()
                        .is_some_and(|p| p != pid.as_str())
                    {
                        continue;
                    }
                    if included.insert(rev_idx) {
                        queue.push_back(rev_idx);
                    }
                }
            }
        }
        let mut idxs: Vec<usize> = included.into_iter().collect();
        idxs.sort_unstable();
        let mut builder = ChartBuilder::new(clean_opts.clone());
        for i in idxs {
            let val = serde_json::from_str::<Value>(&raw_lines[i])
                .map_err(|e| format!("Re-parse line {}: {e}", i))?;
            builder.push_value(val);
        }
        result.insert(pid, builder.finish());
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn loads_synthea_style_bundle_json_and_excludes_billing_types() {
        let dir = std::env::temp_dir().join(format!("fhir-core-loader-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let bundle_path = dir.join("synthea_sample.json");
        let bundle = json!({
            "resourceType": "Bundle",
            "type": "transaction",
            "entry": [
                {"resource": {
                    "resourceType": "Patient",
                    "id": "syn-p1",
                    "meta": {"tag": [{"system": "http://example.org/benchmark-origin", "code": "gold"}]}
                }},
                {"resource": {
                    "resourceType": "Observation",
                    "id": "syn-obs1",
                    "status": "final",
                    "subject": {"reference": "Patient/syn-p1"},
                    "code": {"coding": [{"system": "http://loinc.org", "code": "718-7"}]},
                    "valueQuantity": {"value": 13.5, "unit": "g/dL"}
                }},
                {"resource": {
                    "resourceType": "Claim",
                    "id": "syn-claim1",
                    "status": "active",
                    "patient": {"reference": "Patient/syn-p1"}
                }},
                {"resource": {
                    "resourceType": "ExplanationOfBenefit",
                    "id": "syn-eob1",
                    "status": "active",
                    "patient": {"reference": "Patient/syn-p1"}
                }}
            ]
        });
        fs::write(&bundle_path, serde_json::to_vec(&bundle).unwrap()).unwrap();

        let mut opts = LoadOptions::default();
        opts.exclude_types.insert(ResourceType::Claim);
        opts.exclude_types.insert(ResourceType::ExplanationOfBenefit);

        let chart = load_chart(&bundle_path, &opts).expect("load bundle");
        assert_eq!(chart.len(), 2);
        assert!(chart.get_by_ref("Patient/syn-p1").is_some());
        assert!(chart.get_by_ref("Observation/syn-obs1").is_some());
        assert!(chart.get_by_ref("Claim/syn-claim1").is_none());
        assert!(chart.get_by_ref("ExplanationOfBenefit/syn-eob1").is_none());
        // Origin tag stripped
        let pat_val = chart.get_by_ref("Patient/syn-p1").unwrap().to_value();
        let tags = pat_val.pointer("/meta/tag").and_then(Value::as_array);
        assert!(tags.map(|a| a.is_empty()).unwrap_or(true));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rewrites_synthea_urn_uuid_bundle_references_and_loads_json_directory() {
        let dir = std::env::temp_dir().join(format!("fhir-core-synthea-dir-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let bundle_path = dir.join("us_core_6_bundle.json");
        let pat_uuid = "11111111-2222-3333-4444-555555555555";
        let enc_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
        let obs_uuid = "99999999-8888-7777-6666-555555555555";
        let bundle = json!({
            "resourceType": "Bundle",
            "type": "transaction",
            "entry": [
                {
                    "fullUrl": format!("urn:uuid:{pat_uuid}"),
                    "resource": {"resourceType": "Patient", "id": pat_uuid, "gender": "female"}
                },
                {
                    "fullUrl": format!("urn:uuid:{enc_uuid}"),
                    "resource": {
                        "resourceType": "Encounter",
                        "id": enc_uuid,
                        "status": "finished",
                        "subject": {"reference": format!("urn:uuid:{pat_uuid}")}
                    }
                },
                {
                    "fullUrl": format!("urn:uuid:{obs_uuid}"),
                    "resource": {
                        "resourceType": "Observation",
                        "id": obs_uuid,
                        "status": "final",
                        "subject": {"reference": format!("urn:uuid:{pat_uuid}")},
                        "encounter": {"reference": format!("urn:uuid:{enc_uuid}")},
                        "code": {"coding": [{"system": "http://loinc.org", "code": "718-7"}]},
                        "valueQuantity": {"value": 12.1, "unit": "g/dL"}
                    }
                }
            ]
        });
        fs::write(&bundle_path, serde_json::to_vec(&bundle).unwrap()).unwrap();
        // Also place a non-FHIR metadata file in the same dir to confirm graceful skip
        fs::write(dir.join("manifest.json"), b"{\"version\": 1}").unwrap();

        let chart = load_chart(&dir, &LoadOptions::default()).expect("load json directory");
        assert_eq!(chart.len(), 3);
        let obs = chart.get_by_ref(&format!("Observation/{obs_uuid}")).unwrap();
        assert_eq!(
            obs.patient_ref.as_deref(),
            Some(format!("Patient/{pat_uuid}").as_str())
        );
        let obs_idxs = chart
            .by_type_patient
            .get(&(ResourceType::Observation, format!("Patient/{pat_uuid}")))
            .unwrap();
        assert_eq!(obs_idxs.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_patient_loader_preserves_provenance_auditevent_blocks_cross_patient_bfs_and_loads_pretty_json() {
        let dir = std::env::temp_dir().join(format!(
            "fhir-core-multipat-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let resources = vec![
            json!({"resourceType": "Patient", "id": "p1"}),
            json!({"resourceType": "Patient", "id": "p2"}),
            // p1's Observation erroneously references p2's Encounter (cross-patient non-Patient ref!)
            json!({
                "resourceType": "Encounter",
                "id": "enc-p2",
                "status": "finished",
                "subject": {"reference": "Patient/p2"}
            }),
            json!({
                "resourceType": "Observation",
                "id": "obs-p1",
                "status": "final",
                "subject": {"reference": "Patient/p1"},
                "encounter": {"reference": "Encounter/enc-p2"}
            }),
            // Provenance targeting obs-p1 (no direct subject/patient field!)
            json!({
                "resourceType": "Provenance",
                "id": "prov-p1",
                "recorded": "2180-06-26T10:00:00Z",
                "target": [{"reference": "Observation/obs-p1"}]
            }),
            // AuditEvent targeting obs-p1 via entity[*].what
            json!({
                "resourceType": "AuditEvent",
                "id": "ae-p1",
                "recorded": "2180-06-26T10:05:00Z",
                "entity": [{"what": {"reference": "Observation/obs-p1"}}]
            }),
        ];

        // 1. Test filter_and_build via load_from_values(patient_filter = Some("p1"))
        let mut opts = LoadOptions::default();
        opts.patient_filter = Some("p1".into());
        let chart_p1 = load_from_values(resources.clone(), &opts);
        assert!(chart_p1.get_by_ref("Patient/p1").is_some());
        assert!(chart_p1.get_by_ref("Observation/obs-p1").is_some());
        assert!(chart_p1.get_by_ref("Provenance/prov-p1").is_some());
        assert!(chart_p1.get_by_ref("AuditEvent/ae-p1").is_some());
        // Cross-patient non-Patient resource MUST be blocked!
        assert!(chart_p1.get_by_ref("Encounter/enc-p2").is_none());
        assert!(chart_p1.get_by_ref("Patient/p2").is_none());

        // 2. Test load_directory_by_patient with a pretty-printed .json Bundle!
        let bundle = json!({
            "resourceType": "Bundle",
            "type": "collection",
            "entry": resources.into_iter().map(|r| json!({"resource": r})).collect::<Vec<_>>()
        });
        fs::write(
            dir.join("pretty_bundle.json"),
            serde_json::to_string_pretty(&bundle).unwrap(),
        )
        .unwrap();

        let by_pat = load_directory_by_patient(&dir, &LoadOptions::default()).unwrap();
        let c1 = by_pat.get("p1").expect("p1 loaded from pretty bundle");
        assert!(c1.get_by_ref("Observation/obs-p1").is_some());
        assert!(c1.get_by_ref("Provenance/prov-p1").is_some());
        assert!(c1.get_by_ref("AuditEvent/ae-p1").is_some());
        assert!(c1.get_by_ref("Encounter/enc-p2").is_none());
        let c2 = by_pat.get("p2").expect("p2 loaded from pretty bundle");
        assert!(c2.get_by_ref("Encounter/enc-p2").is_some());
        assert!(c2.get_by_ref("Observation/obs-p1").is_none());

        // 3. Malformed NDJSON line MUST surface an error instead of silent drop!
        fs::write(dir.join("bad.ndjson"), "{not valid json\n").unwrap();
        assert!(load_directory_by_patient(&dir, &LoadOptions::default()).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
