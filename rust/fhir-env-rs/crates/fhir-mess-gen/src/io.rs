use ahash::{AHashMap, AHashSet};
use fhir_core::{
    collect_raw_references, extract_patient_ref, ResourceRef, ResourceType,
};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

/// One patient's raw FHIR R4 resources partitioned from either a `BulkNdjson` directory
/// or a `Bundle` JSON file/directory, with `urn:uuid:` references normalized to `Type/id`
/// and billing bloat (`Claim`, `ExplanationOfBenefit`, `SupplyDelivery`) stripped.
#[derive(Clone, Debug)]
pub struct RawPatientChart {
    pub patient_id: String,
    pub resources: Vec<Value>,
}

/// Memory-compact gzipped per-patient chart (~250 KB/patient instead of ~18 MB `serde_json::Value` DOM)
/// so 2,000+ patient cohorts load & stream across 32–64 CPUs in < 12 GB RAM.
#[derive(Clone, Debug)]
pub struct CompactPatientChart {
    pub patient_id: String,
    pub is_deceased: bool,
    pub ndjson_gz: Vec<u8>,
}

impl CompactPatientChart {
    pub fn from_raw(raw: RawPatientChart) -> Result<Self, String> {
        let is_deceased = patient_is_deceased(&raw.resources);
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        for v in &raw.resources {
            serde_json::to_writer(&mut enc, v).map_err(|e| e.to_string())?;
            enc.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        let ndjson_gz = enc.finish().map_err(|e| e.to_string())?;
        Ok(Self {
            patient_id: raw.patient_id,
            is_deceased,
            ndjson_gz,
        })
    }

    pub fn into_raw(self) -> Result<RawPatientChart, String> {
        let mut reader = BufReader::with_capacity(1 << 16, GzDecoder::new(&self.ndjson_gz[..]));
        let mut resources = Vec::new();
        let mut line = String::new();
        while reader.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
            let t = line.trim();
            if !t.is_empty() {
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    if v.is_object() {
                        resources.push(v);
                    }
                }
            }
            line.clear();
        }
        Ok(RawPatientChart {
            patient_id: self.patient_id,
            resources,
        })
    }
}

/// Memory-bounded parallel loader for large multi-shard cohorts (loads at most 4 shards at a time,
/// immediately compressing each patient into a ~250 KB `CompactPatientChart` before dropping DOMs).
pub fn load_raw_patients_compact(
    input: &Path,
    max_patients: usize,
) -> Result<Vec<CompactPatientChart>, String> {
    if input.is_dir() && !input.join("fhir").is_dir() {
        let mut has_direct_files = false;
        let mut sub_dirs = Vec::new();
        for entry in fs::read_dir(input)
            .map_err(|e| format!("Failed to read dir {}: {e}", input.display()))?
        {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.is_dir() {
                let dname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if !dname.starts_with('.') && !dname.ends_with(".tmp") {
                    sub_dirs.push(p);
                }
            } else if p.is_file() {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if name.ends_with(".ndjson")
                    || name.ends_with(".ndjson.gz")
                    || name.ends_with(".jsonl")
                    || name.ends_with(".jsonl.gz")
                    || (name.ends_with(".json")
                        && name != "parameters.json"
                        && name != "manifest.json"
                        && !name.ends_with("provenance.json"))
                {
                    has_direct_files = true;
                }
            }
        }
        if !has_direct_files && !sub_dirs.is_empty() {
            sub_dirs.sort();
            let mut seen: AHashSet<String> = AHashSet::new();
            let mut combined: Vec<CompactPatientChart> = Vec::new();
            // Load 2 shards at a time while parallelizing file parsing & patient gzip across all cores
            // so peak DOM memory stays bounded while saturating 32-64 CPUs!
            for batch in sub_dirs.chunks(2) {
                let batch_res: Result<Vec<Vec<CompactPatientChart>>, String> = batch
                    .par_iter()
                    .map(|sd| {
                        let raw_list = load_raw_patients(sd, 0)?;
                        raw_list
                            .into_par_iter()
                            .map(CompactPatientChart::from_raw)
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .collect();
                for list in batch_res? {
                    for c in list {
                        if seen.insert(c.patient_id.clone()) {
                            combined.push(c);
                        }
                    }
                }
            }
            combined.sort_by(|a, b| {
                let a_alive = !a.is_deceased;
                let b_alive = !b.is_deceased;
                b_alive
                    .cmp(&a_alive)
                    .then_with(|| a.patient_id.cmp(&b.patient_id))
            });
            if max_patients > 0 && combined.len() > max_patients {
                combined.truncate(max_patients);
            }
            combined.sort_by(|a, b| a.patient_id.cmp(&b.patient_id));
            return Ok(combined);
        }
    }

    let raw_list = load_raw_patients(input, max_patients)?;
    raw_list
        .into_par_iter()
        .map(CompactPatientChart::from_raw)
        .collect()
}

fn is_excluded_billing_type(rt: &str) -> bool {
    matches!(rt, "Claim" | "ExplanationOfBenefit" | "SupplyDelivery")
}

/// Auto-detect and load raw Java Synthea v4.0.0 patients from:
/// - a multi-shard parent directory (e.g. `raw-shards/shard_00..shard_19/fhir/*.ndjson.gz`), loaded in parallel with Rayon
/// - a `BulkNdjson` directory (e.g. `raw/fhir/` containing `Patient.ndjson[.gz]`, `Observation.ndjson[.gz]`, ...)
/// - a `Bundle` JSON directory (containing per-patient `*.json` transaction bundles)
/// - a single `Bundle` JSON file or single `.ndjson` / `.ndjson.gz` file.
pub fn load_raw_patients(input: &Path, max_patients: usize) -> Result<Vec<RawPatientChart>, String> {
    if input.is_file() {
        let lower = input
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower.ends_with(".json") {
            let vals = read_bundle_or_array(input)?;
            return Ok(partition_resources_by_patient(vals, max_patients));
        }
        let mut vals = Vec::new();
        stream_ndjson_file(input, &mut |v| vals.push(v))?;
        return Ok(partition_resources_by_patient(vals, max_patients));
    }

    let search_dir = if input.join("fhir").is_dir() {
        input.join("fhir")
    } else {
        input.to_path_buf()
    };

    let mut ndjson_files = Vec::new();
    let mut json_files = Vec::new();
    let mut sub_dirs = Vec::new();
    for entry in fs::read_dir(&search_dir)
        .map_err(|e| format!("Failed to read dir {}: {e}", search_dir.display()))?
    {
        let p = entry.map_err(|e| e.to_string())?.path();
        if p.is_dir() {
            let dname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            if !dname.starts_with('.') && !dname.ends_with(".tmp") {
                sub_dirs.push(p);
            }
            continue;
        }
        if !p.is_file() {
            continue;
        }
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name.starts_with("claim.")
            || name.starts_with("explanationofbenefit.")
            || name.starts_with("supplydelivery.")
        {
            continue;
        }
        if name.ends_with(".ndjson")
            || name.ends_with(".ndjson.gz")
            || name.ends_with(".jsonl")
            || name.ends_with(".jsonl.gz")
        {
            ndjson_files.push(p);
        } else if name.ends_with(".json")
            && name != "parameters.json"
            && name != "manifest.json"
            && !name.ends_with("provenance.json")
        {
            json_files.push(p);
        }
    }
    ndjson_files.sort();
    json_files.sort();
    sub_dirs.sort();

    if !ndjson_files.is_empty() {
        load_bulk_ndjson_dir(&ndjson_files, max_patients)
    } else if !json_files.is_empty() {
        load_bundle_json_dir(&json_files, max_patients)
    } else if !sub_dirs.is_empty() {
        // Multi-shard parallel load (each shard partitions its own BulkNdjson independently
        // so shared Organization/Practitioner references stay shard-local with zero collisions).
        let shard_results: Result<Vec<Vec<RawPatientChart>>, String> = sub_dirs
            .par_iter()
            .map(|sd| load_raw_patients(sd, 0))
            .collect();
        let shard_lists = shard_results?;
        let mut seen: AHashSet<String> = AHashSet::new();
        let mut combined: Vec<RawPatientChart> = Vec::new();
        for list in shard_lists {
            for chart in list {
                if seen.insert(chart.patient_id.clone()) {
                    combined.push(chart);
                }
            }
        }
        select_preferred_patients(combined, max_patients)
    } else {
        Err(format!(
            "No FHIR NDJSON, Bundle JSON, or shard subdirectories found in {}",
            search_dir.display()
        ))
    }
}

fn load_bulk_ndjson_dir(
    files: &[PathBuf],
    max_patients: usize,
) -> Result<Vec<RawPatientChart>, String> {
    let per_file: Result<Vec<Vec<Value>>, String> = files
        .par_iter()
        .map(|f| {
            let mut vals = Vec::new();
            stream_ndjson_file(f, &mut |v| {
                let rt = v
                    .get("resourceType")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if !rt.is_empty() && !is_excluded_billing_type(rt) {
                    vals.push(v);
                }
            })?;
            Ok(vals)
        })
        .collect();
    let per_file = per_file?;
    let total: usize = per_file.iter().map(Vec::len).sum();
    let mut all_vals = Vec::with_capacity(total);
    for mut v in per_file {
        all_vals.append(&mut v);
    }
    Ok(partition_resources_by_patient(all_vals, max_patients))
}

fn load_bundle_json_dir(
    files: &[PathBuf],
    max_patients: usize,
) -> Result<Vec<RawPatientChart>, String> {
    // Separate shared hospital/practitioner bundles from per-patient bundles.
    let mut shared_resources = Vec::new();
    let mut patient_files = Vec::new();
    for f in files {
        let name = f
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name.starts_with("hospitalinformation") || name.starts_with("practitionerinformation") {
            if let Ok(vals) = read_bundle_or_array(f) {
                shared_resources.extend(vals);
            }
        } else {
            patient_files.push(f);
        }
    }

    let mut shared_by_ref: AHashMap<String, Value> = AHashMap::new();
    for r in shared_resources {
        if let (Some(rt), Some(id)) = (
            r.get("resourceType").and_then(Value::as_str),
            r.get("id").and_then(Value::as_str),
        ) {
            shared_by_ref.insert(format!("{rt}/{id}"), r);
        }
    }

    let mut charts = Vec::new();
    for f in patient_files {
        let Ok(vals) = read_bundle_or_array(f) else {
            continue;
        };
        let filtered: Vec<Value> = vals
            .into_iter()
            .filter(|v| {
                v.get("resourceType")
                    .and_then(Value::as_str)
                    .is_some_and(|rt| !is_excluded_billing_type(rt))
            })
            .collect();
        let pid_opt = filtered.iter().find_map(|v| {
            if v.get("resourceType").and_then(Value::as_str) == Some("Patient") {
                v.get("id").and_then(Value::as_str).map(str::to_string)
            } else {
                None
            }
        });
        let Some(pid) = pid_opt else {
            continue;
        };
        // Attach referenced shared practitioners/organizations if present.
        let mut resources = filtered;
        let mut existing: AHashSet<String> = resources
            .iter()
            .filter_map(|v| {
                Some(format!(
                    "{}/{}",
                    v.get("resourceType")?.as_str()?,
                    v.get("id")?.as_str()?
                ))
            })
            .collect();
        let mut ref_buf = Vec::new();
        for r in &resources {
            collect_raw_references(r, &mut ref_buf);
        }
        for raw_ref in ref_buf {
            if let Some(parsed) = ResourceRef::parse(&raw_ref) {
                let canon = parsed.canonical();
                if !existing.contains(&canon) {
                    if let Some(shared) = shared_by_ref.get(&canon) {
                        existing.insert(canon);
                        resources.push(shared.clone());
                    }
                }
            }
        }
        charts.push(RawPatientChart {
            patient_id: pid,
            resources,
        });
    }

    select_preferred_patients(charts, max_patients)
}

fn partition_resources_by_patient(
    resources: Vec<Value>,
    max_patients: usize,
) -> Vec<RawPatientChart> {
    let mut by_key: AHashMap<String, usize> = AHashMap::with_capacity(resources.len());
    let mut per_patient: AHashMap<String, Vec<usize>> = AHashMap::new();
    let mut all_refs: Vec<Vec<String>> = Vec::with_capacity(resources.len());

    for (i, v) in resources.iter().enumerate() {
        let Some(rt_s) = v.get("resourceType").and_then(Value::as_str) else {
            all_refs.push(Vec::new());
            continue;
        };
        let Some(id_s) = v.get("id").and_then(Value::as_str) else {
            all_refs.push(Vec::new());
            continue;
        };
        let key = format!("{rt_s}/{id_s}");
        by_key.insert(key, i);
        let rt = ResourceType::from_str_name(rt_s);
        let mut refs = Vec::new();
        collect_raw_references(v, &mut refs);
        if let Some(pat) = extract_patient_ref(&rt, v) {
            if let Some(pid) = pat.strip_prefix("Patient/") {
                per_patient.entry(pid.to_string()).or_default().push(i);
            }
        }
        all_refs.push(refs);
    }

    let mut pids: Vec<String> = per_patient.keys().cloned().collect();
    pids.sort();

    let mut charts = Vec::with_capacity(pids.len());
    for pid in pids {
        let Some(initial) = per_patient.get(&pid) else {
            continue;
        };
        let mut included: AHashSet<usize> = initial.iter().copied().collect();
        let mut queue: VecDeque<usize> = initial.iter().copied().collect();
        while let Some(i) = queue.pop_front() {
            for raw_ref in &all_refs[i] {
                let Some(parsed) = ResourceRef::parse(raw_ref) else {
                    continue;
                };
                if parsed.resource_type == "Patient" && parsed.id != pid {
                    continue;
                }
                if let Some(&target_idx) = by_key.get(&parsed.canonical()) {
                    if included.insert(target_idx) {
                        queue.push_back(target_idx);
                    }
                }
            }
        }
        let mut idxs: Vec<usize> = included.into_iter().collect();
        idxs.sort_unstable();
        let pat_resources: Vec<Value> = idxs.into_iter().map(|i| resources[i].clone()).collect();
        charts.push(RawPatientChart {
            patient_id: pid,
            resources: pat_resources,
        });
    }

    select_preferred_patients(charts, max_patients).unwrap_or_default()
}

/// Prefer alive multimorbid patients deterministically when trimming `synthea-rs` output
/// (which emits alive + deceased overflow patients) down to `max_patients`.
fn select_preferred_patients(
    mut charts: Vec<RawPatientChart>,
    max_patients: usize,
) -> Result<Vec<RawPatientChart>, String> {
    charts.sort_by(|a, b| {
        let a_alive = !patient_is_deceased(&a.resources);
        let b_alive = !patient_is_deceased(&b.resources);
        b_alive
            .cmp(&a_alive)
            .then_with(|| a.patient_id.cmp(&b.patient_id))
    });
    if max_patients > 0 && charts.len() > max_patients {
        charts.truncate(max_patients);
    }
    // Final stable sort by patient_id for deterministic splits & seeds
    charts.sort_by(|a, b| a.patient_id.cmp(&b.patient_id));
    Ok(charts)
}

fn patient_is_deceased(resources: &[Value]) -> bool {
    resources.iter().any(|r| {
        r.get("resourceType").and_then(Value::as_str) == Some("Patient")
            && (r.get("deceasedDateTime").is_some()
                || r.get("deceasedBoolean").and_then(Value::as_bool) == Some(true))
    })
}

pub fn read_bundle_or_array(path: &Path) -> Result<Vec<Value>, String> {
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
                                    if res_obj.get("id").and_then(Value::as_str).is_none() {
                                        if let Some(u) =
                                            full_url.and_then(|fu| fu.strip_prefix("urn:uuid:"))
                                        {
                                            res_obj
                                                .insert("id".into(), Value::String(u.to_string()));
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
                        rewrite_urn_uuid_refs(res, &full_url_map, &uuid_to_ref);
                    }
                }
                Ok(out)
            } else if obj.contains_key("resourceType") {
                Ok(vec![val])
            } else {
                Err(format!(
                    "JSON in {} is neither Bundle nor FHIR resource",
                    path.display()
                ))
            }
        }
        _ => Err(format!("Unsupported top-level JSON in {}", path.display())),
    }
}

fn rewrite_urn_uuid_refs(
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
                rewrite_urn_uuid_refs(v, full_url_map, uuid_to_ref);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                rewrite_urn_uuid_refs(item, full_url_map, uuid_to_ref);
            }
        }
        _ => {}
    }
}

pub fn stream_ndjson_file(path: &Path, sink: &mut impl FnMut(Value)) -> Result<(), String> {
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let file = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    if lower.ends_with(".gz") {
        let mut reader = BufReader::with_capacity(1 << 16, GzDecoder::new(file));
        let mut line = String::new();
        while reader.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
            let t = line.trim();
            if !t.is_empty() {
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    if v.is_object() {
                        sink(v);
                    }
                }
            }
            line.clear();
        }
    } else {
        let mut reader = BufReader::with_capacity(1 << 16, file);
        let mut line = String::new();
        while reader.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
            let t = line.trim();
            if !t.is_empty() {
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    if v.is_object() {
                        sink(v);
                    }
                }
            }
            line.clear();
        }
    }
    Ok(())
}

pub fn write_ndjson(path: &Path, values: &[Value]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    if lower.ends_with(".gz") {
        let enc = GzEncoder::new(f, Compression::fast());
        let mut w = BufWriter::with_capacity(1 << 16, enc);
        for v in values {
            serde_json::to_writer(&mut w, v).map_err(|e| e.to_string())?;
            w.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        let enc = w.into_inner().map_err(|e| e.to_string())?;
        enc.finish().map_err(|e| e.to_string())?;
    } else {
        let mut w = BufWriter::with_capacity(1 << 16, f);
        for v in values {
            serde_json::to_writer(&mut w, v).map_err(|e| e.to_string())?;
            w.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub fn write_jsonl<T: serde::Serialize>(path: &Path, items: &[T]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 16, f);
    for item in items {
        serde_json::to_writer(&mut w, item).map_err(|e| e.to_string())?;
        w.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}
