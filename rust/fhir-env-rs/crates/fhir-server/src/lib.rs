pub mod engine;
pub mod params;
pub mod profile;
pub mod projection;
pub mod write_overlay;

pub use engine::{
    bundle_next_url, EffectiveScope, FhirResponse, FhirSession, ServerAuditEvent, SessionSnapshot,
};
pub use params::{
    normalize_patient_target, parse_query_pairs, split_fhir_or_values, split_token_needle,
    supported_params, token_pair_matches, ParamKind, ParamSpec,
};
pub use profile::{ProfileKnobs, ServerProfileKind, SplitMix64, UnknownParamBehavior};
pub use projection::{project_payload, SummaryMode};
pub use write_overlay::{
    flatten_json_strings_lower, FormularyRule, FormularyStatus, WriteOverlay, WritePolicy,
    WriteRecord,
};

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use fhir_core::{load_from_values, ChartIndex, LoadOptions, TemporalClipPolicy, TemporalMask};
    use serde_json::json;
    use std::sync::Arc;

    fn sample_chart() -> Arc<ChartIndex> {
        let note_b64 = base64::engine::general_purpose::STANDARD
            .encode("ADMISSION H&P: Patient held metoprolol 25 mg BID due to bradycardia.");
        let resources = vec![
            json!({
                "resourceType": "Patient",
                "id": "p1",
                "name": [{"family": "Smith", "given": ["Jane", "Marie"]}],
                "gender": "female",
                "birthDate": "1960-05-12",
                "identifier": [{"system": "http://hospital.org/mrn", "value": "MRN-1001"}],
                "meta": {"versionId": "1", "tag": [{"system": "http://synthetic-hospital.local/origin", "code": "origin-gold"}]}
            }),
            json!({
                "resourceType": "Encounter",
                "id": "enc1",
                "status": "finished",
                "subject": {"reference": "Patient/p1"},
                "period": {
                    "start": "2180-06-25T10:00:00-04:00",
                    "end": "2180-06-30T14:00:00-04:00"
                }
            }),
            json!({
                "resourceType": "Observation",
                "id": "obs-hgb-1",
                "status": "final",
                "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}], "text": "Hemoglobin"},
                "subject": {"reference": "Patient/p1"},
                "encounter": {"reference": "Encounter/enc1"},
                "effectiveDateTime": "2180-06-26T08:00:00-04:00",
                "valueQuantity": {"value": 11.4, "unit": "g/dL", "system": "http://unitsofmeasure.org", "code": "g/dL"}
            }),
            json!({
                "resourceType": "Observation",
                "id": "obs-err",
                "status": "entered-in-error",
                "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
                "subject": {"reference": "Patient/p1"},
                "effectiveDateTime": "2180-06-26T09:00:00-04:00",
                "valueQuantity": {"value": 4.1, "unit": "g/dL"}
            }),
            json!({
                "resourceType": "Observation",
                "id": "obs-future",
                "status": "final",
                "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0", "display": "Creatinine"}]},
                "subject": {"reference": "Patient/p1"},
                "effectiveDateTime": "2180-07-10T08:00:00-04:00",
                "valueQuantity": {"value": 2.9, "unit": "mg/dL"}
            }),
            json!({
                "resourceType": "Medication",
                "id": "med-metoprolol",
                "code": {"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "866924", "display": "Metoprolol"}]}
            }),
            json!({
                "resourceType": "MedicationRequest",
                "id": "mr1",
                "status": "active",
                "intent": "order",
                "subject": {"reference": "Patient/p1"},
                "authoredOn": "2180-06-25T12:00:00-04:00",
                "medicationReference": {"reference": "Medication/med-metoprolol"}
            }),
            json!({
                "resourceType": "DocumentReference",
                "id": "doc1",
                "status": "current",
                "docStatus": "final",
                "type": {"coding": [{"system": "http://loinc.org", "code": "34117-2", "display": "History and physical note"}]},
                "category": [{"coding": [{"code": "clinical-note"}]}],
                "subject": {"reference": "Patient/p1"},
                "date": "2180-06-26T12:00:00-04:00",
                "content": [{"attachment": {"contentType": "text/plain", "data": note_b64}}]
            }),
            json!({
                "resourceType": "Provenance",
                "id": "prov1",
                "recorded": "2180-06-26T12:05:00-04:00",
                "target": [{"reference": "Observation/obs-hgb-1"}]
            }),
        ];
        Arc::new(load_from_values(resources, &LoadOptions::default()))
    }

    #[test]
    fn hapi_stock_elements_summary_revinclude_and_no_medref_shortcut() {
        let chart = sample_chart();
        let mask = TemporalMask::parse("2180-06-28", TemporalClipPolicy::ClipFutureEnd);
        let mut sess = FhirSession::new(
            chart,
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            mask,
            vec![],
            40,
            1,
        );

        // Origin tag stripped & realistic version seeded (B-14)
        let pat_resp = sess.request("GET", "Patient/p1");
        assert_eq!(pat_resp.status, 200);
        assert!(pat_resp.body["meta"].get("tag").is_none());

        // Patient?name=Jane Smith works without `text` (B-11)
        let name_resp = sess.request("GET", "Patient?name=Jane+Smith");
        assert_eq!(name_resp.status, 200);
        assert_eq!(name_resp.body["entry"].as_array().unwrap().len(), 1);

        // Future record hidden by `as_of` both on direct GET and search!
        assert_eq!(sess.request("GET", "Observation/obs-future").status, 404);
        let obs_all = sess.request("GET", "Observation?subject=Patient/p1");
        assert_eq!(obs_all.status, 200);
        assert_eq!(obs_all.body["total"], 2); // obs-hgb-1 + obs-err (entered-in-error returned to provider!)

        // Straddling encounter clipped by `TemporalClipPolicy::ClipFutureEnd`!
        let enc_resp = sess.request("GET", "Encounter/enc1");
        assert_eq!(enc_resp.body["status"], "in-progress");
        assert!(enc_resp.body["period"].get("end").is_none());

        // `_elements` projects fields + sets SUBSETTED tag + restricts exposed_fields
        let el_resp = sess.request(
            "GET",
            "Observation?patient=p1&code=718-7&_elements=status,code",
        );
        assert_eq!(el_resp.status, 200);
        let first_res = &el_resp.body["entry"][0]["resource"];
        assert!(first_res.get("valueQuantity").is_none());
        assert!(first_res.get("status").is_some());
        let last_ev = sess.events.last().unwrap();
        assert!(!last_ev.exposed_fields["Observation/obs-hgb-1"]
            .contains(&"valueQuantity".to_string()));

        // `_summary=count` exposes zero resources
        let cnt_resp = sess.request("GET", "Observation?patient=p1&_summary=count");
        assert_eq!(cnt_resp.body["total"], 2);
        assert!(cnt_resp.body["entry"].as_array().unwrap().is_empty());
        assert!(sess.events.last().unwrap().returned_refs.is_empty());

        // `_revinclude=Provenance:target` returns Provenance/prov1
        let rev_resp = sess.request(
            "GET",
            "Observation?patient=p1&_id=obs-hgb-1&_revinclude=Provenance:target",
        );
        let entries = rev_resp.body["entry"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1]["resource"]["resourceType"], "Provenance");

        // B-14: MedicationRequest?code=866924 MUST NOT silently resolve medicationReference!
        let mr_shortcut = sess.request("GET", "MedicationRequest?patient=p1&code=866924");
        assert_eq!(mr_shortcut.body["entry"].as_array().unwrap().len(), 0);
        // Instead, `_include=MedicationRequest:medication` brings the Medication cleanly!
        let mr_inc = sess.request(
            "GET",
            "MedicationRequest?patient=p1&_include=MedicationRequest:medication",
        );
        assert_eq!(mr_inc.body["entry"].as_array().unwrap().len(), 2);

        // Read-only enforcement returns 405
        assert_eq!(sess.request("POST", "Observation").status, 405);
        assert_eq!(sess.blocked_attempts, 1);
    }

    #[test]
    fn epic_like_rules_4111_4112_4122_two_hop_binary_and_page_total() {
        let chart = sample_chart();
        let knobs = ProfileKnobs::deterministic_default(ServerProfileKind::EpicLike);
        let mut sess = FhirSession::new(
            chart,
            ServerProfileKind::EpicLike,
            knobs,
            None,
            vec![],
            40,
            2,
        );

        // Epic has no MedicationStatement (doc: EHR search environment design.md)
        assert_eq!(sess.request("GET", "MedicationStatement?patient=p1").status, 404);

        // Epic Labs API forbids BOTH category=laboratory AND code (error 4112)
        let both = sess.request(
            "GET",
            "Observation?patient=p1&category=laboratory&code=718-7",
        );
        assert_eq!(both.status, 400);
        assert_eq!(both.body["issue"][0]["details"]["coding"][0]["code"], "4112");

        // Epic Observation requires category or code (error 4111)
        let bare = sess.request("GET", "Observation?patient=p1");
        assert_eq!(bare.status, 400);
        assert_eq!(bare.body["issue"][0]["details"]["coding"][0]["code"], "4111");

        // Epic unknown param -> 200 Bundle with warning 4122 + total == page size!
        let paged = sess.request(
            "GET",
            "Observation?patient=p1&category=laboratory&bogus=1&_count=1",
        );
        assert_eq!(paged.status, 200);
        assert_eq!(paged.body["total"], 1); // page size, NOT 3!
        let entries = paged.body["entry"].as_array().unwrap();
        assert_eq!(entries.len(), 2); // 1 match + 1 warning OperationOutcome
        assert_eq!(entries[1]["search"]["mode"], "outcome");
        assert_eq!(entries[1]["resource"]["issue"][0]["details"]["coding"][0]["code"], "4122");

        // Epic two-hop DocumentReference -> Binary
        let docs = sess.request("GET", "DocumentReference?patient=p1&category=clinical-note");
        assert_eq!(docs.status, 200);
        let att = &docs.body["entry"][0]["resource"]["content"][0]["attachment"];
        assert!(att.get("data").is_none());
        let bin_url = att["url"].as_str().unwrap().to_string();
        assert!(bin_url.starts_with("Binary/"));
        let bin_resp = sess.request("GET", &bin_url);
        assert_eq!(bin_resp.status, 200);
        assert_eq!(bin_resp.body["resourceType"], "Binary");
    }

    #[test]
    fn oracle_like_silent_category_drops_code_no_total_and_paging() {
        let chart = sample_chart();
        let knobs = ProfileKnobs::deterministic_default(ServerProfileKind::OracleLike);
        let mut sess = FhirSession::new(
            chart,
            ServerProfileKind::OracleLike,
            knobs,
            None,
            vec![],
            40,
            3,
        );

        // Oracle requires patient/subject/_id
        assert_eq!(sess.request("GET", "Observation?category=laboratory").status, 400);

        // Oracle SILENT TRAP: `category` + `code=NONEXISTENT` silently ignores `code` and returns ALL labs!
        let trap = sess.request(
            "GET",
            "Observation?patient=p1&category=laboratory&code=99999-9&_count=2",
        );
        assert_eq!(trap.status, 200);
        assert!(trap.body.get("total").is_none()); // Oracle omits Bundle.total!
        assert_eq!(trap.body["entry"].as_array().unwrap().len(), 2);
        // Newest-first sort puts obs-future (2180-07-10) first!
        assert_eq!(trap.body["entry"][0]["resource"]["id"], "obs-future");
        // Hidden EffectiveScope accurately reflects that `code` was NOT applied!
        let ev1 = sess.events.last().unwrap().clone();
        assert!(!ev1.page_exhausted);
        assert_eq!(ev1.ground_truth_total, Some(3));
        assert!(!ev1
            .effective_scope
            .unwrap()
            .applied_filters
            .iter()
            .any(|(k, _)| k == "code"));

        // Follow pageContext cursor to exhaust all pages
        let next = bundle_next_url(&trap.body).unwrap().to_string();
        assert!(next.contains("pageContext="));
        let page2 = sess.request("GET", &next);
        assert_eq!(page2.status, 200);
        assert_eq!(page2.body["entry"].as_array().unwrap().len(), 1);
        assert!(bundle_next_url(&page2.body).is_none());
        let ev2 = sess.events.last().unwrap();
        assert!(ev2.page_exhausted);
        assert!(ev2.returned_all_matches);
    }

    #[test]
    fn token_system_pipe_and_missing_modifiers_fixed() {
        let chart = sample_chart();
        let mut knobs = ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock);
        knobs.hapi_missing_enabled = true;
        let mut sess = FhirSession::new(
            chart,
            ServerProfileKind::HapiStock,
            knobs,
            None,
            vec![],
            40,
            4,
        );
        // Absolute URL in path part MUST be rejected (400), while `http://loinc.org|...` in query works!
        assert_eq!(
            sess.request("GET", "http://evil.example/Observation?patient=p1").status,
            400
        );
        let loinc_exact = sess.request("GET", "Observation?patient=p1&code=http://loinc.org|718-7");
        assert_eq!(loinc_exact.status, 200);
        assert_eq!(loinc_exact.body["total"], 2);
        // `system|` matches all LOINC observations (B-09)
        let by_sys = sess.request("GET", "Observation?patient=p1&code=http://loinc.org|");
        assert_eq!(by_sys.body["total"], 3);
        // `|code` matches ONLY system-less codes (none of our LOINC obs lack a system -> 0!) (B-09)
        let no_sys = sess.request("GET", "Observation?patient=p1&code=|718-7");
        assert_eq!(no_sys.body["total"], 0);
        // `:missing` on `date` checks ACTUAL effectiveDateTime, not `resource["date"]` (B-10)!
        let missing_date = sess.request("GET", "Observation?patient=p1&date:missing=true");
        assert_eq!(missing_date.body["total"], 0);
        let present_date = sess.request("GET", "Observation?patient=p1&date:missing=false");
        assert_eq!(present_date.body["total"], 3);

        // Control chars rejected with 400 (even trailing \n or embedded \x07)
        assert_eq!(sess.request("GET", "Patient/p1\n").status, 400);
        assert_eq!(sess.request("GET", "Patient?name=Jane\x07").status, 400);
    }

    #[test]
    fn standalone_binary_read_and_decode_document_audit_enforced() {
        let bin_b64 = base64::engine::general_purpose::STANDARD.encode("Standalone radiology PDF text");
        let chart = Arc::new(load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1"}),
                json!({
                    "resourceType": "Binary",
                    "id": "real-bin-1",
                    "contentType": "text/plain",
                    "data": bin_b64
                }),
            ],
            &LoadOptions::default(),
        ));
        let mut sess = FhirSession::new(
            chart,
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            2,
            5,
        );
        // Standalone real Binary is readable via GET Binary/real-bin-1 AND decode_document!
        let r1 = sess.request("GET", "Binary/real-bin-1");
        assert_eq!(r1.status, 200);
        assert_eq!(r1.body["id"], "real-bin-1");

        let (ct, text, ref_id) = sess.decode_document("Binary/real-bin-1").expect("decode real Binary");
        assert_eq!(ct, "text/plain");
        assert_eq!(text, "Standalone radiology PDF text");
        assert_eq!(ref_id, "Binary/real-bin-1");
        // Emitted ServerAuditEvent + incremented call_count
        assert_eq!(sess.call_count, 2);
        assert_eq!(sess.events.len(), 2);
        assert_eq!(sess.events[1].returned_refs, vec!["Binary/real-bin-1"]);

        // 3rd call exceeds max_calls=2 -> 429 throttled!
        let err = sess.decode_document("Binary/real-bin-1").unwrap_err();
        assert_eq!(err.status, 429);
    }

    #[test]
    fn live_stock_hapi_v760_r4_conformance_regressions() {
        // Regression suite anchored directly in live stock HAPI FHIR R4 v7.6.0 responses
        // (verified against synthea-pilot-100 + mimic-demo-v0.2).
        let chart = sample_chart();
        let mut sess = FhirSession::new(
            chart,
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            7,
        );

        // 1. FHIR R4 §3.1.1.3.4.5: `_count=0` returns HTTP 200 searchset Bundle with total & 0 entries
        //    (live HAPI v7.6.0: HTTP 200 Bundle total=N entry=[], NOT HTTP 400).
        let c0 = sess.request("GET", "Observation?patient=p1&_count=0");
        assert_eq!(c0.status, 200);
        assert_eq!(c0.body["resourceType"], "Bundle");
        assert_eq!(c0.body["total"], 3);
        assert!(c0.body["entry"].as_array().unwrap().is_empty());
        assert!(sess.events.last().unwrap().returned_refs.is_empty());

        // 2. FHIR R4 isSummary=true projections verified against live HAPI v7.6.0:
        //    Observation excludes `category` and `interpretation`; Encounter excludes `period`.
        let sum = sess.request("GET", "Observation/obs-hgb-1?_summary=true");
        assert_eq!(sum.status, 200);
        assert!(sum.body.get("category").is_none());
        assert!(sum.body.get("interpretation").is_none());
        assert!(sum.body.get("code").is_some());
        assert!(sum.body.get("valueQuantity").is_some());
        let enc_sum = sess.request("GET", "Encounter/enc1?_summary=true");
        assert_eq!(enc_sum.status, 200);
        assert!(enc_sum.body.get("period").is_none());
        assert!(enc_sum.body.get("status").is_some());

        // 3. FHIR R4 §3.1.1.3.2: `eq` on a multi-day Encounter period (2180-06-25..2180-06-30)
        //    requires the search range to fully contain the target range
        //    (live HAPI v7.6.0 `Encounter?patient=p1&date=2180-06-25` -> 0 matches;
        //    `date=2180-06` -> 1 match; `date=ge2180-06-25` -> 1 match).
        let enc_eq_day = sess.request("GET", "Encounter?patient=p1&date=2180-06-25");
        assert_eq!(enc_eq_day.status, 200);
        assert_eq!(enc_eq_day.body["entry"].as_array().unwrap().len(), 0);
        let enc_eq_month = sess.request("GET", "Encounter?patient=p1&date=2180-06");
        assert_eq!(enc_eq_month.status, 200);
        assert_eq!(enc_eq_month.body["entry"].as_array().unwrap().len(), 1);
        let enc_ge_day = sess.request("GET", "Encounter?patient=p1&date=ge2180-06-25");
        assert_eq!(enc_ge_day.status, 200);
        assert_eq!(enc_ge_day.body["entry"].as_array().unwrap().len(), 1);

        // 4. Live stock HAPI v7.6.0 enables both `:missing` and token `:text` by default.
        let miss = sess.request("GET", "Observation?patient=p1&date:missing=true");
        assert_eq!(miss.status, 200);
        assert_eq!(miss.body["total"], 0);
        let txt = sess.request("GET", "Observation?patient=p1&code:text=Hemoglobin");
        assert_eq!(txt.status, 200);
        assert_eq!(txt.body["total"], 2);
    }

    #[test]
    fn patient_subject_fast_path_modifiers_and_repeated_and_semantics() {
        let chart = Arc::new(load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1", "identifier": [{"value": "MRN-1"}]}),
                json!({"resourceType": "Patient", "id": "p2", "identifier": [{"value": "MRN-2"}]}),
                json!({
                    "resourceType": "Observation",
                    "id": "o1",
                    "status": "final",
                    "subject": {"reference": "Patient/p1"},
                    "code": {"coding": [{"code": "718-7"}]},
                    "meta": {"lastUpdated": "2180-06-26T10:00:00Z"}
                }),
                json!({
                    "resourceType": "Observation",
                    "id": "o2",
                    "status": "final",
                    "subject": {"reference": "Patient/p2"},
                    "code": {"coding": [{"code": "718-7"}]}
                }),
            ],
            &LoadOptions::default(),
        ));
        let mut sess = FhirSession::new(
            chart,
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            10,
        );

        // P0: `patient:not=p1` MUST return p2's observation and NOT set EffectiveScope.patient_ref = Some("Patient/p1")!
        let r_not = sess.request("GET", "Observation?patient:not=p1");
        assert_eq!(r_not.status, 200);
        assert_eq!(r_not.body["total"], 1);
        assert_eq!(r_not.body["entry"][0]["resource"]["id"], "o2");
        assert!(sess.events.last().unwrap().effective_scope.as_ref().unwrap().patient_ref.is_none());

        // P0: `patient:missing=false` MUST return both observations (NOT look up Patient/false)!
        let r_miss = sess.request("GET", "Observation?patient:missing=false");
        assert_eq!(r_miss.status, 200);
        assert_eq!(r_miss.body["total"], 2);
        assert!(sess.events.last().unwrap().effective_scope.as_ref().unwrap().patient_ref.is_none());

        // P0: Repeated conflicting `patient=p1&patient=p2` and `patient=p1&subject=p2` MUST enforce logical AND -> 0!
        let r_and1 = sess.request("GET", "Observation?patient=p1&patient=p2");
        assert_eq!(r_and1.status, 200);
        assert_eq!(r_and1.body["total"], 0);
        assert!(sess.events.last().unwrap().effective_scope.as_ref().unwrap().patient_ref.is_none());

        let r_and2 = sess.request("GET", "Observation?patient=p1&subject=p2");
        assert_eq!(r_and2.status, 200);
        assert_eq!(r_and2.body["total"], 0);

        // P1: Modifiers preserved on `_id`, `_lastUpdated`, `patient.identifier`!
        let id_not = sess.request("GET", "Observation?_id:not=o1");
        assert_eq!(id_not.status, 200);
        assert_eq!(id_not.body["total"], 1);
        assert_eq!(id_not.body["entry"][0]["resource"]["id"], "o2");

        let pi_not = sess.request("GET", "Observation?patient.identifier:not=MRN-1");
        assert_eq!(pi_not.status, 200);
        assert_eq!(pi_not.body["total"], 1);
        assert_eq!(pi_not.body["entry"][0]["resource"]["id"], "o2");

        let lu_miss = sess.request("GET", "Observation?_lastUpdated:missing=true");
        assert_eq!(lu_miss.status, 200);
        assert_eq!(lu_miss.body["total"], 1);
        assert_eq!(lu_miss.body["entry"][0]["resource"]["id"], "o2");
    }

    #[test]
    fn epic_post_filter_trap_capability_statement_date_params_and_prevalidation() {
        let chart = Arc::new(load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1"}),
                json!({
                    "resourceType": "Observation",
                    "id": "o1",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "718-7"}]},
                    "subject": {"reference": "Patient/p1"},
                    "effectiveDateTime": "2180-06-26T08:00:00-04:00",
                    "valueQuantity": {"value": 11.4, "unit": "g/dL"}
                }),
                json!({
                    "resourceType": "Goal",
                    "id": "g1",
                    "lifecycleStatus": "active",
                    "subject": {"reference": "Patient/p1"},
                    "target": [{"dueDate": "2180-09-01"}]
                }),
                json!({
                    "resourceType": "ServiceRequest",
                    "id": "sr1",
                    "status": "active",
                    "intent": "order",
                    "subject": {"reference": "Patient/p1"},
                    "authoredOn": "2180-06-01",
                    "occurrencePeriod": {"start": "2180-08-05", "end": "2180-08-10"}
                }),
                json!({
                    "resourceType": "DiagnosticReport",
                    "id": "dr1",
                    "status": "final",
                    "subject": {"reference": "Patient/p1"},
                    "effectivePeriod": {"start": "2180-07-20", "end": "2180-07-20"},
                    "issued": "2180-07-25T10:00:00Z"
                }),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-noperiod",
                    "status": "current",
                    "subject": {"reference": "Patient/p1"},
                    "date": "2180-06-26T12:00:00-04:00",
                    "content": [
                        {"attachment": {"contentType": "text/plain", "title": "empty-slot"}},
                        {"attachment": {"contentType": "text/plain", "data": base64::engine::general_purpose::STANDARD.encode("Second attachment text")}}
                    ]
                }),
            ],
            &LoadOptions::default(),
        ));

        // 1. Epic trap + CapabilityStatement checks
        let mut epic = FhirSession::new(
            chart.clone(),
            ServerProfileKind::EpicLike,
            ProfileKnobs::deterministic_default(ServerProfileKind::EpicLike),
            None,
            vec![],
            40,
            11,
        );
        let meta = epic.request("GET", "metadata");
        let res_list = meta.body["rest"][0]["resource"].as_array().unwrap();
        let obs_cap = res_list.iter().find(|r| r["type"] == "Observation").unwrap();
        let obs_params: Vec<&str> = obs_cap["searchParam"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|p| p["name"].as_str())
            .collect();
        assert!(!obs_params.contains(&"value-quantity"));
        assert!(!obs_params.contains(&"based-on"));
        assert!(!obs_params.contains(&"specimen"));
        assert!(obs_cap.get("searchInclude").is_some());

        let bin_cap = res_list.iter().find(|r| r["type"] == "Binary").unwrap();
        let bin_ints: Vec<&str> = bin_cap["interaction"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|i| i["code"].as_str())
            .collect();
        assert_eq!(bin_ints, vec!["read"]);

        // Epic post-filter silent-empty trap is now LIVE!
        let trap = epic.request(
            "GET",
            "Observation?patient=p1&category=laboratory&value-quantity=gt5",
        );
        assert_eq!(trap.status, 200);
        assert_eq!(trap.body["total"], 0);
        assert!(trap.body["entry"].as_array().unwrap().is_empty());
        // Applied filters MUST record value-quantity so absence.rs cannot mistake the trap for absence!
        assert!(epic
            .events
            .last()
            .unwrap()
            .effective_scope
            .as_ref()
            .unwrap()
            .applied_filters
            .iter()
            .any(|(k, _)| k == "value-quantity"));

        // Epic invalid date prefix `ne` returns 400 even when candidates are empty!
        let bad_epic_dt = epic.request("GET", "Observation?patient=p1&code=NONE&date=ne2180-06-26");
        assert_eq!(bad_epic_dt.status, 400);

        // Multi-attachment slot alignment: content[1] rewritten to Binary/doc-noperiod-b1!
        let doc_get = epic.request("GET", "DocumentReference/doc-noperiod");
        assert_eq!(doc_get.status, 200);
        assert_eq!(
            doc_get.body["content"][1]["attachment"]["url"],
            "Binary/doc-noperiod-b1"
        );
        assert!(doc_get.body["content"][1]["attachment"].get("data").is_none());

        // 2. HAPI date search params + pre-candidate validation + scoped searchRevInclude!
        let mut hapi = FhirSession::new(
            chart,
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            12,
        );
        let hapi_meta = hapi.request("GET", "metadata");
        let hapi_res = hapi_meta.body["rest"][0]["resource"].as_array().unwrap();
        let med_cap = hapi_res.iter().find(|r| r["type"] == "Medication").unwrap();
        let med_revs: Vec<&str> = med_cap["searchRevInclude"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect();
        assert!(!med_revs.contains(&"Observation:encounter"));
        assert!(med_revs.contains(&"MedicationRequest:medication"));

        // Goal?target-date=2180-09-01
        assert_eq!(
            hapi.request("GET", "Goal?patient=p1&target-date=2180-09-01").body["total"],
            1
        );
        // ServiceRequest?occurrence filters on occurrencePeriod, NOT authoredOn!
        assert_eq!(
            hapi.request("GET", "ServiceRequest?patient=p1&occurrence=ge2180-08-05").body["total"],
            1
        );
        assert_eq!(
            hapi.request("GET", "ServiceRequest?patient=p1&occurrence=2180-06-01").body["total"],
            0
        );
        // DiagnosticReport?date checks effectivePeriod BEFORE issued!
        assert_eq!(
            hapi.request("GET", "DiagnosticReport?patient=p1&date=2180-07-20").body["total"],
            1
        );
        assert_eq!(
            hapi.request("GET", "DiagnosticReport?patient=p1&date=2180-07-25").body["total"],
            0
        );
        // DocumentReference?period:missing=true does NOT fall back to DocumentReference.date!
        assert_eq!(
            hapi.request("GET", "DocumentReference?patient=p1&period:missing=true").body["total"],
            1
        );

        // Pre-candidate validation returns 400 even when candidates are empty!
        assert_eq!(
            hapi.request("GET", "Observation?patient=p1&code=NONE&date=INVALID").status,
            400
        );
        assert_eq!(
            hapi.request("GET", "Observation?patient=p1&code=NONE&value-quantity=notnum").status,
            400
        );
        assert_eq!(
            hapi.request("GET", "Observation?patient=p1&code=NONE&date:missing=maybe").status,
            400
        );
    }

    #[test]
    fn as_of_blocks_standalone_binary_future_condition_recorded_and_future_issued_and_decode_hop() {
        let b64_future = base64::engine::general_purpose::STANDARD.encode("FUTURE SECRET NOTE");
        let b64_past = base64::engine::general_purpose::STANDARD.encode("PAST ALLOWED NOTE");
        let chart = Arc::new(load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1"}),
                json!({
                    "resourceType": "Binary",
                    "id": "bin-future",
                    "contentType": "text/plain",
                    "data": b64_future
                }),
                json!({
                    "resourceType": "Binary",
                    "id": "bin-orphan",
                    "contentType": "text/plain",
                    "data": b64_future
                }),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-future",
                    "status": "current",
                    "subject": {"reference": "Patient/p1"},
                    "date": "2180-08-05T10:00:00-04:00",
                    "content": [{"attachment": {"contentType": "text/plain", "url": "Binary/bin-future"}}]
                }),
                // A visible doc pointing via URL to a future doc's virtual binary!
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-future-inline",
                    "status": "current",
                    "subject": {"reference": "Patient/p1"},
                    "date": "2180-08-05T10:00:00-04:00",
                    "content": [{"attachment": {"contentType": "text/plain", "data": b64_future}}]
                }),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-hop-sneaky",
                    "status": "current",
                    "subject": {"reference": "Patient/p1"},
                    "date": "2180-07-20T10:00:00-04:00",
                    "content": [{"attachment": {"contentType": "text/plain", "url": "Binary/doc-future-inline-b0"}}]
                }),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-past",
                    "status": "current",
                    "subject": {"reference": "Patient/p1"},
                    "date": "2180-07-25T22:00:00-04:00",
                    "content": [{"attachment": {"contentType": "text/plain", "data": b64_past}}]
                }),
                // Condition with historical onsetDateTime but future recordedDate!
                json!({
                    "resourceType": "Condition",
                    "id": "cond-future-rec",
                    "subject": {"reference": "Patient/p1"},
                    "onsetDateTime": "2170-01-01",
                    "recordedDate": "2180-08-05"
                }),
                // Observation with past effectiveDateTime but future issued!
                json!({
                    "resourceType": "Observation",
                    "id": "obs-future-issued",
                    "status": "final",
                    "subject": {"reference": "Patient/p1"},
                    "effectiveDateTime": "2180-07-20T08:00:00-04:00",
                    "issued": "2180-08-02T09:00:00-04:00"
                }),
            ],
            &LoadOptions::default(),
        ));
        let mask = TemporalMask::parse("2180-07-25", TemporalClipPolicy::ClipFutureEnd);
        let mut sess = FhirSession::new(
            chart,
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            mask,
            vec![],
            40,
            13,
        );

        // Standalone Binary referenced by future DocumentReference -> 404!
        assert_eq!(sess.request("GET", "Binary/bin-future").status, 404);
        assert!(sess.decode_document("Binary/bin-future").is_err());
        // Unreferenced undated standalone Binary under as_of -> 404!
        assert_eq!(sess.request("GET", "Binary/bin-orphan").status, 404);
        // Sneaky URL hop to future virtual binary -> 404!
        assert!(sess.decode_document("DocumentReference/doc-hop-sneaky").is_err());
        // Evening record on as_of local calendar day -> VISIBLE!
        assert_eq!(sess.request("GET", "DocumentReference/doc-past").status, 200);
        // Future recordedDate Condition -> 404!
        assert_eq!(sess.request("GET", "Condition/cond-future-rec").status, 404);
        // Future issued Observation -> 404!
        assert_eq!(sess.request("GET", "Observation/obs-future-issued").status, 404);
    }

    #[test]
    fn three_part_includes_cursor_type_dedup_summary_read_legacy_page_and_backslash_pipe() {
        let chart = sample_chart();
        let mut hapi = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            14,
        );

        // 3-part `_include=MedicationRequest:medication:Medication` works, wrong target filtered out!
        let inc_ok = hapi.request(
            "GET",
            "MedicationRequest?patient=p1&_include=MedicationRequest:medication:Medication",
        );
        assert_eq!(inc_ok.body["entry"].as_array().unwrap().len(), 2);
        let inc_miss = hapi.request(
            "GET",
            "MedicationRequest?patient=p1&_include=MedicationRequest:medication:Patient",
        );
        assert_eq!(inc_miss.body["entry"].as_array().unwrap().len(), 1);

        // 3-part `_revinclude=Provenance:target:Observation` works on HAPI AND Oracle!
        let rev_ok = hapi.request(
            "GET",
            "Observation?patient=p1&_id=obs-hgb-1&_revinclude=Provenance:target:Observation",
        );
        assert_eq!(rev_ok.body["entry"].as_array().unwrap().len(), 2);
        let rev_miss = hapi.request(
            "GET",
            "Observation?patient=p1&_id=obs-hgb-1&_revinclude=Provenance:target:Patient",
        );
        assert_eq!(rev_miss.body["entry"].as_array().unwrap().len(), 1);

        let mut oracle = FhirSession::new(
            chart.clone(),
            ServerProfileKind::OracleLike,
            ProfileKnobs::deterministic_default(ServerProfileKind::OracleLike),
            None,
            vec![],
            40,
            15,
        );
        let ora_rev = oracle.request(
            "GET",
            "Observation?patient=p1&_id=obs-hgb-1&_revinclude=Provenance:target:Observation",
        );
        assert_eq!(ora_rev.status, 200);
        assert_eq!(ora_rev.body["entry"].as_array().unwrap().len(), 2);

        // P2: Cursor type mismatch -> 400!
        let p1 = hapi.request("GET", "Observation?patient=p1&_count=1");
        let next = bundle_next_url(&p1.body).unwrap().to_string();
        let wrong_type = next.replacen("Observation?", "Patient?", 1);
        assert_eq!(hapi.request("GET", &wrong_type).status, 400);

        // P2: Duplicate `_id=obs-hgb-1,obs-hgb-1` deduplicated!
        let dup = hapi.request("GET", "Observation?_id=obs-hgb-1,obs-hgb-1");
        assert_eq!(dup.body["total"], 1);
        assert_eq!(dup.body["entry"].as_array().unwrap().len(), 1);

        // P2: Instance read rejects `_summary=count` and `_summary=bogus` with 400!
        assert_eq!(hapi.request("GET", "Patient/p1?_summary=count").status, 400);
        assert_eq!(hapi.request("GET", "Patient/p1?_summary=bogus").status, 400);

        // P2: LegacyV06Compat multi-page `_page` sets `returned_all_matches = true` on full pagination!
        let mut legacy = FhirSession::new(
            chart,
            ServerProfileKind::LegacyV06Compat,
            ProfileKnobs::deterministic_default(ServerProfileKind::LegacyV06Compat),
            None,
            vec![],
            40,
            16,
        );
        let _lp0 = legacy.request("GET", "Observation?patient=p1&_count=1&_page=0");
        assert!(!legacy.events.last().unwrap().returned_all_matches);
        let _lp1 = legacy.request("GET", "Observation?patient=p1&_count=1&_page=1");
        assert!(!legacy.events.last().unwrap().returned_all_matches);
        let _lp2 = legacy.request("GET", "Observation?patient=p1&_count=1&_page=2");
        assert!(legacy.events.last().unwrap().returned_all_matches);

        // P2: `sys\\|code` preserves escaped backslash across split_fhir_or_values -> split_token_needle!
        let parts = split_fhir_or_values(r"sys\\|code");
        assert_eq!(parts, vec![r"sys\\|code"]);
        let (sys, code) = split_token_needle(&parts[0]);
        assert_eq!(sys.as_deref(), Some(r"sys\"));
        assert_eq!(code.as_deref(), Some("code"));
    }

    #[test]
    fn write_overlay_supports_post_put_formulary_pushback_cost_budget_and_read_after_write() {
        let chart = sample_chart();
        let mut sess = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            77,
        );
        // Default read-only blocks writes with 405
        assert_eq!(
            sess.request_with_body("POST", "MedicationRequest", Some(&json!({"resourceType": "MedicationRequest"})))
                .status,
            405
        );

        // Enable write policy with formulary restriction & cost budget
        let mut policy = WritePolicy {
            enabled: true,
            patient_id: Some("p1".into()),
            formulary_restrictions: vec![FormularyRule {
                medication_pattern: "vancomycin".into(),
                status: FormularyStatus::NonFormulary,
                message: "Restricted to ID consult approval".into(),
                preferred_alternative: Some("doxycycline 100 mg PO BID".into()),
            }],
            max_order_cost: Some(5.0),
            ..Default::default()
        };
        policy.resource_costs.insert("mri".into(), 6.0);
        sess.enable_writes(policy);

        // 1. Cross-patient write MUST be blocked (403)
        let cross = sess.request_with_body(
            "POST",
            "MedicationRequest",
            Some(&json!({
                "resourceType": "MedicationRequest",
                "status": "active",
                "intent": "order",
                "subject": {"reference": "Patient/other-pat"},
                "medicationCodeableConcept": {"text": "Doxycycline 100 mg"}
            })),
        );
        assert_eq!(cross.status, 403);

        // 2. Non-formulary drug rejected with 422 + preferred alternative
        let nf = sess.request_with_body(
            "POST",
            "MedicationRequest",
            Some(&json!({
                "resourceType": "MedicationRequest",
                "status": "active",
                "intent": "order",
                "subject": {"reference": "Patient/p1"},
                "medicationCodeableConcept": {"text": "Vancomycin 1g IV"}
            })),
        );
        assert_eq!(nf.status, 422);
        assert!(nf.body.to_string().contains("doxycycline"));

        // 3. Cost-budget overrun rejected with 422
        let costly = sess.request_with_body(
            "POST",
            "ServiceRequest",
            Some(&json!({
                "resourceType": "ServiceRequest",
                "status": "active",
                "intent": "order",
                "subject": {"reference": "Patient/p1"},
                "code": {"text": "Brain MRI with contrast"}
            })),
        );
        assert_eq!(costly.status, 422);

        // 4. Valid POST creates resource & is immediately readable via GET and search
        let created = sess.request_with_body(
            "POST",
            "MedicationRequest",
            Some(&json!({
                "resourceType": "MedicationRequest",
                "status": "active",
                "intent": "order",
                "subject": {"reference": "Patient/p1"},
                "medicationCodeableConcept": {"text": "Doxycycline 100 mg PO BID"}
            })),
        );
        assert_eq!(created.status, 201);
        let new_id = created.body["id"].as_str().unwrap().to_string();
        let read_back = sess.request("GET", &format!("MedicationRequest/{new_id}"));
        assert_eq!(read_back.status, 200);
        assert_eq!(read_back.body["medicationCodeableConcept"]["text"], "Doxycycline 100 mg PO BID");

        // 5. PUT updates existing chart resource (mr1 active -> stopped) without mutating shared chart
        let upd = sess.request_with_body(
            "PUT",
            "MedicationRequest/mr1",
            Some(&json!({
                "resourceType": "MedicationRequest",
                "id": "mr1",
                "status": "stopped",
                "intent": "order",
                "subject": {"reference": "Patient/p1"},
                "statusReason": {"text": "bradycardia"}
            })),
        );
        assert_eq!(upd.status, 200);
        assert_eq!(sess.request("GET", "MedicationRequest/mr1").body["status"], "stopped");
        // Search status=active excludes stopped mr1 and includes newly created order!
        let active_search = sess.request("GET", "MedicationRequest?patient=p1&status=active");
        assert_eq!(active_search.status, 200);
        let active_ids: Vec<&str> = active_search.body["entry"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|e| e["resource"]["id"].as_str())
            .collect();
        assert!(!active_ids.contains(&"mr1"));
        assert!(active_ids.contains(&new_id.as_str()));
        // Underlying shared Arc<ChartIndex> remains untouched!
        assert_eq!(chart.get_by_ref("MedicationRequest/mr1").unwrap().status.as_deref(), Some("active"));
    }
}
