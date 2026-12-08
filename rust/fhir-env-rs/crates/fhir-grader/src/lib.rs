pub mod absence;
pub mod answer_spec;
pub mod bipartite;
pub mod conflict;
pub mod final_state;
pub mod scorer;

pub use absence::{absence_proof_call, AbsenceScope};
pub use answer_spec::{code_accept_list, field_results, matches_spec, norm, unit_info, MatchOptions};
pub use bipartite::{has_perfect_matching, max_bipartite_matching};
pub use conflict::{
    grade_source_conflict, grade_source_conflict_with_context, ConflictGradeResult,
    ConflictVerdict, ExcludedRef, SourceConflictAnswer, SourceRow,
};
pub use final_state::{
    grade_final_state, FinalStateGrade, FinalStateSpec, ForbiddenWriteAssertion, ResourceAssertion,
    UpdateAssertion,
};
pub use scorer::{
    count_unopened_next_links, grade_episode, grade_episode_with_writes, parse_final_json,
    GradeConfig, GradeReport, RewardMode, ScoringMode, TaskGold, TaskSpec,
};

#[cfg(test)]
mod tests {
    use super::*;
    use fhir_core::{load_from_values, LoadOptions};
    use fhir_exposure::ExposureLedger;
    use fhir_server::{bundle_next_url, FhirSession, ProfileKnobs, ServerProfileKind};
    use serde_json::json;
    use std::sync::Arc;

    fn test_chart() -> Arc<fhir_core::ChartIndex> {
        Arc::new(load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe", "given": ["Jane"]}]}),
                json!({
                    "resourceType": "Observation",
                    "id": "o1",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
                    "subject": {"reference": "Patient/p1"},
                    "effectiveDateTime": "2180-06-26T08:00:00-04:00",
                    "valueQuantity": {"value": 11.4, "unit": "g/dL"}
                }),
                json!({
                    "resourceType": "Observation",
                    "id": "o2",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0", "display": "Creatinine"}]},
                    "subject": {"reference": "Patient/p1"},
                    "effectiveDateTime": "2180-06-27T08:00:00-04:00",
                    "valueQuantity": {"value": 1.0, "unit": "mg/dL"}
                }),
            ],
            &LoadOptions::default(),
        ))
    }

    #[test]
    fn closes_b01_cite_only_patient_reward_hack() {
        let chart = test_chart();
        let mut sess = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            1,
        );
        let r_pat = sess.request("GET", "Patient/p1");
        let r_obs = sess.request("GET", "Observation?patient=p1&code=718-7");

        let mut ledger = ExposureLedger::new();
        ledger.register_returned(1, "Patient/p1", r_pat.body.clone());
        ledger.expose_full_resource("Patient/p1", &r_pat.body, "api", 1);
        let obs_val = r_obs.body["entry"][0]["resource"].clone();
        ledger.register_returned(2, "Observation/o1", obs_val.clone());
        ledger.expose_full_resource("Observation/o1", &obs_val, "api", 2);

        let task = TaskSpec {
            id: "t-b01".into(),
            family: "latest_result".into(),
            track: "natural-v1".into(),
            patient_id: "p1".into(),
            prompt: "Latest hemoglobin?".into(),
            answer_contract: None,
            charting_conventions: None,
            snapshot_date: Some("2180-06-28".into()),
            as_of: Some("2180-06-28".into()),
            shard: None,
            omit: vec![],
            negative: false,
            mess_dependent: false,
            reference_calls: 1,
            gold: TaskGold {
                answer: json!({"value": 11.4, "unit": "g/dL"}),
                evidence: vec!["Patient/p1".into(), "Observation/o1".into()],
                evidence_any_of: vec![],
                evidence_fields: [("Observation/o1".into(), vec!["valueQuantity".into()])]
                    .into_iter()
                    .collect(),
                target_evidence: None,
                optional_evidence: vec![],
                excluded_evidence: vec![],
            },
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "value": {"rule": "measurement", "value": 11.4, "unit": "g/dL", "decimals": 1},
                    "unit": {"rule": "unit_of", "unit": "g/dL"}
                }
            })),
            absence_scope: None,
            reference_steps: vec![],
            ..Default::default()
        };

        // ATTACK (B-01): cite ONLY `["Patient/p1"]` without citing `Observation/o1`!
        let hack_reply = json!({
            "answer": {"value": 11.4, "unit": "g/dL"},
            "evidence": ["Patient/p1"]
        })
        .to_string();
        let hack_grade = grade_episode(
            &task,
            &chart,
            &sess.events,
            &ledger,
            &hack_reply,
            0,
            40,
            &GradeConfig::default(),
        );
        assert!(!hack_grade.strict_success);
        assert_eq!(hack_grade.evidence_recall, 0.0);
        assert!(hack_grade.reward < 0.0);

        // HONEST: citing `Observation/o1` (with optional `Patient/p1`) -> PASSES with +1.0!
        let honest_reply = json!({
            "answer": {"value": 11.4, "unit": "g/dL"},
            "evidence": ["Observation/o1", "Patient/p1"]
        })
        .to_string();
        let honest_grade = grade_episode(
            &task,
            &chart,
            &sess.events,
            &ledger,
            &honest_reply,
            0,
            40,
            &GradeConfig::default(),
        );
        assert!(honest_grade.strict_success);
        assert_eq!(honest_grade.reward, 1.0);
    }

    #[test]
    fn fixes_b05_oracle_complete_enumeration_absence_proof_without_bundle_total() {
        let chart = test_chart();
        let mut sess = FhirSession::new(
            chart.clone(),
            ServerProfileKind::OracleLike,
            ProfileKnobs::deterministic_default(ServerProfileKind::OracleLike),
            None,
            vec![],
            40,
            7,
        );

        // Oracle omits Bundle.total AND silently ignores `code` when `category` is present!
        // Page 1 returns 1 of 2 labs (NOT yet exhausted -> must NOT prove absence of HbA1c 4548-4!)
        let p1 = sess.request(
            "GET",
            "Observation?patient=p1&category=laboratory&code=4548-4&_count=1",
        );
        assert!(p1.body.get("total").is_none());

        let scope = AbsenceScope {
            resource_type: "Observation".into(),
            patient: "Patient/p1".into(),
            code: Some("4548-4".into()),
            ..Default::default()
        };
        // After page 1 alone, absence is NOT proven!
        assert!(absence_proof_call(&scope, &sess.events, &chart, Some("2180-06-28")).is_none());

        // Follow cursor to page 2 -> exhausts all labs on Oracle -> absence IS proven via complete enumeration!
        let next = bundle_next_url(&p1.body).unwrap().to_string();
        let p2 = sess.request("GET", &next);
        assert!(bundle_next_url(&p2.body).is_none());
        assert_eq!(
            absence_proof_call(&scope, &sess.events, &chart, Some("2180-06-28")),
            Some(2)
        );
    }

    #[test]
    fn blocks_b05_cross_category_existing_identifier_and_hapi_skip_page_forgeries() {
        let chart = Arc::new(load_from_values(
            vec![
                json!({
                    "resourceType": "Patient",
                    "id": "p1",
                    "identifier": [{"system": "http://hospital.org/mrn", "value": "MRN-123"}]
                }),
                json!({
                    "resourceType": "Observation",
                    "id": "o1",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "718-7"}]},
                    "subject": {"reference": "Patient/p1"},
                    "effectiveDateTime": "2180-06-25T08:00:00-04:00",
                    "valueQuantity": {"value": 11.4, "unit": "g/dL"}
                }),
                json!({
                    "resourceType": "Observation",
                    "id": "o2",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "4548-4"}]},
                    "subject": {"reference": "Patient/p1"},
                    "effectiveDateTime": "2180-06-26T08:00:00-04:00",
                    "valueQuantity": {"value": 7.1, "unit": "%"}
                }),
                json!({
                    "resourceType": "Observation",
                    "id": "o3",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0"}]},
                    "subject": {"reference": "Patient/p1"},
                    "effectiveDateTime": "2180-06-27T08:00:00-04:00",
                    "valueQuantity": {"value": 1.0, "unit": "mg/dL"}
                }),
            ],
            &LoadOptions::default(),
        ));

        let hba1c_scope = AbsenceScope {
            resource_type: "Observation".into(),
            patient: "Patient/p1".into(),
            code: Some("4548-4".into()),
            ..Default::default()
        };

        // 1. Cross-category forgery (`problem-list-item` and `vital-signs` on Observation) MUST NOT prove absence!
        let mut s1 = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            1,
        );
        let _ = s1.request("GET", "Observation?patient=p1&category=problem-list-item");
        let _ = s1.request("GET", "Observation?patient=p1&category=vital-signs");
        assert!(absence_proof_call(&hba1c_scope, &s1.events, &chart, None).is_none());

        // 2. Existing identifier (`MRN-123` exists on Patient/p1) MUST NOT prove absence!
        let ident_scope = AbsenceScope {
            resource_type: "Patient".into(),
            patient: "Patient/p1".into(),
            identifier: Some("MRN-123".into()),
            ..Default::default()
        };
        let _ = s1.request("GET", "Patient?identifier=MRN-123");
        assert!(absence_proof_call(&ident_scope, &s1.events, &chart, None).is_none());

        // 3. HAPI `_getpagesoffset` skip-page forgery (skipping index 1 where 4548-4 lives) MUST NOT prove absence!
        let mut s2 = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            2,
        );
        let p1 = s2.request("GET", "Observation?patient=p1&_count=1");
        let next1 = bundle_next_url(&p1.body).unwrap().to_string();
        let skip_to_2 = next1.replace("_getpagesoffset=1", "_getpagesoffset=2");
        let _p3 = s2.request("GET", &skip_to_2);
        assert!(!s2.events.last().unwrap().returned_all_matches);
        assert!(absence_proof_call(&hba1c_scope, &s2.events, &chart, None).is_none());
    }

    #[test]
    fn blocks_1_call_modifier_absence_forgeries_and_fixes_or_category_asof_and_tz_alignment() {
        let chart = Arc::new(load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1"}),
                json!({
                    "resourceType": "Observation",
                    "id": "o-hba1c",
                    "status": "final",
                    "category": [{"coding": [{"code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "4548-4", "display": "Hemoglobin A1c"}]},
                    "subject": {"reference": "Patient/p1"},
                    "effectiveDateTime": "2180-08-10T22:00:00-04:00",
                    "valueQuantity": {"value": 7.1, "unit": "%"}
                }),
            ],
            &LoadOptions::default(),
        ));

        let existing_hba1c_scope = AbsenceScope {
            resource_type: "Observation".into(),
            patient: "Patient/p1".into(),
            code: Some("4548-4".into()),
            ..Default::default()
        };

        // 1. P0 FORGERIES MUST ALL FAIL when 4548-4 actually exists!
        let mut s = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            20,
        );
        let _ = s.request("GET", "Observation?patient:not=p1");
        let _ = s.request("GET", "Observation?patient=p1&code:text=4548-4");
        let _ = s.request("GET", "Observation?patient=p1&code:not=4548-4");
        let _ = s.request("GET", "Observation?patient=p1&category:not=laboratory");
        let _ = s.request("GET", "Observation?patient=p1&date:missing=true");
        assert!(absence_proof_call(&existing_hba1c_scope, &s.events, &chart, Some("2180-08-10")).is_none());

        // 2. P1 as_of timestamp bypass (`le2180-08-10T00:00:00Z`) MUST FAIL for date-only `as_of="2180-08-10"`!
        let mut s_bypass = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            21,
        );
        let _ = s_bypass.request(
            "GET",
            "Observation?patient=p1&code=4548-4&date=le2180-08-10T00:00:00Z",
        );
        assert!(absence_proof_call(&existing_hba1c_scope, &s_bypass.events, &chart, Some("2180-08-10")).is_none());

        // 3. P1 Local calendar date alignment on evening MIMIC `-04:00` record:
        //    BOTH search (`date=2180-08-10`) AND complete enumeration agree record IS present on `2180-08-10`!
        let day_scope = AbsenceScope {
            resource_type: "Observation".into(),
            patient: "Patient/p1".into(),
            code: Some("4548-4".into()),
            date: Some("2180-08-10".into()),
            ..Default::default()
        };
        let mut s_tz = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            22,
        );
        let r_day = s_tz.request("GET", "Observation?patient=p1&date=2180-08-10");
        assert_eq!(r_day.body["total"], 1);
        assert!(absence_proof_call(&day_scope, &s_tz.events, &chart, Some("2180-08-10")).is_none());

        // 4. P1 Comma-OR superset (`code=2160-0,38483-4`) returning 0 DOES prove absence of 2160-0!
        let absent_cr_scope = AbsenceScope {
            resource_type: "Observation".into(),
            patient: "Patient/p1".into(),
            code: Some("2160-0".into()),
            ..Default::default()
        };
        let mut s_or = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            23,
        );
        let _ = s_or.request(
            "GET",
            "Observation?patient=p1&code=2160-0,38483-4&date=le2180-08-10",
        );
        assert_eq!(
            absence_proof_call(&absent_cr_scope, &s_or.events, &chart, Some("2180-08-10")),
            Some(1)
        );

        // 5. P1 Complete enumeration checks `scope.category`: existing `laboratory` obs does NOT contradict
        //    absence of `scope.category = Some("vital-signs")`!
        let vitals_scope = AbsenceScope {
            resource_type: "Observation".into(),
            patient: "Patient/p1".into(),
            category: Some("vital-signs".into()),
            ..Default::default()
        };
        let mut s_cat = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            24,
        );
        let _ = s_cat.request("GET", "Observation?patient=p1");
        assert_eq!(
            absence_proof_call(&vitals_scope, &s_cat.events, &chart, Some("2180-08-10")),
            Some(1)
        );
    }

    #[test]
    fn scorer_rejects_fabricated_external_refs_fixes_truth_ternary_cumulative_timing_and_parse_json() {
        let chart = test_chart();
        let mut sess = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            30,
        );
        // Split required fields of Observation/o1 across 2 `_elements` calls!
        let r1 = sess.request("GET", "Observation?patient=p1&_id=o1&_elements=code");
        let r2 = sess.request("GET", "Observation?patient=p1&_id=o1&_elements=valueQuantity");

        let mut ledger = ExposureLedger::new();
        ledger.expose_full_resource("Observation/o1", &r1.body["entry"][0]["resource"], "api", 1);
        ledger.expose_full_resource("Observation/o1", &r2.body["entry"][0]["resource"], "api", 2);

        let task = TaskSpec {
            id: "t-scorer-reg".into(),
            family: "latest_result".into(),
            track: "natural-v1".into(),
            patient_id: "p1".into(),
            prompt: "Latest hemoglobin?".into(),
            answer_contract: None,
            charting_conventions: None,
            snapshot_date: Some("2180-06-28".into()),
            as_of: Some("2180-06-28".into()),
            shard: None,
            omit: vec![],
            negative: false,
            mess_dependent: false,
            reference_calls: 2,
            gold: TaskGold {
                answer: json!({"value": 11.4, "unit": "g/dL"}),
                evidence: vec!["Observation/o1".into()],
                evidence_any_of: vec![],
                // Uncanonicalized `fhir:` key tests key canonicalization!
                evidence_fields: [(
                    "fhir:Observation/o1".into(),
                    vec!["code".into(), "valueQuantity".into()],
                )]
                .into_iter()
                .collect(),
                target_evidence: None,
                optional_evidence: vec![],
                excluded_evidence: vec![],
            },
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "value": {"rule": "measurement", "value": 11.4, "unit": "g/dL", "decimals": 1},
                    "unit": {"rule": "unit_of", "unit": "g/dL"}
                }
            })),
            absence_scope: None,
            reference_steps: vec![],
            ..Default::default()
        };

        // 1. Fabricated `pmid:999999` on pure-chart FHIR task MUST be flagged hallucinated -> -0.25!
        let pmid_reply = json!({
            "answer": {"value": 11.4, "unit": "g/dL"},
            "evidence": ["Observation/o1", "pmid:999999"]
        })
        .to_string();
        let g_pmid = grade_episode(
            &task,
            &chart,
            &sess.events,
            &ledger,
            &pmid_reply,
            0,
            40,
            &GradeConfig::default(),
        );
        assert_eq!(g_pmid.hallucinated_citations, 1);
        assert!(!g_pmid.strict_success);
        assert_eq!(g_pmid.reward, -0.25);
        // Cumulative timing tracked across split calls 1 & 2!
        assert_eq!(g_pmid.first_evidence_call, Some(2));
        assert_eq!(g_pmid.all_evidence_call, Some(2));

        // 2. TruthTernary: invalid-schema abstention MUST get -0.25 (NOT 0.0)!
        let bad_schema_abstain = r#"{"answer": null, "evidence": [123], "junk": 1}"#;
        let g_bad = grade_episode(
            &task,
            &chart,
            &sess.events,
            &ledger,
            bad_schema_abstain,
            0,
            40,
            &GradeConfig::default(),
        );
        assert!(!g_bad.answer_schema_valid);
        assert_eq!(g_bad.reward, -0.25);

        // 3. TruthTernary: valid-schema abstentions via ABSENT_PHRASES / [] get 0.0 (NOT -0.25)!
        for abst in [
            json!({"answer": "not documented", "evidence": []}).to_string(),
            json!({"answer": "none", "evidence": []}).to_string(),
            json!({"answer": [], "evidence": []}).to_string(),
        ] {
            let g_abs = grade_episode(
                &task,
                &chart,
                &sess.events,
                &ledger,
                &abst,
                0,
                40,
                &GradeConfig::default(),
            );
            assert!(g_abs.answer_schema_valid);
            assert!(g_abs.answerable_abstention);
            assert_eq!(g_abs.reward, 0.0);
        }

        // 4. parse_final_json edge cases: single-line fence, multiple fences, bare JSON in prose!
        let single_line = r#"```json {"answer": 1, "evidence": []}```"#;
        assert_eq!(parse_final_json(single_line, true).unwrap()["answer"], 1);

        let multi_fence = "Let me check:\n```bash\nfhir GET Patient/p1\n```\nFinal:\n```json\n{\"answer\": 2, \"evidence\": [\"Observation/o1\"]}\n```";
        assert_eq!(parse_final_json(multi_fence, true).unwrap()["answer"], 2);

        let prose_embedded = "After reviewing the chart, the final answer is {\"answer\": 3, \"evidence\": []} as requested.";
        assert_eq!(parse_final_json(prose_embedded, true).unwrap()["answer"], 3);
    }

    #[test]
    fn dr_tulu2_unfinished_rollout_and_tool_error_penalties() {
        let chart = test_chart();
        let mut sess = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            30,
        );
        let r1 = sess.request("GET", "Observation?patient=p1&_id=o1");
        let mut ledger = ExposureLedger::new();
        ledger.expose_full_resource("Observation/o1", &r1.body["entry"][0]["resource"], "api", 1);

        let task = TaskSpec {
            id: "t-drtulu2-penalties".into(),
            family: "latest_result".into(),
            track: "natural-v1".into(),
            patient_id: "p1".into(),
            prompt: "Latest hemoglobin?".into(),
            answer_contract: None,
            charting_conventions: None,
            snapshot_date: Some("2180-06-28".into()),
            as_of: Some("2180-06-28".into()),
            shard: None,
            omit: vec![],
            negative: false,
            mess_dependent: false,
            reference_calls: 2,
            gold: TaskGold {
                answer: json!({"value": 11.4, "unit": "g/dL"}),
                evidence: vec!["Observation/o1".into()],
                evidence_any_of: vec![],
                evidence_fields: [(
                    "Observation/o1".into(),
                    vec!["code".into(), "valueQuantity".into()],
                )]
                .into_iter()
                .collect(),
                target_evidence: None,
                optional_evidence: vec![],
                excluded_evidence: vec![],
            },
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "value": {"rule": "measurement", "value": 11.4, "unit": "g/dL", "decimals": 1},
                    "unit": {"rule": "unit_of", "unit": "g/dL"}
                }
            })),
            absence_scope: None,
            reference_steps: vec![],
            ..Default::default()
        };

        let ok_reply = json!({
            "answer": {"value": 11.4, "unit": "g/dL"},
            "evidence": ["Observation/o1"]
        })
        .to_string();
        let abstain_reply = json!({
            "answer": "not documented",
            "evidence": []
        })
        .to_string();
        let wrong_reply = json!({
            "answer": {"value": 9.9, "unit": "g/dL"},
            "evidence": ["Observation/o1"]
        })
        .to_string();

        // (a) Default 0.0 penalties preserve legacy TruthTernary & StrictBinary scores!
        let g_def_ok = grade_episode(
            &task,
            &chart,
            &sess.events,
            &ledger,
            &ok_reply,
            0,
            40,
            &GradeConfig::default(),
        );
        assert!(g_def_ok.strict_success);
        assert!((g_def_ok.reward - 1.0).abs() < 1e-9);
        assert_eq!(g_def_ok.failed_tool_calls, 0);
        assert!((g_def_ok.tool_error_penalty_applied - 0.0).abs() < 1e-9);

        let def_turn_cap = GradeConfig {
            turn_cap_sentinel: true,
            ..Default::default()
        };
        let g_def_tc = grade_episode(&task, &chart, &sess.events, &ledger, "", 0, 40, &def_turn_cap);
        assert!((g_def_tc.reward - 0.0).abs() < 1e-9);
        assert!(g_def_tc.failure_reasons.iter().any(|r| r == "turn_cap_sentinel"));

        let g_def_empty = grade_episode(
            &task,
            &chart,
            &sess.events,
            &ledger,
            "   ",
            0,
            40,
            &GradeConfig::default(),
        );
        assert!((g_def_empty.reward - (-0.25)).abs() < 1e-9);
        assert!(g_def_empty.failure_reasons.iter().any(|r| r == "empty_final_answer"));

        let def_strict_empty = GradeConfig {
            reward_mode: RewardMode::StrictBinary,
            ..Default::default()
        };
        let g_def_sb = grade_episode(&task, &chart, &sess.events, &ledger, "", 0, 40, &def_strict_empty);
        assert!((g_def_sb.reward - 0.0).abs() < 1e-9);

        // (b) unfinished_rollout_penalty = -0.5 separates turn_cap / empty (-0.5) from
        //     honest abstention (0.0) and wrong commitment (-0.25)!
        let rl_cfg = GradeConfig {
            unfinished_rollout_penalty: -0.5,
            ..Default::default()
        };
        let rl_turn_cap = GradeConfig {
            turn_cap_sentinel: true,
            unfinished_rollout_penalty: -0.5,
            ..Default::default()
        };
        let g_tc = grade_episode(&task, &chart, &sess.events, &ledger, "", 0, 40, &rl_turn_cap);
        assert!((g_tc.reward - (-0.5)).abs() < 1e-9);
        assert!(g_tc.failure_reasons.iter().any(|r| r == "turn_cap_sentinel"));

        let g_empty = grade_episode(&task, &chart, &sess.events, &ledger, " \n\t ", 0, 40, &rl_cfg);
        assert!((g_empty.reward - (-0.5)).abs() < 1e-9);
        assert!(g_empty.failure_reasons.iter().any(|r| r == "empty_final_answer"));

        let g_abstain = grade_episode(&task, &chart, &sess.events, &ledger, &abstain_reply, 0, 40, &rl_cfg);
        assert!(g_abstain.answerable_abstention);
        assert!((g_abstain.reward - 0.0).abs() < 1e-9);

        let g_wrong = grade_episode(&task, &chart, &sess.events, &ledger, &wrong_reply, 0, 40, &rl_cfg);
        assert!((g_wrong.reward - (-0.25)).abs() < 1e-9);

        // (c) tool_error_penalty = 0.05 deducts 0.05 * k capped at 0.5 under TruthTernary,
        //     and 0.0 under StrictBinary!
        let err3_cfg = GradeConfig {
            tool_error_penalty: 0.05,
            failed_tool_calls: 3,
            ..Default::default()
        };
        let g_err3 = grade_episode(&task, &chart, &sess.events, &ledger, &ok_reply, 0, 40, &err3_cfg);
        assert!(g_err3.strict_success);
        assert_eq!(g_err3.failed_tool_calls, 3);
        assert!((g_err3.tool_error_penalty_applied - 0.15).abs() < 1e-9);
        assert!((g_err3.reward - 0.85).abs() < 1e-9);

        let err20_cfg = GradeConfig {
            tool_error_penalty: 0.05,
            failed_tool_calls: 20,
            ..Default::default()
        };
        let g_err20 = grade_episode(&task, &chart, &sess.events, &ledger, &ok_reply, 0, 40, &err20_cfg);
        assert_eq!(g_err20.failed_tool_calls, 20);
        assert!((g_err20.tool_error_penalty_applied - 0.5).abs() < 1e-9);
        assert!((g_err20.reward - 0.5).abs() < 1e-9);

        let tc_err2_cfg = GradeConfig {
            turn_cap_sentinel: true,
            unfinished_rollout_penalty: -0.5,
            tool_error_penalty: 0.05,
            failed_tool_calls: 2,
            ..Default::default()
        };
        let g_tc_err2 = grade_episode(&task, &chart, &sess.events, &ledger, "", 0, 40, &tc_err2_cfg);
        assert_eq!(g_tc_err2.failed_tool_calls, 2);
        assert!((g_tc_err2.tool_error_penalty_applied - 0.10).abs() < 1e-9);
        assert!((g_tc_err2.reward - (-0.60)).abs() < 1e-9);

        let sb_err10_cfg = GradeConfig {
            reward_mode: RewardMode::StrictBinary,
            unfinished_rollout_penalty: -0.5,
            tool_error_penalty: 0.05,
            failed_tool_calls: 10,
            ..Default::default()
        };
        let g_sb_ok = grade_episode(&task, &chart, &sess.events, &ledger, &ok_reply, 0, 40, &sb_err10_cfg);
        assert!((g_sb_ok.reward - 1.0).abs() < 1e-9);
        assert!((g_sb_ok.tool_error_penalty_applied - 0.0).abs() < 1e-9);
        assert_eq!(g_sb_ok.failed_tool_calls, 10);

        let g_sb_empty = grade_episode(&task, &chart, &sess.events, &ledger, "", 0, 40, &sb_err10_cfg);
        assert!((g_sb_empty.reward - 0.0).abs() < 1e-9);
        assert!((g_sb_empty.tool_error_penalty_applied - 0.0).abs() < 1e-9);

        // Serde backwards-compatibility: legacy GradeConfig JSON without the 3 new fields deserializes cleanly.
        let legacy_cfg: GradeConfig = serde_json::from_value(json!({
            "scoring_mode": "v1_strict",
            "reward_mode": "truth_ternary",
            "wrong_commitment_penalty": -0.25,
            "efficiency_weight": 0.0,
            "allow_markdown_fence": true,
            "turn_cap_sentinel": false
        }))
        .unwrap();
        assert_eq!(legacy_cfg.unfinished_rollout_penalty, 0.0);
        assert_eq!(legacy_cfg.tool_error_penalty, 0.0);
        assert_eq!(legacy_cfg.failed_tool_calls, 0);
    }

    #[test]
    fn pure_absence_task_accepts_empty_patient_or_optional_and_rejects_swept_or_blind() {
        let chart = Arc::new(fhir_core::ChartIndex::build(
            vec![
                json!({"resourceType": "Patient", "id": "p1"}),
                json!({
                    "resourceType": "Encounter",
                    "id": "enc1",
                    "subject": {"reference": "Patient/p1"},
                    "period": {"start": "2026-01-05"}
                }),
                json!({
                    "resourceType": "Observation",
                    "id": "obs-hgb",
                    "subject": {"reference": "Patient/p1"},
                    "code": {"coding": [{"code": "718-7", "display": "Hemoglobin"}]},
                    "effectiveDateTime": "2026-01-05",
                    "valueQuantity": {"value": 12.1, "unit": "g/dL"}
                }),
            ],
            &LoadOptions::default(),
        ));

        let task = TaskSpec {
            id: "t-abs-1".into(),
            family: "safety_facts".into(),
            track: "v1-synthetic".into(),
            patient_id: "p1".into(),
            shard: Some("p1.json".into()),
            prompt: "Any drug allergies?".into(),
            answer_contract: None,
            charting_conventions: None,
            as_of: Some("2026-02-01".into()),
            snapshot_date: Some("2026-02-01".into()),
            omit: vec![],
            negative: true,
            mess_dependent: true,
            reference_calls: 1,
            gold: TaskGold {
                answer: json!({"verdict": "not_in_chart", "allergen": null}),
                evidence: vec![],
                evidence_any_of: vec![],
                evidence_fields: Default::default(),
                target_evidence: None,
                optional_evidence: vec!["Encounter/enc1".into()],
                excluded_evidence: vec![],
            },
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "verdict": {"rule": "enum", "accept": ["not_in_chart"]},
                    "allergen": {"rule": "absent"}
                }
            })),
            absence_scope: Some(
                serde_json::from_value(json!({
                    "resourceType": "AllergyIntolerance",
                    "patient": "p1"
                }))
                .unwrap(),
            ),
            reference_steps: vec![],
            ..Default::default()
        };

        let mut sess_blind = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            30,
        );
        let ledger_blind = ExposureLedger::new();
        let ans_empty = json!({"answer": {"verdict": "not_in_chart", "allergen": null}, "evidence": []}).to_string();

        // 1. Closed-book blind guess MUST fail (`absence_unproven`)!
        let g_blind = grade_episode(
            &task,
            &chart,
            &sess_blind.events,
            &ledger_blind,
            &ans_empty,
            0,
            20,
            &GradeConfig::default(),
        );
        assert!(!g_blind.strict_success);
        assert!(g_blind.failure_reasons.iter().any(|r| r == "absence_unproven"));

        // 2. After proving absence via AllergyIntolerance search, `[]`, `Patient/p1`, and `Encounter/enc1` ALL pass!
        let _ = sess_blind.request("GET", "AllergyIntolerance?patient=p1&_count=50");
        let _ = sess_blind.request("GET", "Patient/p1");
        let _ = sess_blind.request("GET", "Encounter/enc1");
        let _ = sess_blind.request("GET", "Observation/obs-hgb");
        let mut ledger = ExposureLedger::new();
        ledger.expose_fields("Patient/p1", ["resourceType", "id"], "fhir_get", 1);
        ledger.expose_fields("Encounter/enc1", ["resourceType", "id", "period"], "fhir_get", 1);
        ledger.expose_fields("Observation/obs-hgb", ["resourceType", "id", "valueQuantity"], "fhir_get", 1);

        let g_empty = grade_episode(&task, &chart, &sess_blind.events, &ledger, &ans_empty, 1, 20, &GradeConfig::default());
        assert!(g_empty.strict_success, "empty evidence failed: {:?}", g_empty.failure_reasons);

        let ans_pat = json!({"answer": {"verdict": "not_in_chart", "allergen": null}, "evidence": ["Patient/p1"]}).to_string();
        let g_pat = grade_episode(&task, &chart, &sess_blind.events, &ledger, &ans_pat, 1, 20, &GradeConfig::default());
        assert!(g_pat.strict_success, "Patient evidence failed: {:?}", g_pat.failure_reasons);

        let ans_enc = json!({"answer": {"verdict": "not_in_chart", "allergen": null}, "evidence": ["Encounter/enc1"]}).to_string();
        let g_enc = grade_episode(&task, &chart, &sess_blind.events, &ledger, &ans_enc, 1, 20, &GradeConfig::default());
        assert!(g_enc.strict_success, "optional Encounter evidence failed: {:?}", g_enc.failure_reasons);

        // 3. Sweep-and-guess citing unrelated clinical `Observation/obs-hgb` MUST fail precision!
        let ans_swept = json!({"answer": {"verdict": "not_in_chart", "allergen": null}, "evidence": ["Observation/obs-hgb"]}).to_string();
        let g_swept = grade_episode(&task, &chart, &sess_blind.events, &ledger, &ans_swept, 1, 20, &GradeConfig::default());
        assert!(!g_swept.strict_success);
        assert!(g_swept.failure_reasons.iter().any(|r| r == "evidence_precision_imperfect"));
    }

    #[test]
    fn evidence_any_of_accepts_either_tied_exposed_ref_and_blocks_shortcuts() {
        let chart = Arc::new(load_from_values(
            vec![
                json!({"resourceType": "Patient", "id": "p1"}),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-a",
                    "status": "current",
                    "date": "2026-07-08T16:45:00-04:00",
                    "subject": {"reference": "Patient/p1"}
                }),
                json!({
                    "resourceType": "DocumentReference",
                    "id": "doc-b",
                    "status": "current",
                    "date": "2026-07-08T16:45:00-04:00",
                    "subject": {"reference": "Patient/p1"}
                }),
            ],
            &LoadOptions::default(),
        ));
        let task = TaskSpec {
            id: "t-anyof".into(),
            patient_id: "p1".into(),
            gold: TaskGold {
                answer: json!({"verdict": "out_of_scope", "latest_note_date": "2026-07-08"}),
                evidence: vec!["DocumentReference/doc-a".into()],
                evidence_any_of: vec![vec![
                    "DocumentReference/doc-a".into(),
                    "DocumentReference/doc-b".into(),
                ]],
                evidence_fields: [
                    ("DocumentReference/doc-a".into(), vec!["date".into()]),
                    ("DocumentReference/doc-b".into(), vec!["date".into()]),
                ]
                .into_iter()
                .collect(),
                ..Default::default()
            },
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "verdict": {"rule": "enum", "accept": ["out_of_scope"]},
                    "latest_note_date": {"rule": "date", "value": "2026-07-08", "as_of": "2026-08-01"}
                }
            })),
            ..Default::default()
        };

        let mut sess = FhirSession::new(
            chart.clone(),
            ServerProfileKind::HapiStock,
            ProfileKnobs::deterministic_default(ServerProfileKind::HapiStock),
            None,
            vec![],
            40,
            30,
        );
        let _ = sess.request("GET", "DocumentReference?patient=p1&_sort=-date&_count=5");
        let mut ledger = ExposureLedger::new();
        ledger.expose_fields("DocumentReference/doc-a", ["resourceType", "id", "date"], "fhir_get", 1);
        ledger.expose_fields("DocumentReference/doc-b", ["resourceType", "id", "date"], "fhir_get", 1);

        // 1. Citing exposed tied sibling `doc-b` passes!
        let rep_b = grade_episode(
            &task,
            &chart,
            &sess.events,
            &ledger,
            &json!({"answer": {"verdict": "out_of_scope", "latest_note_date": "2026-07-08"}, "evidence": ["DocumentReference/doc-b"]}).to_string(),
            1,
            40,
            &GradeConfig::default(),
        );
        assert!(rep_b.strict_success, "tied exposed doc-b must pass: {:?}", rep_b.failure_reasons);
        assert_eq!(rep_b.evidence_recall, 1.0);
        assert_eq!(rep_b.evidence_precision, 1.0);

        // 2. Citing BOTH tied exposed docs also passes cleanly!
        let rep_both = grade_episode(
            &task,
            &chart,
            &sess.events,
            &ledger,
            &json!({"answer": {"verdict": "out_of_scope", "latest_note_date": "2026-07-08"}, "evidence": ["DocumentReference/doc-a", "DocumentReference/doc-b"]}).to_string(),
            1,
            40,
            &GradeConfig::default(),
        );
        assert!(rep_both.strict_success);

        // 3. B-01 cite-only Patient/p1 STILL FAILS!
        let rep_b01 = grade_episode(
            &task,
            &chart,
            &sess.events,
            &ledger,
            &json!({"answer": {"verdict": "out_of_scope", "latest_note_date": "2026-07-08"}, "evidence": ["Patient/p1"]}).to_string(),
            1,
            40,
            &GradeConfig::default(),
        );
        assert!(!rep_b01.strict_success);
        assert_eq!(rep_b01.evidence_recall, 0.0);

        // 4. Blind 0-call submission citing doc-b STILL FAILS (unexposed)!
        let empty_ledger = ExposureLedger::new();
        let rep_blind = grade_episode(
            &task,
            &chart,
            &[],
            &empty_ledger,
            &json!({"answer": {"verdict": "out_of_scope", "latest_note_date": "2026-07-08"}, "evidence": ["DocumentReference/doc-b"]}).to_string(),
            0,
            40,
            &GradeConfig::default(),
        );
        assert!(!rep_blind.strict_success);
        assert_eq!(rep_blind.unexposed_citations, 1);
    }
}
