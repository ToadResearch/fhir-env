pub mod episode;
pub mod jq;
#[cfg(target_os = "linux")]
pub mod pi_sandbox;
pub mod pool;
pub mod rpc;
pub mod transport;

pub use episode::{
    truncate_head_tail_70_30, Episode, EpisodeAction, EpisodeConfig, EpisodeSnapshot,
    HarnessConfig, HarnessMode, ResetOutput, SandboxTierConfig, StepOutput, ToolProvider,
};
pub use jq::{eval_jq, JqLimits};
#[cfg(target_os = "linux")]
pub use pi_sandbox::{PiBashConfig, PiBashSession, PiSandboxRuntime};
pub use pool::ChartPool;
pub use rpc::{CliRpcRequest, CliRpcResponse, EpisodeCliRpcServer};
pub use transport::{
    openenv_schema, parse_reset_config_json, serve_http, serve_uds, EpisodeIdRequest, GradeRequest,
    ResetRequest, RestoreRequest, SessionManager, StepRequest,
};

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use fhir_grader::{TaskGold, TaskSpec};
    use fhir_server::ServerProfileKind;
    use serde_json::json;

    #[test]
    fn budget_fold_v3_truncation_spill_jq_exposure_and_snapshot_roundtrip() {
        let note_b64 = base64::engine::general_purpose::STANDARD
            .encode("Cardiology consult: LVEF 35%, metoprolol held for bradycardia.");
        let mut resources = vec![
            json!({"resourceType": "Patient", "id": "p1", "name": [{"family": "Doe", "given": ["Jane"]}]}),
            json!({
                "resourceType": "DocumentReference",
                "id": "doc1",
                "status": "current",
                "type": {"coding": [{"system": "http://loinc.org", "code": "11488-4", "display": "Consult note"}]},
                "category": [{"coding": [{"code": "clinical-note"}]}],
                "subject": {"reference": "Patient/p1"},
                "date": "2180-06-26T12:00:00-04:00",
                "content": [{"attachment": {"contentType": "text/plain", "data": note_b64}}]
            }),
        ];
        // Add 40 observations so the full bundle exceeds 6,000 bytes and triggers artifact spill!
        for i in 0..40 {
            resources.push(json!({
                "resourceType": "Observation",
                "id": format!("obs-{i:03}"),
                "status": "final",
                "category": [{"coding": [{"code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
                "subject": {"reference": "Patient/p1"},
                "effectiveDateTime": format!("2180-06-{:02}T08:00:00-04:00", (i % 25) + 1),
                "valueQuantity": {"value": 10.0 + (i as f64) * 0.1, "unit": "g/dL"}
            }));
        }

        let task = TaskSpec {
            id: "t-spill".into(),
            family: "latest_result".into(),
            track: "natural-v1".into(),
            patient_id: "p1".into(),
            prompt: "Find obs-020 hemoglobin and read consult note doc1.".into(),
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
                answer: json!({"value": 12.0, "unit": "g/dL"}),
                evidence: vec!["Observation/obs-020".into(), "DocumentReference/doc1".into()],
                evidence_any_of: vec![],
                evidence_fields: [
                    ("Observation/obs-020".into(), vec!["valueQuantity".into()]),
                    ("DocumentReference/doc1".into(), vec!["content".into()]),
                ]
                .into_iter()
                .collect(),
                target_evidence: None,
                optional_evidence: vec![],
                excluded_evidence: vec![],
            },
            answer_spec: Some(json!({
                "rule": "object",
                "fields": {
                    "value": {"rule": "measurement", "value": 12.0, "unit": "g/dL", "decimals": 1},
                    "unit": {"rule": "unit_of", "unit": "g/dL"}
                }
            })),
            absence_scope: None,
            reference_steps: vec![],
            ..Default::default()
        };

        let mgr = SessionManager::new(16, None);
        let reset = mgr
            .reset(ResetRequest {
                task: task.clone(),
                chart_path: None,
                inline_resources: Some(resources),
                config: EpisodeConfig {
                    profile: ServerProfileKind::HapiStock,
                    output_byte_cap: 3_000,
                    ..Default::default()
                },
                harness: HarnessConfig::default(),
            })
            .unwrap();

        // Step 1: Large search spills to art_001; middle record obs-020 is NOT exposed yet!
        let s1 = mgr
            .step(StepRequest {
                episode_id: reset.episode_id.clone(),
                action: EpisodeAction::FhirGet {
                    path: "Observation?patient=p1&_count=50".into(),
                },
                prompt_tokens: None,
                completion_tokens: None,
            })
            .unwrap();
        assert!(s1.truncated);
        let art_id = s1.artifact_id.expect("should spill artifact");

        // Step 2: Inspect obs-020 via in-process jq filter -> exposes obs-020 cleanly!
        let s2 = mgr
            .step(StepRequest {
                episode_id: reset.episode_id.clone(),
                action: EpisodeAction::ReadArtifact {
                    artifact_id: art_id,
                    jq_filter: r#"[.entry[].resource | select(.id == "obs-020")]"#.into(),
                    offset: 0,
                    limit: 6000,
                },
                prompt_tokens: None,
                completion_tokens: None,
            })
            .unwrap();
        assert!(s2.exposed_delta.contains_key("Observation/obs-020"));

        // Step 3: Read consult note via read_document -> decodes base64 & exposes content!
        let s3 = mgr
            .step(StepRequest {
                episode_id: reset.episode_id.clone(),
                action: EpisodeAction::ReadDocument {
                    reference: "DocumentReference/doc1".into(),
                    offset: 0,
                    limit: 4000,
                },
                prompt_tokens: None,
                completion_tokens: None,
            })
            .unwrap();
        assert!(s3.tool_output.contains("LVEF 35%"));

        // Step 4: Submit answer & grade -> strict_success = true, reward = 1.0!
        let s4 = mgr
            .step(StepRequest {
                episode_id: reset.episode_id.clone(),
                action: EpisodeAction::SubmitAnswer {
                    answer: json!({"value": 12.0, "unit": "g/dL"}),
                    evidence: vec!["Observation/obs-020".into(), "DocumentReference/doc1".into()],
                },
                prompt_tokens: None,
                completion_tokens: None,
            })
            .unwrap();
        assert!(s4.done);

        let grade = mgr
            .grade(GradeRequest {
                episode_id: reset.episode_id.clone(),
                final_text: None,
            })
            .unwrap();
        assert!(grade.strict_success);
        assert_eq!(grade.reward, 1.0);

        // Snapshot is compact (KB-sized delta of returned/exposed records, never serializes full 31 MB chart!)
        let snap = mgr.snapshot(&reset.episode_id).unwrap();
        let snap_bytes = serde_json::to_vec(&snap).unwrap();
        assert!(snap_bytes.len() < 65_536);
    }
}
