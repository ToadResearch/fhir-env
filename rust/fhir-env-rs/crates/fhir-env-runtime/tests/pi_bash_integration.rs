#![cfg(target_os = "linux")]

use base64::Engine;
use fhir_core::{load_from_values, LoadOptions};
use fhir_env_runtime::{EpisodeConfig, PiBashConfig, PiBashSession};
use fhir_grader::{ScoringMode, TaskGold, TaskSpec};
use fhir_server::ServerProfileKind;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

fn find_sibling_bin(name: &str) -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let target_dir = exe
        .parent()
        .and_then(|p| p.parent())
        .expect("target release/debug dir");
    let direct = target_dir.join(name);
    assert!(
        direct.exists(),
        "Expected compiled binary {} at {}",
        name,
        direct.display()
    );
    direct
}

#[test]
fn end_to_end_pi_bash_5layer_jail_with_fhir_cli_exposure_and_v1_grader() {
    let note_b64 = base64::engine::general_purpose::STANDARD
        .encode("Discharge note: metoprolol 25 mg BID was held on 2180-06-27 due to HR 48.");
    let chart = Arc::new(load_from_values(
        vec![
            json!({"resourceType": "Patient", "id": "p1", "name": [{"family": "Smith", "given": ["Jane"]}]}),
            json!({
                "resourceType": "MedicationRequest",
                "id": "mr1",
                "status": "active",
                "intent": "order",
                "subject": {"reference": "Patient/p1"},
                "authoredOn": "2180-06-25T10:00:00-04:00",
                "medicationCodeableConcept": {
                    "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "866924", "display": "Metoprolol"}]
                }
            }),
            json!({
                "resourceType": "DocumentReference",
                "id": "doc1",
                "status": "current",
                "type": {"coding": [{"system": "http://loinc.org", "code": "11488-4", "display": "Consult note"}]},
                "category": [{"coding": [{"code": "clinical-note"}]}],
                "subject": {"reference": "Patient/p1"},
                "date": "2180-06-27T11:00:00-04:00",
                "content": [{"attachment": {"contentType": "text/plain", "data": note_b64}}]
            }),
            json!({
                "resourceType": "Observation",
                "id": "obs-err",
                "status": "entered-in-error",
                "category": [{"coding": [{"code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
                "subject": {"reference": "Patient/p1"},
                "effectiveDateTime": "2180-06-26T08:00:00-04:00",
                "valueQuantity": {"value": 4.2, "unit": "g/dL"}
            }),
        ],
        &LoadOptions::default(),
    ));

    let gold_answer = json!({
        "kind": "source_conflict",
        "per_source": [
            {"source": "orders", "status": "active", "refs": ["MedicationRequest/mr1"], "as_of": "2180-06-25"},
            {"source": "notes", "status": "held", "refs": ["DocumentReference/doc1"], "as_of": "2180-06-27"}
        ],
        "verdict": "sources_disagree",
        "conflict_type": "status_conflict",
        "most_recent_source": "notes",
        "excluded": [{"ref": "Observation/obs-err", "reason": "entered-in-error"}]
    });

    let task = TaskSpec {
        id: "pi-int-1".into(),
        family: "medication_history".into(),
        track: "natural-v1".into(),
        patient_id: "p1".into(),
        prompt: "Reconcile metoprolol order vs notes.".into(),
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
            answer: gold_answer.clone(),
            evidence: vec!["MedicationRequest/mr1".into(), "DocumentReference/doc1".into()],
            evidence_any_of: vec![],
            evidence_fields: [
                ("MedicationRequest/mr1".into(), vec!["status".into()]),
                ("DocumentReference/doc1".into(), vec!["content".into()]),
            ]
            .into_iter()
            .collect(),
            target_evidence: None,
            optional_evidence: vec![],
            excluded_evidence: vec!["Observation/obs-err".into()],
        },
        answer_spec: None,
        absence_scope: None,
        reference_steps: vec![],
        ..Default::default()
    };

    let cfg = PiBashConfig {
        episode: EpisodeConfig {
            profile: ServerProfileKind::HapiStock,
            randomize_knobs: false,
            scoring_mode: ScoringMode::V1Strict,
            ..Default::default()
        },
        init_bin: Some(find_sibling_bin("fhir-sandbox-init")),
        fhir_cli_bin: Some(find_sibling_bin("fhir")),
        ..Default::default()
    };

    let mut pi = PiBashSession::new("pi-e2e-1".into(), task, chart, cfg).expect("PiBashSession init");

    // 1. Hostile host filesystem access blocked inside FullJail!
    let hostile = pi.run_bash("cat /etc/shadow 2>&1 || true", None).unwrap();
    if let Ok(user) = std::env::var("USER") {
        if !user.is_empty() {
            assert!(!hostile.tool_output.contains(&format!("{user}:")));
        }
    }

    // 2. Hostile write & control-char rejected client-side by `fhir` CLI!
    let write_try = pi.run_bash("fhir POST Observation", None).unwrap();
    assert_ne!(write_try.status, 200);

    // 2b. Adversarial RPC DoS check inside FullJail:
    //     - 1 half-open socket MUST NOT wedge concurrent `fhir ping`!
    //     - Streaming >256 KiB without newline MUST return HTTP 413 and disconnect (no host OOM)!
    let dos_check = pi
        .run_bash(
            r#"python3 -c '
import json, socket, subprocess
s_hold = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s_hold.connect("/run/fhir/rpc.sock")
# Concurrent fhir ping MUST succeed immediately while s_hold stays open!
out = subprocess.check_output(["fhir", "ping"], timeout=3).decode()
assert "pong" in out, out
s_hold.close()
# Oversized non-newline flood (>300 KiB) MUST receive 413 and close!
s_big = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s_big.settimeout(3)
s_big.connect("/run/fhir/rpc.sock")
broken = False
try:
    for _ in range(16):
        s_big.sendall(b"A" * 65536)
except OSError:
    broken = True
try:
    resp = s_big.recv(4096).decode(errors="replace")
except OSError:
    resp = ""
s_big.close()
assert broken or "413" in resp, f"broken={broken} resp={resp!r}"
print("RPC_DOS_GUARD_OK")
'"#,
            None,
        )
        .unwrap();
    assert_eq!(dos_check.status, 200, "dos_check output: {}", dos_check.tool_output);
    assert!(dos_check.tool_output.contains("RPC_DOS_GUARD_OK"));

    // 3. Redirected query (> /dev/null) MUST NOT expose MedicationRequest/mr1 (Exposure Parity!)
    let hidden = pi
        .run_bash("fhir GET 'MedicationRequest?patient=p1' > /dev/null", None)
        .unwrap();
    assert!(!hidden.exposed_delta.contains_key("MedicationRequest/mr1"));

    // 4. Printing MedicationRequest/mr1 via `fhir GET ... | jq` exposes it cleanly!
    let med = pi
        .run_bash(
            "fhir GET 'MedicationRequest?patient=p1' | jq -c '.entry[0].resource'",
            None,
        )
        .unwrap();
    assert_eq!(med.status, 200, "med output: {}", med.tool_output);
    assert!(med.exposed_delta.contains_key("MedicationRequest/mr1"));

    // 5a. Redirecting decode-note to /dev/null MUST NOT expose DocumentReference/doc1 (Exposure Parity!)
    let hidden_note = pi
        .run_bash("fhir decode-note DocumentReference/doc1 --text > /dev/null", None)
        .unwrap();
    assert_eq!(hidden_note.status, 200);
    assert!(!hidden_note.exposed_delta.contains_key("DocumentReference/doc1"));

    // 5b. Decoding clinical note via `fhir decode-note --text` exposes DocumentReference/doc1 content!
    let note = pi
        .run_bash("fhir decode-note DocumentReference/doc1 --text", None)
        .unwrap();
    assert_eq!(note.status, 200, "note output: {}", note.tool_output);
    assert!(note.tool_output.contains("HR 48"));
    assert!(note.exposed_delta.contains_key("DocumentReference/doc1"));

    // 5c. Inspecting the entered-in-error Observation exposes Observation/obs-err before citing it in `excluded`!
    let err_obs = pi
        .run_bash("fhir GET 'Observation/obs-err' | jq -c .", None)
        .unwrap();
    assert_eq!(err_obs.status, 200, "err_obs output: {}", err_obs.tool_output);
    assert!(err_obs.exposed_delta.contains_key("Observation/obs-err"));

    // 6. B-01 check: citing ONLY Patient/p1 fails!
    let bad_grade = pi
        .grade(Some(
            &json!({"answer": gold_answer, "evidence": ["Patient/p1"]}).to_string(),
        ))
        .unwrap();
    assert!(!bad_grade.strict_success);

    // 7. Honest submission -> strict_success = true, reward = 1.0!
    let sub = pi
        .submit_answer(
            gold_answer,
            vec!["MedicationRequest/mr1".into(), "DocumentReference/doc1".into()],
        )
        .unwrap();
    assert!(sub.done);
    let good_grade = pi.grade(None).unwrap();
    assert!(good_grade.strict_success, "unexpected failures: {:?}", good_grade.failure_reasons);
    assert_eq!(good_grade.reward, 1.0);
}
