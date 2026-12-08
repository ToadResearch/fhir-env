use fhir_env_runtime::{
    openenv_schema, parse_reset_config_json, EpisodeAction, EpisodeSnapshot, GradeRequest,
    ResetRequest, RestoreRequest, SessionManager, StepRequest,
};
use fhir_grader::TaskSpec;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;

/// High-throughput, GIL-releasing native Rust FHIR R4 RL environment pool for Python
/// (`prime-rl` `verifiers.v1`, TRL, OpenEnv, NeMo RL).
/// Immutable patient charts (`Arc<ChartIndex>`) are shared across all concurrent rollouts;
/// `snapshot()` returns only a tiny KB JSON delta!
#[pyclass]
pub struct FhirEnvPool {
    mgr: Arc<SessionManager>,
}

#[pymethods]
impl FhirEnvPool {
    #[new]
    #[pyo3(signature = (data_dir=None, cache_capacity=128))]
    fn new(data_dir: Option<String>, cache_capacity: usize) -> Self {
        Self {
            mgr: Arc::new(SessionManager::new(
                cache_capacity,
                data_dir.map(PathBuf::from),
            )),
        }
    }

    /// Health & cache stats as a JSON string.
    fn health_json(&self) -> PyResult<String> {
        let v = self
            .mgr
            .dispatch_rpc("health", serde_json::json!({}))
            .map_err(PyValueError::new_err)?;
        serde_json::to_string(&v).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn schema_json(&self) -> PyResult<String> {
        serde_json::to_string(&openenv_schema()).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Reset/create an isolated episode from a task JSON string (releases GIL during chart loading!).
    #[pyo3(signature = (task_json, config_json=None, chart_path=None, inline_resources_json=None))]
    fn reset(
        &self,
        py: Python<'_>,
        task_json: String,
        config_json: Option<String>,
        chart_path: Option<String>,
        inline_resources_json: Option<String>,
    ) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let task: TaskSpec = serde_json::from_str(&task_json)
                .map_err(|e| format!("Invalid task_json: {e}"))?;
            let (config, harness) = parse_reset_config_json(config_json.as_deref())?;
            let inline_resources: Option<Vec<Value>> = match inline_resources_json {
                Some(s) if !s.trim().is_empty() => Some(
                    serde_json::from_str(&s)
                        .map_err(|e| format!("Invalid inline_resources_json: {e}"))?,
                ),
                _ => None,
            };
            let out = mgr.reset(ResetRequest {
                task,
                chart_path,
                inline_resources,
                config,
                harness,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Execute one tool action JSON string (releases GIL during FHIR search / jq filtering!).
    #[pyo3(signature = (episode_id, action_json, prompt_tokens=None, completion_tokens=None))]
    fn step(
        &self,
        py: Python<'_>,
        episode_id: String,
        action_json: String,
        prompt_tokens: Option<usize>,
        completion_tokens: Option<usize>,
    ) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let action: EpisodeAction = serde_json::from_str(&action_json)
                .map_err(|e| format!("Invalid action_json: {e}"))?;
            let out = mgr.step(StepRequest {
                episode_id,
                action,
                prompt_tokens,
                completion_tokens,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Convenience shortcut for `fhir_get(path)` without constructing an action JSON string.
    fn fhir_get(&self, py: Python<'_>, episode_id: String, path: String) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let out = mgr.step(StepRequest {
                episode_id,
                action: EpisodeAction::FhirGet { path },
                prompt_tokens: None,
                completion_tokens: None,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Convenience shortcut for Wave-2 `fhir_post(resource_type, body_json)`.
    fn fhir_post(
        &self,
        py: Python<'_>,
        episode_id: String,
        resource_type: String,
        body_json: String,
    ) -> PyResult<String> {
        let body: serde_json::Value = serde_json::from_str(&body_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid body_json: {e}")))?;
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let out = mgr.step(StepRequest {
                episode_id,
                action: EpisodeAction::FhirPost {
                    path: resource_type,
                    body,
                },
                prompt_tokens: None,
                completion_tokens: None,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Convenience shortcut for Wave-2 `fhir_put(path, body_json)`.
    fn fhir_put(
        &self,
        py: Python<'_>,
        episode_id: String,
        path: String,
        body_json: String,
    ) -> PyResult<String> {
        let body: serde_json::Value = serde_json::from_str(&body_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid body_json: {e}")))?;
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let out = mgr.step(StepRequest {
                episode_id,
                action: EpisodeAction::FhirPut { path, body },
                prompt_tokens: None,
                completion_tokens: None,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Convenience shortcut for `read_document(reference, offset, limit)`.
    #[pyo3(signature = (episode_id, reference, offset=0, limit=4000))]
    fn read_document(
        &self,
        py: Python<'_>,
        episode_id: String,
        reference: String,
        offset: usize,
        limit: usize,
    ) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let out = mgr.step(StepRequest {
                episode_id,
                action: EpisodeAction::ReadDocument {
                    reference,
                    offset,
                    limit,
                },
                prompt_tokens: None,
                completion_tokens: None,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Convenience shortcut for `read_artifact(artifact_id, jq_filter, offset, limit)`.
    #[pyo3(signature = (episode_id, artifact_id, jq_filter=".".to_string(), offset=0, limit=6000))]
    fn read_artifact(
        &self,
        py: Python<'_>,
        episode_id: String,
        artifact_id: String,
        jq_filter: String,
        offset: usize,
        limit: usize,
    ) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let out = mgr.step(StepRequest {
                episode_id,
                action: EpisodeAction::ReadArtifact {
                    artifact_id,
                    jq_filter,
                    offset,
                    limit,
                },
                prompt_tokens: None,
                completion_tokens: None,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Deterministically grade an episode (releases GIL!).
    #[pyo3(signature = (episode_id, final_text=None))]
    fn grade(
        &self,
        py: Python<'_>,
        episode_id: String,
        final_text: Option<String>,
    ) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let rep = mgr.grade(GradeRequest {
                episode_id,
                final_text,
            })?;
            serde_json::to_string(&rep).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Tiny KB-sized delta snapshot (NEVER copies the 31 MB patient chart!).
    fn snapshot(&self, py: Python<'_>, episode_id: String) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let snap = mgr.snapshot(&episode_id)?;
            serde_json::to_string(&snap).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Restore an episode from a tiny delta snapshot against the shared ChartPool.
    #[pyo3(signature = (task_json, snapshot_json, chart_path=None))]
    fn restore(
        &self,
        py: Python<'_>,
        task_json: String,
        snapshot_json: String,
        chart_path: Option<String>,
    ) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let task: TaskSpec = serde_json::from_str(&task_json)
                .map_err(|e| format!("Invalid task_json: {e}"))?;
            let snapshot: EpisodeSnapshot = serde_json::from_str(&snapshot_json)
                .map_err(|e| format!("Invalid snapshot_json: {e}"))?;
            mgr.restore(RestoreRequest {
                task,
                chart_path,
                snapshot,
            })
        })
        .map_err(PyValueError::new_err)
    }

    /// Convenience shortcut for `bash(command, timeout_secs)` in `pi_bash_v2` mode (releases GIL!).
    #[pyo3(signature = (episode_id, command, timeout_secs=None))]
    fn bash(
        &self,
        py: Python<'_>,
        episode_id: String,
        command: String,
        timeout_secs: Option<f64>,
    ) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let out = mgr.step(StepRequest {
                episode_id,
                action: EpisodeAction::Bash {
                    command,
                    timeout_secs,
                },
                prompt_tokens: None,
                completion_tokens: None,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Convenience shortcut for `read(path, offset, limit)` in `pi_bash_v2` mode (releases GIL!).
    #[pyo3(signature = (episode_id, path, offset=0, limit=6000))]
    fn read(
        &self,
        py: Python<'_>,
        episode_id: String,
        path: String,
        offset: usize,
        limit: usize,
    ) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let out = mgr.step(StepRequest {
                episode_id,
                action: EpisodeAction::Read {
                    path,
                    offset,
                    limit,
                },
                prompt_tokens: None,
                completion_tokens: None,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    /// Convenience shortcut for `submit_answer(answer_json)` in `pi_bash_v2` mode (releases GIL!).
    fn submit_answer_json(
        &self,
        py: Python<'_>,
        episode_id: String,
        answer_json: String,
    ) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let out = mgr.step(StepRequest {
                episode_id,
                action: EpisodeAction::SubmitAnswerJson { answer_json },
                prompt_tokens: None,
                completion_tokens: None,
            })?;
            serde_json::to_string(&out).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    fn close(&self, episode_id: String) -> PyResult<bool> {
        self.mgr.close(&episode_id).map_err(PyValueError::new_err)
    }

    fn close_all(&self) -> PyResult<usize> {
        self.mgr.close_all().map_err(PyValueError::new_err)
    }

    /// Dispatch raw MCP JSON-RPC 2.0 request string directly against the shared pool.
    fn handle_mcp_json(&self, py: Python<'_>, request_json: String) -> PyResult<String> {
        let mgr = Arc::clone(&self.mgr);
        py.allow_threads(move || {
            let req: Value = serde_json::from_str(&request_json)
                .map_err(|e| format!("Invalid MCP JSON: {e}"))?;
            let resp = mgr.handle_mcp(&req);
            serde_json::to_string(&resp).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }
}

#[pymodule]
fn fhir_env_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FhirEnvPool>()?;
    Ok(())
}
