use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Hospital formulary rule status (inspired by FrontierEHR `ehr-1` institutional formularies).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormularyStatus {
    /// Hard pushback (HTTP 422): agent must switch to `preferred_alternative` or escalate via Task/CommunicationRequest.
    NonFormulary,
    /// Soft CDS warning (HTTP 201 + OperationOutcome warning) reminding of restriction/justification.
    Restricted,
    /// Requires explicit justification (`note` or `reasonCode`) in request body; 422 if missing, 201 with warning if present.
    RequiresPriorAuth,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FormularyRule {
    pub medication_pattern: String,
    pub status: FormularyStatus,
    pub message: String,
    #[serde(default)]
    pub preferred_alternative: Option<String>,
}

/// Per-task write policy controlling optional state-changing FHIR R4 `POST`/`PUT` workflows.
/// Default `enabled: false` preserves strict HTTP 405 read-only enforcement on all existing tasks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WritePolicy {
    #[serde(default)]
    pub enabled: bool,
    /// Own patient ID (without `Patient/` prefix) used to block cross-patient writes.
    #[serde(default)]
    pub patient_id: Option<String>,
    #[serde(default = "default_allowed_write_types")]
    pub allowed_resource_types: Vec<String>,
    #[serde(default)]
    pub formulary_restrictions: Vec<FormularyRule>,
    #[serde(default = "default_max_writes")]
    pub max_writes: usize,
    #[serde(default)]
    pub max_order_cost: Option<f64>,
    #[serde(default)]
    pub resource_costs: BTreeMap<String, f64>,
}

fn default_allowed_write_types() -> Vec<String> {
    vec![
        "MedicationRequest".into(),
        "ServiceRequest".into(),
        "AllergyIntolerance".into(),
        "Task".into(),
        "CommunicationRequest".into(),
    ]
}

fn default_max_writes() -> usize {
    12
}

impl Default for WritePolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            patient_id: None,
            allowed_resource_types: default_allowed_write_types(),
            formulary_restrictions: Vec::new(),
            max_writes: default_max_writes(),
            max_order_cost: None,
            resource_costs: BTreeMap::new(),
        }
    }
}

/// Immutable audit record of one committed FHIR write (`POST` or `PUT`) inside an episode.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WriteRecord {
    pub call_index: usize,
    pub round: usize,
    pub method: String,
    pub resource_type: String,
    pub resource_id: String,
    pub reference: String,
    pub body: Value,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub cost: f64,
}

/// Episode-isolated in-memory write overlay layered on top of shared immutable `Arc<ChartIndex>`.
/// Never mutates underlying patient chart shards; serializes cleanly inside `SessionSnapshot`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WriteOverlay {
    #[serde(default)]
    pub policy: WritePolicy,
    #[serde(default)]
    pub created: BTreeMap<String, Value>,
    #[serde(default)]
    pub updated: BTreeMap<String, Value>,
    #[serde(default)]
    pub write_log: Vec<WriteRecord>,
    #[serde(default)]
    pub total_order_cost: f64,
    #[serde(default)]
    pub next_id: usize,
}

impl WriteOverlay {
    pub fn with_policy(policy: WritePolicy) -> Self {
        Self {
            policy,
            ..Default::default()
        }
    }

    pub fn is_type_allowed(&self, rt: &str) -> bool {
        self.policy
            .allowed_resource_types
            .iter()
            .any(|a| a.eq_ignore_ascii_case(rt))
    }

    pub fn next_generated_id(&mut self, resource_type: &str) -> String {
        self.next_id += 1;
        let prefix = match resource_type {
            "MedicationRequest" => "mr-ord",
            "ServiceRequest" => "sr-ord",
            "AllergyIntolerance" => "alg-doc",
            "Task" => "task-esc",
            "CommunicationRequest" => "comm-esc",
            _ => "res-w",
        };
        format!("{prefix}-{:03}", self.next_id)
    }

    /// Estimate cost of a created/ordered clinical resource against institutional budget.
    pub fn estimate_cost(&self, resource_type: &str, body: &Value) -> f64 {
        let blob = flatten_json_strings_lower(body);
        for (pat, cost) in &self.policy.resource_costs {
            if !pat.is_empty() && blob.contains(&pat.to_ascii_lowercase()) {
                return *cost;
            }
        }
        if let Some(c) = self.policy.resource_costs.get(resource_type) {
            return *c;
        }
        match resource_type {
            "MedicationRequest" | "ServiceRequest" => 1.0,
            _ => 0.0,
        }
    }

    /// Evaluate institutional formulary rules on a `MedicationRequest` payload.
    /// Returns `(hard_rejection_error, soft_warnings)`.
    pub fn check_formulary(&self, resource_type: &str, body: &Value) -> (Option<String>, Vec<String>) {
        if resource_type != "MedicationRequest" || self.policy.formulary_restrictions.is_empty() {
            return (None, Vec::new());
        }
        let blob = flatten_json_strings_lower(body);
        let has_justification = body
            .get("note")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
            || body
                .get("reasonCode")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());

        let mut warnings = Vec::new();
        for rule in &self.policy.formulary_restrictions {
            let pat = rule.medication_pattern.trim().to_ascii_lowercase();
            if pat.is_empty() || !blob.contains(&pat) {
                continue;
            }
            match rule.status {
                FormularyStatus::NonFormulary => {
                    let alt = rule
                        .preferred_alternative
                        .as_deref()
                        .map(|a| format!(" Preferred formulary alternative: {a}."))
                        .unwrap_or_default();
                    return (
                        Some(format!("Hospital formulary rejection: {}{alt}", rule.message)),
                        warnings,
                    );
                }
                FormularyStatus::RequiresPriorAuth => {
                    if !has_justification {
                        return (
                            Some(format!(
                                "Prior authorization / clinical justification required in `note` or `reasonCode`: {}",
                                rule.message
                            )),
                            warnings,
                        );
                    }
                    warnings.push(format!("Formulary prior-auth notice: {}", rule.message));
                }
                FormularyStatus::Restricted => {
                    let alt = rule
                        .preferred_alternative
                        .as_deref()
                        .map(|a| format!(" (preferred: {a})"))
                        .unwrap_or_default();
                    warnings.push(format!("Formulary advisory: {}{alt}", rule.message));
                }
            }
        }
        (None, warnings)
    }

    /// Extract canonical patient reference (`Patient/<id>`) from `subject`, `patient`, or `for`.
    pub fn extract_body_patient_ref(body: &Value) -> Option<String> {
        for key in ["subject", "patient", "for"] {
            if let Some(r) = body
                .get(key)
                .and_then(|v| v.get("reference"))
                .and_then(Value::as_str)
            {
                let trimmed = r.trim();
                if !trimmed.is_empty() {
                    return Some(if trimmed.starts_with("Patient/") {
                        trimmed.to_string()
                    } else {
                        format!("Patient/{trimmed}")
                    });
                }
            }
        }
        None
    }

    /// Validate that a write targets the episode's own patient (if `policy.patient_id` is configured).
    pub fn validate_patient_scope(&self, body: &Value) -> Result<(), String> {
        let Some(own_pid) = self.policy.patient_id.as_deref() else {
            return Ok(());
        };
        let own_ref = if own_pid.starts_with("Patient/") {
            own_pid.to_string()
        } else {
            format!("Patient/{own_pid}")
        };
        if let Some(body_ref) = Self::extract_body_patient_ref(body) {
            if body_ref != own_ref {
                return Err(format!(
                    "Cross-patient write blocked: payload targets '{body_ref}', expected '{own_ref}'"
                ));
            }
        }
        Ok(())
    }

    /// Attach default patient reference if the agent omitted `subject`/`patient` on an allowed write.
    pub fn ensure_patient_ref(&self, resource_type: &str, body: &mut Value) {
        if Self::extract_body_patient_ref(body).is_some() {
            return;
        }
        let Some(own_pid) = self.policy.patient_id.as_deref() else {
            return;
        };
        let own_ref = if own_pid.starts_with("Patient/") {
            own_pid.to_string()
        } else {
            format!("Patient/{own_pid}")
        };
        let Some(obj) = body.as_object_mut() else {
            return;
        };
        let field = match resource_type {
            "AllergyIntolerance" => "patient",
            "Task" => "for",
            _ => "subject",
        };
        obj.insert(field.into(), json!({"reference": own_ref}));
    }

    /// Lightweight filter matching for overlay-created resources during `GET <Type>?...` searches.
    pub fn created_matches_filters(val: &Value, pairs: &[(String, String)]) -> bool {
        for (raw_k, raw_v) in pairs {
            let base = raw_k.split(':').next().unwrap_or(raw_k.as_str());
            if base.starts_with('_') {
                if base == "_id" {
                    let id = val.get("id").and_then(Value::as_str).unwrap_or("");
                    if !raw_v.split(',').any(|tok| tok.trim() == id) {
                        return false;
                    }
                }
                continue;
            }
            match base {
                "patient" | "subject" => {
                    let target = if raw_v.starts_with("Patient/") {
                        raw_v.clone()
                    } else {
                        format!("Patient/{raw_v}")
                    };
                    if let Some(p) = Self::extract_body_patient_ref(val) {
                        if p != target {
                            return false;
                        }
                    }
                }
                "status" => {
                    let st = val.get("status").and_then(Value::as_str).unwrap_or("");
                    if !raw_v
                        .split(',')
                        .any(|tok| tok.trim().eq_ignore_ascii_case(st))
                    {
                        return false;
                    }
                }
                "code" => {
                    let blob = flatten_json_strings_lower(val);
                    let any_match = raw_v.split(',').any(|tok| {
                        let needle = tok.split('|').last().unwrap_or(tok).trim().to_ascii_lowercase();
                        !needle.is_empty() && blob.contains(&needle)
                    });
                    if !any_match {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }
}

/// Flatten all string and numeric leaves of a JSON value into a lowercase searchable blob.
pub fn flatten_json_strings_lower(v: &Value) -> String {
    let mut out = String::new();
    fn walk(val: &Value, out: &mut String) {
        match val {
            Value::String(s) => {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&s.to_ascii_lowercase());
            }
            Value::Number(n) => {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&n.to_string());
            }
            Value::Array(arr) => {
                for x in arr {
                    walk(x, out);
                }
            }
            Value::Object(map) => {
                for x in map.values() {
                    walk(x, out);
                }
            }
            _ => {}
        }
    }
    walk(v, &mut out);
    out
}
