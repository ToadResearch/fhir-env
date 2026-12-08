use serde_json::Value;

/// FHIR R4 Required ValueSet enum validation (fixes B-15: e.g., rejecting
/// `ServiceRequest.status = "cancelled"` when R4 requires `"revoked"`).
pub fn validate_required_valuesets(resource: &Value) -> Result<(), String> {
    let Some(obj) = resource.as_object() else {
        return Err("Resource must be a JSON object".into());
    };
    let Some(rt) = obj.get("resourceType").and_then(Value::as_str) else {
        return Err("Resource missing resourceType".into());
    };

    let check = |field: &str, allowed: &[&str]| -> Result<(), String> {
        if let Some(val) = obj.get(field) {
            let Some(s) = val.as_str() else {
                return Err(format!("{rt}.{field} must be a code string"));
            };
            if !allowed.contains(&s) {
                return Err(format!(
                    "Invalid FHIR R4 required ValueSet code {rt}.{field}={s:?}; expected one of: {}",
                    allowed.join(", ")
                ));
            }
        }
        Ok(())
    };

    match rt {
        "Observation" => {
            check(
                "status",
                &[
                    "registered",
                    "preliminary",
                    "final",
                    "amended",
                    "corrected",
                    "cancelled",
                    "entered-in-error",
                    "unknown",
                ],
            )?;
        }
        "ServiceRequest" => {
            // Note: R4 RequestStatus uses "revoked", NOT "cancelled"!
            check(
                "status",
                &[
                    "draft",
                    "active",
                    "on-hold",
                    "revoked",
                    "completed",
                    "entered-in-error",
                    "unknown",
                ],
            )?;
            check(
                "intent",
                &[
                    "proposal",
                    "plan",
                    "directive",
                    "order",
                    "original-order",
                    "reflex-order",
                    "filler-order",
                    "instance-order",
                    "option",
                ],
            )?;
        }
        "MedicationRequest" => {
            check(
                "status",
                &[
                    "active",
                    "on-hold",
                    "cancelled",
                    "completed",
                    "entered-in-error",
                    "stopped",
                    "draft",
                    "unknown",
                ],
            )?;
            check(
                "intent",
                &[
                    "proposal",
                    "plan",
                    "order",
                    "original-order",
                    "reflex-order",
                    "filler-order",
                    "instance-order",
                    "option",
                ],
            )?;
        }
        "MedicationStatement" => {
            check(
                "status",
                &[
                    "active",
                    "completed",
                    "entered-in-error",
                    "intended",
                    "stopped",
                    "on-hold",
                    "unknown",
                    "not-taken",
                ],
            )?;
        }
        "MedicationAdministration" => {
            check(
                "status",
                &[
                    "in-progress",
                    "not-done",
                    "on-hold",
                    "completed",
                    "entered-in-error",
                    "stopped",
                    "unknown",
                ],
            )?;
        }
        "MedicationDispense" => {
            check(
                "status",
                &[
                    "preparation",
                    "in-progress",
                    "cancelled",
                    "on-hold",
                    "completed",
                    "entered-in-error",
                    "stopped",
                    "declined",
                    "unknown",
                ],
            )?;
        }
        "Encounter" => {
            check(
                "status",
                &[
                    "planned",
                    "arrived",
                    "triaged",
                    "in-progress",
                    "onleave",
                    "finished",
                    "cancelled",
                    "entered-in-error",
                    "unknown",
                ],
            )?;
        }
        "DiagnosticReport" => {
            check(
                "status",
                &[
                    "registered",
                    "partial",
                    "preliminary",
                    "final",
                    "amended",
                    "corrected",
                    "appended",
                    "cancelled",
                    "entered-in-error",
                    "unknown",
                ],
            )?;
        }
        "DocumentReference" => {
            check("status", &["current", "superseded", "entered-in-error"])?;
            check(
                "docStatus",
                &["preliminary", "final", "amended", "entered-in-error"],
            )?;
        }
        "Procedure" => {
            check(
                "status",
                &[
                    "preparation",
                    "in-progress",
                    "not-done",
                    "on-hold",
                    "stopped",
                    "completed",
                    "entered-in-error",
                    "unknown",
                ],
            )?;
        }
        "Task" => {
            check(
                "status",
                &[
                    "draft",
                    "requested",
                    "received",
                    "accepted",
                    "rejected",
                    "ready",
                    "cancelled",
                    "in-progress",
                    "on-hold",
                    "failed",
                    "completed",
                    "entered-in-error",
                ],
            )?;
            check(
                "intent",
                &[
                    "unknown",
                    "proposal",
                    "plan",
                    "order",
                    "original-order",
                    "reflex-order",
                    "filler-order",
                    "instance-order",
                    "option",
                ],
            )?;
        }
        "Appointment" => {
            check(
                "status",
                &[
                    "proposed",
                    "pending",
                    "booked",
                    "arrived",
                    "fulfilled",
                    "cancelled",
                    "noshow",
                    "entered-in-error",
                    "checked-in",
                    "waitlist",
                ],
            )?;
        }
        "Communication" => {
            check(
                "status",
                &[
                    "preparation",
                    "in-progress",
                    "not-done",
                    "on-hold",
                    "stopped",
                    "completed",
                    "entered-in-error",
                    "unknown",
                ],
            )?;
        }
        "Immunization" => {
            check("status", &["completed", "entered-in-error", "not-done"])?;
        }
        "Patient" => {
            check("gender", &["male", "female", "other", "unknown"])?;
        }
        "AllergyIntolerance" => {
            check("type", &["allergy", "intolerance"])?;
            check("criticality", &["low", "high", "unable-to-assess"])?;
        }
        _ => {}
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_invalid_servicerequest_cancelled_accepts_revoked() {
        let bad = json!({"resourceType": "ServiceRequest", "status": "cancelled", "intent": "order"});
        assert!(validate_required_valuesets(&bad).is_err());
        let ok = json!({"resourceType": "ServiceRequest", "status": "revoked", "intent": "order"});
        assert!(validate_required_valuesets(&ok).is_ok());
    }
}
