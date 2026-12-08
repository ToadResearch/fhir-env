use crate::model::{FhirDateInterval, ResourceType};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// How resources straddling `as_of` (`start <= as_of < end`) are handled.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TemporalClipPolicy {
    /// Default v1 policy: strip future `period.end` / `effectivePeriod.end` / `performedPeriod.end`
    /// and downgrade completed/finished status to `in-progress`, plus hide future `Patient.deceasedDateTime`.
    ClipFutureEnd,
    /// Legacy replay policy: drop records with `start > as_of` without mutating straddling records.
    StrictRaw,
}

impl Default for TemporalClipPolicy {
    fn default() -> Self {
        Self::ClipFutureEnd
    }
}

/// Hard engine-level temporal visibility cutoff (`as_of`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TemporalMask {
    pub as_of: FhirDateInterval,
    pub clip_policy: TemporalClipPolicy,
}

impl TemporalMask {
    pub fn parse(as_of: &str, clip_policy: TemporalClipPolicy) -> Option<Self> {
        let interval = FhirDateInterval::parse(as_of)?;
        Some(Self {
            as_of: interval,
            clip_policy,
        })
    }

    pub fn cutoff_ms(&self) -> i64 {
        self.as_of.effective_end_ms()
    }

    /// True iff `dt` occurs strictly after `as_of`.
    /// - When `as_of` is date-only (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`), compares in local calendar days
    ///   so evening timestamps like `2180-08-10T22:00:00-04:00` remain visible on `as_of = "2180-08-10"`.
    /// - When `as_of` has a clock time / timezone, compares exact UTC milliseconds.
    /// - Open-start periods (`{ "end": "2180-08-01" }`) anchor at `end` so they never leak early.
    pub fn is_after_cutoff(&self, dt: &FhirDateInterval) -> bool {
        if self.as_of.is_date_only() {
            if let (Some(anchor_day), Some(cutoff_day)) =
                (dt.visibility_start_day(), self.as_of.local_end_day())
            {
                return anchor_day > cutoff_day;
            }
        }
        dt.visibility_start_ms() > self.cutoff_ms()
    }

    /// True iff a resource with `primary_time` (or `visibility_time`) is visible at or before `as_of`.
    /// Undated structural resources (`Patient`, `Organization`, `Location`, `Medication`, etc.)
    /// remain visible.
    pub fn is_visible(&self, primary_time: Option<&FhirDateInterval>) -> bool {
        match primary_time {
            None => true,
            Some(t) => !self.is_after_cutoff(t),
        }
    }

    fn str_is_after_cutoff(&self, s: &str) -> bool {
        FhirDateInterval::parse(s).is_some_and(|dt| self.is_after_cutoff(&dt))
    }

    fn period_end_after_cutoff(&self, p: &serde_json::Map<String, Value>) -> bool {
        p.get("end")
            .and_then(Value::as_str)
            .is_some_and(|s| self.str_is_after_cutoff(s))
    }

    fn period_start_after_cutoff(&self, p: &serde_json::Map<String, Value>) -> bool {
        p.get("start")
            .and_then(Value::as_str)
            .is_some_and(|s| self.str_is_after_cutoff(s))
    }

    /// Project a visible resource through `clip_policy` so no post-`as_of` end dates,
    /// discharge dispositions, resolutions, deaths, or `meta.lastUpdated` timestamps leak.
    pub fn project_resource(&self, resource_type: &ResourceType, raw: &Value) -> Value {
        if self.clip_policy == TemporalClipPolicy::StrictRaw {
            return raw.clone();
        }
        let Some(obj) = raw.as_object() else {
            return raw.clone();
        };

        const TOP_PERIOD_FIELDS: &[&str] = &[
            "period",
            "effectivePeriod",
            "performedPeriod",
            "occurrencePeriod",
            "onsetPeriod",
            "executionPeriod",
        ];

        // Fast check: does this resource have any future field requiring redaction?
        let mut needs_clip = TOP_PERIOD_FIELDS.iter().any(|field| {
            obj.get(*field)
                .and_then(Value::as_object)
                .is_some_and(|p| self.period_end_after_cutoff(p))
        });

        if !needs_clip {
            if obj
                .get("context")
                .and_then(|c| c.get("period"))
                .and_then(Value::as_object)
                .is_some_and(|p| self.period_end_after_cutoff(p))
            {
                needs_clip = true;
            }
        }
        if !needs_clip {
            if obj
                .get("collection")
                .and_then(|c| c.get("collectedPeriod"))
                .and_then(Value::as_object)
                .is_some_and(|p| self.period_end_after_cutoff(p))
            {
                needs_clip = true;
            }
        }
        if !needs_clip && matches!(resource_type, ResourceType::Patient) {
            if obj
                .get("deceasedDateTime")
                .and_then(Value::as_str)
                .is_some_and(|s| self.str_is_after_cutoff(s))
            {
                needs_clip = true;
            }
        }
        if !needs_clip && matches!(resource_type, ResourceType::Condition) {
            if obj
                .get("abatementDateTime")
                .and_then(Value::as_str)
                .is_some_and(|s| self.str_is_after_cutoff(s))
            {
                needs_clip = true;
            } else if let Some(ap) = obj.get("abatementPeriod").and_then(Value::as_object) {
                if self.period_start_after_cutoff(ap) || self.period_end_after_cutoff(ap) {
                    needs_clip = true;
                }
            }
        }
        if !needs_clip {
            if obj
                .get("meta")
                .and_then(|m| m.get("lastUpdated"))
                .and_then(Value::as_str)
                .is_some_and(|s| self.str_is_after_cutoff(s))
            {
                needs_clip = true;
            }
        }
        if !needs_clip {
            return raw.clone();
        }

        let mut cloned = raw.clone();
        if let Some(map) = cloned.as_object_mut() {
            let mut clipped_period = false;
            let mut clipped_encounter_period = false;
            for field in TOP_PERIOD_FIELDS {
                if let Some(period) = map.get_mut(*field).and_then(Value::as_object_mut) {
                    if self.period_end_after_cutoff(period) {
                        period.remove("end");
                        clipped_period = true;
                        if *field == "period" && matches!(resource_type, ResourceType::Encounter) {
                            clipped_encounter_period = true;
                        }
                    }
                }
            }
            if let Some(ctx_period) = map
                .get_mut("context")
                .and_then(Value::as_object_mut)
                .and_then(|c| c.get_mut("period"))
                .and_then(Value::as_object_mut)
            {
                if self.period_end_after_cutoff(ctx_period) {
                    ctx_period.remove("end");
                }
            }
            if let Some(coll_period) = map
                .get_mut("collection")
                .and_then(Value::as_object_mut)
                .and_then(|c| c.get_mut("collectedPeriod"))
                .and_then(Value::as_object_mut)
            {
                if self.period_end_after_cutoff(coll_period) {
                    coll_period.remove("end");
                }
            }

            if clipped_period {
                if let Some(st) = map.get("status").and_then(Value::as_str) {
                    if matches!(st, "finished" | "completed") {
                        map.insert("status".into(), Value::String("in-progress".into()));
                    }
                }
            }
            if clipped_encounter_period {
                map.remove("length");
                let mut remove_hosp = false;
                if let Some(hosp) = map.get_mut("hospitalization").and_then(Value::as_object_mut) {
                    hosp.remove("dischargeDisposition");
                    if hosp.is_empty() {
                        remove_hosp = true;
                    }
                }
                if remove_hosp {
                    map.remove("hospitalization");
                }
            }
            if matches!(resource_type, ResourceType::Patient) {
                let future_death = map
                    .get("deceasedDateTime")
                    .and_then(Value::as_str)
                    .is_some_and(|s| self.str_is_after_cutoff(s));
                if future_death {
                    map.remove("deceasedDateTime");
                }
            }
            if matches!(resource_type, ResourceType::Condition) {
                let mut reverted_abatement = false;
                let future_abate_dt = map
                    .get("abatementDateTime")
                    .and_then(Value::as_str)
                    .is_some_and(|s| self.str_is_after_cutoff(s));
                if future_abate_dt {
                    map.remove("abatementDateTime");
                    reverted_abatement = true;
                }
                let mut remove_abate_period = false;
                if let Some(ap) = map.get_mut("abatementPeriod").and_then(Value::as_object_mut) {
                    let start_after = self.period_start_after_cutoff(ap);
                    let end_after = self.period_end_after_cutoff(ap);
                    let has_start = ap.get("start").and_then(Value::as_str).is_some();
                    if start_after || (!has_start && end_after) {
                        remove_abate_period = true;
                        reverted_abatement = true;
                    } else if end_after {
                        ap.remove("end");
                        reverted_abatement = true;
                    }
                }
                if remove_abate_period {
                    map.remove("abatementPeriod");
                }
                if reverted_abatement {
                    revert_condition_clinical_status_to_active(map);
                }
            }
            if let Some(meta) = map.get_mut("meta").and_then(Value::as_object_mut) {
                let future_lu = meta
                    .get("lastUpdated")
                    .and_then(Value::as_str)
                    .is_some_and(|s| self.str_is_after_cutoff(s));
                if future_lu {
                    meta.remove("lastUpdated");
                }
            }
        }
        cloned
    }
}

fn revert_condition_clinical_status_to_active(map: &mut serde_json::Map<String, Value>) {
    let Some(cs) = map.get_mut("clinicalStatus").and_then(Value::as_object_mut) else {
        return;
    };
    if let Some(codings) = cs.get_mut("coding").and_then(Value::as_array_mut) {
        for c in codings {
            if let Some(cobj) = c.as_object_mut() {
                let is_non_active = cobj
                    .get("code")
                    .and_then(Value::as_str)
                    .is_some_and(|s| {
                        matches!(
                            s.to_ascii_lowercase().as_str(),
                            "resolved" | "remission" | "inactive"
                        )
                    });
                if is_non_active {
                    cobj.insert("code".into(), Value::String("active".into()));
                    if cobj.contains_key("display") {
                        cobj.insert("display".into(), Value::String("Active".into()));
                    }
                }
            }
        }
    }
    let text_non_active = cs
        .get("text")
        .and_then(Value::as_str)
        .is_some_and(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "resolved" | "remission" | "inactive"
            )
        });
    if text_non_active {
        cs.insert("text".into(), Value::String("active".into()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn clips_straddling_encounter_and_future_death() {
        let mask = TemporalMask::parse("2180-07-25", TemporalClipPolicy::ClipFutureEnd).unwrap();
        let enc = json!({
            "resourceType": "Encounter",
            "id": "e1",
            "status": "finished",
            "period": {
                "start": "2180-07-23T10:00:00-04:00",
                "end": "2180-07-30T14:00:00-04:00"
            },
            "length": {"value": 7, "unit": "d"},
            "hospitalization": {
                "admitSource": {"text": "Emergency"},
                "dischargeDisposition": {"text": "Home"}
            },
            "meta": {"versionId": "2", "lastUpdated": "2180-07-30T15:00:00-04:00"}
        });
        let proj = mask.project_resource(&ResourceType::Encounter, &enc);
        assert_eq!(proj["status"], "in-progress");
        assert!(proj["period"].get("end").is_none());
        assert!(proj["period"].get("start").is_some());
        assert!(proj.get("length").is_none());
        assert!(proj["hospitalization"].get("dischargeDisposition").is_none());
        assert!(proj["hospitalization"].get("admitSource").is_some());
        assert!(proj["meta"].get("lastUpdated").is_none());

        let pat = json!({
            "resourceType": "Patient",
            "id": "p1",
            "deceasedDateTime": "2180-08-01T00:00:00Z"
        });
        let proj_pat = mask.project_resource(&ResourceType::Patient, &pat);
        assert!(proj_pat.get("deceasedDateTime").is_none());
    }

    #[test]
    fn clips_condition_abatement_reverts_clinical_status_and_nested_periods() {
        let mask = TemporalMask::parse("2180-07-25", TemporalClipPolicy::ClipFutureEnd).unwrap();
        let cond = json!({
            "resourceType": "Condition",
            "id": "c1",
            "clinicalStatus": {
                "coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "resolved", "display": "Resolved"}],
                "text": "resolved"
            },
            "onsetPeriod": {"start": "2180-07-01", "end": "2180-08-10"},
            "abatementDateTime": "2180-08-01T10:00:00-04:00",
            "meta": {"lastUpdated": "2180-08-01T12:00:00-04:00"}
        });
        let proj = mask.project_resource(&ResourceType::Condition, &cond);
        assert!(proj.get("abatementDateTime").is_none());
        assert!(proj["onsetPeriod"].get("end").is_none());
        assert_eq!(proj["clinicalStatus"]["coding"][0]["code"], "active");
        assert_eq!(proj["clinicalStatus"]["text"], "active");
        assert!(proj["meta"].get("lastUpdated").is_none());

        let cond_p = json!({
            "resourceType": "Condition",
            "id": "c2",
            "clinicalStatus": {"coding": [{"code": "remission"}], "text": "remission"},
            "abatementPeriod": {"start": "2180-07-20", "end": "2180-08-05"}
        });
        let proj_p = mask.project_resource(&ResourceType::Condition, &cond_p);
        assert!(proj_p["abatementPeriod"].get("end").is_none());
        assert_eq!(proj_p["clinicalStatus"]["coding"][0]["code"], "active");
        assert_eq!(proj_p["clinicalStatus"]["text"], "active");

        let doc = json!({
            "resourceType": "DocumentReference",
            "id": "d1",
            "date": "2180-07-23T10:00:00-04:00",
            "context": {"period": {"start": "2180-07-23", "end": "2180-07-30"}}
        });
        let proj_doc = mask.project_resource(&ResourceType::DocumentReference, &doc);
        assert!(proj_doc["context"]["period"].get("end").is_none());

        let sr = json!({
            "resourceType": "ServiceRequest",
            "id": "sr1",
            "status": "completed",
            "occurrencePeriod": {"start": "2180-07-20", "end": "2180-08-05"}
        });
        let proj_sr = mask.project_resource(&ResourceType::ServiceRequest, &sr);
        assert!(proj_sr["occurrencePeriod"].get("end").is_none());
        assert_eq!(proj_sr["status"], "in-progress");

        let spec = json!({
            "resourceType": "Specimen",
            "id": "sp1",
            "collection": {"collectedPeriod": {"start": "2180-07-24", "end": "2180-07-29"}}
        });
        let proj_spec = mask.project_resource(&ResourceType::Specimen, &spec);
        assert!(proj_spec["collection"]["collectedPeriod"].get("end").is_none());
    }

    #[test]
    fn date_only_as_of_uses_local_calendar_day_and_hides_open_start_future_period() {
        let mask = TemporalMask::parse("2180-08-10", TemporalClipPolicy::ClipFutureEnd).unwrap();
        // Evening MIMIC record on as_of local day MUST be visible!
        let evening = FhirDateInterval::parse("2180-08-10T22:00:00-04:00").unwrap();
        assert!(mask.is_visible(Some(&evening)));
        // Next local day MUST be hidden!
        let next_day = FhirDateInterval::parse("2180-08-11T00:10:00-04:00").unwrap();
        assert!(!mask.is_visible(Some(&next_day)));
        // Open-start Period with future end MUST be hidden before its end!
        let open_future = FhirDateInterval::from_period(None, Some("2180-08-15")).unwrap();
        assert!(!mask.is_visible(Some(&open_future)));
        let open_past = FhirDateInterval::from_period(None, Some("2180-08-10")).unwrap();
        assert!(mask.is_visible(Some(&open_past)));
    }
}
