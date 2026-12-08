use serde::{Deserialize, Serialize};
use std::fmt;

/// Core FHIR R4 resource types with an escape hatch for custom/less-common types.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum ResourceType {
    Patient,
    Encounter,
    Condition,
    Observation,
    MedicationRequest,
    MedicationStatement,
    MedicationAdministration,
    MedicationDispense,
    Medication,
    AllergyIntolerance,
    DiagnosticReport,
    DocumentReference,
    Binary,
    Procedure,
    ServiceRequest,
    Immunization,
    Specimen,
    CarePlan,
    CareTeam,
    Goal,
    Practitioner,
    PractitionerRole,
    Organization,
    Location,
    Provenance,
    AuditEvent,
    Device,
    DeviceRequest,
    DeviceUseStatement,
    ImagingStudy,
    List,
    Communication,
    CommunicationRequest,
    Task,
    Coverage,
    Flag,
    RelatedPerson,
    Appointment,
    AppointmentResponse,
    Schedule,
    Slot,
    EpisodeOfCare,
    Composition,
    Consent,
    NutritionOrder,
    SupplyDelivery,
    HealthcareService,
    Claim,
    ExplanationOfBenefit,
    Other(String),
}

impl ResourceType {
    pub fn from_str_name(s: &str) -> Self {
        match s {
            "Patient" => Self::Patient,
            "Encounter" => Self::Encounter,
            "Condition" => Self::Condition,
            "Observation" => Self::Observation,
            "MedicationRequest" => Self::MedicationRequest,
            "MedicationStatement" => Self::MedicationStatement,
            "MedicationAdministration" => Self::MedicationAdministration,
            "MedicationDispense" => Self::MedicationDispense,
            "Medication" => Self::Medication,
            "AllergyIntolerance" => Self::AllergyIntolerance,
            "DiagnosticReport" => Self::DiagnosticReport,
            "DocumentReference" => Self::DocumentReference,
            "Binary" => Self::Binary,
            "Procedure" => Self::Procedure,
            "ServiceRequest" => Self::ServiceRequest,
            "Immunization" => Self::Immunization,
            "Specimen" => Self::Specimen,
            "CarePlan" => Self::CarePlan,
            "CareTeam" => Self::CareTeam,
            "Goal" => Self::Goal,
            "Practitioner" => Self::Practitioner,
            "PractitionerRole" => Self::PractitionerRole,
            "Organization" => Self::Organization,
            "Location" => Self::Location,
            "Provenance" => Self::Provenance,
            "AuditEvent" => Self::AuditEvent,
            "Device" => Self::Device,
            "DeviceRequest" => Self::DeviceRequest,
            "DeviceUseStatement" => Self::DeviceUseStatement,
            "ImagingStudy" => Self::ImagingStudy,
            "List" => Self::List,
            "Communication" => Self::Communication,
            "CommunicationRequest" => Self::CommunicationRequest,
            "Task" => Self::Task,
            "Coverage" => Self::Coverage,
            "Flag" => Self::Flag,
            "RelatedPerson" => Self::RelatedPerson,
            "Appointment" => Self::Appointment,
            "AppointmentResponse" => Self::AppointmentResponse,
            "Schedule" => Self::Schedule,
            "Slot" => Self::Slot,
            "EpisodeOfCare" => Self::EpisodeOfCare,
            "Composition" => Self::Composition,
            "Consent" => Self::Consent,
            "NutritionOrder" => Self::NutritionOrder,
            "SupplyDelivery" => Self::SupplyDelivery,
            "HealthcareService" => Self::HealthcareService,
            "Claim" => Self::Claim,
            "ExplanationOfBenefit" => Self::ExplanationOfBenefit,
            other => Self::Other(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Patient => "Patient",
            Self::Encounter => "Encounter",
            Self::Condition => "Condition",
            Self::Observation => "Observation",
            Self::MedicationRequest => "MedicationRequest",
            Self::MedicationStatement => "MedicationStatement",
            Self::MedicationAdministration => "MedicationAdministration",
            Self::MedicationDispense => "MedicationDispense",
            Self::Medication => "Medication",
            Self::AllergyIntolerance => "AllergyIntolerance",
            Self::DiagnosticReport => "DiagnosticReport",
            Self::DocumentReference => "DocumentReference",
            Self::Binary => "Binary",
            Self::Procedure => "Procedure",
            Self::ServiceRequest => "ServiceRequest",
            Self::Immunization => "Immunization",
            Self::Specimen => "Specimen",
            Self::CarePlan => "CarePlan",
            Self::CareTeam => "CareTeam",
            Self::Goal => "Goal",
            Self::Practitioner => "Practitioner",
            Self::PractitionerRole => "PractitionerRole",
            Self::Organization => "Organization",
            Self::Location => "Location",
            Self::Provenance => "Provenance",
            Self::AuditEvent => "AuditEvent",
            Self::Device => "Device",
            Self::DeviceRequest => "DeviceRequest",
            Self::DeviceUseStatement => "DeviceUseStatement",
            Self::ImagingStudy => "ImagingStudy",
            Self::List => "List",
            Self::Communication => "Communication",
            Self::CommunicationRequest => "CommunicationRequest",
            Self::Task => "Task",
            Self::Coverage => "Coverage",
            Self::Flag => "Flag",
            Self::RelatedPerson => "RelatedPerson",
            Self::Appointment => "Appointment",
            Self::AppointmentResponse => "AppointmentResponse",
            Self::Schedule => "Schedule",
            Self::Slot => "Slot",
            Self::EpisodeOfCare => "EpisodeOfCare",
            Self::Composition => "Composition",
            Self::Consent => "Consent",
            Self::NutritionOrder => "NutritionOrder",
            Self::SupplyDelivery => "SupplyDelivery",
            Self::HealthcareService => "HealthcareService",
            Self::Claim => "Claim",
            Self::ExplanationOfBenefit => "ExplanationOfBenefit",
            Self::Other(s) => s.as_str(),
        }
    }

    pub fn is_patient_compartment(&self) -> bool {
        !matches!(
            self,
            Self::Medication
                | Self::Organization
                | Self::Practitioner
                | Self::PractitionerRole
                | Self::Location
                | Self::Schedule
                | Self::Slot
                | Self::HealthcareService
                | Self::Binary
        )
    }

    pub fn all_known_clinical() -> &'static [ResourceType] {
        &[
            Self::Patient,
            Self::Encounter,
            Self::Condition,
            Self::Observation,
            Self::MedicationRequest,
            Self::MedicationStatement,
            Self::MedicationAdministration,
            Self::MedicationDispense,
            Self::Medication,
            Self::AllergyIntolerance,
            Self::DiagnosticReport,
            Self::DocumentReference,
            Self::Binary,
            Self::Procedure,
            Self::ServiceRequest,
            Self::Immunization,
            Self::Specimen,
            Self::CarePlan,
            Self::CareTeam,
            Self::Goal,
            Self::Practitioner,
            Self::PractitionerRole,
            Self::Organization,
            Self::Location,
            Self::Provenance,
            Self::AuditEvent,
            Self::Device,
            Self::DeviceRequest,
            Self::DeviceUseStatement,
            Self::ImagingStudy,
            Self::List,
            Self::Communication,
            Self::CommunicationRequest,
            Self::Task,
            Self::Coverage,
            Self::Flag,
            Self::RelatedPerson,
            Self::Appointment,
            Self::AppointmentResponse,
            Self::Schedule,
            Self::Slot,
            Self::EpisodeOfCare,
            Self::Composition,
            Self::Consent,
            Self::NutritionOrder,
            Self::SupplyDelivery,
            Self::HealthcareService,
        ]
    }
}

impl fmt::Display for ResourceType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compact index into `ChartIndex::resources`.
#[derive(Copy, Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct ResIdx(pub u32);

/// Parsed canonical FHIR `Type/id` reference.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct ResourceRef {
    pub resource_type: String,
    pub id: String,
}

impl ResourceRef {
    pub fn new(resource_type: impl Into<String>, id: impl Into<String>) -> Self {
        Self {
            resource_type: resource_type.into(),
            id: id.into(),
        }
    }

    pub fn canonical(&self) -> String {
        format!("{}/{}", self.resource_type, self.id)
    }

    /// Parses relative (`Type/id`), versioned (`Type/id/_history/2`), absolute URL
    /// (`https://example.org/fhir/Type/id`), or `fhir:Type/id` references.
    /// Rejects `#contained` and `urn:uuid:...` internal references.
    pub fn parse(raw: &str) -> Option<Self> {
        let mut s = raw.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with("urn:") {
            return None;
        }
        if let Some(rest) = s.strip_prefix("fhir:") {
            s = rest.trim();
        }
        if let Some(hash_idx) = s.find('#') {
            s = &s[..hash_idx];
        }
        if let Some(q_idx) = s.find('?') {
            s = &s[..q_idx];
        }
        if let Some(scheme_idx) = s.find("://") {
            let after_scheme = &s[scheme_idx + 3..];
            let path_start = after_scheme.find('/')?;
            s = &after_scheme[path_start..];
        }
        let parts: Vec<&str> = s.split('/').filter(|p| !p.is_empty()).collect();
        if parts.len() < 2 {
            return None;
        }
        let (rt, id) = if let Some(hist_pos) = parts.iter().position(|p| *p == "_history") {
            if hist_pos < 2 {
                return None;
            }
            (parts[hist_pos - 2], parts[hist_pos - 1])
        } else {
            (parts[parts.len() - 2], parts[parts.len() - 1])
        };
        if !is_valid_resource_type_token(rt) || !is_valid_fhir_id(id) {
            return None;
        }
        Some(Self::new(rt, id))
    }
}

fn is_valid_resource_type_token(rt: &str) -> bool {
    let mut chars = rt.chars();
    match chars.next() {
        Some(c) if c.is_ascii_uppercase() => chars.all(|c| c.is_ascii_alphanumeric()),
        _ => false,
    }
}

fn is_valid_fhir_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.' || b == b'_')
}

/// Normalize a citation reference string to `Type/id` when it parses as a FHIR ref.
pub fn normalize_fhir_ref(raw: &str) -> String {
    ResourceRef::parse(raw)
        .map(|r| r.canonical())
        .unwrap_or_else(|| raw.trim().to_string())
}

/// Polymorphic citation grammar supporting FHIR records and external PubMed/guideline citations.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum CitationRef {
    Fhir(ResourceRef),
    Pmid(String),
    Pmcid(String),
    Guideline {
        source: String,
        key: String,
        block_id: Option<String>,
    },
    Unknown(String),
}

impl CitationRef {
    pub fn parse(raw: &str) -> Self {
        let s = raw.trim();
        if let Some(rest) = s.strip_prefix("pmid:").or_else(|| s.strip_prefix("PMID:")) {
            let id = rest.trim();
            if !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()) {
                return Self::Pmid(id.to_string());
            }
        }
        if let Some(rest) = s.strip_prefix("pmcid:").or_else(|| s.strip_prefix("PMCID:")) {
            let id = rest.trim();
            if !id.is_empty() {
                return Self::Pmcid(id.to_uppercase());
            }
        }
        if let Some(rest) = s.strip_prefix("guideline:") {
            let (main_part, block_id) = match rest.split_once('#') {
                Some((m, b)) => (m, if b.is_empty() { None } else { Some(b.to_string()) }),
                None => (rest, None),
            };
            if let Some((source, key)) = main_part.split_once(':') {
                if !source.is_empty() && !key.is_empty() {
                    return Self::Guideline {
                        source: source.to_string(),
                        key: key.to_string(),
                        block_id,
                    };
                }
            }
        }
        if let Some(r) = ResourceRef::parse(s) {
            return Self::Fhir(r);
        }
        Self::Unknown(s.to_string())
    }

    pub fn canonical(&self) -> String {
        match self {
            Self::Fhir(r) => r.canonical(),
            Self::Pmid(id) => format!("pmid:{id}"),
            Self::Pmcid(id) => format!("pmcid:{id}"),
            Self::Guideline {
                source,
                key,
                block_id: Some(b),
            } => format!("guideline:{source}:{key}#{b}"),
            Self::Guideline {
                source,
                key,
                block_id: None,
            } => format!("guideline:{source}:{key}"),
            Self::Unknown(s) => s.clone(),
        }
    }

    pub fn as_fhir(&self) -> Option<&ResourceRef> {
        match self {
            Self::Fhir(r) => Some(r),
            _ => None,
        }
    }
}

/// Precision of a parsed FHIR date/dateTime value.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DatePrecision {
    Year,
    Month,
    Day,
    Minute,
    Second,
    Millisecond,
}

/// FHIR R4 date search prefix.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DatePrefix {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
    Sa,
    Eb,
    Ap,
}

impl DatePrefix {
    pub fn split(raw: &str) -> (Self, &str) {
        if raw.len() >= 2 {
            let (head, tail) = raw.split_at(2);
            match head {
                "eq" => return (Self::Eq, tail),
                "ne" => return (Self::Ne, tail),
                "gt" => return (Self::Gt, tail),
                "ge" => return (Self::Ge, tail),
                "lt" => return (Self::Lt, tail),
                "le" => return (Self::Le, tail),
                "sa" => return (Self::Sa, tail),
                "eb" => return (Self::Eb, tail),
                "ap" => return (Self::Ap, tail),
                _ => {}
            }
        }
        (Self::Eq, raw)
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Sa => "sa",
            Self::Eb => "eb",
            Self::Ap => "ap",
        }
    }
}

/// Exact UTC millisecond interval `[start_ms, end_ms]` representing either an imprecise date
/// (`2180-08-10` -> full day), an exact timestamp, or a FHIR `Period { start, end }`.
/// Uses proleptic Gregorian arithmetic supporting years `0001..=9999` (including MIMIC 2100s).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FhirDateInterval {
    /// Inclusive UTC start in milliseconds since 1970-01-01T00:00:00Z.
    pub start_ms: i64,
    /// Inclusive UTC end in milliseconds (None = open-ended period).
    pub end_ms: Option<i64>,
    /// Original precision of the start date/time.
    pub precision: DatePrecision,
    /// Whether the parsed timestamp explicitly named a timezone (`Z` or `±HH:MM`).
    pub has_tz: bool,
    /// Local calendar date `"YYYY-MM-DD"` (or prefix for Year/Month) for fast day comparisons.
    pub local_date: String,
    /// Local calendar end date `"YYYY-MM-DD"` (or prefix for Year/Month); None for open-ended periods.
    #[serde(default)]
    pub end_local_date: Option<String>,
    /// Local clock minute `"YYYY-MM-DDTHH:MM"` when time is present.
    pub local_minute: Option<String>,
    /// Raw string for stable lexicographic tie-breaking.
    pub raw: String,
}

impl FhirDateInterval {
    /// Parse a single FHIR ISO-8601 date or dateTime (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`,
    /// `YYYY-MM-DDTHH:MM(:SS(.fff)?)?(Z|[+-]HH:MM)?`).
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.len() < 4 || !s.is_ascii() {
            return None;
        }
        let b = s.as_bytes();
        if !b[0..4].iter().all(u8::is_ascii_digit) {
            return None;
        }
        let year: i32 = s[0..4].parse().ok()?;
        if !(1..=9999).contains(&year) {
            return None;
        }
        // YYYY
        if s.len() == 4 {
            let start_ms = ymd_hms_ms(year, 1, 1, 0, 0, 0, 0)?;
            let end_ms = ymd_hms_ms(year, 12, 31, 23, 59, 59, 999)?;
            return Some(Self {
                start_ms,
                end_ms: Some(end_ms),
                precision: DatePrecision::Year,
                has_tz: false,
                local_date: s.to_string(),
                end_local_date: Some(s.to_string()),
                local_minute: None,
                raw: s.to_string(),
            });
        }
        if *b.get(4)? != b'-' {
            return None;
        }
        if s.len() < 7 || !b[5..7].iter().all(u8::is_ascii_digit) {
            return None;
        }
        let month: u32 = s[5..7].parse().ok()?;
        if !(1..=12).contains(&month) {
            return None;
        }
        // YYYY-MM
        if s.len() == 7 {
            let last_day = days_in_month(year, month);
            let start_ms = ymd_hms_ms(year, month, 1, 0, 0, 0, 0)?;
            let end_ms = ymd_hms_ms(year, month, last_day, 23, 59, 59, 999)?;
            return Some(Self {
                start_ms,
                end_ms: Some(end_ms),
                precision: DatePrecision::Month,
                has_tz: false,
                local_date: s.to_string(),
                end_local_date: Some(s.to_string()),
                local_minute: None,
                raw: s.to_string(),
            });
        }
        if *b.get(7)? != b'-' {
            return None;
        }
        if s.len() < 10 || !b[8..10].iter().all(u8::is_ascii_digit) {
            return None;
        }
        let day: u32 = s[8..10].parse().ok()?;
        if day < 1 || day > days_in_month(year, month) {
            return None;
        }
        let local_date = format!("{year:04}-{month:02}-{day:02}");
        // YYYY-MM-DD
        if s.len() == 10 {
            let start_ms = ymd_hms_ms(year, month, day, 0, 0, 0, 0)?;
            let end_ms = ymd_hms_ms(year, month, day, 23, 59, 59, 999)?;
            return Some(Self {
                start_ms,
                end_ms: Some(end_ms),
                precision: DatePrecision::Day,
                has_tz: false,
                local_date: local_date.clone(),
                end_local_date: Some(local_date),
                local_minute: None,
                raw: s.to_string(),
            });
        }
        let sep = *b.get(10)?;
        if sep != b'T' && sep != b't' && sep != b' ' {
            return None;
        }
        let time_part = &s[11..];
        let (hms_part, tz_offset_secs, has_tz) = split_timezone(time_part)?;
        let (hour, min, sec_opt, ms_opt) = parse_hms(hms_part)?;
        let local_minute = Some(format!("{local_date}T{hour:02}:{min:02}"));
        let offset_ms = (tz_offset_secs as i64) * 1000;
        let (start_ms, end_ms, precision) = match (sec_opt, ms_opt) {
            (None, _) => {
                let s_ms = ymd_hms_ms(year, month, day, hour, min, 0, 0)? - offset_ms;
                let e_ms = ymd_hms_ms(year, month, day, hour, min, 59, 999)? - offset_ms;
                (s_ms, e_ms, DatePrecision::Minute)
            }
            (Some(sec), None) => {
                let s_ms = ymd_hms_ms(year, month, day, hour, min, sec, 0)? - offset_ms;
                let e_ms = ymd_hms_ms(year, month, day, hour, min, sec, 999)? - offset_ms;
                (s_ms, e_ms, DatePrecision::Second)
            }
            (Some(sec), Some(ms)) => {
                let s_ms = ymd_hms_ms(year, month, day, hour, min, sec, ms)? - offset_ms;
                (s_ms, s_ms, DatePrecision::Millisecond)
            }
        };
        Some(Self {
            start_ms,
            end_ms: Some(end_ms),
            precision,
            has_tz,
            local_date: local_date.clone(),
            end_local_date: Some(local_date),
            local_minute,
            raw: s.to_string(),
        })
    }

    /// Parse a FHIR `Period { start, end }` JSON object.
    pub fn from_period(start: Option<&str>, end: Option<&str>) -> Option<Self> {
        match (start.and_then(Self::parse), end.and_then(Self::parse)) {
            (Some(s), Some(e)) => Some(Self {
                start_ms: s.start_ms,
                end_ms: e.end_ms.or(Some(e.start_ms)),
                precision: s.precision,
                has_tz: s.has_tz,
                local_date: s.local_date,
                end_local_date: e.end_local_date.or(Some(e.local_date)),
                local_minute: s.local_minute,
                raw: s.raw,
            }),
            (Some(s), None) => Some(Self {
                start_ms: s.start_ms,
                end_ms: None,
                precision: s.precision,
                has_tz: s.has_tz,
                local_date: s.local_date,
                end_local_date: None,
                local_minute: s.local_minute,
                raw: s.raw,
            }),
            (None, Some(e)) => Some(Self {
                start_ms: i64::MIN / 4,
                end_ms: e.end_ms.or(Some(e.start_ms)),
                precision: e.precision,
                has_tz: e.has_tz,
                local_date: e.local_date.clone(),
                end_local_date: e.end_local_date.or(Some(e.local_date)),
                local_minute: e.local_minute,
                raw: e.raw,
            }),
            (None, None) => None,
        }
    }

    pub fn effective_end_ms(&self) -> i64 {
        self.end_ms.unwrap_or(i64::MAX / 4)
    }

    /// True if this interval comes from an open-start `Period { "end": ... }` without `start`.
    pub fn is_open_start(&self) -> bool {
        self.start_ms == i64::MIN / 4
    }

    /// True if this parsed interval represents a date-only value (`YYYY`, `YYYY-MM`, or `YYYY-MM-DD`)
    /// with no clock time or timezone suffix.
    pub fn is_date_only(&self) -> bool {
        matches!(
            self.precision,
            DatePrecision::Year | DatePrecision::Month | DatePrecision::Day
        ) && !self.has_tz
            && self.local_minute.is_none()
    }

    /// Inclusive start day (days since 1970-01-01) in local calendar coordinates (`None` for open-start periods).
    pub fn local_start_day(&self) -> Option<i64> {
        if self.is_open_start() {
            return None;
        }
        parse_local_date_day_range(&self.local_date).map(|(s, _)| s)
    }

    /// Inclusive end day (days since 1970-01-01) in local calendar coordinates (`None` for open-end periods).
    pub fn local_end_day(&self) -> Option<i64> {
        if self.end_ms.is_none() {
            return None;
        }
        let end_str = self
            .end_local_date
            .as_deref()
            .unwrap_or(self.local_date.as_str());
        parse_local_date_day_range(end_str).map(|(_, e)| e)
    }

    /// Local calendar day used for `as_of` temporal visibility checks.
    /// For open-start `Period { "end": "2180-08-01" }`, anchors at `end` so future-only periods never leak early!
    pub fn visibility_start_day(&self) -> Option<i64> {
        if self.is_open_start() {
            self.local_end_day()
        } else {
            parse_local_date_day_range(&self.local_date).map(|(s, _)| s)
        }
    }

    /// Exact UTC epoch ms used for timestamp-precision `as_of` visibility checks.
    /// For open-start `Period { "end": ... }`, anchors at the parsed `end` start_ms rather than `i64::MIN / 4`.
    pub fn visibility_start_ms(&self) -> i64 {
        if self.is_open_start() {
            Self::parse(&self.raw)
                .map(|d| d.start_ms)
                .unwrap_or_else(|| self.effective_end_ms())
        } else {
            self.start_ms
        }
    }

    /// FHIR R4 interval comparison semantics (`https://hl7.org/fhir/R4/search.html#date`).
    /// `self` is the resource's date/period interval; `target` is the search parameter interval.
    /// When `target` is date-only (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`), compares in local calendar day coordinates
    /// so evening timestamps like `2180-08-10T22:00:00-04:00` align 100% with local calendar day `2180-08-10`
    /// across search, `TemporalMask`, and `absence.rs`.
    pub fn matches_search(&self, prefix: DatePrefix, target: &Self) -> bool {
        if target.is_date_only() {
            if let (Some(t_start), Some(t_end)) = (target.local_start_day(), target.local_end_day()) {
                let r_start = self.local_start_day().unwrap_or(i64::MIN / 4);
                let r_end = self.local_end_day().unwrap_or(i64::MAX / 4);
                return match prefix {
                    DatePrefix::Eq => r_start >= t_start && r_end <= t_end,
                    DatePrefix::Ne => !(r_start >= t_start && r_end <= t_end),
                    DatePrefix::Gt => r_end > t_end,
                    DatePrefix::Ge => r_end >= t_start,
                    DatePrefix::Lt => r_start < t_start,
                    DatePrefix::Le => r_start <= t_end,
                    DatePrefix::Sa => r_start > t_end,
                    DatePrefix::Eb => r_end < t_start,
                    DatePrefix::Ap => {
                        let width = (t_end - t_start + 1).max(1);
                        let pad = (width / 10).max(1);
                        r_end >= t_start.saturating_sub(pad) && r_start <= t_end.saturating_add(pad)
                    }
                };
            }
        }
        let r_start = self.start_ms;
        let r_end = self.effective_end_ms();
        let t_start = target.start_ms;
        let t_end = target.effective_end_ms();
        match prefix {
            // eq: resource range is fully contained within target range
            DatePrefix::Eq => r_start >= t_start && r_end <= t_end,
            DatePrefix::Ne => !(r_start >= t_start && r_end <= t_end),
            // gt: resource range ends after target range ends (or has part above target)
            DatePrefix::Gt => r_end > t_end,
            // ge: resource range ends on or after target range starts (any part >= target start)
            DatePrefix::Ge => r_end >= t_start,
            // lt: resource range starts before target range starts
            DatePrefix::Lt => r_start < t_start,
            // le: resource range starts on or before target range ends
            DatePrefix::Le => r_start <= t_end,
            // sa (starts after): resource range starts strictly after target range ends
            DatePrefix::Sa => r_start > t_end,
            // eb (ends before): resource range ends strictly before target range starts
            DatePrefix::Eb => r_end < t_start,
            // ap (approximately): within 10% of distance from now or ±1 day minimum window
            DatePrefix::Ap => {
                let width = (t_end - t_start).max(86_400_000);
                let pad = (width / 10).max(86_400_000);
                r_end >= t_start.saturating_sub(pad) && r_start <= t_end.saturating_add(pad)
            }
        }
    }

    /// Variant of `eq` used for Period overlap matching (when searching e.g. `Encounter?date=2180-06-26`
    /// where an encounter spans multiple days `2180-06-25..2180-06-28`, FHIR `eq` overlaps if
    /// resource has a Period and query is day/month precision, OR standard containment).
    pub fn matches_search_with_period_overlap(&self, prefix: DatePrefix, target: &Self) -> bool {
        if matches!(prefix, DatePrefix::Eq) {
            if target.is_date_only() {
                if let (Some(t_start), Some(t_end)) =
                    (target.local_start_day(), target.local_end_day())
                {
                    let r_start = self.local_start_day().unwrap_or(i64::MIN / 4);
                    let r_end = self.local_end_day().unwrap_or(i64::MAX / 4);
                    if r_end > r_start {
                        return r_start <= t_end && r_end >= t_start;
                    }
                }
            } else if self.end_ms.is_none_or(|e| e > self.start_ms + 86_400_000) {
                let r_end = self.effective_end_ms();
                let t_end = target.effective_end_ms();
                return self.start_ms <= t_end && r_end >= target.start_ms;
            }
        }
        self.matches_search(prefix, target)
    }

    /// UTC epoch minutes (`start_ms / 60_000`) for minute-precision instant comparisons.
    pub fn start_epoch_minute(&self) -> i64 {
        self.start_ms.div_euclid(60_000)
    }

    /// Format a shifted day (`YYYY-MM-DD`) by adding `delta_days` (can be negative).
    pub fn add_days_ymd(ymd: &str, delta_days: i64) -> Option<String> {
        if ymd.len() < 10 || !ymd.is_ascii() {
            return None;
        }
        let b = ymd.as_bytes();
        if b[4] != b'-'
            || b[7] != b'-'
            || !b[0..4].iter().all(u8::is_ascii_digit)
            || !b[5..7].iter().all(u8::is_ascii_digit)
            || !b[8..10].iter().all(u8::is_ascii_digit)
        {
            return None;
        }
        let y: i32 = ymd[0..4].parse().ok()?;
        let m: u32 = ymd[5..7].parse().ok()?;
        let d: u32 = ymd[8..10].parse().ok()?;
        let days = days_from_civil(y, m, d) + delta_days;
        let (ny, nm, nd) = civil_from_days(days);
        Some(format!("{ny:04}-{nm:02}-{nd:02}"))
    }
}

fn parse_local_date_day_range(s: &str) -> Option<(i64, i64)> {
    if !s.is_ascii() || s.len() < 4 {
        return None;
    }
    let b = s.as_bytes();
    if !b[0..4].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let y: i32 = s[0..4].parse().ok()?;
    if s.len() == 4 {
        return Some((days_from_civil(y, 1, 1), days_from_civil(y, 12, 31)));
    }
    if s.len() < 7 || b[4] != b'-' || !b[5..7].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let m: u32 = s[5..7].parse().ok()?;
    if !(1..=12).contains(&m) {
        return None;
    }
    if s.len() == 7 {
        let last_day = days_in_month(y, m);
        return Some((days_from_civil(y, m, 1), days_from_civil(y, m, last_day)));
    }
    if s.len() < 10 || b[7] != b'-' || !b[8..10].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let d: u32 = s[8..10].parse().ok()?;
    if d < 1 || d > days_in_month(y, m) {
        return None;
    }
    let day = days_from_civil(y, m, d);
    Some((day, day))
}

fn split_timezone(s: &str) -> Option<(&str, i32, bool)> {
    if !s.is_ascii() {
        return None;
    }
    if let Some(stripped) = s.strip_suffix('Z').or_else(|| s.strip_suffix('z')) {
        return Some((stripped, 0, true));
    }
    // Look for '+' or '-' timezone offset after HH:MM (at least index 5).
    if let Some(pos) = s.rfind(['+', '-']) {
        if pos >= 5 {
            let tz = &s[pos..];
            let sign = if tz.starts_with('-') { -1 } else { 1 };
            let rest = &tz[1..];
            let (hh, mm) = if let Some((h, m)) = rest.split_once(':') {
                if h.len() != 2
                    || m.len() != 2
                    || !h.bytes().all(|b| b.is_ascii_digit())
                    || !m.bytes().all(|b| b.is_ascii_digit())
                {
                    return None;
                }
                (h.parse::<i32>().ok()?, m.parse::<i32>().ok()?)
            } else if rest.len() == 4 && rest.bytes().all(|b| b.is_ascii_digit()) {
                (rest[0..2].parse::<i32>().ok()?, rest[2..4].parse::<i32>().ok()?)
            } else if rest.len() == 2 && rest.bytes().all(|b| b.is_ascii_digit()) {
                (rest.parse::<i32>().ok()?, 0)
            } else {
                return None;
            };
            if hh > 23 || mm > 59 {
                return None;
            }
            return Some((&s[..pos], sign * (hh * 3600 + mm * 60), true));
        }
    }
    Some((s, 0, false))
}

fn parse_hms(s: &str) -> Option<(u32, u32, Option<u32>, Option<u32>)> {
    if !s.is_ascii() {
        return None;
    }
    let mut parts = s.split(':');
    let h_str = parts.next()?;
    let m_str = parts.next()?;
    if h_str.len() != 2
        || m_str.len() != 2
        || !h_str.bytes().all(|b| b.is_ascii_digit())
        || !m_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let hour: u32 = h_str.parse().ok()?;
    let min: u32 = m_str.parse().ok()?;
    if hour > 23 || min > 59 {
        return None;
    }
    let Some(sec_part) = parts.next() else {
        return Some((hour, min, None, None));
    };
    if parts.next().is_some() {
        return None;
    }
    if let Some((sec_s, frac_s)) = sec_part.split_once('.') {
        if sec_s.len() != 2 || !sec_s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let sec: u32 = sec_s.parse().ok()?;
        if sec > 60 {
            return None;
        }
        let clamped_sec = sec.min(59);
        if frac_s.is_empty() || !frac_s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut ms_str = frac_s.chars().take(3).collect::<String>();
        while ms_str.len() < 3 {
            ms_str.push('0');
        }
        let ms: u32 = ms_str.parse().ok()?;
        Some((hour, min, Some(clamped_sec), Some(ms)))
    } else {
        if sec_part.len() != 2 || !sec_part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let sec: u32 = sec_part.parse().ok()?;
        if sec > 60 {
            return None;
        }
        Some((hour, min, Some(sec.min(59)), None))
    }
}

fn is_leap_year(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap_year(y) { 29 } else { 28 },
        _ => 0,
    }
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
pub fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = (year as i64) - if month <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64; // [0, 399]
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Inverse of `days_from_civil`.
pub fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
    (year, m as u32, d as u32)
}

fn ymd_hms_ms(year: i32, month: u32, day: u32, h: u32, m: u32, s: u32, ms: u32) -> Option<i64> {
    let days = days_from_civil(year, month, day);
    let secs = days
        .checked_mul(86_400)?
        .checked_add((h as i64) * 3600 + (m as i64) * 60 + (s as i64))?;
    secs.checked_mul(1000)?.checked_add(ms as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mimic_2100s_dates_and_intervals() {
        let d = FhirDateInterval::parse("2180-08-10T12:53:00-04:00").unwrap();
        assert_eq!(d.local_date, "2180-08-10");
        assert_eq!(d.local_minute.as_deref(), Some("2180-08-10T12:53"));
        assert!(d.has_tz);
        let day = FhirDateInterval::parse("2180-08-10").unwrap();
        assert!(d.matches_search(DatePrefix::Eq, &day));
        assert!(d.matches_search(DatePrefix::Ge, &day));
        assert!(d.matches_search(DatePrefix::Le, &day));
        let prev = FhirDateInterval::parse("2180-08-09").unwrap();
        assert!(d.matches_search(DatePrefix::Gt, &prev));
        assert!(d.matches_search(DatePrefix::Sa, &prev));
        let next = FhirDateInterval::parse("2180-08-11").unwrap();
        assert!(d.matches_search(DatePrefix::Lt, &next));
        assert!(d.matches_search(DatePrefix::Eb, &next));
    }

    #[test]
    fn polymorphic_citations_parse_cleanly() {
        assert_eq!(
            CitationRef::parse("fhir:Observation/obs-1").canonical(),
            "Observation/obs-1"
        );
        assert_eq!(
            CitationRef::parse("https://hapi.example/fhir/Patient/p1/_history/3").canonical(),
            "Patient/p1"
        );
        assert_eq!(CitationRef::parse("pmid:36156143").canonical(), "pmid:36156143");
        assert_eq!(CitationRef::parse("PMCID:pmc6547090").canonical(), "pmcid:PMC6547090");
        assert_eq!(
            CitationRef::parse("guideline:kdigo:ckd-2024#rec-3.1").canonical(),
            "guideline:kdigo:ckd-2024#rec-3.1"
        );
    }

    #[test]
    fn day_arithmetic_across_leap_year() {
        assert_eq!(
            FhirDateInterval::add_days_ymd("2180-03-01", -1).as_deref(),
            Some("2180-02-29") // 2180 is a leap year
        );
        assert_eq!(
            FhirDateInterval::add_days_ymd("2100-03-01", -1).as_deref(),
            Some("2100-02-28") // 2100 is NOT a leap year
        );
    }

    #[test]
    fn evening_mimic_tz_aligns_with_local_calendar_day_on_date_only_queries() {
        // 22:00 EDT is 02:00Z the NEXT UTC day, but local calendar day is 2180-08-10!
        let evening = FhirDateInterval::parse("2180-08-10T22:00:00-04:00").unwrap();
        assert_eq!(evening.local_date, "2180-08-10");
        let day10 = FhirDateInterval::parse("2180-08-10").unwrap();
        let day11 = FhirDateInterval::parse("2180-08-11").unwrap();
        let day09 = FhirDateInterval::parse("2180-08-09").unwrap();

        assert!(evening.matches_search(DatePrefix::Eq, &day10));
        assert!(evening.matches_search(DatePrefix::Le, &day10));
        assert!(evening.matches_search(DatePrefix::Ge, &day10));
        assert!(!evening.matches_search(DatePrefix::Gt, &day10));
        assert!(!evening.matches_search(DatePrefix::Lt, &day10));
        assert!(!evening.matches_search(DatePrefix::Eq, &day11));
        assert!(evening.matches_search(DatePrefix::Lt, &day11));
        assert!(evening.matches_search(DatePrefix::Gt, &day09));

        // Explicit timestamp-with-TZ bound still uses exact UTC milliseconds!
        let utc_midnight_11 = FhirDateInterval::parse("2180-08-11T00:00:00Z").unwrap();
        assert!(evening.matches_search(DatePrefix::Gt, &utc_midnight_11));
        assert!(!evening.matches_search(DatePrefix::Le, &utc_midnight_11));
    }

    #[test]
    fn rejects_non_ascii_timezone_and_plus_signed_date_components_without_panic() {
        // 4-byte UTF-8 suffix ("€a" is 3 + 1 = 4 bytes) must return None, never panic!
        assert!(FhirDateInterval::parse("2020-01-01T12:00+€a").is_none());
        assert!(FhirDateInterval::parse("2020-01-01T12:00-€a").is_none());
        // Leading '+' inside date/time integer components must be rejected!
        assert!(FhirDateInterval::parse("2020-+1-+5").is_none());
        assert!(FhirDateInterval::parse("+202-01-01").is_none());
        assert!(FhirDateInterval::parse("2020-01-01T+1:+2").is_none());
    }

    #[test]
    fn open_start_period_visibility_anchor_prevents_future_leak() {
        let p = FhirDateInterval::from_period(None, Some("2180-08-01")).unwrap();
        assert!(p.is_open_start());
        assert_eq!(p.local_date, "2180-08-01");
        assert_eq!(p.visibility_start_day(), Some(days_from_civil(2180, 8, 1)));
        // Search still preserves FHIR R4 open-start semantics:
        let july25 = FhirDateInterval::parse("2180-07-25").unwrap();
        assert!(p.matches_search(DatePrefix::Le, &july25));
        assert!(!p.matches_search(DatePrefix::Eq, &july25));
    }
}
