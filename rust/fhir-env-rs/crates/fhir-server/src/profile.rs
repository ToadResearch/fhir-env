use serde::{Deserialize, Serialize};

/// Realistic FHIR R4 server profile modeled directly on vendor documentation & US Core SHALL floor.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ServerProfileKind {
    /// Spec-faithful stock HAPI JPA starter control.
    HapiStock,
    /// Epic R4 vendor profile (category/code rules, 4111/4112/4113/4122, sessionID, 2-hop Binary notes).
    EpicLike,
    /// Oracle Health Millennium R4 held-out generalization profile (code ignored when category set, pageContext, no total).
    OracleLike,
    /// Legacy v0.6 compatibility profile (strictly for regression replay against mimic-demo-v0.2; NEVER for v1 training).
    LegacyV06Compat,
}

impl ServerProfileKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HapiStock => "hapi-stock",
            Self::EpicLike => "epic-like",
            Self::OracleLike => "oracle-like",
            Self::LegacyV06Compat => "legacy-v06-compat",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hapi-stock" | "hapi" => Some(Self::HapiStock),
            "epic-like" | "epic" => Some(Self::EpicLike),
            "oracle-like" | "oracle" | "cerner" => Some(Self::OracleLike),
            "legacy-v06-compat" | "legacy" | "v0.6" => Some(Self::LegacyV06Compat),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnknownParamBehavior {
    Error400,
    WarnInBundle,
    SilentIgnore,
}

/// Deterministic SplitMix64 PRNG for episode-level vendor knob randomization & opaque cursors.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_hex_token(&mut self, prefix: &str) -> String {
        let a = self.next_u64();
        let b = self.next_u64();
        format!("{prefix}_{a:016x}{b:08x}")
    }
}

/// Per-episode domain-randomized undocumented vendor behaviors (seeded from `(task_id, episode_seed, profile)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProfileKnobs {
    /// Epic HTTP status on fatal search errors 4111/4112/4113 (undocumented in public docs: 400 vs 422).
    pub epic_fatal_status: u16,
    /// Epic behavior when `_count > 999`: true = clamp to 999, false = 400 error.
    pub epic_over_count_clamp: bool,
    /// Epic two-hop Binary notes (`DocumentReference` serves `attachment.url = "Binary/<id>"`).
    pub epic_two_hop_notes: bool,
    /// Oracle unknown-parameter handling (undocumented: randomized across episodes).
    pub oracle_unknown_param: UnknownParamBehavior,
    /// Oracle occasional repeated resource ID across page boundaries (documented quirk).
    pub oracle_repeat_page_boundary_id: bool,
    /// Oracle occasional short page (< requested `_count`, documented quirk).
    pub oracle_short_pages: bool,
    /// Cursor TTL measured in episode search calls (deterministic, never wall-clock).
    pub cursor_ttl_calls: usize,
    /// HAPI `:missing` modifier enabled (off by default in stock HAPI JPA).
    pub hapi_missing_enabled: bool,
    /// HAPI `:text` modifier index enabled (off by default -> HTTP 405 in stock HAPI).
    pub hapi_text_enabled: bool,
    /// HAPI threshold above which `Bundle.total` is omitted unless `_total=accurate`.
    pub hapi_total_omit_threshold: usize,
    /// HAPI configured maximum `_count` (clamped silently when exceeded).
    pub hapi_max_count: usize,
    /// Strictly false for all v1 profiles; true ONLY for `LegacyV06Compat` regression replay.
    pub legacy_medref_code_shortcut: bool,
}

impl ProfileKnobs {
    pub fn deterministic_default(profile: ServerProfileKind) -> Self {
        Self {
            epic_fatal_status: 400,
            epic_over_count_clamp: true,
            epic_two_hop_notes: matches!(profile, ServerProfileKind::EpicLike),
            oracle_unknown_param: UnknownParamBehavior::Error400,
            oracle_repeat_page_boundary_id: false,
            oracle_short_pages: false,
            cursor_ttl_calls: 40,
            // Verified against live stock HAPI FHIR R4 v7.6.0: both `:missing` and token `:text`
            // are enabled out-of-the-box in stock HAPI JPA Starter.
            hapi_missing_enabled: matches!(
                profile,
                ServerProfileKind::HapiStock | ServerProfileKind::LegacyV06Compat
            ),
            hapi_text_enabled: matches!(profile, ServerProfileKind::HapiStock),
            hapi_total_omit_threshold: 50,
            hapi_max_count: if matches!(profile, ServerProfileKind::LegacyV06Compat) {
                50
            } else {
                200
            },
            legacy_medref_code_shortcut: matches!(profile, ServerProfileKind::LegacyV06Compat),
        }
    }

    /// Seed randomized undocumented vendor knobs per episode (reproducible for replay!).
    pub fn randomized(profile: ServerProfileKind, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut k = Self::deterministic_default(profile);
        if matches!(profile, ServerProfileKind::LegacyV06Compat) {
            return k;
        }
        k.epic_fatal_status = if rng.next_u64() % 2 == 0 { 400 } else { 422 };
        k.epic_over_count_clamp = rng.next_u64() % 2 == 0;
        k.oracle_unknown_param = match rng.next_u64() % 3 {
            0 => UnknownParamBehavior::Error400,
            1 => UnknownParamBehavior::WarnInBundle,
            _ => UnknownParamBehavior::SilentIgnore,
        };
        k.oracle_repeat_page_boundary_id = rng.next_u64() % 3 == 0;
        k.oracle_short_pages = rng.next_u64() % 3 == 0;
        k.cursor_ttl_calls = 25 + (rng.next_u64() % 36) as usize; // 25..=60 calls
        k
    }
}
