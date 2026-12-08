pub mod audit;
pub mod clinical_tables;
pub mod io;
pub mod mimic_v03;
pub mod passes;
pub mod prompts;
pub mod task_compiler;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Processing mode for `fhir-mess-gen`:
/// - `Realistic`: Full 7-pass clinical realism, mess, conflict, copy-forward note & heavy-tail pipeline.
/// - `RawBaseline`: Matched ablation twin running ONLY Pass 1 (clinical sanity clamp) + Pass 2
///   (identity & Synthea origin-tag strip), skipping mess/local-code/status-churn/conflict passes 3–6.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum PipelineMode {
    Realistic,
    RawBaseline,
}

impl PipelineMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Realistic => "realistic",
            Self::RawBaseline => "raw-baseline",
        }
    }
}

/// Deterministic SplitMix64 PRNG with numeric/sampling utilities.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn from_seed_and_str(seed: u64, key: &str) -> Self {
        Self::new(seed ^ fnv1a_64(key.as_bytes()))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn chance(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }

    pub fn range_usize(&mut self, low: usize, high_exclusive: usize) -> usize {
        if high_exclusive <= low {
            return low;
        }
        low + (self.next_u64() as usize) % (high_exclusive - low)
    }

    pub fn range_i64(&mut self, low: i64, high_inclusive: i64) -> i64 {
        if high_inclusive <= low {
            return low;
        }
        let span = (high_inclusive - low + 1) as u64;
        low + (self.next_u64() % span) as i64
    }

    pub fn range_f64(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    pub fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        let idx = (self.next_u64() as usize) % items.len();
        &items[idx]
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = self.range_usize(0, i + 1);
            slice.swap(i, j);
        }
    }

    pub fn next_id(&mut self, prefix: &str) -> String {
        let a = self.next_u64();
        let b = (self.next_u64() & 0xFFFF_FFFF) as u32;
        format!("{prefix}-{a:016x}{b:08x}")
    }
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn round_decimals(v: f64, decimals: i32) -> f64 {
    let factor = 10f64.powi(decimals);
    (v * factor).round() / factor
}

/// Atomic ground-truth ledger record emitted during the 7-pass realism/mess pipeline.
/// Task & Gold compilation reads directly from these records + the mutated chart so
/// gold labels are guaranteed consistent with the exact emitted FHIR resources.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FactLedgerEntry {
    pub patient_id: String,
    pub pass: u8,
    pub kind: String,
    /// Primary FHIR resource reference(s) participating in this fact.
    pub refs: Vec<String>,
    /// Clinical date/timestamp (`YYYY-MM-DD` or ISO-8601) at which the clinical fact occurred.
    pub clinical_time: String,
    /// Optional separate indexing/transcription timestamp (for Health Skillz `date` vs `context.period` trap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indexed_time: Option<String>,
    /// Structured ground-truth payload used by Pass 7 (time-sliced notes) and `compile-tasks`.
    pub data: Value,
}

/// Strictly time-sliced prompt record emitted by Pass 7 for downstream open-weight
/// clinical note enrichment (`GPT-OSS-120B` / `Inkling-2-Mini`), guaranteed `<= encounter_time`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpenNotePrompt {
    pub patient_id: String,
    pub doc_ref: String,
    pub encounter_ref: Option<String>,
    pub note_type_loinc: String,
    pub note_type_display: String,
    pub encounter_time: String,
    pub document_date: String,
    pub copy_forward_ratio: f64,
    pub required_ledger_facts: Vec<Value>,
    pub prompt: String,
}

/// Pipeline configuration for the 7-pass realism/mess post-processor.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineConfig {
    pub mode: PipelineMode,
    pub seed: u64,
    pub max_patients: usize,
    pub gzip_shards: bool,
    pub target_ref_range_rate: f64,
    pub target_string_lab_rate: f64,
    pub target_missing_unit_rate: f64,
    pub target_local_code_rate: f64,
    pub target_med_discrepancy_patient_rate: f64,
    pub target_drug_allergy_adult_rate: f64,
    pub target_free_text_allergy_rate: f64,
    pub target_date_trap_rate: f64,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            mode: PipelineMode::Realistic,
            seed: 20261128,
            max_patients: 100,
            gzip_shards: false,
            target_ref_range_rate: 0.83,
            target_string_lab_rate: 0.11,
            target_missing_unit_rate: 0.028,
            target_local_code_rate: 0.14,
            target_med_discrepancy_patient_rate: 0.68,
            target_drug_allergy_adult_rate: 0.36,
            target_free_text_allergy_rate: 0.26,
            target_date_trap_rate: 0.30,
        }
    }
}
