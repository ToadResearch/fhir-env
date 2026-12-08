//! Curated open-knowledge clinical reference tables for the 7-pass realism/mess post-processor:
//! - Diverse realistic patient/clinician/organization identities (zero Synthea artifacts)
//! - Age- and sex-specific laboratory reference ranges, critical thresholds, and local site codes
//! - All 10 US Core clinical note LOINCs
//! - Realistic inpatient admission templates, drug allergy catalog, and outside-HIE organizations.

pub const LOCAL_LAB_SYSTEM: &str = "http://ehr.meridianhealth.org/fhir/CodeSystem/local-lab";
pub const LOCAL_MRN_SYSTEM: &str = "http://ehr.meridianhealth.org/fhir/sid/mrn";
pub const LOCAL_ORG_SYSTEM: &str = "http://ehr.meridianhealth.org/fhir/sid/organization";
pub const US_CORE_NOTE_CAT_SYSTEM: &str =
    "http://hl7.org/fhir/us/core/CodeSystem/us-core-documentreference-category";

pub const FEMALE_FIRST_NAMES: &[&str] = &[
    "Elena", "Priya", "Maya", "Hannah", "Camila", "Nadia", "Simone", "Tessa", "Rachel", "Lillian",
    "Naomi", "Carmen", "Aisha", "Keiko", "Beatrice", "Miriam", "Sofia", "Valerie", "Grace", "Lydia",
    "Audrey", "Clara", "Diana", "Evelyn", "Fiona", "Gloria", "Irene", "Josephine", "Kendra", "Lauren",
    "Marisol", "Nora", "Olivia", "Patricia", "Rebecca", "Sandra", "Theresa", "Vanessa", "Wendy", "Yolanda",
];

pub const MALE_FIRST_NAMES: &[&str] = &[
    "Marcus", "David", "Mateo", "Samuel", "Omar", "Kenji", "Gabriel", "Nathan", "Victor", "Arthur",
    "Daniel", "Rafael", "Tariq", "Hiroshi", "Bernard", "Isaac", "Carlos", "Vincent", "George", "Leonard",
    "Andrew", "Charles", "Dennis", "Edward", "Francis", "Gregory", "Henry", "Joseph", "Kenneth", "Lawrence",
    "Manuel", "Nicholas", "Oscar", "Patrick", "Raymond", "Stephen", "Thomas", "Walter", "William", "Xavier",
];

pub const LAST_NAMES: &[&str] = &[
    "Alvarez", "Patel", "Okafor", "Lindholm", "Nakamura", "Kowalski", "Delgado", "Haddad",
    "Morrison", "Bhattacharya", "Sullivan", "Chavez", "Mensah", "Sorensen", "Keller", "Reyes",
    "Whitaker", "Farouk", "Gallagher", "Takahashi", "Vargas", "Rosenthal", "Benson", "Contreras",
    "Diaz", "Edwards", "Ferreira", "Goldstein", "Hernandez", "Ibrahim", "Jensen", "Kimball",
    "Lombardi", "Maldonado", "Novak", "Ortega", "Pellegrini", "Ramirez", "Schwartz", "Thornton",
];

pub const PRACTITIONER_NAMES: &[(&str, &str)] = &[
    ("Dr. Rachel Okafor, MD", "Internal Medicine"),
    ("Dr. Sanjay Kulkarni, MD", "Cardiology"),
    ("Dr. Claire Beaumont, MD", "Pulmonary & Critical Care"),
    ("Dr. Benjamin Navarro, MD", "Nephrology"),
    ("Dr. Hannah Lindqvist, MD", "Hospital Medicine"),
    ("Dr. David Al-Mansoor, MD", "Endocrinology"),
    ("Dr. Grace Morales, MD", "Gastroenterology"),
    ("Dr. Kenneth Takahashi, MD", "Radiology"),
    ("Dr. Miriam Goldstein, MD", "Infectious Disease"),
    ("Dr. Robert Callahan, MD", "Primary Care"),
    ("Dr. Amina Diallo, MD", "Hematology/Oncology"),
    ("Dr. Thomas Kowalczyk, MD", "Neurology"),
];

pub const LOCAL_HOSPITALS: &[(&str, &str)] = &[
    ("org-meridian-main", "Meridian University Medical Center"),
    ("org-meridian-west", "Meridian West Outpatient Clinic"),
    ("org-meridian-heart", "Meridian Heart & Vascular Institute"),
];

pub const OUTSIDE_HIE_ORGS: &[(&str, &str)] = &[
    ("org-hie-bayview", "Bayview Regional Medical Center"),
    ("org-hie-harborview", "Harborview Cardiology Associates"),
    ("org-hie-commonwealth", "Commonwealth Diagnostic Laboratories"),
    ("org-hie-riverside", "Riverside Community Hospital"),
];

pub const OCCUPATIONS: &[&str] = &[
    "retired high school teacher",
    "municipal accountant",
    "commercial electrician",
    "registered nurse (retired)",
    "small business owner",
    "postal carrier",
    "civil engineer",
    "hospitality manager",
    "librarian",
    "mechanical technician",
    "pharmacist (retired)",
    "architectural drafter",
];

pub const LIVING_SITUATIONS: &[&str] = &[
    "lives independently with spouse in a single-story home",
    "lives alone in an apartment, independent in ADLs and IADLs",
    "lives with adult daughter who assists with transportation to appointments",
    "lives independently in senior housing, ambulates without assistive device",
    "lives with partner, walks 20 minutes daily when well",
];

/// All 10 official US Core Clinical Note LOINC document types.
#[derive(Copy, Clone, Debug)]
pub struct NoteTypeSpec {
    pub loinc: &'static str,
    pub display: &'static str,
    pub short_key: &'static str,
}

pub const US_CORE_NOTE_TYPES: &[NoteTypeSpec] = &[
    NoteTypeSpec { loinc: "11488-4", display: "Consult note", short_key: "consult" },
    NoteTypeSpec { loinc: "18842-5", display: "Discharge summary", short_key: "discharge_summary" },
    NoteTypeSpec { loinc: "34117-2", display: "History and physical note", short_key: "hp" },
    NoteTypeSpec { loinc: "28570-0", display: "Procedure note", short_key: "procedure" },
    NoteTypeSpec { loinc: "11506-3", display: "Progress note", short_key: "progress" },
    NoteTypeSpec { loinc: "18748-4", display: "Diagnostic imaging study", short_key: "imaging_narrative" },
    NoteTypeSpec { loinc: "11502-2", display: "Laboratory report", short_key: "lab_narrative" },
    NoteTypeSpec { loinc: "11526-1", display: "Pathology study", short_key: "pathology" },
    NoteTypeSpec { loinc: "57133-1", display: "Referral note", short_key: "referral" },
    NoteTypeSpec { loinc: "34108-1", display: "Outpatient Note", short_key: "outpatient" },
];

/// Reference range & local-code specification for a laboratory analyte.
#[derive(Copy, Clone, Debug)]
pub struct LabAnalyteSpec {
    pub loinc: &'static str,
    pub alt_loincs: &'static [&'static str],
    pub local_code: &'static str,
    pub display: &'static str,
    pub unit: &'static str,
    pub male_low: f64,
    pub male_high: f64,
    pub female_low: f64,
    pub female_high: f64,
    pub crit_low: Option<f64>,
    pub crit_high: Option<f64>,
    pub decimals: i32,
}

pub const LAB_SPECS: &[LabAnalyteSpec] = &[
    LabAnalyteSpec {
        loinc: "718-7", alt_loincs: &["30313-1", "20509-6"], local_code: "MUMC-HGB",
        display: "Hemoglobin [Mass/volume] in Blood", unit: "g/dL",
        male_low: 13.5, male_high: 17.5, female_low: 12.0, female_high: 15.5,
        crit_low: Some(7.0), crit_high: Some(20.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "4544-3", alt_loincs: &["20570-8"], local_code: "MUMC-HCT",
        display: "Hematocrit [Volume Fraction] of Blood", unit: "%",
        male_low: 41.0, male_high: 53.0, female_low: 36.0, female_high: 46.0,
        crit_low: Some(21.0), crit_high: Some(60.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "6690-2", alt_loincs: &["26464-8"], local_code: "MUMC-WBC",
        display: "Leukocytes [#/volume] in Blood", unit: "10*3/uL",
        male_low: 4.5, male_high: 11.0, female_low: 4.5, female_high: 11.0,
        crit_low: Some(2.0), crit_high: Some(30.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "777-3", alt_loincs: &["26515-7"], local_code: "MUMC-PLT",
        display: "Platelets [#/volume] in Blood", unit: "10*3/uL",
        male_low: 150.0, male_high: 400.0, female_low: 150.0, female_high: 400.0,
        crit_low: Some(50.0), crit_high: Some(1000.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "2951-2", alt_loincs: &["2947-0"], local_code: "MUMC-NA",
        display: "Sodium [Moles/volume] in Serum or Plasma", unit: "mmol/L",
        male_low: 136.0, male_high: 145.0, female_low: 136.0, female_high: 145.0,
        crit_low: Some(120.0), crit_high: Some(160.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "2823-3", alt_loincs: &["6298-4"], local_code: "MUMC-K",
        display: "Potassium [Moles/volume] in Serum or Plasma", unit: "mmol/L",
        male_low: 3.5, male_high: 5.1, female_low: 3.5, female_high: 5.1,
        crit_low: Some(2.8), crit_high: Some(6.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "2075-0", alt_loincs: &["2069-3"], local_code: "MUMC-CL",
        display: "Chloride [Moles/volume] in Serum or Plasma", unit: "mmol/L",
        male_low: 98.0, male_high: 107.0, female_low: 98.0, female_high: 107.0,
        crit_low: Some(80.0), crit_high: Some(120.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "20565-8", alt_loincs: &["2028-9", "1963-8"], local_code: "MUMC-CO2",
        display: "Carbon dioxide, total [Moles/volume] in Blood", unit: "mmol/L",
        male_low: 22.0, male_high: 29.0, female_low: 22.0, female_high: 29.0,
        crit_low: Some(12.0), crit_high: Some(40.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "3094-0", alt_loincs: &["6299-2"], local_code: "MUMC-BUN",
        display: "Urea nitrogen [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 7.0, male_high: 20.0, female_low: 7.0, female_high: 20.0,
        crit_low: None, crit_high: Some(80.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "2160-0", alt_loincs: &["38483-4"], local_code: "MUMC-CREAT",
        display: "Creatinine [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 0.74, male_high: 1.35, female_low: 0.59, female_high: 1.04,
        crit_low: None, crit_high: Some(5.0), decimals: 2,
    },
    LabAnalyteSpec {
        loinc: "33914-3", alt_loincs: &["48642-3", "48643-1", "62238-1", "98979-8"], local_code: "MUMC-EGFR",
        display: "Glomerular filtration rate/1.73 sq M.predicted [Volume Rate/Area] in Serum or Plasma by CKD-EPI",
        unit: "mL/min/1.73m2",
        male_low: 60.0, male_high: 120.0, female_low: 60.0, female_high: 120.0,
        crit_low: Some(15.0), crit_high: None, decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "2345-7", alt_loincs: &["2339-0"], local_code: "MUMC-GLU",
        display: "Glucose [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 70.0, male_high: 99.0, female_low: 70.0, female_high: 99.0,
        crit_low: Some(45.0), crit_high: Some(400.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "4548-4", alt_loincs: &["17856-6", "41995-2"], local_code: "MUMC-A1C",
        display: "Hemoglobin A1c/Hemoglobin.total in Blood", unit: "%",
        male_low: 4.0, male_high: 5.6, female_low: 4.0, female_high: 5.6,
        crit_low: None, crit_high: Some(12.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "17861-6", alt_loincs: &["49765-1"], local_code: "MUMC-CA",
        display: "Calcium [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 8.6, male_high: 10.2, female_low: 8.6, female_high: 10.2,
        crit_low: Some(6.5), crit_high: Some(13.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "1920-8", alt_loincs: &[], local_code: "MUMC-AST",
        display: "Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma", unit: "U/L",
        male_low: 10.0, male_high: 40.0, female_low: 9.0, female_high: 32.0,
        crit_low: None, crit_high: Some(500.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "1742-6", alt_loincs: &[], local_code: "MUMC-ALT",
        display: "Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma", unit: "U/L",
        male_low: 10.0, male_high: 55.0, female_low: 7.0, female_high: 35.0,
        crit_low: None, crit_high: Some(500.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "1975-2", alt_loincs: &[], local_code: "MUMC-TBIL",
        display: "Bilirubin.total [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 0.2, male_high: 1.2, female_low: 0.2, female_high: 1.2,
        crit_low: None, crit_high: Some(12.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "1751-7", alt_loincs: &[], local_code: "MUMC-ALB",
        display: "Albumin [Mass/volume] in Serum or Plasma", unit: "g/dL",
        male_low: 3.5, male_high: 5.0, female_low: 3.5, female_high: 5.0,
        crit_low: Some(2.0), crit_high: None, decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "10839-9", alt_loincs: &["6598-7", "49563-0", "89579-7"], local_code: "MUMC-TROP",
        display: "Troponin I.cardiac [Mass/volume] in Serum or Plasma", unit: "ng/mL",
        male_low: 0.0, male_high: 0.04, female_low: 0.0, female_high: 0.04,
        crit_low: None, crit_high: Some(0.40), decimals: 3,
    },
    LabAnalyteSpec {
        loinc: "30934-4", alt_loincs: &["33762-6"], local_code: "MUMC-BNP",
        display: "Natriuretic peptide B [Mass/volume] in Serum or Plasma", unit: "pg/mL",
        male_low: 0.0, male_high: 100.0, female_low: 0.0, female_high: 100.0,
        crit_low: None, crit_high: Some(900.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "2524-7", alt_loincs: &["32693-4"], local_code: "MUMC-LACT",
        display: "Lactate [Moles/volume] in Serum or Plasma", unit: "mmol/L",
        male_low: 0.5, male_high: 2.0, female_low: 0.5, female_high: 2.0,
        crit_low: None, crit_high: Some(4.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "6301-6", alt_loincs: &["34714-6"], local_code: "MUMC-INR",
        display: "INR in Platelet poor plasma by Coagulation assay", unit: "{INR}",
        male_low: 0.8, male_high: 1.2, female_low: 0.8, female_high: 1.2,
        crit_low: None, crit_high: Some(4.5), decimals: 2,
    },
    LabAnalyteSpec {
        loinc: "3016-3", alt_loincs: &["11580-8"], local_code: "MUMC-TSH",
        display: "Thyrotropin [Units/volume] in Serum or Plasma", unit: "mIU/L",
        male_low: 0.4, male_high: 4.0, female_low: 0.4, female_high: 4.0,
        crit_low: Some(0.05), crit_high: Some(20.0), decimals: 2,
    },
    LabAnalyteSpec {
        loinc: "2093-3", alt_loincs: &["35200-5"], local_code: "MUMC-CHOL",
        display: "Cholesterol [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 120.0, male_high: 200.0, female_low: 120.0, female_high: 200.0,
        crit_low: None, crit_high: Some(320.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "18262-6", alt_loincs: &["13457-7", "2089-1"], local_code: "MUMC-LDL",
        display: "Cholesterol in LDL [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 0.0, male_high: 100.0, female_low: 0.0, female_high: 100.0,
        crit_low: None, crit_high: Some(190.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "2085-9", alt_loincs: &[], local_code: "MUMC-HDL",
        display: "Cholesterol in HDL [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 40.0, male_high: 90.0, female_low: 50.0, female_high: 100.0,
        crit_low: None, crit_high: None, decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "2571-8", alt_loincs: &["35217-9"], local_code: "MUMC-TRIG",
        display: "Triglyceride [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 35.0, male_high: 150.0, female_low: 35.0, female_high: 150.0,
        crit_low: None, crit_high: Some(500.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "19123-9", alt_loincs: &["2601-3"], local_code: "MUMC-MG",
        display: "Magnesium [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 1.7, male_high: 2.3, female_low: 1.7, female_high: 2.3,
        crit_low: Some(1.0), crit_high: Some(4.5), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "2777-1", alt_loincs: &[], local_code: "MUMC-PHOS",
        display: "Phosphate [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 2.5, male_high: 4.5, female_low: 2.5, female_high: 4.5,
        crit_low: Some(1.0), crit_high: Some(8.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "1988-5", alt_loincs: &["30522-7"], local_code: "MUMC-CRP",
        display: "C reactive protein [Mass/volume] in Serum or Plasma", unit: "mg/L",
        male_low: 0.0, male_high: 5.0, female_low: 0.0, female_high: 5.0,
        crit_low: None, crit_high: Some(100.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "2276-4", alt_loincs: &[], local_code: "MUMC-FERR",
        display: "Ferritin [Mass/volume] in Serum or Plasma", unit: "ng/mL",
        male_low: 24.0, male_high: 336.0, female_low: 11.0, female_high: 307.0,
        crit_low: None, crit_high: Some(1000.0), decimals: 0,
    },
    // Specialized twin-pool analytes with real clinical reference ranges
    LabAnalyteSpec {
        loinc: "2132-9", alt_loincs: &[], local_code: "MUMC-B12",
        display: "Vitamin B12 [Mass/volume] in Serum or Plasma", unit: "pg/mL",
        male_low: 200.0, male_high: 900.0, female_low: 200.0, female_high: 900.0,
        crit_low: None, crit_high: None, decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "2284-8", alt_loincs: &[], local_code: "MUMC-FOL",
        display: "Folate [Mass/volume] in Serum or Plasma", unit: "ng/mL",
        male_low: 2.7, male_high: 17.0, female_low: 2.7, female_high: 17.0,
        crit_low: None, crit_high: None, decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "1989-3", alt_loincs: &[], local_code: "MUMC-VITD",
        display: "25-Hydroxyvitamin D [Mass/volume] in Serum or Plasma", unit: "ng/mL",
        male_low: 30.0, male_high: 100.0, female_low: 30.0, female_high: 100.0,
        crit_low: None, crit_high: Some(150.0), decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "2532-0", alt_loincs: &[], local_code: "MUMC-LDH",
        display: "Lactate dehydrogenase [Enzymatic activity/volume] in Serum or Plasma", unit: "U/L",
        male_low: 120.0, male_high: 250.0, female_low: 120.0, female_high: 250.0,
        crit_low: None, crit_high: Some(1000.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "3040-3", alt_loincs: &[], local_code: "MUMC-LIP",
        display: "Lipase [Enzymatic activity/volume] in Serum or Plasma", unit: "U/L",
        male_low: 13.0, male_high: 60.0, female_low: 13.0, female_high: 60.0,
        crit_low: None, crit_high: Some(600.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "2885-2", alt_loincs: &[], local_code: "MUMC-TPROT",
        display: "Protein [Mass/volume] in Serum or Plasma", unit: "g/dL",
        male_low: 6.0, male_high: 8.3, female_low: 6.0, female_high: 8.3,
        crit_low: None, crit_high: None, decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "48065-7", alt_loincs: &["48066-5"], local_code: "MUMC-DDIM",
        display: "Fibrin D-dimer FEU [Mass/volume] in Platelet poor plasma", unit: "ng/mL",
        male_low: 0.0, male_high: 250.0, female_low: 0.0, female_high: 250.0,
        crit_low: None, crit_high: None, decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "3084-1", alt_loincs: &[], local_code: "MUMC-URIC",
        display: "Urate [Mass/volume] in Serum or Plasma", unit: "mg/dL",
        male_low: 3.5, male_high: 7.2, female_low: 2.6, female_high: 6.0,
        crit_low: None, crit_high: Some(12.0), decimals: 1,
    },
    // Additional common Synthea CBC/CMP analytes for authentic reference ranges
    LabAnalyteSpec {
        loinc: "6768-6", alt_loincs: &[], local_code: "MUMC-ALP",
        display: "Alkaline phosphatase [Enzymatic activity/volume] in Serum or Plasma", unit: "U/L",
        male_low: 44.0, male_high: 147.0, female_low: 44.0, female_high: 147.0,
        crit_low: None, crit_high: Some(1000.0), decimals: 0,
    },
    LabAnalyteSpec {
        loinc: "787-2", alt_loincs: &[], local_code: "MUMC-MCV",
        display: "MCV [Entitic volume] by Automated count", unit: "fL",
        male_low: 80.0, male_high: 100.0, female_low: 80.0, female_high: 100.0,
        crit_low: None, crit_high: None, decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "785-6", alt_loincs: &[], local_code: "MUMC-MCH",
        display: "MCH [Entitic mass] by Automated count", unit: "pg",
        male_low: 27.0, male_high: 33.0, female_low: 27.0, female_high: 33.0,
        crit_low: None, crit_high: None, decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "786-4", alt_loincs: &[], local_code: "MUMC-MCHC",
        display: "MCHC [Mass/volume] by Automated count", unit: "g/dL",
        male_low: 32.0, male_high: 36.0, female_low: 32.0, female_high: 36.0,
        crit_low: None, crit_high: None, decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "788-0", alt_loincs: &["21000-5"], local_code: "MUMC-RDW",
        display: "Erythrocyte distribution width [Ratio] by Automated count", unit: "%",
        male_low: 11.5, male_high: 14.5, female_low: 11.5, female_high: 14.5,
        crit_low: None, crit_high: None, decimals: 1,
    },
    LabAnalyteSpec {
        loinc: "789-8", alt_loincs: &["26453-1"], local_code: "MUMC-RBC",
        display: "Erythrocytes [#/volume] in Blood by Automated count", unit: "10*6/uL",
        male_low: 4.5, male_high: 5.9, female_low: 4.1, female_high: 5.1,
        crit_low: None, crit_high: None, decimals: 2,
    },
];

pub fn lookup_lab_spec(code: &str) -> Option<&'static LabAnalyteSpec> {
    LAB_SPECS.iter().find(|s| {
        s.loinc == code || s.local_code == code || s.alt_loincs.contains(&code)
    })
}

/// String-valued lab tests injected to reach realistic 10–12% string-valued lab census.
#[derive(Copy, Clone, Debug)]
pub struct StringLabSpec {
    pub loinc: &'static str,
    pub local_code: &'static str,
    pub display: &'static str,
    pub values: &'static [&'static str],
}

pub const STRING_LAB_SPECS: &[StringLabSpec] = &[
    StringLabSpec {
        loinc: "5799-2", local_code: "MUMC-ULEUK", display: "Leukocyte esterase [Presence] in Urine",
        values: &["Negative", "Trace", "1+ (Small)", "2+ (Moderate)"],
    },
    StringLabSpec {
        loinc: "5802-4", local_code: "MUMC-UNITR", display: "Nitrite [Presence] in Urine",
        values: &["Negative", "Positive"],
    },
    StringLabSpec {
        loinc: "5804-0", local_code: "MUMC-UPROT", display: "Protein [Presence] in Urine",
        values: &["Negative", "Trace", "1+ (30 mg/dL)", "2+ (100 mg/dL)"],
    },
    StringLabSpec {
        loinc: "5797-6", local_code: "MUMC-UKET", display: "Ketones [Presence] in Urine",
        values: &["Negative", "Trace", "Small"],
    },
    StringLabSpec {
        loinc: "2335-8", local_code: "MUMC-FOBT", display: "Hemoglobin.gastrointestinal [Presence] in Stool",
        values: &["Negative", "Positive - repeat advised"],
    },
    StringLabSpec {
        loinc: "94500-6", local_code: "MUMC-RESP", display: "Respiratory viral panel PCR [Interpretation]",
        values: &["Not detected", "Influenza A detected", "RSV detected", "SARS-CoV-2 detected"],
    },
    StringLabSpec {
        loinc: "600-7", local_code: "MUMC-BCX", display: "Bacteria identified in Blood by Culture",
        values: &["No growth at 5 days", "Staphylococcus epidermidis (1/2 bottles, probable contaminant)", "Escherichia coli"],
    },
];

/// Rare / specialized lab analytes used strictly as realistic candidate pool for matched-twin
/// `not_in_chart` negatives (and occasionally present on some patients so entity name alone NEVER leaks verdict!).
pub const TWIN_LAB_POOL: &[(&str, &str, &str)] = &[
    ("2132-9", "Vitamin B12", "pg/mL"),
    ("2284-8", "Folate", "ng/mL"),
    ("1989-3", "25-Hydroxyvitamin D", "ng/mL"),
    ("2532-0", "Lactate dehydrogenase (LDH)", "U/L"),
    ("3040-3", "Serum lipase", "U/L"),
    ("2885-2", "Total protein", "g/dL"),
    ("48065-7", "D-dimer", "ng/mL"),
    ("3084-1", "Uric acid", "mg/dL"),
    ("3016-3", "TSH", "mIU/L"),
    ("2276-4", "Ferritin", "ng/mL"),
    ("1988-5", "C-reactive protein (CRP)", "mg/L"),
    ("30934-4", "BNP", "pg/mL"),
];

/// Drug allergy catalog (~13% penicillin among adults; ~25% free-text-only reactions).
#[derive(Copy, Clone, Debug)]
pub struct DrugAllergySpec {
    pub rxnorm: &'static str,
    pub drug_name: &'static str,
    pub criticality: &'static str,
    pub coded_manifestation_snomed: &'static str,
    pub coded_manifestation_display: &'static str,
    pub free_text_reaction: &'static str,
    pub is_penicillin: bool,
}

pub const DRUG_ALLERGIES: &[DrugAllergySpec] = &[
    DrugAllergySpec {
        rxnorm: "7980", drug_name: "Penicillin G", criticality: "high",
        coded_manifestation_snomed: "247472004", coded_manifestation_display: "Hives",
        free_text_reaction: "Generalized urticaria and facial swelling within 30 minutes of oral penicillin",
        is_penicillin: true,
    },
    DrugAllergySpec {
        rxnorm: "723", drug_name: "Amoxicillin", criticality: "high",
        coded_manifestation_snomed: "271807003", coded_manifestation_display: "Maculopapular rash",
        free_text_reaction: "Diffuse pruritic rash across trunk and arms after childhood ear infection course",
        is_penicillin: true,
    },
    DrugAllergySpec {
        rxnorm: "10831", drug_name: "Sulfamethoxazole / Trimethoprim", criticality: "high",
        coded_manifestation_snomed: "271807003", coded_manifestation_display: "Eruption of skin",
        free_text_reaction: "Blistering morbilliform skin rash requiring urgent care visit",
        is_penicillin: false,
    },
    DrugAllergySpec {
        rxnorm: "29046", drug_name: "Lisinopril", criticality: "high",
        coded_manifestation_snomed: "41291007", coded_manifestation_display: "Angioedema",
        free_text_reaction: "Lip and tongue swelling documented in emergency department; ACE inhibitors strictly avoided",
        is_penicillin: false,
    },
    DrugAllergySpec {
        rxnorm: "7052", drug_name: "Morphine", criticality: "low",
        coded_manifestation_snomed: "422587007", coded_manifestation_display: "Nausea and vomiting",
        free_text_reaction: "Severe nausea, intractable vomiting, and intense pruritus",
        is_penicillin: false,
    },
    DrugAllergySpec {
        rxnorm: "1191", drug_name: "Aspirin", criticality: "high",
        coded_manifestation_snomed: "4386001", coded_manifestation_display: "Bronchospasm",
        free_text_reaction: "Acute wheezing and nasal congestion within 1 hour of ingestion",
        is_penicillin: false,
    },
    DrugAllergySpec {
        rxnorm: "11124", drug_name: "Vancomycin", criticality: "low",
        coded_manifestation_snomed: "271807003", coded_manifestation_display: "Flushing",
        free_text_reaction: "Upper torso flushing and pruritus with rapid infusion (infusion reaction)",
        is_penicillin: false,
    },
    DrugAllergySpec {
        rxnorm: "5640", drug_name: "Ibuprofen", criticality: "low",
        coded_manifestation_snomed: "247472004", coded_manifestation_display: "Hives",
        free_text_reaction: "Periorbital swelling and urticaria after OTC dose",
        is_penicillin: false,
    },
    DrugAllergySpec {
        rxnorm: "2670", drug_name: "Codeine", criticality: "low",
        coded_manifestation_snomed: "422587007", coded_manifestation_display: "Nausea and vomiting",
        free_text_reaction: "Intractable nausea, dizziness, and pruritus after oral dose",
        is_penicillin: false,
    },
    DrugAllergySpec {
        rxnorm: "2582", drug_name: "Clindamycin", criticality: "high",
        coded_manifestation_snomed: "271807003", coded_manifestation_display: "Maculopapular rash",
        free_text_reaction: "Widespread erythematous maculopapular rash on day 4 of therapy",
        is_penicillin: false,
    },
    DrugAllergySpec {
        rxnorm: "4053", drug_name: "Erythromycin", criticality: "low",
        coded_manifestation_snomed: "422587007", coded_manifestation_display: "Nausea and vomiting",
        free_text_reaction: "Severe epigastric cramping and emesis requiring discontinuation",
        is_penicillin: false,
    },
];

/// Chronic medications used for realistic med-list discrepancies (omissions, stale active, dose/hold changes)
/// AND matched-twin positives/negatives across patients.
#[derive(Copy, Clone, Debug)]
pub struct MedDiscrepancySpec {
    pub rxnorm: &'static str,
    pub name: &'static str,
    pub old_dose: &'static str,
    pub new_dose: &'static str,
    pub stop_reason_code: &'static str,
    pub stop_reason_text: &'static str,
}

pub const CHRONIC_MED_POOL: &[MedDiscrepancySpec] = &[
    MedDiscrepancySpec {
        rxnorm: "866924", name: "Metoprolol Succinate", old_dose: "50 mg PO daily", new_dose: "25 mg PO daily",
        stop_reason_code: "bradycardia", stop_reason_text: "symptomatic bradycardia (HR 46 bpm)",
    },
    MedDiscrepancySpec {
        rxnorm: "314076", name: "Lisinopril", old_dose: "20 mg PO daily", new_dose: "10 mg PO daily",
        stop_reason_code: "hyperkalemia", stop_reason_text: "hyperkalemia (K 5.8 mmol/L) and rising creatinine",
    },
    MedDiscrepancySpec {
        rxnorm: "310429", name: "Furosemide", old_dose: "40 mg PO daily", new_dose: "20 mg PO daily",
        stop_reason_code: "hyponatremia", stop_reason_text: "hyponatremia (Na 128 mmol/L) and orthostatic dizziness",
    },
    MedDiscrepancySpec {
        rxnorm: "860975", name: "Metformin", old_dose: "1000 mg PO twice daily", new_dose: "500 mg PO twice daily",
        stop_reason_code: "aki", stop_reason_text: "acute kidney injury with eGFR falling below 30 mL/min/1.73m2",
    },
    MedDiscrepancySpec {
        rxnorm: "617312", name: "Atorvastatin", old_dose: "80 mg PO daily", new_dose: "40 mg PO daily",
        stop_reason_code: "myalgia", stop_reason_text: "proximal muscle aches with mildly elevated CK",
    },
    MedDiscrepancySpec {
        rxnorm: "1364435", name: "Apixaban", old_dose: "5 mg PO twice daily", new_dose: "2.5 mg PO twice daily",
        stop_reason_code: "bleeding", stop_reason_text: "epistaxis and mild lower GI bleeding",
    },
    MedDiscrepancySpec {
        rxnorm: "308136", name: "Amlodipine", old_dose: "10 mg PO daily", new_dose: "5 mg PO daily",
        stop_reason_code: "edema", stop_reason_text: "bilateral lower extremity pitting edema",
    },
    MedDiscrepancySpec {
        rxnorm: "313002", name: "Spironolactone", old_dose: "25 mg PO daily", new_dose: "12.5 mg PO daily",
        stop_reason_code: "hyperkalemia", stop_reason_text: "recurrent serum potassium elevation above 5.5 mmol/L",
    },
    MedDiscrepancySpec {
        rxnorm: "197884", name: "Losartan", old_dose: "100 mg PO daily", new_dose: "50 mg PO daily",
        stop_reason_code: "hypotension", stop_reason_text: "systolic blood pressure 88-94 mmHg with lightheadedness",
    },
    MedDiscrepancySpec {
        rxnorm: "311036", name: "Hydrochlorothiazide", old_dose: "25 mg PO daily", new_dose: "12.5 mg PO daily",
        stop_reason_code: "hypokalemia", stop_reason_text: "hypokalemia (K 3.1 mmol/L) and gout flare",
    },
];

pub const OMITTED_OUTSIDE_MEDS: &[(&str, &str, &str)] = &[
    ("1191", "Aspirin 81 mg PO daily", "taking over-the-counter daily per outside cardiologist"),
    ("198051", "Omeprazole 20 mg PO daily", "purchased over-the-counter for nightly reflux"),
    ("5640", "Ibuprofen 400 mg PO PRN", "taking 3-4 times weekly for knee osteoarthritis"),
    ("2418", "Cholecalciferol (Vitamin D3) 2000 IU PO daily", "started by outside primary care clinic"),
    ("315266", "Melatonin 5 mg PO nightly", "taking nightly for sleep maintenance"),
];

/// Dedicated acute-inpatient formulary for Pass 4 admission orders.
/// Strictly disjoint from `CHRONIC_MED_POOL` (zero interference with Families 2/3 reconciliation
/// or `med_not_in_chart_twin` stratum balance, zero ACEi+ARB duplication, and zero overlap with
/// `DRUG_ALLERGIES`!).
#[derive(Copy, Clone, Debug)]
pub struct InpatientMedSpec {
    pub rxnorm: &'static str,
    pub name: &'static str,
    pub dose: &'static str,
    pub class_group: &'static str,
}

pub const INPATIENT_MED_POOL: &[InpatientMedSpec] = &[
    InpatientMedSpec { rxnorm: "161", name: "Acetaminophen", dose: "650 mg PO q6h PRN", class_group: "analgesic" },
    InpatientMedSpec { rxnorm: "26225", name: "Ondansetron", dose: "4 mg IV q6h PRN", class_group: "antiemetic" },
    InpatientMedSpec { rxnorm: "67108", name: "Enoxaparin", dose: "40 mg SubQ daily", class_group: "vte_prophylaxis" },
    InpatientMedSpec { rxnorm: "5224", name: "Heparin Sodium", dose: "5000 units SubQ q8h", class_group: "vte_prophylaxis" },
    InpatientMedSpec { rxnorm: "40790", name: "Pantoprazole", dose: "40 mg IV daily", class_group: "gi_prophylaxis" },
    InpatientMedSpec { rxnorm: "4278", name: "Famotidine", dose: "20 mg PO twice daily", class_group: "gi_prophylaxis" },
    InpatientMedSpec { rxnorm: "9863", name: "Sodium Chloride 0.9%", dose: "1000 mL IV infusion", class_group: "iv_fluid" },
    InpatientMedSpec { rxnorm: "35827", name: "Dextrose 5% in 0.45% NaCl", dose: "1000 mL IV at 75 mL/hr", class_group: "iv_fluid" },
    InpatientMedSpec { rxnorm: "8591", name: "Potassium Chloride", dose: "20 mEq PO once PRN", class_group: "electrolyte_k" },
    InpatientMedSpec { rxnorm: "6585", name: "Magnesium Sulfate", dose: "2 g IV once PRN", class_group: "electrolyte_mg" },
    InpatientMedSpec { rxnorm: "10689", name: "Senna", dose: "8.6 mg PO nightly", class_group: "bowel_stim" },
    InpatientMedSpec { rxnorm: "82003", name: "Docusate Sodium", dose: "100 mg PO twice daily", class_group: "bowel_soft" },
    InpatientMedSpec { rxnorm: "221147", name: "Polyethylene Glycol 3350", dose: "17 g PO daily PRN", class_group: "bowel_osm" },
    InpatientMedSpec { rxnorm: "435", name: "Albuterol", dose: "2.5 mg nebulized q4h PRN", class_group: "bronchodilator_saba" },
    InpatientMedSpec { rxnorm: "7213", name: "Ipratropium Bromide", dose: "0.5 mg nebulized q6h PRN", class_group: "bronchodilator_sama" },
    InpatientMedSpec { rxnorm: "5856", name: "Insulin Lispro", dose: "4 units SubQ AC/HS sliding scale", class_group: "insulin_rapid" },
    InpatientMedSpec { rxnorm: "274783", name: "Insulin Glargine", dose: "12 units SubQ nightly", class_group: "insulin_basal" },
    InpatientMedSpec { rxnorm: "6902", name: "Methylprednisolone", dose: "40 mg IV q12h", class_group: "steroid" },
    InpatientMedSpec { rxnorm: "18631", name: "Azithromycin", dose: "500 mg IV daily", class_group: "abx_macrolide" },
    InpatientMedSpec { rxnorm: "3640", name: "Doxycycline", dose: "100 mg PO twice daily", class_group: "abx_tetra" },
    InpatientMedSpec { rxnorm: "115698", name: "Chlorhexidine 0.12% Oral Rinse", dose: "15 mL swish and spit BID", class_group: "oral_care" },
];

/// Curated non-diabetic chronic clinical `(disorder)` fallbacks for Family 7 when a light-outpatient
/// Synthea chart lacks any raw active clinical `(disorder)` (NEVER fall back to SDOH findings!).
pub const CHRONIC_DISORDER_FALLBACKS: &[(&str, &str)] = &[
    ("59621000", "Essential hypertension (disorder)"),
    ("55822004", "Hyperlipidemia (disorder)"),
    ("235595009", "Gastroesophageal reflux disease (disorder)"),
    ("396275006", "Osteoarthritis (disorder)"),
    ("40930008", "Hypothyroidism (disorder)"),
    ("40055000", "Chronic sinusitis (disorder)"),
    ("195967001", "Asthma (disorder)"),
    ("37796009", "Migraine (disorder)"),
];

/// Extract the canonical lowercase drug ingredient stem for a medication name/text so absence
/// checks & conflict guards never fail across different RxNorm formulations (e.g. `866924` vs
/// `866412` Metoprolol, `311036` vs `310798` Hydrochlorothiazide, `197884` vs `979485` Losartan).
pub fn canonical_med_ingredient(name_or_text: &str) -> String {
    let low = name_or_text.trim().to_ascii_lowercase();
    for stem in [
        "metoprolol",
        "lisinopril",
        "furosemide",
        "metformin",
        "atorvastatin",
        "apixaban",
        "amlodipine",
        "spironolactone",
        "losartan",
        "hydrochlorothiazide",
        "simvastatin",
        "acetaminophen",
        "nitroglycerin",
        "clopidogrel",
        "naproxen",
        "amoxicillin",
        "penicillin",
        "ibuprofen",
        "aspirin",
        "omeprazole",
        "pantoprazole",
        "famotidine",
        "warfarin",
        "insulin",
        "vancomycin",
        "morphine",
        "sulfamethoxazole",
        "trimethoprim",
        "azithromycin",
        "doxycycline",
    ] {
        if low.contains(stem) {
            return stem.to_string();
        }
    }
    low.split(|c: char| !c.is_ascii_alphabetic())
        .find(|tok| tok.len() >= 3)
        .unwrap_or("")
        .to_string()
}

pub const ACUTE_ANTIBIOTIC_KEYWORDS: &[&str] = &[
    "amoxicillin",
    "azithromycin",
    "ciprofloxacin",
    "levofloxacin",
    "cephalexin",
    "doxycycline",
    "metronidazole",
    "nitrofurantoin",
    "clindamycin",
    "vancomycin",
    "ceftriaxone",
    "piperacillin",
    "cefuroxime",
    "sulfamethoxazole",
];

/// Inpatient admission templates for Pass 4 densification.
#[derive(Copy, Clone, Debug)]
pub struct InpatientScenario {
    pub key: &'static str,
    pub primary_dx_snomed: &'static str,
    pub primary_dx_display: &'static str,
    pub secondary_dx: &'static [(&'static str, &'static str)],
    pub chief_complaint: &'static str,
    pub consult_specialty: &'static str,
    pub consult_conclusion: &'static str,
    pub diag_report_loinc: &'static str,
    pub diag_report_name: &'static str,
    pub diag_report_category: &'static str,
    pub diag_report_conclusion: &'static str,
    pub lvef_pct: Option<u32>,
    pub pending_order_name: &'static str,
    pub pending_order_code: &'static str,
    pub followup_plan: &'static str,
    pub code_status: &'static str,
}

pub const INPATIENT_SCENARIOS: &[InpatientScenario] = &[
    InpatientScenario {
        key: "adhf",
        primary_dx_snomed: "42343007",
        primary_dx_display: "Congestive heart failure (disorder)",
        secondary_dx: &[
            ("38341003", "Hypertension (disorder)"),
            ("49436004", "Atrial fibrillation (disorder)"),
            ("709044004", "Chronic kidney disease stage 3 (disorder)"),
        ],
        chief_complaint: "progressive dyspnea on exertion, orthopnea, and 5 kg weight gain over 10 days",
        consult_specialty: "Cardiology",
        consult_conclusion: "Decompensated HFrEF triggered by dietary sodium indiscretion; optimize GDMT and initiate SGLT2 inhibitor after euvolemia",
        diag_report_loinc: "34552-0",
        diag_report_name: "Transthoracic Echocardiogram (TTE)",
        diag_report_category: "CUS",
        diag_report_conclusion: "Left ventricular ejection fraction 35% with global hypokinesis and moderate mitral regurgitation; estimated RVSP 44 mmHg",
        lvef_pct: Some(35),
        pending_order_name: "Outpatient iron studies and ferritin panel",
        pending_order_code: "2276-4",
        followup_plan: "Heart Failure Clinic follow-up in 7 days with repeat BMP and daily morning weights",
        code_status: "Full Code",
    },
    InpatientScenario {
        key: "copd_exac",
        primary_dx_snomed: "195951007",
        primary_dx_display: "Acute exacerbation of chronic obstructive airways disease (disorder)",
        secondary_dx: &[
            ("13645005", "Chronic obstructive lung disease (disorder)"),
            ("38341003", "Hypertension (disorder)"),
            ("233604007", "Pneumonia (disorder)"),
        ],
        chief_complaint: "worsening wheezing, productive cough with purulent sputum, and resting hypoxemia",
        consult_specialty: "Pulmonary & Critical Care",
        consult_conclusion: "GOLD Group E COPD exacerbation; complete 5-day prednisone burst, transition to triple inhaler therapy, and arrange home nocturnal oximetry",
        diag_report_loinc: "36643-5",
        diag_report_name: "CT Chest with IV Contrast",
        diag_report_category: "RAD",
        diag_report_conclusion: "Centrilobular emphysema with mild right lower lobe bronchial wall thickening; no pulmonary embolism and no suspicious pulmonary nodule",
        lvef_pct: None,
        pending_order_name: "Sputum bacterial culture and sensitivities",
        pending_order_code: "6460-0",
        followup_plan: "Pulmonology clinic in 2 weeks for repeat spirometry and pulmonary rehabilitation referral",
        code_status: "Full Code",
    },
    InpatientScenario {
        key: "nstemi",
        primary_dx_snomed: "401314000",
        primary_dx_display: "Acute non-ST segment elevation myocardial infarction (disorder)",
        secondary_dx: &[
            ("53741008", "Coronary arteriosclerosis (disorder)"),
            ("55822004", "Hyperlipidemia (disorder)"),
            ("44054006", "Type 2 diabetes mellitus (disorder)"),
        ],
        chief_complaint: "substernal chest pressure radiating to left jaw with diaphoresis lasting 45 minutes",
        consult_specialty: "Interventional Cardiology",
        consult_conclusion: "Type 1 NSTEMI; successful drug-eluting stent placement to proximal LAD; continue dual antiplatelet therapy for at least 12 months",
        diag_report_loinc: "34552-0",
        diag_report_name: "Transthoracic Echocardiogram (TTE)",
        diag_report_category: "CUS",
        diag_report_conclusion: "Mildly reduced left ventricular systolic function with LVEF 45% and anterior wall hypokinesis; no pericardial effusion",
        lvef_pct: Some(45),
        pending_order_name: "Fasting lipid panel and lipoprotein(a) send-out",
        pending_order_code: "10835-7",
        followup_plan: "Cardiology clinic in 10 days and Phase II cardiac rehabilitation enrollment",
        code_status: "Full Code",
    },
    InpatientScenario {
        key: "aki_hyperk",
        primary_dx_snomed: "14669001",
        primary_dx_display: "Acute renal failure syndrome (disorder)",
        secondary_dx: &[
            ("14140009", "Hyperkalemia (disorder)"),
            ("709044004", "Chronic kidney disease stage 3 (disorder)"),
            ("44054006", "Type 2 diabetes mellitus (disorder)"),
        ],
        chief_complaint: "fatigue, reduced urine output, and routine outpatient creatinine rising to 3.4 mg/dL",
        consult_specialty: "Nephrology",
        consult_conclusion: "Prerenal AKI compounded by ACE inhibitor and NSAID use; hold nephrotoxins permanently and recheck renal panel within 72 hours of discharge",
        diag_report_loinc: "24558-9",
        diag_report_name: "Renal Ultrasound with Doppler",
        diag_report_category: "RAD",
        diag_report_conclusion: "Normal bilateral renal size with mildly increased cortical echogenicity consistent with medical renal disease; no hydronephrosis or calculi",
        lvef_pct: None,
        pending_order_name: "Urine protein-to-creatinine ratio and SPEP",
        pending_order_code: "2890-2",
        followup_plan: "Nephrology outpatient visit in 1 week with repeat serum creatinine and potassium",
        code_status: "DNR/DNI",
    },
    InpatientScenario {
        key: "cap_sepsis",
        primary_dx_snomed: "233604007",
        primary_dx_display: "Community-acquired pneumonia (disorder)",
        secondary_dx: &[
            ("91302008", "Sepsis (disorder)"),
            ("38341003", "Hypertension (disorder)"),
            ("44054006", "Type 2 diabetes mellitus (disorder)"),
        ],
        chief_complaint: "3 days of fever to 39.2 C, rigors, pleuritic right-sided chest pain, and confusion",
        consult_specialty: "Infectious Disease",
        consult_conclusion: "Severe community-acquired pneumonia with transient lactic acidosis; transition from IV ceftriaxone/azithromycin to oral amoxicillin-clavulanate to finish 7-day total course",
        diag_report_loinc: "30746-2",
        diag_report_name: "Chest Radiograph (PA and Lateral)",
        diag_report_category: "RAD",
        diag_report_conclusion: "Right lower lobe airspace consolidation with trace ipsilateral pleural effusion; normal cardiomediastinal silhouette",
        lvef_pct: None,
        pending_order_name: "Repeat chest radiograph at 6 weeks to confirm resolution",
        pending_order_code: "30746-2",
        followup_plan: "Primary care visit in 7 days and follow-up chest X-ray in 6 weeks",
        code_status: "Full Code",
    },
    InpatientScenario {
        key: "gi_bleed",
        primary_dx_snomed: "37372002",
        primary_dx_display: "Upper gastrointestinal hemorrhage (disorder)",
        secondary_dx: &[
            ("271737000", "Anemia (disorder)"),
            ("49436004", "Atrial fibrillation (disorder)"),
            ("38341003", "Hypertension (disorder)"),
        ],
        chief_complaint: "2 days of melena, lightheadedness upon standing, and hemoglobin drop to 7.8 g/dL",
        consult_specialty: "Gastroenterology",
        consult_conclusion: "Forrest IIb duodenal ulcer treated with endoscopic epinephrine injection and hemoclip placement; hold anticoagulation for 7 days and prescribe twice-daily pantoprazole",
        diag_report_loinc: "18745-0",
        diag_report_name: "Esophagogastroduodenoscopy (EGD) Report",
        diag_report_category: "GE",
        diag_report_conclusion: "1.2 cm posterior duodenal bulb ulcer with adherent clot treated with two hemoclips; antral biopsies obtained for H. pylori",
        lvef_pct: None,
        pending_order_name: "Gastric antral biopsy H. pylori surgical pathology",
        pending_order_code: "11526-1",
        followup_plan: "GI clinic in 4 weeks to review H. pylori pathology and confirm anticoagulation resumption",
        code_status: "Full Code",
    },
];

/// Race-free 2021 CKD-EPI eGFR calculation (mL/min/1.73m2) from serum creatinine (mg/dL), age (years), and female flag.
pub fn ckd_epi_2021(creatinine_mg_dl: f64, age_years: f64, is_female: bool) -> f64 {
    let scr = creatinine_mg_dl.clamp(0.3, 18.0);
    let age = age_years.clamp(18.0, 110.0);
    let (kappa, alpha, sex_factor) = if is_female {
        (0.7, -0.241, 1.012)
    } else {
        (0.9, -0.302, 1.0)
    };
    let ratio = scr / kappa;
    let min_term = ratio.min(1.0).powf(alpha);
    let max_term = ratio.max(1.0).powf(-1.200);
    let egfr = 142.0 * min_term * max_term * 0.9938f64.powf(age) * sex_factor;
    egfr.clamp(4.0, 130.0)
}
