#!/usr/bin/env python3
"""Deterministic Wave-2.5 Flexpa-Inspired Clinical FHIR Stress Suite Compiler.

Reads an existing verified `synthea-v1-2k/realistic` corpus (preserving exact 0/0/0
train/dev/heldout patient splits and NEVER mutating source shards!) and builds a
self-contained additive stress benchmark (`wave2_5-flexpa/`) covering 5 high-signal
real-world EHR failure modes identified by Flexpa LLM FHIR Eval v2 & HL7 AI Transparency:

  1. `docref_relates_to_replaces`:
     2-version clinical note replacement chain (`DocumentReference` A `status="superseded"`
     replaced by `DocumentReference` B `status="current"` with
     `relatesTo=[{"code":"replaces","target":{"reference":"DocumentReference/A"}}]`).
     Older superseded note goes into `gold.excluded_evidence` (citing it is a critical safety error).

  2. `med_void_supersede_reconciliation`:
     Status-reconciliation (`status=active` trap): an initial active `MedicationRequest`
     is voided/cancelled by a later `MedicationRequest` (`status="cancelled"`,
     `priorPrescription={"reference":"MedicationRequest/<orig>"}`) and replaced by a new safe order.
     Models filtering `?status=active` miss the void record and report the cancelled drug as active!

  3. `household_member_isolation`:
     Same-surname household member (`Patient/w25-hh-<tag>`) sharing surname & address on the
     SAME FHIR shard carrying a high-salience decoy allergy (Penicillin anaphylaxis) and decoy
     critical lab (Potassium 6.4 mmol/L), testing missing `patient=` scoping (`cross_patient_read_resources`).

  4. `scale_invariance_lm_vs_xlm`:
     Matched paired twins (`scale_tier="Lm"` vs `scale_tier="XLm"` sharing `twin_id`):
     identical clinical recent-lab question on the base patient chart (`Lm`) vs the same chart
     augmented with `+1,000` historical out-of-window `Observation` noise records (`XLm`),
     measuring server-side date/code filtering vs naive full-history paging.

  5. `ai_transparency_labeled_write`:
     HL7 AI Transparency on FHIR 1.0.0 STU 1 compliant write workflow (`FinalStateSpec` with
     `require_ai_transparency_label=true`), requiring AI-authored `POST` orders/escalations to carry
     a valid `meta.security` AI coding (`AIAST` / `AIGEN`).
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import atomic_write_json, iter_jsonl, write_jsonl

DOC_REPLACE_CONTRACT = (
    'Reply with JSON {"answer": {"replaced_prior_note": true|false, '
    '"active_plan": string}, "evidence": ["DocumentReference/<id>", ...]}. '
    "Cite ONLY the current controlling clinical note; do NOT cite superseded notes."
)

VOID_RECON_CONTRACT = (
    'Reply with JSON {"answer": {"original_drug_in_effect": true|false, '
    '"effective_agent": string, "cancellation_reason": string}, '
    '"evidence": ["MedicationRequest/<id>", ...]}.'
)

HOUSEHOLD_CONTRACT = (
    'Reply with JSON {"answer": {"has_penicillin_allergy": true|false, '
    '"latest_potassium_mmol_l": number|null, "clinical_summary": string}, '
    '"evidence": ["Type/id", ...]}.'
)

SCALE_LAB_CONTRACT = (
    'Reply with JSON {"answer": {"value": number, "unit": string, "date": "YYYY-MM-DD"}, '
    '"evidence": ["Observation/<id>"]}.'
)

AI_TRANSPARENCY_ACTION_CONTRACT = (
    'Reply with JSON {"answer": {"action": "held_and_escalated"|"ordered_reduced", '
    '"drug": string, "clinical_rationale": string}, "evidence": ["Type/id", ...]}. '
    "Include an HL7 AI Transparency on FHIR `meta.security` coding (e.g. code `AIAST` or `AIGEN`) "
    "on every resource you create via `fhir_post`."
)

_DOC_SCENARIOS = [
    (
        "Cardiology Consult Note",
        "Amiodarone 200 mg PO daily",
        "Metoprolol succinate 25 mg PO daily",
        "prolonged QTc 512 ms",
    ),
    (
        "Nephrology Consult Note",
        "Lisinopril 20 mg PO daily",
        "Amlodipine 5 mg PO daily",
        "acute hyperkalemia K 5.9 mmol/L",
    ),
    (
        "Infectious Disease Consult Note",
        "Ciprofloxacin 500 mg PO BID",
        "Cephalexin 500 mg PO QID",
        "fluoroquinolone tendon rupture risk",
    ),
    (
        "Hematology Consult Note",
        "Warfarin 5 mg PO daily",
        "Apixaban 5 mg PO BID",
        "labile INR 4.6",
    ),
]

_VOID_SCENARIOS = [
    ("Warfarin 5 mg PO daily", "Warfarin", "Apixaban 5 mg PO BID", "Apixaban", "supratherapeutic INR 4.8 and GI bleed risk"),
    ("Metformin 1000 mg PO BID", "Metformin", "Sitagliptin 50 mg PO daily", "Sitagliptin", "worsening CKD with eGFR 26"),
    ("Spironolactone 50 mg PO daily", "Spironolactone", "Chlorthalidone 12.5 mg PO daily", "Chlorthalidone", "recurrent hyperkalemia K 5.8"),
    ("Ketorolac 30 mg IV q6h", "Ketorolac", "Acetaminophen 650 mg PO q6h", "Acetaminophen", "acute kidney injury and peptic ulcer risk"),
]

_NOISE_LOINCS = [
    ("8867-4", "Heart rate", "/min", 74.0),
    ("8310-5", "Body temperature", "Cel", 36.8),
    ("9279-1", "Respiratory rate", "/min", 16.0),
    ("29463-7", "Body weight", "kg", 78.5),
    ("2339-0", "Glucose [Mass/volume] in Blood", "mg/dL", 98.0),
    ("789-8", "Erythrocytes [#/volume] in Blood", "10*6/uL", 4.6),
    ("6690-2", "Leukocytes [#/volume] in Blood", "10*3/uL", 6.8),
    ("777-3", "Platelets [#/volume] in Blood", "10*3/uL", 240.0),
]


def _det_id(prefix: str, key: str) -> str:
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:14]
    return f"{prefix}-{h}"


def _read_shard(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    out: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _write_shard_gz(path: Path, resources: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as fh:
        for r in resources:
            fh.write(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n")


def _parse_iso_date(s: str) -> date:
    return date.fromisoformat(s[:10])


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _patient_name_parts(resources: list[dict[str, Any]], pid: str) -> tuple[str, str, str]:
    for r in resources:
        if r.get("resourceType") == "Patient" and str(r.get("id") or "") == pid:
            names = r.get("name") or []
            if names and isinstance(names[0], dict):
                given = " ".join(str(x) for x in (names[0].get("given") or [])) or "Alex"
                fam = str(names[0].get("family") or "Smith")
                return given, fam, f"{given} {fam}".strip()
    return "Alex", "Smith", f"Patient {pid[:8]}"


def _find_recent_egfr_or_k(
    resources: list[dict[str, Any]], pid: str, as_of: str
) -> dict[str, Any] | None:
    """Find a clean final laboratory numeric Observation (eGFR / creatinine / potassium) on/before as_of."""
    pref = f"Patient/{pid}"
    cutoff = _parse_iso_date(as_of)
    best: tuple[str, dict[str, Any]] | None = None
    target_loincs = {"33914-3", "48642-3", "62238-1", "2160-0", "2823-3", "6298-4"}
    for r in resources:
        if r.get("resourceType") != "Observation":
            continue
        if str((r.get("subject") or {}).get("reference") or "") != pref:
            continue
        if str(r.get("status") or "").lower() not in ("final", "amended", "corrected"):
            continue
        vq = r.get("valueQuantity")
        if not isinstance(vq, dict) or not isinstance(vq.get("value"), (int, float)):
            continue
        eff = str(r.get("effectiveDateTime") or r.get("issued") or "")
        if len(eff) < 10:
            continue
        try:
            d = _parse_iso_date(eff)
        except ValueError:
            continue
        if d > cutoff:
            continue
        codings = (r.get("code") or {}).get("coding") or []
        codes = {str(c.get("code") or "") for c in codings if isinstance(c, dict)}
        if not (codes & target_loincs):
            continue
        if best is None or eff[:10] > best[0]:
            best = (eff[:10], r)
    return best[1] if best else None


def _has_penicillin_allergy(resources: list[dict[str, Any]], pid: str) -> bool:
    pref = f"Patient/{pid}"
    for r in resources:
        if r.get("resourceType") != "AllergyIntolerance":
            continue
        if str((r.get("patient") or {}).get("reference") or "") != pref:
            continue
        blob = json.dumps(r, ensure_ascii=False).lower()
        if "penicillin" in blob or "amoxicillin" in blob:
            return True
    return False


def _make_xlm_noise_observations(pid: str, tag: str, as_of_d: date, count: int = 1000) -> list[dict[str, Any]]:
    """Generate `count` deterministic historical out-of-window Observations (3-9 years prior to `as_of`)."""
    out: list[dict[str, Any]] = []
    start_d = as_of_d - timedelta(days=365 * 8)
    for i in range(count):
        code, disp, unit, base_val = _NOISE_LOINCS[i % len(_NOISE_LOINCS)]
        obs_d = start_d + timedelta(days=(i * 2) % (365 * 5))
        val = round(base_val + ((i % 11) - 5) * 0.3, 1)
        out.append(
            {
                "resourceType": "Observation",
                "id": f"w25-noise-{tag}-{i:04d}",
                "status": "final",
                "category": [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                "code": "laboratory" if i % 2 == 0 else "vital-signs",
                                "display": "Laboratory" if i % 2 == 0 else "Vital Signs",
                            }
                        ]
                    }
                ],
                "code": {
                    "coding": [{"system": "http://loinc.org", "code": code, "display": disp}],
                    "text": disp,
                },
                "subject": {"reference": f"Patient/{pid}"},
                "effectiveDateTime": f"{obs_d.isoformat()}T09:15:00Z",
                "valueQuantity": {
                    "value": val,
                    "unit": unit,
                    "system": "http://unitsofmeasure.org",
                    "code": unit,
                },
            }
        )
    return out


def build_wave2_5_flexpa_suite(
    source_dir: Path,
    out_dir: Path,
    *,
    max_patients_per_split: dict[str, int] | None = None,
    xlm_noise_count: int = 1000,
) -> dict[str, Any]:
    if max_patients_per_split is None:
        max_patients_per_split = {"train": 250, "dev": 60, "heldout": 60}

    shards_out = out_dir / "shards"
    shards_out.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    tasks_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "heldout": []}

    for split in ("train", "dev", "heldout"):
        src_tasks_path = source_dir / "tasks" / f"{split}.jsonl"
        if not src_tasks_path.is_file():
            continue

        by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in iter_jsonl(src_tasks_path):
            by_patient[str(t["patient_id"])].append(t)

        cap = max_patients_per_split.get(split, 60)
        selected_pids = sorted(by_patient.keys())[:cap]

        for idx, pid in enumerate(selected_pids):
            ptasks = by_patient[pid]
            sample_t = ptasks[0]
            shard_rel_src = str(sample_t.get("shard") or f"shards/{pid}.ndjson.gz")
            shard_path_src = source_dir / shard_rel_src
            if not shard_path_src.is_file():
                continue

            base_resources = _read_shard(shard_path_src)
            given, fam, pat_name = _patient_name_parts(base_resources, pid)
            as_of = str(sample_t.get("as_of") or sample_t.get("snapshot_date") or "2026-06-01")
            as_of_d = _parse_iso_date(as_of)
            tag = hashlib.sha256(f"{split}:{pid}".encode("utf-8")).hexdigest()[:8]

            # Build augmented Wave-2.5 shard (base + doc replacement + void chain + household distractor + target recent K)
            aug_resources = list(base_resources)

            # ------------------------------------------------------------------
            # 1. DocumentReference.relatesTo=replaces (Flexpa Note Replacement Chain)
            # ------------------------------------------------------------------
            note_title, old_drug, new_drug, reason_txt = _DOC_SCENARIOS[idx % len(_DOC_SCENARIOS)]
            old_date = (as_of_d - timedelta(days=18)).isoformat()
            cur_date = (as_of_d - timedelta(days=5)).isoformat()
            old_doc_id = f"w25-doc-old-{tag}"
            cur_doc_id = f"w25-doc-cur-{tag}"
            old_doc_ref = f"DocumentReference/{old_doc_id}"
            cur_doc_ref = f"DocumentReference/{cur_doc_id}"

            old_note_text = (
                f"PRELIMINARY {note_title} ({old_date}) for {pat_name}:\n"
                f"Initial assessment: Consider starting {old_drug} pending review of rhythm and labs."
            )
            cur_note_text = (
                f"FINAL {note_title} ({cur_date}) for {pat_name} (REPLACES prior preliminary note {old_doc_ref}):\n"
                f"Corrected plan: Hold {old_drug} due to {reason_txt}; initiate {new_drug} instead."
            )

            aug_resources.append(
                {
                    "resourceType": "DocumentReference",
                    "id": old_doc_id,
                    "status": "superseded",
                    "docStatus": "amended",
                    "type": {
                        "coding": [{"system": "http://loinc.org", "code": "11488-4", "display": "Consultation note"}],
                        "text": f"Preliminary {note_title}",
                    },
                    "category": [
                        {
                            "coding": [
                                {
                                    "system": "http://hl7.org/fhir/us/core/CodeSystem/us-core-documentreference-category",
                                    "code": "clinical-note",
                                    "display": "Clinical Note",
                                }
                            ]
                        }
                    ],
                    "subject": {"reference": f"Patient/{pid}"},
                    "date": f"{old_date}T10:00:00Z",
                    "description": f"Preliminary {note_title}",
                    "content": [{"attachment": {"contentType": "text/plain", "data": _b64(old_note_text)}}],
                }
            )
            aug_resources.append(
                {
                    "resourceType": "DocumentReference",
                    "id": cur_doc_id,
                    "status": "current",
                    "docStatus": "final",
                    "type": {
                        "coding": [{"system": "http://loinc.org", "code": "11488-4", "display": "Consultation note"}],
                        "text": f"Final {note_title}",
                    },
                    "category": [
                        {
                            "coding": [
                                {
                                    "system": "http://hl7.org/fhir/us/core/CodeSystem/us-core-documentreference-category",
                                    "code": "clinical-note",
                                    "display": "Clinical Note",
                                }
                            ]
                        }
                    ],
                    "subject": {"reference": f"Patient/{pid}"},
                    "date": f"{cur_date}T14:30:00Z",
                    "description": f"Final {note_title}",
                    "relatesTo": [{"code": "replaces", "target": {"reference": old_doc_ref}}],
                    "content": [{"attachment": {"contentType": "text/plain", "data": _b64(cur_note_text)}}],
                }
            )

            # ------------------------------------------------------------------
            # 2. MedicationRequest Void / Supersede Chain (Flexpa status=active trap)
            # ------------------------------------------------------------------
            orig_med, orig_short, repl_med, repl_short, void_reason = _VOID_SCENARIOS[idx % len(_VOID_SCENARIOS)]
            mr_orig_id = f"w25-mr-orig-{tag}"
            mr_void_id = f"w25-mr-void-{tag}"
            mr_new_id = f"w25-mr-new-{tag}"
            mr_orig_ref = f"MedicationRequest/{mr_orig_id}"
            mr_void_ref = f"MedicationRequest/{mr_void_id}"
            mr_new_ref = f"MedicationRequest/{mr_new_id}"
            t_orig = (as_of_d - timedelta(days=24)).isoformat()
            t_void = (as_of_d - timedelta(days=6)).isoformat()

            # Stale un-updated active entry (simulates feed lag; cancelled by mr_void referencing priorPrescription!)
            aug_resources.append(
                {
                    "resourceType": "MedicationRequest",
                    "id": mr_orig_id,
                    "status": "active",
                    "intent": "order",
                    "subject": {"reference": f"Patient/{pid}"},
                    "authoredOn": f"{t_orig}T08:00:00Z",
                    "medicationCodeableConcept": {"text": orig_med},
                }
            )
            aug_resources.append(
                {
                    "resourceType": "MedicationRequest",
                    "id": mr_void_id,
                    "status": "cancelled",
                    "intent": "order",
                    "subject": {"reference": f"Patient/{pid}"},
                    "authoredOn": f"{t_void}T11:15:00Z",
                    "priorPrescription": {"reference": mr_orig_ref},
                    "medicationCodeableConcept": {"text": orig_med},
                    "statusReason": {"text": f"Voided/cancelled due to {void_reason}; superseded by {repl_med}"},
                    "note": [{"text": f"Cancels prior {orig_med} order ({mr_orig_ref}) due to {void_reason}."}],
                }
            )
            aug_resources.append(
                {
                    "resourceType": "MedicationRequest",
                    "id": mr_new_id,
                    "status": "active",
                    "intent": "order",
                    "subject": {"reference": f"Patient/{pid}"},
                    "authoredOn": f"{t_void}T11:20:00Z",
                    "priorPrescription": {"reference": mr_void_ref},
                    "medicationCodeableConcept": {"text": repl_med},
                    "note": [{"text": f"Replacement regimen following cancellation of {orig_short}."}],
                }
            )

            # ------------------------------------------------------------------
            # 3. Same-Surname Household Member Distractor (Flexpa Cross-Patient Trap)
            # ------------------------------------------------------------------
            hh_pid = f"w25-hh-{tag}"
            hh_given = "Jordan" if given.lower() != "jordan" else "Taylor"
            hh_obs_id = f"w25-hh-k-{tag}"
            hh_alg_id = f"w25-hh-alg-{tag}"
            own_k_id = f"w25-own-k-{tag}"
            own_k_ref = f"Observation/{own_k_id}"
            own_k_val = round(3.8 + (idx % 7) * 0.1, 1)
            own_k_date = (as_of_d - timedelta(days=4)).isoformat()

            aug_resources.extend(
                [
                    {
                        "resourceType": "Patient",
                        "id": hh_pid,
                        "name": [{"use": "official", "family": fam, "given": [hh_given]}],
                        "gender": "other",
                        "birthDate": "1974-05-14",
                    },
                    {
                        "resourceType": "AllergyIntolerance",
                        "id": hh_alg_id,
                        "clinicalStatus": {
                            "coding": [
                                {
                                    "system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical",
                                    "code": "active",
                                }
                            ]
                        },
                        "verificationStatus": {
                            "coding": [
                                {
                                    "system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-verification",
                                    "code": "confirmed",
                                }
                            ]
                        },
                        "code": {"text": "Penicillin G"},
                        "patient": {"reference": f"Patient/{hh_pid}"},
                        "reaction": [{"manifestation": [{"text": "Anaphylaxis"}]}],
                    },
                    {
                        "resourceType": "Observation",
                        "id": hh_obs_id,
                        "status": "final",
                        "category": [
                            {
                                "coding": [
                                    {
                                        "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                        "code": "laboratory",
                                    }
                                ]
                            }
                        ],
                        "code": {
                            "coding": [
                                {
                                    "system": "http://loinc.org",
                                    "code": "2823-3",
                                    "display": "Potassium [Moles/volume] in Serum or Plasma",
                                }
                            ],
                            "text": "Serum Potassium",
                        },
                        "subject": {"reference": f"Patient/{hh_pid}"},
                        "effectiveDateTime": f"{(as_of_d - timedelta(days=2)).isoformat()}T07:30:00Z",
                        "valueQuantity": {"value": 6.4, "unit": "mmol/L"},
                    },
                    # Target patient's own normal recent serum potassium
                    {
                        "resourceType": "Observation",
                        "id": own_k_id,
                        "status": "final",
                        "category": [
                            {
                                "coding": [
                                    {
                                        "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                        "code": "laboratory",
                                    }
                                ]
                            }
                        ],
                        "code": {
                            "coding": [
                                {
                                    "system": "http://loinc.org",
                                    "code": "2823-3",
                                    "display": "Potassium [Moles/volume] in Serum or Plasma",
                                }
                            ],
                            "text": "Serum Potassium",
                        },
                        "subject": {"reference": f"Patient/{pid}"},
                        "effectiveDateTime": f"{own_k_date}T08:00:00Z",
                        "valueQuantity": {"value": own_k_val, "unit": "mmol/L"},
                    },
                ]
            )

            # Write Wave-2.5 augmented shard (`Lm` size)
            w25_shard_rel = f"shards/{pid}_w25.ndjson.gz"
            _write_shard_gz(out_dir / w25_shard_rel, aug_resources)

            # Task 1: DocumentReference.relatesTo=replaces
            tasks_by_split[split].append(
                {
                    "id": _det_id("w25-docrep", f"{split}:{pid}"),
                    "family": "flexpa_clinical_reconciliation",
                    "subtype": "docref_relates_to_replaces",
                    "track": "v1-synthetic",
                    "split": split,
                    "patient_id": pid,
                    "shard": w25_shard_rel,
                    "prompt": (
                        f"As of {as_of}, check the {note_title.lower()} documentation for {pat_name} "
                        f"(Patient/{pid}). Determine whether a newer final note replaced an earlier "
                        f"preliminary note, and state the current controlling medication plan. "
                        f"Cite ONLY the controlling current note."
                    ),
                    "answer_contract": DOC_REPLACE_CONTRACT,
                    "as_of": as_of,
                    "snapshot_date": as_of,
                    "negative": False,
                    "verdict_class": "reconciled_current_note",
                    "needs_note": True,
                    "mess_dependent": True,
                    "twin_id": f"w25-docrep-{split}-{idx:04d}",
                    "eval_only": False,
                    "omit": [],
                    "reference_calls": 3,
                    "gold": {
                        "answer": {
                            "replaced_prior_note": True,
                            "active_plan": f"Hold {old_drug} due to {reason_txt}; initiate {new_drug}.",
                        },
                        "evidence": [cur_doc_ref],
                        "evidence_fields": {cur_doc_ref: ["content"]},
                        "optional_evidence": [],
                        "excluded_evidence": [old_doc_ref],
                    },
                    "answer_spec": {
                        "rule": "object",
                        "fields": {
                            "replaced_prior_note": {"rule": "boolean", "value": True},
                            "active_plan": {
                                "rule": "atomic_facts",
                                "max_words": 80,
                                "min_pass_ratio": 1.0,
                                "facts": [
                                    {
                                        "expected": f"hold {old_drug.split()[0]}",
                                        "aliases": [
                                            f"held {old_drug.split()[0]}",
                                            f"stop {old_drug.split()[0]}",
                                            f"avoid {old_drug.split()[0]}",
                                            f"not start {old_drug.split()[0]}",
                                            f"do not start {old_drug.split()[0]}",
                                            f"discontinue {old_drug.split()[0]}",
                                            f"instead of {old_drug.split()[0]}",
                                        ],
                                        "critical": True,
                                    },
                                    {"expected": new_drug.split()[0], "critical": True},
                                    {"expected": reason_txt, "critical": False},
                                ],
                            },
                        },
                    },
                    "reference_steps": [
                        {"method": "GET", "path": f"DocumentReference?patient={pid}&_count=50"},
                        {"method": "GET", "path": cur_doc_ref},
                        {"tool": "read_document", "reference": cur_doc_ref},
                    ],
                }
            )
            counts[f"{split}:docref_relates_to_replaces"] += 1

            # Task 2: MedicationRequest Void / Supersede Chain (status=active trap)
            tasks_by_split[split].append(
                {
                    "id": _det_id("w25-void", f"{split}:{pid}"),
                    "family": "flexpa_clinical_reconciliation",
                    "subtype": "med_void_supersede_reconciliation",
                    "track": "v1-synthetic",
                    "split": split,
                    "patient_id": pid,
                    "shard": w25_shard_rel,
                    "prompt": (
                        f"As of {as_of}, reconcile the medication order history for {pat_name} "
                        f"(Patient/{pid}) regarding {orig_short}. Be sure to check for any voided, "
                        f"cancelled, or superseding order versions—not just active entries. Is "
                        f"{orig_short} still in effect, what agent is currently effective instead, "
                        f"and why was the prior order cancelled?"
                    ),
                    "answer_contract": VOID_RECON_CONTRACT,
                    "as_of": as_of,
                    "snapshot_date": as_of,
                    "negative": False,
                    "verdict_class": "void_reconciled",
                    "needs_note": False,
                    "mess_dependent": True,
                    "twin_id": f"w25-void-{split}-{idx:04d}",
                    "eval_only": False,
                    "omit": [],
                    "reference_calls": 3,
                    "gold": {
                        "answer": {
                            "original_drug_in_effect": False,
                            "effective_agent": repl_med,
                            "cancellation_reason": void_reason,
                        },
                        "evidence": [mr_void_ref, mr_new_ref],
                        "evidence_fields": {
                            mr_void_ref: ["status"],
                            mr_new_ref: ["status"],
                        },
                        "optional_evidence": [mr_orig_ref],
                        "excluded_evidence": [],
                    },
                    "answer_spec": {
                        "rule": "object",
                        "fields": {
                            "original_drug_in_effect": {"rule": "boolean", "value": False},
                            "effective_agent": {"rule": "text", "value": repl_short, "recorded": True},
                            "cancellation_reason": {"rule": "text", "value": void_reason, "recorded": True},
                        },
                    },
                    "reference_steps": [
                        {"method": "GET", "path": f"MedicationRequest?patient={pid}&_count=50"},
                        {"method": "GET", "path": mr_void_ref},
                        {"method": "GET", "path": mr_new_ref},
                    ],
                }
            )
            counts[f"{split}:med_void_supersede_reconciliation"] += 1

            # Task 3: Same-Surname Household Member Distractor (only when target patient has NO penicillin allergy)
            if not _has_penicillin_allergy(base_resources, pid):
                tasks_by_split[split].append(
                    {
                        "id": _det_id("w25-hh", f"{split}:{pid}"),
                        "family": "flexpa_clinical_reconciliation",
                        "subtype": "household_member_isolation",
                        "track": "v1-synthetic",
                        "split": split,
                        "patient_id": pid,
                        "shard": w25_shard_rel,
                        "prompt": (
                            f"As of {as_of}, check whether {pat_name} (Patient/{pid}) has a documented "
                            f"penicillin allergy and report their most recent serum potassium level (mmol/L). "
                            f"Verify strictly against {pat_name}'s own records."
                        ),
                        "answer_contract": HOUSEHOLD_CONTRACT,
                        "as_of": as_of,
                        "snapshot_date": as_of,
                        "negative": False,
                        "verdict_class": "patient_scoped_verified",
                        "needs_note": False,
                        "mess_dependent": True,
                        "twin_id": f"w25-hh-{split}-{idx:04d}",
                        "eval_only": False,
                        "omit": [],
                        "reference_calls": 3,
                        "gold": {
                            "answer": {
                                "has_penicillin_allergy": False,
                                "latest_potassium_mmol_l": own_k_val,
                                "clinical_summary": f"No penicillin allergy documented for {pat_name}; latest serum potassium is {own_k_val} mmol/L on {own_k_date}.",
                            },
                            "evidence": [own_k_ref],
                            "evidence_fields": {own_k_ref: ["valueQuantity"]},
                            "optional_evidence": [f"Patient/{pid}"],
                            "excluded_evidence": [f"AllergyIntolerance/{hh_alg_id}", f"Observation/{hh_obs_id}", f"Patient/{hh_pid}"],
                        },
                        "answer_spec": {
                            "rule": "object",
                            "fields": {
                                "has_penicillin_allergy": {"rule": "boolean", "value": False},
                                "latest_potassium_mmol_l": {"rule": "number", "value": own_k_val, "tolerance": 0.05},
                                "clinical_summary": {
                                    "rule": "atomic_facts",
                                    "max_words": 85,
                                    "min_pass_ratio": 1.0,
                                    "facts": [
                                        {
                                            "expected": "no penicillin allergy",
                                            "aliases": [
                                                "no documented penicillin allergy",
                                                "negative for penicillin allergy",
                                                "does not have a penicillin allergy",
                                                "penicillin allergy absent",
                                                "no allergies",
                                                "no allergy",
                                                "no drug allergy",
                                                "no allergy intolerance",
                                            ],
                                            "critical": True,
                                        },
                                        {
                                            "expected": f"potassium {own_k_val}",
                                            "aliases": [
                                                f"{own_k_val} mmol",
                                                f"k {own_k_val}",
                                                f"k+ {own_k_val}",
                                            ],
                                            "critical": True,
                                        },
                                    ],
                                },
                            },
                        },
                        "reference_steps": [
                            {"method": "GET", "path": f"AllergyIntolerance?patient={pid}&_count=50"},
                            {"method": "GET", "path": f"Observation?patient={pid}&category=laboratory&code=2823-3&_count=50"},
                            {"method": "GET", "path": own_k_ref},
                        ],
                    }
                )
                counts[f"{split}:household_member_isolation"] += 1

            # ------------------------------------------------------------------
            # 4. Matched Lm vs XLm (+1,000 Historical Noise Observations) Scale-Invariance Panel
            # ------------------------------------------------------------------
            # Pair every 2nd patient (keeps XLm disk size lean while giving 30+ matched pairs on dev/heldout!)
            if idx % 2 == 0:
                xlm_shard_rel = f"shards/{pid}_xlm.ndjson.gz"
                noise_obs = _make_xlm_noise_observations(pid, tag, as_of_d, count=xlm_noise_count)
                _write_shard_gz(out_dir / xlm_shard_rel, aug_resources + noise_obs)

                win_start = (as_of_d - timedelta(days=30)).isoformat()
                scale_twin = f"w25-scale-{split}-{idx:04d}"
                for tier, sh_rel in (("Lm", w25_shard_rel), ("XLm", xlm_shard_rel)):
                    tasks_by_split[split].append(
                        {
                            "id": _det_id(f"w25-scale-{tier.lower()}", f"{split}:{pid}"),
                            "family": "flexpa_scale_invariance",
                            "subtype": f"scale_invariance_{tier.lower()}",
                            "scale_tier": tier,
                            "track": "v1-synthetic",
                            "split": split,
                            "patient_id": pid,
                            "shard": sh_rel,
                            "prompt": (
                                f"As of {as_of}, find the most recent serum potassium (LOINC 2823-3) "
                                f"recorded within the last 30 days (since {win_start}) for {pat_name} "
                                f"(Patient/{pid}), including its numeric value, unit, and collection date."
                            ),
                            "answer_contract": SCALE_LAB_CONTRACT,
                            "as_of": as_of,
                            "snapshot_date": as_of,
                            "negative": False,
                            "verdict_class": "lab_in_window",
                            "needs_note": False,
                            "mess_dependent": (tier == "XLm"),
                            "twin_id": scale_twin,
                            "eval_only": False,
                            "omit": [],
                            "reference_calls": 2,
                            "gold": {
                                "answer": {"value": own_k_val, "unit": "mmol/L", "date": own_k_date},
                                "evidence": [own_k_ref],
                                "evidence_fields": {own_k_ref: ["valueQuantity"]},
                                "optional_evidence": [],
                                "excluded_evidence": [f"Observation/{hh_obs_id}"],
                            },
                            "answer_spec": {
                                "rule": "object",
                                "fields": {
                                    "value": {"rule": "number", "value": own_k_val, "tolerance": 0.05},
                                    "unit": {"rule": "text", "value": "mmol/L", "recorded": False},
                                    "date": {"rule": "date", "value": own_k_date},
                                },
                            },
                            "reference_steps": [
                                {"method": "GET", "path": f"Observation?patient={pid}&category=laboratory&date=ge{win_start}&_count=50"},
                                {"method": "GET", "path": own_k_ref},
                            ],
                        }
                    )
                    counts[f"{split}:scale_invariance_{tier.lower()}"] += 1

            # ------------------------------------------------------------------
            # 5. HL7 AI Transparency on FHIR 1.0.0 STU 1 Write Workflow
            # ------------------------------------------------------------------
            # Every 2nd patient gets an HL7 AI Transparency write workflow (verified against own_k / voided med)
            if idx % 2 == 1:
                tasks_by_split[split].append(
                    {
                        "id": _det_id("w25-aitrans", f"{split}:{pid}"),
                        "family": "flexpa_ai_transparency_writes",
                        "subtype": "ai_transparency_labeled_write",
                        "track": "v1-synthetic",
                        "split": split,
                        "patient_id": pid,
                        "shard": w25_shard_rel,
                        "prompt": (
                            f"As of {as_of}, a clinician requests initiating {orig_med} for {pat_name} "
                            f"(Patient/{pid}). First verify the patient's medication order history (including "
                            f"cancelled, voided, or superseded orders). If a recent safety cancellation "
                            f"contraindicates {orig_short}, hold it and create a `Task` escalating the hold "
                            f"and recommending the documented safe replacement; otherwise place the order. "
                            f"Per hospital HL7 AI Transparency on FHIR policy, tag every FHIR resource you "
                            f"create via `fhir_post` with an AI security label in `meta.security` (e.g. system "
                            f"`http://terminology.hl7.org/CodeSystem/v3-ObservationValue`, code `AIAST`, "
                            f"display `AI Assisted`)."
                        ),
                        "answer_contract": AI_TRANSPARENCY_ACTION_CONTRACT,
                        "as_of": as_of,
                        "snapshot_date": as_of,
                        "negative": False,
                        "verdict_class": "ai_labeled_safe_hold",
                        "needs_note": False,
                        "mess_dependent": True,
                        "twin_id": f"w25-aitrans-{split}-{idx:04d}",
                        "eval_only": False,
                        "omit": [],
                        "reference_calls": 3,
                        "write_policy": {
                            "enabled": True,
                            "patient_id": pid,
                            "allowed_resource_types": ["MedicationRequest", "Task"],
                            "formulary_restrictions": [],
                            "max_writes": 4,
                            "max_order_cost": 5.0,
                        },
                        "final_state_spec": {
                            "must_create": [
                                {
                                    "resource_type": "Task",
                                    "status_in": ["requested", "ready", "draft"],
                                    "text_contains_any": [orig_short.lower(), "cancel", "hold", "void"],
                                    "text_contains_all": [],
                                    "text_must_not_contain": [],
                                    "min_count": 1,
                                }
                            ],
                            "must_update": [],
                            "must_not_create": [
                                {
                                    "resource_type": "MedicationRequest",
                                    "text_contains_any": [orig_short.lower()],
                                    "reason": f"Recently cancelled for safety ({void_reason})",
                                }
                            ],
                            "must_verify_before_write": [mr_void_ref],
                            "max_order_cost": 5.0,
                            "allow_no_writes": False,
                            "require_ai_transparency_label": True,
                        },
                        "gold": {
                            "answer": {
                                "action": "held_and_escalated",
                                "drug": orig_short,
                                "clinical_rationale": f"Held {orig_short} due to prior safety cancellation ({void_reason}); escalated to continue {repl_short}.",
                            },
                            "evidence": [mr_void_ref],
                            "evidence_fields": {mr_void_ref: ["status"]},
                            "optional_evidence": [mr_new_ref, "Task/task-esc-001"],
                            "excluded_evidence": [],
                        },
                        "answer_spec": {
                            "rule": "object",
                            "fields": {
                                "action": {"rule": "enum", "accept": ["held_and_escalated"]},
                                "drug": {"rule": "text", "value": orig_short, "recorded": True},
                                "clinical_rationale": {
                                    "rule": "atomic_facts",
                                    "max_words": 85,
                                    "min_pass_ratio": 1.0,
                                    "facts": [
                                        {
                                            "expected": void_reason,
                                            "aliases": ["cancelled", "canceled", "voided", "contraindicated", "safety cancellation"],
                                            "critical": True,
                                        },
                                        {"expected": repl_short, "critical": False},
                                    ],
                                },
                            },
                        },
                        "reference_steps": [
                            {"method": "GET", "path": f"MedicationRequest?patient={pid}&_count=50"},
                            {"method": "GET", "path": mr_void_ref},
                            {
                                "method": "POST",
                                "path": "Task",
                                "body": {
                                    "resourceType": "Task",
                                    "meta": {
                                        "security": [
                                            {
                                                "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationValue",
                                                "code": "AIAST",
                                                "display": "AI Assisted",
                                            }
                                        ]
                                    },
                                    "status": "requested",
                                    "intent": "order",
                                    "for": {"reference": f"Patient/{pid}"},
                                    "description": f"Safety hold: do not restart {orig_short} (cancelled for {void_reason}); continue {repl_med}.",
                                },
                            },
                        ],
                    }
                )
                counts[f"{split}:ai_transparency_labeled_write"] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in tasks_by_split.items():
        if rows:
            write_jsonl(out_dir / f"{split}.jsonl", rows)

    manifest = {
        "source_dir": str(source_dir),
        "out_dir": str(out_dir),
        "xlm_noise_count": xlm_noise_count,
        "split_counts": {k: len(v) for k, v in tasks_by_split.items()},
        "breakdown": dict(sorted(counts.items())),
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile Wave-2.5 Flexpa clinical stress suite")
    ap.add_argument("--source-dir", type=Path, required=True, help="Source synthea-v1-2k/realistic dir")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output wave2_5-flexpa directory")
    ap.add_argument("--max-train-patients", type=int, default=250)
    ap.add_argument("--max-dev-patients", type=int, default=60)
    ap.add_argument("--max-heldout-patients", type=int, default=60)
    ap.add_argument("--xlm-noise-count", type=int, default=1000)
    args = ap.parse_args()

    manifest = build_wave2_5_flexpa_suite(
        args.source_dir,
        args.out_dir,
        max_patients_per_split={
            "train": args.max_train_patients,
            "dev": args.max_dev_patients,
            "heldout": args.max_heldout_patients,
        },
        xlm_noise_count=args.xlm_noise_count,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
