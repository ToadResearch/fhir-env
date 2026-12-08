#!/usr/bin/env python3
"""Per-patient chart summaries from the MIMIC-IV FHIR demo, for note generation.

Streams the demo's NDJSON files (one per MIMIC profile) once and groups
resources by patient and hospital encounter. For each admission it keeps what a
clinician would put in a discharge summary: dates and disposition, coded
diagnoses and procedures, medication orders, labs that were ever flagged
abnormal (first, worst and last value) and positive microbiology. The large
chartevents file is skipped. Standard library only.

    python3 scripts/mimic_charts.py --input .../fhir_resources --output data/mimic-notes/summaries
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

FILES = {
    "patient": ["MimicPatient.ndjson"],
    "encounter": ["MimicEncounter.ndjson"],
    "condition": ["MimicCondition.ndjson"],
    "procedure": ["MimicProcedure.ndjson"],
    "medication": ["MimicMedication.ndjson", "MimicMedicationMix.ndjson"],
    "request": ["MimicMedicationRequest.ndjson"],
    "lab": ["MimicObservationLabevents.ndjson"],
    "micro": ["MimicObservationMicroOrg.ndjson"],
}


def stream(directory, names):
    for name in names:
        path = directory / name
        if not path.exists() and (directory / f"{name}.gz").exists():
            path = directory / f"{name}.gz"
        if not path.exists():
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def ref_id(reference):
    return (reference or {}).get("reference", "").split("/")[-1] or None


def display(concept):
    if not isinstance(concept, dict):
        return None
    for coding in concept.get("coding", []):
        if coding.get("display"):
            return coding["display"]
    return concept.get("text") or next(
        (c.get("code") for c in concept.get("coding", []) if c.get("code")), None
    )


def medication_name(resource=None, concept=None):
    """MIMIC keeps the drug name in a Medication identifier (or a request's
    concept coding) with the mimic-medication-name system; NDC codes otherwise."""
    for entry in (resource or {}).get("identifier", []) + (concept or {}).get("coding", []):
        if str(entry.get("system", "")).endswith("medication-name"):
            return entry.get("value") or entry.get("code")
    return display(concept) if concept else display((resource or {}).get("code"))


def quantity(resource):
    if "valueQuantity" in resource:
        value = resource["valueQuantity"]
        return f"{value.get('value')} {value.get('unit', '')}".strip()
    for key in ("valueString", "valueCodeableConcept"):
        if key in resource:
            value = resource[key]
            return display(value) if isinstance(value, dict) else str(value)
    return None


def numeric(resource):
    try:
        return float(resource["valueQuantity"]["value"])
    except (KeyError, TypeError, ValueError):
        return None


def abnormal(resource):
    """Flagged abnormal, or outside its reference range (MIMIC labs carry
    ranges but no interpretation codes)."""
    for interp in resource.get("interpretation", []):
        for coding in interp.get("coding", []):
            if coding.get("code") not in (None, "N"):
                return True
    value = numeric(resource)
    for bounds in resource.get("referenceRange", []):
        low = (bounds.get("low") or {}).get("value")
        high = (bounds.get("high") or {}).get("value")
        if value is not None and (
            (low is not None and value < low) or (high is not None and value > high)
        ):
            return True
    return False


def summarize(directory, admissions_per_patient):
    patients = {p["id"]: p for p in stream(directory, FILES["patient"])}
    encounters = defaultdict(list)
    for e in stream(directory, FILES["encounter"]):
        encounters[ref_id(e.get("subject"))].append(e)
    by_encounter = defaultdict(lambda: defaultdict(list))
    for kind in ("condition", "procedure"):
        for r in stream(directory, FILES[kind]):
            if ref_id(r.get("encounter")):
                by_encounter[ref_id(r["encounter"])][kind].append(r)
    medications = {m["id"]: m for m in stream(directory, FILES["medication"])}
    for r in stream(directory, FILES["request"]):
        if ref_id(r.get("encounter")):
            by_encounter[ref_id(r["encounter"])]["request"].append(r)
    labs = defaultdict(lambda: defaultdict(list))
    for r in stream(directory, FILES["lab"]):
        encounter = ref_id(r.get("encounter"))
        if encounter:
            labs[encounter][display(r.get("code")) or "lab"].append(r)
    unlinked_micro = defaultdict(list)
    for r in stream(directory, FILES["micro"]):
        if ref_id(r.get("encounter")):
            by_encounter[ref_id(r["encounter"])]["micro"].append(r)
        else:
            unlinked_micro[ref_id(r.get("subject"))].append(r)
    # Cultures without an encounter link belong to the stay that contains them.
    for patient_id, cultures in unlinked_micro.items():
        for e in encounters.get(patient_id, []):
            period = e.get("period") or {}
            for r in cultures:
                when = r.get("effectiveDateTime", "")
                if period.get("start", "") <= when <= period.get("end", "~"):
                    by_encounter[e["id"]]["micro"].append(r)

    for patient_id, patient in patients.items():
        stays = sorted(
            encounters.get(patient_id, []),
            key=lambda e: (e.get("period") or {}).get("start", ""),
        )[-admissions_per_patient:]
        admissions = []
        for e in stays:
            eid, linked = e["id"], by_encounter.get(e["id"], {})
            hosp = e.get("hospitalization", {})
            meds = []
            for r in linked.get("request", []):
                if ref_id(r.get("medicationReference")) in medications:
                    med = medication_name(medications[ref_id(r["medicationReference"])])
                else:
                    med = medication_name(concept=r.get("medicationCodeableConcept"))
                dose = (r.get("dosageInstruction") or [{}])[0]
                route = display(dose.get("route"))
                amount = ((dose.get("doseAndRate") or [{}])[0].get("doseQuantity") or {})
                line = " ".join(
                    str(x)
                    for x in (med, amount.get("value"), amount.get("unit"), route)
                    if x not in (None, "")
                )
                if line and line not in meds:
                    meds.append(line)
            lab_lines = []
            for test, series in labs.get(eid, {}).items():
                if not any(abnormal(r) for r in series):
                    continue
                series = sorted(series, key=lambda r: r.get("effectiveDateTime", ""))
                values = [r for r in series if numeric(r) is not None]
                worst = (
                    max(values, key=lambda r: abs(numeric(r))) if values else series[-1]
                )
                lab_lines.append(
                    {
                        "test": test,
                        "first": [series[0].get("effectiveDateTime", "")[:16], quantity(series[0])],
                        "extreme": [worst.get("effectiveDateTime", "")[:16], quantity(worst)],
                        "last": [series[-1].get("effectiveDateTime", "")[:16], quantity(series[-1])],
                        "n": len(series),
                    }
                )
            admissions.append(
                {
                    "encounter_id": eid,
                    "class": (e.get("class") or {}).get("display") or (e.get("class") or {}).get("code"),
                    "start": (e.get("period") or {}).get("start"),
                    "end": (e.get("period") or {}).get("end"),
                    "admit_source": display(hosp.get("admitSource")),
                    "discharge_disposition": display(hosp.get("dischargeDisposition")),
                    "service": display(e.get("serviceType")),
                    "diagnoses": [display(r.get("code")) for r in linked.get("condition", [])][:15],
                    "procedures": [
                        [display(r.get("code")), (r.get("performedDateTime") or "")[:10]]
                        for r in linked.get("procedure", [])
                    ][:12],
                    "medication_orders": meds[:30],
                    "abnormal_labs": sorted(lab_lines, key=lambda x: -x["n"])[:25],
                    "microbiology": [
                        [r.get("effectiveDateTime", "")[:10], quantity(r)]
                        for r in linked.get("micro", [])
                    ][:10],
                }
            )
        yield {
            "patient_id": patient_id,
            "gender": patient.get("gender"),
            "birth_date": patient.get("birthDate"),
            "deceased": patient.get("deceasedDateTime"),
            "marital_status": display(patient.get("maritalStatus")),
            "admissions": admissions,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Directory of Mimic*.ndjson files")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--admissions", type=int, default=3, help="Most recent admissions per patient")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    count = admissions = 0
    for summary in summarize(args.input, args.admissions):
        (args.output / f"{summary['patient_id']}.json").write_text(json.dumps(summary, indent=1))
        count += 1
        admissions += len(summary["admissions"])
    print(json.dumps({"patients": count, "admissions": admissions}))


if __name__ == "__main__":
    main()
