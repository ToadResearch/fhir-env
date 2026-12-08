"""Clinician-style, read-only chart questions over the frozen synthetic corpus.

Suite 0.5.0-clinical adds five patient-level families. Every instance is
compiled deterministically from one patient's existing NDJSON chart: no
resources or clinical facts are generated, so the suite reuses the source
corpus's shards unchanged. Prompts follow the three layers recommended in
docs/research/abridge-prompts/README.md: a short clinician request (one of three
original paraphrases, chosen by a stable hash of the task id), explicit context
(MRN and as-of date) and an explicit answer/evidence contract.

A patient is skipped for a family, and the reason counted, whenever the gold
answer would depend on a tie-break or an interpretation the contract does not
settle. Gold answers are never guessed. Every reference plan is replayed through
FhirStore and the strict scorer before anything is written; the answer is also
recompiled from only the records that plan retrieved. See docs/clinical-suite.md.

The build pipeline takes a Suite, so other suites over the same charts (such as
clinical_hard.HARD) reuse it unchanged; CLINICAL is this module's suite.
"""

import hashlib
import json
import multiprocessing
import os
import re
import shutil
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .dataset import LOINC, MRN_SYSTEM, annotate_dependencies, load_jsonl, stable_id
from .scoring import evaluate_training
from .store import FhirStore
from .validation import patient_ref, ref, references

SUITE_VERSION = "0.5.0-clinical"
SPLITS = ("train", "dev")
FAMILIES = (
    "outstanding_orders",
    "results_since_emergency_visit",
    "prescription_fill_status",
    "corrected_results_review",
    "hemoglobin_change",
)
HEMOGLOBIN = "718-7"
RESULT_STATUSES = ("final", "corrected")
# Laboratory codes present in the v0.4.0 charts. A corrected Observation outside
# this set would not be a "lab result" in the clinician's sense.
LAB_CODES = frozenset(
    {
        "718-7",
        "4548-4",
        "2160-0",
        "3016-3",
        "35200-5",
        "35217-9",
        "selected-lipids",
        "blood-count-subset",
    }
)
# Resource types whose dates must not postdate the as-of date.
CHART_TYPES = frozenset(
    {
        "ServiceRequest",
        "DiagnosticReport",
        "Encounter",
        "Observation",
        "MedicationRequest",
        "MedicationDispense",
    }
)
DATE_FIELDS = (
    "effectiveDateTime",
    "issued",
    "authoredOn",
    "whenPrepared",
    "whenHandedOver",
)
# Fields a citation must have exposed: what the answer was read from.
EVIDENCE_FIELDS = {
    "Patient": ("identifier",),
    "ServiceRequest": ("authoredOn", "code", "status", "subject"),
    "DiagnosticReport": ("basedOn", "status", "subject"),
    "Encounter": ("class", "period", "subject"),
    "Observation": ("code", "effectiveDateTime", "status", "subject", "valueQuantity"),
    "MedicationRequest": (
        "medicationCodeableConcept",
        "medicationReference",
        "status",
        "subject",
    ),
    "Medication": ("code",),
    "MedicationDispense": ("authorizingPrescription", "status", "subject"),
}

# Digests of the code as imported, so a manifest names the code that actually
# compiled and verified the suite even if a file is edited during a build.
CODE_SHA256 = {
    f"fhir_query_rl/{name}": hashlib.sha256(
        (Path(__file__).parent / name).read_bytes()
    ).hexdigest()
    for name in ("clinical.py", "scoring.py", "store.py")
}
WORDINGS = 3
REQUESTS = {
    "outstanding_orders": (
        "Before I see this patient, which orders are still open, and did any of their reports get cancelled?",
        "I'm about to see this patient. What orders are still outstanding, and was the report on any of them cancelled?",
        "Quick check before the visit: what is still pending on this patient's orders, and did any of those reports come back cancelled?",
    ),
    "results_since_emergency_visit": (
        "What hemoglobin results have come back since this patient's last ED visit?",
        "Pull up every hemoglobin this patient has had since their most recent emergency department visit.",
        "Since this patient was last seen in the ER, what have their hemoglobin levels been?",
    ),
    "prescription_fill_status": (
        "Which of this patient's current prescriptions have actually been dispensed?",
        "Has the pharmacy filled this patient's current prescriptions yet?",
        "For the medications this patient is currently prescribed, which ones has the pharmacy actually dispensed?",
    ),
    "corrected_results_review": (
        "Were any of this patient's lab results corrected after they were first reported?",
        "Has the lab amended any of this patient's results after releasing them? I need the corrected values.",
        "Before I rely on this patient's labs, tell me whether any results were corrected after the fact.",
    ),
    "hemoglobin_change": (
        "Is this patient's hemoglobin going up or down? Give me the last two values.",
        "How has this patient's hemoglobin changed between the two most recent checks?",
        "Compare this patient's two latest hemoglobin results. Is it trending up or down?",
    ),
}

_HEAD = "Answer contract: reply with only a JSON object with exactly two keys, answer and evidence. "
_VALUE = (
    "date (string: effective date, YYYY-MM-DD), value (number: valueQuantity.value "
    "exactly as recorded) and unit (string: valueQuantity.unit)"
)
_TAIL = ", using retrieved Type/id references and nothing else. This is read-only: do not change the chart."
CONTRACTS = {
    "outstanding_orders": _HEAD
    + 'answer is {"open_orders": [...]} with one entry for every ServiceRequest (lab, '
    "imaging or referral order; medication orders are out of scope) whose status is "
    "active. Each entry has exactly these keys: code (string: the order's first "
    "code.coding code), ordered (string: its authoredOn date, YYYY-MM-DD) and "
    "report_status (string: the status of the DiagnosticReport linked to that order "
    'through basedOn, or "none" when no report is linked). Sort entries by ordered, '
    "then code, ascending. evidence lists the resolved Patient and every record used "
    "for the answer (each listed ServiceRequest and each linked DiagnosticReport)"
    + _TAIL,
    "results_since_emergency_visit": _HEAD
    + 'answer is {"visit_date": ..., "results": [...]}. visit_date (string, '
    "YYYY-MM-DD) is the period start date of the most recent emergency department "
    "Encounter (class code EMER) on or before the as-of date. results has one entry "
    "for every Observation coded LOINC 718-7 (hemoglobin) with status final or "
    "corrected whose effective date is on or after visit_date and on or before the "
    "as-of date, oldest first. Each entry has exactly these keys: "
    + _VALUE
    + ". evidence lists the resolved Patient and every record used for the answer "
    "(that Encounter and each listed Observation)" + _TAIL,
    "prescription_fill_status": _HEAD
    + 'answer is {"prescriptions": [...]} with one entry for every MedicationRequest '
    "whose status is active (draft and all other statuses are excluded). Each entry "
    "has exactly these keys: medication (string: the request's "
    "medicationCodeableConcept.text, or the code.text of the Medication it "
    "references) and dispense_status (string: the status of the MedicationDispense "
    'whose authorizingPrescription references that request, or "none" when no '
    "dispense references it). Sort entries by medication, then dispense_status, "
    "ascending. evidence lists the resolved Patient and every record used for the "
    "answer (each listed MedicationRequest, each Medication used for a name and each "
    "linked MedicationDispense)" + _TAIL,
    "corrected_results_review": _HEAD
    + 'answer is {"corrected_results": [...]} with one entry for every Observation '
    "whose status is corrected and whose effective date is on or before the as-of "
    "date. Each entry has exactly these keys: code (string: the Observation's first "
    "code.coding code), "
    + _VALUE
    + ". Sort entries by date, then code, ascending. evidence lists the resolved "
    "Patient and every record used for the answer (each listed Observation)" + _TAIL,
    "hemoglobin_change": _HEAD
    + "Consider only Observations coded LOINC 718-7 (hemoglobin) with status final or "
    "corrected and an effective date on or before the as-of date; ignore every other "
    'status. answer is {"latest": {...}, "previous": {...}, "change": ..., '
    '"direction": ...}. latest is the most recent such result and previous the one '
    "immediately before it, each with exactly these keys: "
    + _VALUE
    + ". change (number) is latest.value minus previous.value, rounded to one "
    'decimal place. direction (string) is "increased" if change is above 0, '
    '"decreased" if it is below 0, otherwise "unchanged". evidence lists the '
    "resolved Patient and every record used for the answer (the two Observations)"
    + _TAIL,
}


class Skip(Exception):
    """The contract cannot make this patient's answer unambiguous; never guessed."""


class SuiteBuildError(ValueError):
    """A compiled task failed reference replay or an output safety check."""


def _day(value):
    return str(value or "")[:10]


def _first_code(concept):
    return ((concept or {}).get("coding") or [{}])[0].get("code")


def _has_code(concept, system, code):
    return any(
        c.get("system") == system and c.get("code") == code
        for c in (concept or {}).get("coding", [])
    )


def _dates(resource):
    for field in DATE_FIELDS:
        if resource.get(field):
            yield _day(resource[field])
    for field in ("start", "end"):
        if (resource.get("period") or {}).get(field):
            yield _day(resource["period"][field])


def _quantity(observation):
    """date/value/unit of a result; a contract entry needs a numeric quantity."""
    quantity = observation.get("valueQuantity") or {}
    value = quantity.get("value")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isinstance(quantity.get("unit"), str)
        or not observation.get("effectiveDateTime")
    ):
        raise Skip("result without a dated numeric value")
    return {
        "date": _day(observation["effectiveDateTime"]),
        "value": value,
        "unit": quantity["unit"],
    }


def _get(path):
    return {"method": "GET", "path": path}


class Chart:
    """One patient's records as of a snapshot date, plus the shard for lookups."""

    def __init__(self, patient, resources, shard, snapshot):
        self.patient = patient
        self.pid = patient["id"]
        self.ref = ref(patient)
        self.shard = shard
        self.snapshot = snapshot
        self.index = {ref(r): r for r in resources}
        self.owned = defaultdict(list)
        for resource in resources:
            if patient_ref(resource) == self.ref:
                self.owned[resource["resourceType"]].append(resource)
        mrns = [
            i.get("value")
            for i in patient.get("identifier", [])
            if i.get("system") == MRN_SYSTEM
        ]
        holders = sum(
            any(
                i.get("system") == MRN_SYSTEM and i.get("value") in mrns
                for i in r.get("identifier", [])
            )
            for r in resources
            if r["resourceType"] == "Patient"
        )
        self.mrn = mrns[0] if len(mrns) == 1 and holders == 1 else None

    def of(self, kind):
        return self.owned.get(kind, [])

    def mrn_step(self):
        return _get(f"Patient?identifier={MRN_SYSTEM}|{self.mrn}")

    def hemoglobin(self):
        """Final/corrected hemoglobin Observations (own code 718-7) as of snapshot."""
        return [
            o
            for o in self.of("Observation")
            if _has_code(o.get("code"), LOINC, HEMOGLOBIN)
            and o.get("status") in RESULT_STATUSES
            and _day(o.get("effectiveDateTime")) <= self.snapshot
        ]

    def component_hemoglobin_since(self, start):
        """Hemoglobin reported only inside another Observation's components."""
        return any(
            any(
                _has_code(c.get("code"), LOINC, HEMOGLOBIN)
                for c in o.get("component", [])
            )
            and start <= _day(o.get("effectiveDateTime")) <= self.snapshot
            for o in self.of("Observation")
        )


def outstanding_orders(chart):
    orders = [r for r in chart.of("ServiceRequest") if r.get("status") == "active"]
    if not orders:
        raise Skip("no open orders")
    linked = defaultdict(list)
    for report in chart.of("DiagnosticReport"):
        for target in references(report.get("basedOn")):
            linked[target].append(report)
    rows, evidence = [], [chart.patient]
    for order in orders:
        reports = linked.get(ref(order), [])
        if len(reports) > 1:
            raise Skip("open order with several linked reports")
        if not order.get("authoredOn") or not _first_code(order.get("code")):
            raise Skip("open order without a code or authored date")
        rows.append(
            {
                "code": _first_code(order["code"]),
                "ordered": _day(order["authoredOn"]),
                "report_status": reports[0]["status"] if reports else "none",
            }
        )
        evidence += [order, *reports]
    keys = [(row["ordered"], row["code"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise Skip("open orders tied on date and code")
    rows.sort(key=lambda row: (row["ordered"], row["code"]))
    order_refs = ",".join(sorted(ref(order) for order in orders))
    return {
        "answer": {"open_orders": rows},
        "evidence": evidence,
        "steps": [
            chart.mrn_step(),
            _get(f"ServiceRequest?patient={chart.pid}&status=active&_count=50"),
            _get(f"DiagnosticReport?based-on={order_refs}&_count=50"),
        ],
        "edges": [
            ("supplied_mrn", "patient"),
            ("patient", "open_orders"),
            ("open_orders", "order_reports"),
        ],
        "relationships": [["patient", "order"], ["order", "report"]],
        "variant": "reports:"
        + "+".join(sorted({row["report_status"] for row in rows})),
    }


def results_since_emergency_visit(chart):
    visits = [
        e
        for e in chart.of("Encounter")
        if (e.get("class") or {}).get("code") == "EMER"
        and (e.get("period") or {}).get("start")
        and _day(e["period"]["start"]) <= chart.snapshot
    ]
    if not visits:
        raise Skip("no emergency visit")
    start = max(_day(e["period"]["start"]) for e in visits)
    latest = [e for e in visits if _day(e["period"]["start"]) == start]
    if len(latest) > 1:
        raise Skip("several emergency visits on the latest visit date")
    visit = latest[0]
    if visit.get("status") != "finished":
        raise Skip("latest emergency visit is not finished")
    results = [
        o for o in chart.hemoglobin() if _day(o.get("effectiveDateTime")) >= start
    ]
    if not results:
        raise Skip("no hemoglobin since the emergency visit")
    if chart.component_hemoglobin_since(start):
        raise Skip("panel-component hemoglobin since the emergency visit")
    rows = sorted((_quantity(o) for o in results), key=lambda row: row["date"])
    if len({row["date"] for row in rows}) != len(rows):
        raise Skip("several hemoglobin results on one date")
    return {
        "answer": {"visit_date": start, "results": rows},
        "evidence": [chart.patient, visit, *results],
        "steps": [
            chart.mrn_step(),
            _get(
                f"Encounter?patient={chart.pid}&date=le{chart.snapshot}&_sort=-date&_count=50"
            ),
            _get(
                f"Observation?patient={chart.pid}&code={LOINC}|{HEMOGLOBIN}"
                f"&status=final,corrected&date=ge{start}&date=le{chart.snapshot}"
                "&_sort=date&_count=50"
            ),
        ],
        "edges": [
            ("supplied_mrn", "patient"),
            ("patient", "emergency_visit"),
            ("patient", "hemoglobin_results"),
            ("emergency_visit", "hemoglobin_results"),
        ],
        "relationships": [["patient", "encounter"], ["patient", "observation"]],
        "variant": ("repeat" if len(visits) > 1 else "single")
        + f"-ed-visit:{len(rows)}-results",
    }


def prescription_fill_status(chart):
    requests = [m for m in chart.of("MedicationRequest") if m.get("status") == "active"]
    if not requests:
        raise Skip("no active prescriptions")
    linked = defaultdict(list)
    for dispense in chart.of("MedicationDispense"):
        for target in references(dispense.get("authorizingPrescription")):
            linked[target].append(dispense)
    rows, evidence = [], [chart.patient]
    for request in requests:
        medication = None
        if "medicationReference" in request:
            medication = chart.index.get(
                request["medicationReference"].get("reference")
            )
            name = ((medication or {}).get("code") or {}).get("text")
        else:
            name = (request.get("medicationCodeableConcept") or {}).get("text")
        if not name:
            raise Skip("prescription without a medication name")
        dispenses = linked.get(ref(request), [])
        if len(dispenses) > 1:
            raise Skip("prescription with several linked dispenses")
        rows.append(
            {
                "medication": name,
                "dispense_status": dispenses[0]["status"] if dispenses else "none",
            }
        )
        evidence += [request, *([medication] if medication else []), *dispenses]
    rows.sort(key=lambda row: (row["medication"], row["dispense_status"]))
    return {
        "answer": {"prescriptions": rows},
        "evidence": evidence,
        "steps": [
            chart.mrn_step(),
            _get(
                f"MedicationRequest?patient={chart.pid}&status=active"
                "&_include=MedicationRequest:medication&_count=50"
            ),
            _get(f"MedicationDispense?patient={chart.pid}&_count=50"),
        ],
        "edges": [
            ("supplied_mrn", "patient"),
            ("patient", "active_prescriptions"),
            ("patient", "dispenses"),
            ("active_prescriptions", "medications"),
            ("active_prescriptions", "dispenses"),
        ],
        "relationships": [
            ["patient", "prescription"],
            ["prescription", "medication"],
            ["prescription", "dispense"],
        ],
        "variant": "dispenses:"
        + "+".join(sorted({row["dispense_status"] for row in rows})),
    }


def corrected_results_review(chart):
    corrected = [
        o
        for o in chart.of("Observation")
        if o.get("status") == "corrected"
        and _day(o.get("effectiveDateTime")) <= chart.snapshot
    ]
    if not corrected:
        raise Skip("no corrected results")
    if any(_first_code(o.get("code")) not in LAB_CODES for o in corrected):
        raise Skip("corrected non-laboratory observation")
    if any("valueQuantity" not in o for o in corrected):
        # Panels carry values in components or member Observations; whether the
        # grouping record itself is cited would be an unstated convention.
        raise Skip("corrected panel without its own value")
    rows = [{"code": _first_code(o["code"]), **_quantity(o)} for o in corrected]
    keys = [(row["date"], row["code"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise Skip("corrected results tied on date and code")
    rows.sort(key=lambda row: (row["date"], row["code"]))
    return {
        "answer": {"corrected_results": rows},
        "evidence": [chart.patient, *corrected],
        "steps": [
            chart.mrn_step(),
            _get(
                f"Observation?patient={chart.pid}&status=corrected"
                f"&date=le{chart.snapshot}&_sort=date&_count=50"
            ),
        ],
        "edges": [("supplied_mrn", "patient"), ("patient", "corrected_results")],
        "relationships": [["patient", "observation"]],
        "variant": f"corrected:{len(rows)}",
    }


def hemoglobin_change(chart):
    series = sorted(
        chart.hemoglobin(), key=lambda o: o["effectiveDateTime"], reverse=True
    )
    if len(series) < 2:
        raise Skip("fewer than two hemoglobin results")
    days = [_day(o["effectiveDateTime"]) for o in series[:3]]
    if days[0] == days[1] or (len(days) > 2 and days[1] == days[2]):
        raise Skip("latest hemoglobin results tied on date")
    if chart.component_hemoglobin_since(days[1]):
        raise Skip("panel-component hemoglobin among the latest results")
    latest, previous = _quantity(series[0]), _quantity(series[1])
    if latest["unit"] != previous["unit"]:
        raise Skip("latest hemoglobin results use different units")
    # Adding 0.0 turns a negative zero into 0.0.
    change = round(latest["value"] - previous["value"], 1) + 0.0
    direction = (
        "increased" if change > 0 else "decreased" if change < 0 else "unchanged"
    )
    return {
        "answer": {
            "latest": latest,
            "previous": previous,
            "change": change,
            "direction": direction,
        },
        "evidence": [chart.patient, series[0], series[1]],
        "steps": [
            chart.mrn_step(),
            _get(
                f"Observation?patient={chart.pid}&code={LOINC}|{HEMOGLOBIN}"
                f"&status=final,corrected&date=le{chart.snapshot}&_sort=-date&_count=2"
            ),
        ],
        "edges": [("supplied_mrn", "patient"), ("patient", "hemoglobin_series")],
        "relationships": [["patient", "observation"]],
        "variant": direction,
    }


COMPILERS = {
    "outstanding_orders": outstanding_orders,
    "results_since_emergency_visit": results_since_emergency_visit,
    "prescription_fill_status": prescription_fill_status,
    "corrected_results_review": corrected_results_review,
    "hemoglobin_change": hemoglobin_change,
}


@dataclass(frozen=True, eq=False)
class Suite:
    """One suite's families, prompts and generator code; the pipeline is shared.

    Compilers must be module-level functions so that replay workers, which are
    spawned processes, can unpickle the suite.
    """

    version: str
    families: tuple
    compilers: dict
    requests: dict
    contracts: dict
    evidence_fields: dict
    description: str
    generator_sha256: dict


CLINICAL = Suite(
    version=SUITE_VERSION,
    families=FAMILIES,
    compilers=COMPILERS,
    requests=REQUESTS,
    contracts=CONTRACTS,
    evidence_fields=EVIDENCE_FIELDS,
    description="Clinician-style, read-only chart questions compiled from the "
    "frozen synthetic-hospital charts; shards are symlinked, not copied.",
    generator_sha256={key: CODE_SHA256[key] for key in ["fhir_query_rl/clinical.py"]},
)


def task_id(split, family, patient_id, version=SUITE_VERSION):
    return stable_id(version, split, family, patient_id)


def wording_index(identifier):
    """Stable paraphrase choice (0-2) from the task id, independent of the answer."""
    return int(hashlib.sha256(identifier.encode()).hexdigest(), 16) % WORDINGS


def age_band(patient, snapshot):
    try:
        born = date.fromisoformat(patient["birthDate"][:10])
    except (KeyError, ValueError):
        return "not_annotated"
    years = (date.fromisoformat(snapshot) - born).days / 365.2425
    return "pediatric" if years < 18 else "adult"


def compile_task(chart, family, split, upstream_split, suite=CLINICAL):
    compiled = suite.compilers[family](chart)
    identifier = task_id(split, family, chart.pid, suite.version)
    wording = wording_index(identifier)
    evidence = {ref(r): r for r in compiled["evidence"]}
    task = {
        "id": identifier,
        "family": family,
        "domain": "clinical",
        "role": "clinician",
        "suite_version": suite.version,
        "scenario_variant": compiled["variant"],
        "wording_variant": wording + 1,
        "information_regime": "mrn_and_clinical_context",
        "age_band": age_band(chart.patient, chart.snapshot),
        "crud": "R",
        "patient_id": chart.pid,
        "shard": chart.shard,
        "split": split,
        "upstream_split": upstream_split,
        "snapshot_date": chart.snapshot,
        "prompt": "\n".join(
            [
                suite.requests[family][wording],
                (
                    f"Context: patient MRN {chart.mrn} (identifier system "
                    f"{MRN_SYSTEM}); as-of date {chart.snapshot}, treated as today."
                ),
                suite.contracts[family],
            ]
        ),
        "omit": [],
        "writable_types": [],
        "writable_refs": [],
        "delete_refs": [],
        "requires_read_before_write": False,
        "requires_transaction": False,
        "reference_steps": compiled["steps"],
        "reference_calls": len(compiled["steps"]),
        "dependency_edges": compiled["edges"],
        "resource_relationship_edges": compiled["relationships"],
        "gold": {
            "answer": compiled["answer"],
            "evidence": sorted(evidence),
            "target_evidence": sorted(set(evidence) - {chart.ref}),
            "evidence_fields": {
                key: [f for f in suite.evidence_fields[r["resourceType"]] if f in r]
                for key, r in sorted(evidence.items())
            },
            "creates": [],
            "updates": [],
            "deletes": [],
        },
    }
    if compiled.get("absence_scope"):
        # An empty answer is accepted only after a scorer-recognized empty search.
        task["absence_scope"] = compiled["absence_scope"]
    # Sets retrieval_dependencies, dependency_depth, workflow_depth, depth_basis.
    annotate_dependencies(task)
    task["dependency_edges"] = [list(edge) for edge in task["dependency_edges"]]
    return task


def _patient_context(source_root, split):
    """Each patient's as-of date and upstream split from the frozen task file."""
    snapshots, upstream = defaultdict(set), {}
    for task in load_jsonl(Path(source_root) / split / "tasks.jsonl"):
        value = task.get("snapshot_date")
        # Skips e.g. "unspecified" on identity-only tasks.
        if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            date.fromisoformat(value)  # rejects impossible calendar dates
            snapshots[task["patient_id"]].add(value)
        upstream.setdefault(task["patient_id"], task.get("upstream_split", split))
    return {pid: max(values) for pid, values in snapshots.items()}, upstream


def _shards(source_root, split):
    root = Path(source_root)
    for path in sorted((root / split / "shards").glob("*.ndjson")):
        yield path.relative_to(root).as_posix(), load_jsonl(path)


def build_clinical_tasks(source_root, split, suite=CLINICAL):
    """Compile every eligible (patient, family) instance of one split.

    Returns (tasks, skipped) where skipped counts reasons per family. The as-of
    date reuses the patient's snapshot_date from the frozen tasks (the latest
    chart activity), falling back to their latest record date; a patient with
    any order, report, visit, result or medication record dated after it is
    skipped rather than answered with an inconsistent cutoff.
    """
    snapshots, upstream = _patient_context(source_root, split)
    tasks, skipped = [], {family: Counter() for family in suite.families}
    for shard, resources in _shards(source_root, split):
        groups = defaultdict(list)
        for resource in resources:
            groups[patient_ref(resource)].append(resource)
        # Unowned records (e.g. Medication) and every Patient, for MRN uniqueness.
        shared = groups[None] + [r for r in resources if r["resourceType"] == "Patient"]
        for patient in (r for r in resources if r["resourceType"] == "Patient"):
            owned = [r for r in groups[ref(patient)] if r["resourceType"] != "Patient"]
            latest = max(
                (
                    d
                    for r in owned
                    if r["resourceType"] in CHART_TYPES
                    for d in _dates(r)
                ),
                default="",
            )
            snapshot = snapshots.get(patient["id"], latest)
            chart = Chart(patient, owned + shared, shard, snapshot)
            reason = (
                "patient MRN missing or not unique"
                if chart.mrn is None
                else "no dated chart records"
                if not snapshot
                else "record dated after the as-of date"
                if latest > snapshot
                else None
            )
            for family in suite.families:
                if reason:
                    skipped[family][reason] += 1
                    continue
                try:
                    tasks.append(
                        compile_task(
                            chart,
                            family,
                            split,
                            upstream.get(patient["id"], split),
                            suite,
                        )
                    )
                except Skip as skip:
                    skipped[family][str(skip)] += 1
    ids = [task["id"] for task in tasks]
    if len(set(ids)) != len(ids):
        raise SuiteBuildError("Duplicate clinical task id")
    return tasks, {family: dict(sorted(c.items())) for family, c in skipped.items()}


def replay_reference(task, resources):
    """Run the reference plan in a fresh store; return (store, bodies, metrics)."""
    omitted = set(task["omit"])
    store = FhirStore(
        [r for r in resources if ref(r) not in omitted],
        "Patient/" + task["patient_id"],
        task["writable_types"],
        task["delete_refs"],
        writable_refs=task.get("writable_refs", ()),
    )
    bodies = []
    for i, step in enumerate(task["reference_steps"], 1):
        store.round = i
        result = store.request(
            step["method"], step["path"], step.get("body"), step.get("headers")
        )
        if result["status"] >= 300:
            raise SuiteBuildError(
                f"Reference step failed for {task['id']}: {step['path']} -> {result}"
            )
        bodies.append(result["body"])
    reply = json.dumps(
        {"answer": task["gold"]["answer"], "evidence": task["gold"]["evidence"]}
    )
    return store, bodies, evaluate_training(task, store, reply, answer_mode="strict")


def plan_derived(task, bodies, suite=CLINICAL):
    """Recompile the answer from only the records the reference plan retrieved."""
    found = {}
    for body in bodies:
        if body.get("resourceType") == "Bundle":
            resources = [
                e["resource"] for e in body.get("entry", []) if "resource" in e
            ]
        else:
            resources = [body]
        for resource in resources:
            found[ref(resource)] = resource
    patient = found.get("Patient/" + task["patient_id"])
    if patient is None:
        return None, []
    chart = Chart(patient, list(found.values()), task["shard"], task["snapshot_date"])
    try:
        compiled = suite.compilers[task["family"]](chart)
    except Skip:
        return None, []
    return compiled["answer"], sorted({ref(r) for r in compiled["evidence"]})


def _verify_shard(job):
    """Replay one shard's tasks; a top-level function so worker processes can run it."""
    source_root, shard, tasks, suite = job
    resources = load_jsonl(Path(source_root) / shard)
    results = []
    for task in tasks:
        try:
            _, bodies, metrics = replay_reference(task, resources)
        except SuiteBuildError as error:
            results.append((task["family"], False, False, str(error)))
            continue
        ok = metrics["strict_success"] == 1 and metrics["reward"] == 1
        matches = plan_derived(task, bodies, suite) == (
            task["gold"]["answer"],
            task["gold"]["evidence"],
        )
        problem = (
            ""
            if ok and matches
            else f"{task['id']} {task['family']}: strict_success="
            f"{metrics['strict_success']} plan_derived_match={matches}"
        )
        results.append((task["family"], ok, matches, problem))
    return results


def verify_tasks(source_root, tasks, workers=1, suite=CLINICAL):
    """Replay every task strictly; raise SuiteBuildError listing any failure.

    Each reference plan runs in a fresh FhirStore over its full source shard, the
    gold reply is scored by evaluate_training(answer_mode="strict"), and the
    answer is recompiled from only the records that plan retrieved.
    """
    if not 1 <= workers <= 16:
        raise ValueError("workers must be in 1..16")
    by_shard = defaultdict(list)
    for task in tasks:
        by_shard[task["shard"]].append(task)
    jobs = [
        (str(source_root), shard, by_shard[shard], suite) for shard in sorted(by_shard)
    ]
    if workers > 1 and len(jobs) > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            groups = list(pool.map(_verify_shard, jobs))
    else:
        groups = [_verify_shard(job) for job in jobs]
    families = defaultdict(Counter)
    failures = []
    for family, ok, matches, problem in (row for group in groups for row in group):
        families[family]["tasks"] += 1
        families[family]["strict_success"] += ok
        families[family]["plan_derived_answer"] += matches
        if problem:
            failures.append(problem)
    if failures or not tasks:
        raise SuiteBuildError(
            f"Reference replay failed for {len(failures)} of {len(tasks)} tasks: "
            + "; ".join(failures[:10])
        )
    total = {
        key: sum(counts[key] for counts in families.values())
        for key in ("tasks", "strict_success", "plan_derived_answer")
    }
    return {
        **total,
        "strict_success_rate": total["strict_success"] / total["tasks"],
        "families": {f: dict(c) for f, c in sorted(families.items())},
    }


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_output(source, output):
    """Refuse an existing output or one inside, equal to or containing the source."""
    resolved_source, resolved = Path(source).resolve(), Path(output).resolve()
    if resolved == resolved_source or resolved_source in resolved.parents:
        raise SuiteBuildError("Refusing to write inside the source corpus")
    if resolved in resolved_source.parents:
        raise SuiteBuildError("Output must not contain the source corpus")
    if Path(output).exists() or Path(output).is_symlink():
        raise SuiteBuildError(f"Use a new output path; suites are immutable: {output}")


def _verified_source(source, splits):
    """Source manifest digest, after checking every split file it lists."""
    manifest_bytes = (source / "manifest.json").read_bytes()
    listed = json.loads(manifest_bytes).get("files", {})
    for split in splits:
        paths = [p for p in listed if p.split("/", 1)[0] == split]
        if f"{split}/tasks.jsonl" not in paths:
            raise SuiteBuildError(f"Source manifest does not list {split}/tasks.jsonl")
        on_disk = {
            p.relative_to(source).as_posix()
            for p in (source / split / "shards").glob("*.ndjson")
        }
        if on_disk != {p for p in paths if "/shards/" in p}:
            raise SuiteBuildError(f"Source {split} shards differ from its manifest")
        for path in paths:
            if _sha256((source / path).read_bytes()) != listed[path]:
                raise SuiteBuildError(f"Source checksum mismatch: {path}")
    return _sha256(manifest_bytes)


def build_suite(source, output, splits=SPLITS, workers=1, suite=CLINICAL):
    """Compile, replay and only then publish the suite as a sidecar corpus.

    Each split directory holds tasks.jsonl and a relative ``shards`` symlink to
    the source corpus, so load_environment(data_dir=output) works unchanged.
    Output is written to a sibling temporary directory and renamed into place
    only after every task has passed replay.
    """
    check_output(source, output)
    source, output = Path(source).resolve(), Path(output).resolve()
    if not (source / "manifest.json").is_file():
        raise SuiteBuildError(f"Source corpus manifest not found under {source}")
    if not splits or set(splits) - set(SPLITS):
        raise SuiteBuildError(f"Splits must be drawn from {SPLITS}")
    splits = [split for split in SPLITS if split in splits]  # canonical order
    source_digest = _verified_source(source, splits)
    families = list(suite.families)
    built = {}
    for split in splits:
        tasks, skipped = build_clinical_tasks(source, split, suite)
        missing = [f for f in families if not any(t["family"] == f for t in tasks)]
        if missing:
            raise SuiteBuildError(f"No {split} tasks for families: {missing}")
        built[split] = (tasks, skipped, verify_tasks(source, tasks, workers, suite))
    files = {}
    texts = {}
    for split, (tasks, _, _) in built.items():
        text = "".join(json.dumps(t, sort_keys=True) + "\n" for t in tasks).encode()
        texts[split] = text
        files[f"{split}/tasks.jsonl"] = _sha256(text)
        for shard in sorted({t["shard"] for t in tasks}):
            files[shard] = _sha256((source / shard).read_bytes())
    manifest = {
        "version": suite.version,
        "description": suite.description,
        "source": {"corpus": source.name, "manifest_sha256": source_digest},
        "splits": splits,
        "families": families,
        "task_counts": {
            split: {f: sum(t["family"] == f for t in tasks) for f in families}
            for split, (tasks, _, _) in built.items()
        },
        "tasks": sum(len(tasks) for tasks, _, _ in built.values()),
        "skipped": {split: skipped for split, (_, skipped, _) in built.items()},
        "files": dict(sorted(files.items())),
        "generator_sha256": dict(suite.generator_sha256),
        "replay_code_sha256": {
            key: CODE_SHA256[key]
            for key in ["fhir_query_rl/scoring.py", "fhir_query_rl/store.py"]
        },
        "replay": {split: replay for split, (_, _, replay) in built.items()},
        "limitations": "Reference replay submits the gold answer: it proves each "
        "plan is executable, retrieves every cited record and yields the gold answer "
        "under the strict scorer. It does not validate clinical realism, model "
        "capability or the natural-language equivalence of the paraphrases.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # A sibling of output, so relative shard links are already correct; mkdir
    # (unlike mkdtemp) keeps the usual umask permissions for shared clusters.
    work = output.parent / f".{output.name}.building-{uuid.uuid4().hex[:12]}"
    work.mkdir()
    try:
        for split, text in texts.items():
            (work / split).mkdir()
            (work / split / "tasks.jsonl").write_bytes(text)
            os.symlink(
                os.path.relpath(source / split / "shards", output / split),
                work / split / "shards",
                target_is_directory=True,
            )
        (work / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        work.rename(output)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return manifest
