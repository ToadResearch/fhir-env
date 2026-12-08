"""FHIR agent demo: query a synthetic patient's chart yourself, or watch a model do it.

One static page and a small JSON API on the standard library's http.server.

- Charts come from the local benchmark data (dev split by default). Each browser
  session gets a private, in-memory copy of the patient's shard, built the way a
  task episode builds its FhirStore, so console or agent writes never reach the
  source chart.
- The agent talks to any OpenAI-compatible /chat/completions endpoint with the
  environment's own v0.5 system prompt and fhir_request tool schema. Its loop
  mirrors the evaluation harness (Verifiers' null tool loop): the assistant message
  is appended as returned, each tool call gets a tool message, and the run ends at
  the first reply without tool calls or at the turn limit.
- The page also browses that copy: a patient header and clinical summary (allergies,
  problems, medications, code status, labs with trends and flags, vitals, visits,
  notes), the whole chart, each record in readable form with its references both
  ways, and each run's sources (what it retrieved and cited, and for a suite
  question the compiled task's gold evidence).
- Each run is also described in plain words for the page: what every request asked,
  which records back each part of the answer, whether the citations check out, and
  what the run changed in the chart.

Run from the repository root:

    uv run python demo/app.py --base-url http://127.0.0.1:8000/v1 --model LiquidAI/LFM3-1.7B
"""

import argparse
import asyncio
import base64
import binascii
import functools
import html
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from collections import Counter, OrderedDict, defaultdict
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlsplit
from urllib.request import Request, urlopen

import fhir_query_rl
from fhir_query_rl.clinical import (
    CHART_TYPES,
    CLINICAL,
    HEMOGLOBIN,
    Chart,
    Skip,
    _dates,
    _patient_context,
    compile_task,
)
from fhir_query_rl.clinical_hard import HARD
from fhir_query_rl.dataset import LOINC, MRN_SYSTEM, load_jsonl
from fhir_query_rl.fhir_query_rl import (
    FhirTask,
    FhirTaskConfig,
    FhirTaskset,
    FhirTasksetConfig,
    FhirToolset,
    episode_store,
    load_environment,
    read_shard,
    request_function,
)
from fhir_query_rl.protocol import parse_object
from fhir_query_rl.store import PARAMS, resource_date
from fhir_query_rl.validation import patient_ref, ref, references
from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
PACKAGE = Path(fhir_query_rl.__file__).resolve().parent
PRESETS = ROOT / "configs/eval/models.json"

# Episode limits default to the environment's: model calls (turns) and chart requests.
MAX_TURNS = inspect.signature(load_environment).parameters["max_turns"].default
MAX_TOOL_CALLS = FhirTaskConfig.model_fields["max_calls"].default
UNLIMITED = 10**9  # console requests are not budgeted
PREVIEW_CHARS = 6000
SUITES = (CLINICAL, HARD)
METHODS = ("GET", "POST", "PUT", "DELETE")


class BadRequest(ValueError):
    """The request is malformed; the API answers 400."""


class NotFound(LookupError):
    """The request names something the demo does not have; the API answers 404."""


# --- The environment's contract -------------------------------------------------


@functools.cache
def contract():
    """The v0.5 system prompt and tool schema, built exactly as the environment builds them.

    The system prompt is the taskset's (raw REST tools, v0.5 interface). The tool list is
    what the harness advertises to the model: the toolset's FastMCP listing, rendered as
    OpenAI function tools.
    """
    config = FhirTaskConfig(interface="v0.5", query_mode="rest", tool_profile="raw")
    taskset = FhirTaskset(
        FhirTasksetConfig(id="fhir-query-rl", pilot=True, max_examples=1, task=config)
    )
    system_prompt = next(iter(taskset.load())).data.system_prompt
    (toolset,) = FhirTask.toolsets(config)
    server = FastMCP("fhir-demo-schema")
    toolset.register(server)
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema,
            },
        }
        for tool in asyncio.run(server.list_tools())
    ]
    return {
        "system_prompt": system_prompt,
        "tools": tools,
        "tool_config": toolset.config,
    }


def context_line(patient):
    """The patient context exactly as the clinical suites state it (clinical.compile_task)."""
    if patient["mrn"]:
        return (
            f"Context: patient MRN {patient['mrn']} (identifier system "
            f"{MRN_SYSTEM}); as-of date {patient['as_of']}, treated as today."
        )
    # No unique MRN in this shard (none in the shipped data): name the known Patient instead.
    return (
        f"Context: known patient {patient['ref']}; as-of date {patient['as_of']}, "
        "treated as today."
    )


def suite_contract(family):
    for suite in SUITES:
        if family in suite.contracts:
            return suite.contracts[family]
    raise BadRequest(f"Unknown question family: {family!r}")


def user_prompt(patient, question, family=None):
    """Request, then the context line, then optionally that family's answer contract.

    With a suite's own wording and its contract this is byte-identical to the clinical
    task prompt for the patient; without the contract it is the free-text request the
    rubric set uses.
    """
    parts = [question.strip(), context_line(patient)]
    if family:
        parts.append(suite_contract(family))
    return "\n".join(parts)


def examples():
    return [
        {
            "suite": suite.version,
            "family": family,
            "label": family.replace("_", " "),
            "question": suite.requests[family][0],
        }
        for suite in SUITES
        for family in suite.families
    ]


def question_family(question, family=None):
    """The suite family a question asks: the contract's, else one whose wording it repeats.

    An example fills in its suite's own request, so asking it without the contract is
    still that family's compiled task.
    """
    if family:
        return family
    text = question.strip()
    for suite in SUITES:
        for name in suite.families:
            if text in suite.requests[name]:
                return name
    return None


def compiled_task(index, patient, family):
    """The patient's compiled task for a suite family, as build_clinical_tasks builds it.

    Returns its id, gold evidence and gold answer, or why the suite has no such task.
    Gold comes from the source chart, never from the session's sandbox copy.
    """
    suite = next(s for s in SUITES if family in s.families)
    task = {
        "suite": suite.version,
        "family": family,
        "id": None,
        "gold": None,
        "gold_answer": None,
        "skipped": None,
    }
    resources = read_shard(str(index.data_dir / patient["shard"]))
    record = next(
        r
        for r in resources
        if r["resourceType"] == "Patient" and r["id"] == patient["id"]
    )
    chart = Chart(record, resources, patient["shard"], patient["as_of"])
    latest = max(
        (d for kind in CHART_TYPES for r in chart.of(kind) for d in _dates(r)),
        default="",
    )
    # The suite drops the whole patient for these before any family compiles.
    task["skipped"] = (
        "patient MRN missing or not unique"
        if chart.mrn is None
        else "no dated chart records"
        if not patient["as_of"]
        else "record dated after the as-of date"
        if latest > patient["as_of"]
        else None
    )
    if task["skipped"]:
        return task
    try:
        compiled = compile_task(chart, family, index.split, index.split, suite)
    except Skip as skip:
        return {**task, "skipped": str(skip)}
    gold = compiled["gold"]
    return {
        **task,
        "id": compiled["id"],
        "gold": gold["evidence"],
        "gold_answer": gold["answer"],
    }


# --- Charts ----------------------------------------------------------------------


def owner(resource):
    """The resource's patient reference; None for shared or multi-patient records."""
    try:
        return patient_ref(resource)
    except ValueError:
        return None


def default_data_dir():
    """The full v0.4.0 corpus, else the packaged train/dev copy, else the pilot fixture."""
    for candidate in (
        ROOT / "data/synthetic-hospital-v0.4.0",
        PACKAGE / "training_data",
        PACKAGE / "pilot",
    ):
        if (candidate / "dev/tasks.jsonl").is_file():
            return candidate
    return PACKAGE / "pilot"


def display_name(patient):
    for name in patient.get("name") or []:
        if isinstance(name, dict):
            text = name.get("text") or " ".join(
                [*name.get("given", []), name.get("family", "")]
            )
            if text.strip():
                return text.strip()
    return ref(patient)


def age(birth_date, as_of):
    try:
        born, today = date.fromisoformat(birth_date[:10]), date.fromisoformat(as_of)
    except (TypeError, ValueError):
        return None
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


class ChartIndex:
    """The split's task patients, with the MRN and as-of date their tasks state."""

    def __init__(self, data_dir, split="dev"):
        self.data_dir = Path(data_dir).resolve()
        self.split = split
        path = self.data_dir / split / "tasks.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"No compiled {split!r} split at {path}")
        shards = {}
        for task in load_jsonl(path):
            shards.setdefault(task["patient_id"], task["shard"])
        # The clinical suites' as-of date: the patient's latest task snapshot_date.
        snapshots, _ = _patient_context(self.data_dir, split)
        self.patients = {}
        for shard in sorted(set(shards.values())):
            resources = load_jsonl(self.data_dir / shard)
            owned = {}
            for resource in resources:
                key = owner(resource)
                if key:
                    owned.setdefault(key, []).append(resource)
            for patient in resources:
                if (
                    patient["resourceType"] != "Patient"
                    or shards.get(patient["id"]) != shard
                ):
                    continue
                records = owned.get(ref(patient), [])
                as_of = snapshots.get(patient["id"]) or max(
                    (resource_date(r)[:10] for r in records if resource_date(r)),
                    default=None,
                )
                counts = Counter(r["resourceType"] for r in records)
                self.patients[patient["id"]] = {
                    "id": patient["id"],
                    "ref": ref(patient),
                    "mrn": Chart(patient, resources, shard, as_of).mrn,
                    "name": display_name(patient),
                    "gender": patient.get("gender"),
                    "birth_date": patient.get("birthDate"),
                    "age": age(patient.get("birthDate"), as_of),
                    "as_of": as_of,
                    "shard": shard,
                    "shard_resources": len(resources),
                    "shard_patients": sum(
                        r["resourceType"] == "Patient" for r in resources
                    ),
                    "counts": dict(counts.most_common()),
                    "total": len(records),
                }

    def listing(self):
        return sorted(self.patients.values(), key=lambda p: (p["name"], p["id"]))


class SessionToolset(FhirToolset):
    """The environment's toolset, executing against one live session store.

    Registration, argument validation and error text are FhirToolset's own, through
    FastMCP. Only state handling differs: the evaluation harness restores the episode
    store from its state channel on every call, while the demo keeps it in memory.
    """

    def __init__(self, config, store):
        super().__init__(config)
        self.store = store

    async def execute(self, name, arguments):
        if name != "fhir_request":
            raise ValueError(f"The demo serves only fhir_request, not {name}")
        self.store.active_tool = name
        self.store.agent_tools.append(name)
        return await request_function(self.config.interface)(
            **arguments, _store=self.store
        )


def tool_text(result):
    """The text the harness hands the model for a FastMCP tool result."""
    blocks = result[0] if isinstance(result, tuple) else result
    if isinstance(blocks, dict):
        return json.dumps(blocks, indent=2)
    return "\n".join(getattr(block, "text", str(block)) for block in blocks)


class ChartSession:
    """One browser session's private copy of a patient's shard, shared by console and agent."""

    def __init__(self, index, patient_id):
        self.patient = index.patients[patient_id]
        own = self.patient["ref"]
        shard = read_shard(str(index.data_dir / self.patient["shard"]))
        case = {
            "shard": self.patient["shard"],
            "omit": [],
            "patient_id": patient_id,
            # A sandbox rather than a task: any type may be written for this patient,
            # the patient's own records may be deleted and shared Slots may change status.
            "writable_types": sorted(PARAMS),
            "delete_refs": sorted(
                ref(r)
                for r in shard
                if owner(r) == own and r["resourceType"] != "Patient"
            ),
            "writable_refs": sorted(
                ref(r) for r in shard if r["resourceType"] == "Slot"
            ),
        }
        tool_config = contract()["tool_config"]
        # episode_store deep-copies the cached shard, as every task episode does.
        _, self.store = episode_store(
            case, index.data_dir, UNLIMITED, interface=tool_config.interface
        )
        self.lock = threading.Lock()
        self.tools = FastMCP("fhir-demo")
        SessionToolset(tool_config, self.store).register(self.tools)

    def request(self, method, path, body=None, if_match="", if_none_exist=""):
        """A console request through FhirStore.request; writes stay in this copy."""
        headers = {
            name: value
            for name, value in (
                ("If-Match", if_match),
                ("If-None-Exist", if_none_exist),
            )
            if value
        }
        with self.lock:
            self.store.active_tool = "console"
            self.store.max_calls = UNLIMITED
            started = time.perf_counter()
            result = self.store.request(method, path, body, headers)
            elapsed = time.perf_counter() - started
            return {
                **result,
                "ms": round(elapsed * 1000, 2),
                "changes": len(self.store.audit),
            }

    def snapshot(self):
        """(records by reference, deleted references, change count) as of now.

        FhirStore writes replace records rather than modify them, so the records stay
        consistent after the lock is released.
        """
        with self.lock:
            store = self.store
            return dict(store.resources), set(store.deleted), len(store.audit)

    def call_tool(self, name, arguments, budget, turn):
        """Answer one model tool call as the environment would.

        Returns (tool message content, chart requests made). FhirStore's own budget
        check answers calls past this run's budget with its 429 response.
        """
        with self.lock:
            store = self.store
            before = len(store.events)
            store.max_calls = before + max(budget, 0)
            store.round = turn
            try:
                content = tool_text(asyncio.run(self.tools.call_tool(name, arguments)))
            except Exception as error:  # noqa: BLE001 -- MCP returns the failure as text
                content = str(error)
            finally:
                store.max_calls = UNLIMITED
            return content, len(store.events) - before


# --- Chart browsing --------------------------------------------------------------
# Read-only views of a session's copy for the page: the whole chart, one record with
# what it says, and the references between records. They never count as requests.

REF_PATTERN = re.compile(r"[A-Z][A-Za-z]+/[A-Za-z0-9\-.]{1,64}")
# Reference targets that are not records in the store: absolute URLs and contained.
EXTERNAL = ("http:", "https:", "urn:", "#")
CODING = {"system", "version", "code", "display", "userSelected"}
DOCUMENTS = {
    "DiagnosticReport": "report",
    "DocumentReference": "note",
    "Composition": "composition",
}
ENCOUNTER_CLASSES = {  # v3 ActCode, as Encounter.class uses it
    "AMB": "ambulatory",
    "EMER": "emergency",
    "IMP": "inpatient",
    "ACUTE": "inpatient acute",
    "NONAC": "inpatient non-acute",
    "OBSENC": "observation",
    "PRENC": "pre-admission",
    "SS": "short stay",
    "HH": "home health",
    "VR": "virtual",
    "FLD": "field",
}
LABEL_FIELDS = (
    "title",
    "description",
    "code",
    "type",
    "name",
    "category",
    "serviceType",
    "vaccineCode",
    "activity",
)
FACTS_FIRST = (
    "title",
    "description",
    "code",
    "type",
    "category",
    "class",
    "status",
    "docStatus",
    "intent",
    "clinicalStatus",
    "verificationStatus",
    "date",
    "effectiveDateTime",
    "issued",
    "authoredOn",
    "period",
    "subject",
    "patient",
    "for",
    "encounter",
    "context",
    "author",
)
# Left to the JSON view, or shown on their own (attachments, sections, components).
FACTS_SKIP = {
    "resourceType",
    "id",
    "meta",
    "text",
    "contained",
    "extension",
    "modifierExtension",
    "implicitRules",
    "language",
    "content",
    "presentedForm",
    "section",
    "component",
}
LABEL_CHARS = 160
SNIPPET_CHARS = 240
TEXT_CHARS = 200_000  # decoded characters shown per attachment
# How the page names fields and record types for readers who do not know FHIR. The
# FHIR names stay in the data (and on the page in Advanced mode).
FIELD_LABELS = {
    "status": "Status",
    "clinicalStatus": "Clinical status",
    "verificationStatus": "Verification",
    "lifecycleStatus": "Status",
    "docStatus": "Document status",
    "statusReason": "Status reason",
    "code": "Code",
    "category": "Category",
    "type": "Type",
    "class": "Visit class",
    "intent": "Intent",
    "priority": "Priority",
    "subject": "Patient",
    "patient": "Patient",
    "for": "Patient",
    "beneficiary": "Patient",
    "encounter": "Visit",
    "context.encounter": "Visit",
    "effectiveDateTime": "Date",
    "effectiveInstant": "Date",
    "effectivePeriod": "Period",
    "occurrenceDateTime": "Date",
    "performedDateTime": "Performed",
    "performedPeriod": "Performed",
    "issued": "Issued",
    "authoredOn": "Ordered",
    "date": "Date",
    "dateTime": "Date",
    "period": "Period",
    "start": "Start",
    "end": "End",
    "created": "Created",
    "started": "Started",
    "recorded": "Recorded",
    "recordedDate": "Recorded",
    "onsetDateTime": "Onset",
    "abatementDateTime": "Resolved",
    "sent": "Sent",
    "received": "Received",
    "receivedTime": "Received",
    "identifiedDateTime": "Identified",
    "whenPrepared": "Prepared",
    "whenHandedOver": "Handed over",
    "performer": "Performed by",
    "requester": "Ordered by",
    "author": "Author",
    "recorder": "Recorded by",
    "asserter": "Reported by",
    "resultsInterpreter": "Interpreted by",
    "valueQuantity": "Value",
    "valueCodeableConcept": "Value",
    "valueString": "Value",
    "valueBoolean": "Value",
    "valueInteger": "Value",
    "valueDateTime": "Value",
    "dataAbsentReason": "Missing value",
    "interpretation": "Interpretation",
    "referenceRange": "Reference range",
    "conclusion": "Conclusion",
    "note": "Note",
    "description": "Description",
    "title": "Title",
    "reasonCode": "Reason",
    "reasonReference": "Reason",
    "basedOn": "Based on",
    "partOf": "Part of",
    "result": "Result",
    "hasMember": "Panel member",
    "derivedFrom": "Derived from",
    "specimen": "Specimen",
    "imagingStudy": "Imaging study",
    "medicationCodeableConcept": "Medication",
    "medicationReference": "Medication",
    "dosageInstruction": "Dose",
    "dosage": "Dose",
    "dispenseRequest": "Dispense request",
    "authorizingPrescription": "Prescription",
    "request": "Order",
    "quantity": "Quantity",
    "daysSupply": "Days supply",
    "participant": "Participant",
    "participant.actor": "Participant",
    "participant.member": "Member",
    "serviceType": "Service",
    "appointmentType": "Appointment type",
    "slot": "Slot",
    "schedule": "Schedule",
    "payor": "Payer",
    "subscriberId": "Subscriber ID",
    "identifier": "Identifier",
    "focus": "About",
    "about": "About",
    "owner": "Owner",
    "payload": "Message",
    "recipient": "Recipient",
    "sender": "Sender",
    "location": "Location",
    "location.location": "Location",
    "serviceProvider": "Facility",
    "managingOrganization": "Organization",
    "generalPractitioner": "Primary care",
    "name": "Name",
    "telecom": "Contact",
    "gender": "Sex",
    "birthDate": "Date of birth",
    "address": "Address",
    "active": "Active",
    "criticality": "Criticality",
    "reaction": "Reaction",
    "target": "Target",
    "agent.who": "Recorded by",
    "activity": "Activity",
    "goal": "Goal",
    "addresses": "Addresses",
    "entry.item": "Entry",
    "implicated": "Concerns",
    "detail": "Detail",
    "policyRule": "Policy",
    "scope": "Scope",
}
TYPE_NOUNS = {  # (one, many)
    "Patient": ("patient", "patients"),
    "Observation": ("result", "results"),
    "DiagnosticReport": ("report", "reports"),
    "DocumentReference": ("note", "notes"),
    "Composition": ("document", "documents"),
    "Encounter": ("visit", "visits"),
    "Condition": ("problem", "problems"),
    "AllergyIntolerance": ("allergy", "allergies"),
    "MedicationRequest": ("prescription", "prescriptions"),
    "MedicationStatement": ("medication entry", "medication entries"),
    "MedicationDispense": ("pharmacy dispense", "pharmacy dispenses"),
    "MedicationAdministration": ("dose record", "dose records"),
    "Medication": ("medication", "medications"),
    "ServiceRequest": ("order", "orders"),
    "Procedure": ("procedure", "procedures"),
    "Immunization": ("immunization", "immunizations"),
    "ImagingStudy": ("imaging study", "imaging studies"),
    "Specimen": ("specimen", "specimens"),
    "Appointment": ("appointment", "appointments"),
    "AppointmentResponse": ("appointment reply", "appointment replies"),
    "Slot": ("schedule slot", "schedule slots"),
    "Schedule": ("schedule", "schedules"),
    "Coverage": ("insurance coverage", "insurance coverages"),
    "CoverageEligibilityRequest": ("eligibility check", "eligibility checks"),
    "CoverageEligibilityResponse": ("eligibility result", "eligibility results"),
    "CareTeam": ("care team", "care teams"),
    "CarePlan": ("care plan", "care plans"),
    "Goal": ("goal", "goals"),
    "Consent": ("consent", "consents"),
    "Flag": ("alert", "alerts"),
    "Task": ("task", "tasks"),
    "Communication": ("message", "messages"),
    "CommunicationRequest": ("message request", "message requests"),
    "Practitioner": ("clinician", "clinicians"),
    "PractitionerRole": ("clinician role", "clinician roles"),
    "Organization": ("organization", "organizations"),
    "Location": ("location", "locations"),
    "RelatedPerson": ("contact person", "contact people"),
    "Provenance": ("audit record", "audit records"),
    "EpisodeOfCare": ("episode of care", "episodes of care"),
    "DetectedIssue": ("flagged issue", "flagged issues"),
    "QuestionnaireResponse": ("questionnaire answer", "questionnaire answers"),
}


def field_label(path):
    """A field path (context.encounter) as a reader would name it (Visit)."""
    if not path:
        return ""
    last = path.rsplit(".", 1)[-1]
    if path in FIELD_LABELS or last in FIELD_LABELS:
        return FIELD_LABELS.get(path) or FIELD_LABELS[last]
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", last).lower()
    return words[:1].upper() + words[1:]


def noun(kind, many=False):
    """A resource type as a reader would name it: MedicationRequest -> prescription."""
    if kind in TYPE_NOUNS:
        return TYPE_NOUNS[kind][many]
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", kind or "record").lower()
    return words + ("s" if many else "")


def links(value, path=""):
    """(field path, reference) for each Reference in a resource; list indices dropped."""
    if isinstance(value, dict):
        if isinstance(value.get("reference"), str):
            yield path, value["reference"]
        for key, child in value.items():
            if isinstance(child, (dict, list)):
                yield from links(child, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for child in value:
            yield from links(child, path)


def backlinks(resources):
    """Target reference -> [(source reference, field path)] across the whole store."""
    index = defaultdict(list)
    for key, resource in resources.items():
        for path, target in links(resource):
            index[target].append((key, path))
    return index


def concept_text(value):
    """Text of a CodeableConcept, Coding, HumanName, display-only Reference or string."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "; ".join(dict.fromkeys(filter(None, map(concept_text, value))))
    if not isinstance(value, dict):
        return ""
    if isinstance(value.get("text"), str) and value["text"].strip():
        return value["text"].strip()
    if "family" in value or "given" in value:
        return " ".join([*value.get("given", []), value.get("family", "")]).strip()
    for coding in value.get("coding") or [value]:
        if isinstance(coding, dict) and (coding.get("display") or coding.get("code")):
            return str(coding.get("display") or coding.get("code"))
    return ""


def quantity_text(quantity):
    if not isinstance(quantity, dict) or quantity.get("value") is None:
        return ""
    unit = quantity.get("unit") or quantity.get("code") or quantity.get("currency")
    return f"{quantity.get('comparator', '')}{quantity['value']} {unit or ''}".strip()


def period_text(period):
    start, end = period.get("start"), period.get("end")
    if start and end:
        return f"{start} – {end}"
    return f"from {start}" if start else f"until {end}" if end else ""


def range_text(low, high):
    low, high = quantity_text(low), quantity_text(high)
    if low and high:
        return f"{low} – {high}"
    return f"≥ {low}" if low else f"≤ {high}" if high else ""


def value_text(record):
    """An Observation's (or component's) value[x], missing value or components, as text."""
    for key, value in record.items():
        if not key.startswith("value"):
            continue
        if isinstance(value, dict) and "value" in value:
            return quantity_text(value)
        if isinstance(value, dict) and {"low", "high"} & set(value):
            return range_text(value.get("low"), value.get("high"))
        if isinstance(value, dict) and {"start", "end"} & set(value):
            return period_text(value)
        if isinstance(value, (dict, list)):
            return concept_text(value)
        return json.dumps(value) if isinstance(value, bool) else str(value)
    if record.get("dataAbsentReason"):
        return "no value: " + concept_text(record["dataAbsentReason"])
    parts = [
        f"{concept_text(c.get('code'))} {value_text(c)}".strip()
        for c in record.get("component") or []
        if isinstance(c, dict)
    ]
    return "; ".join(filter(None, parts))


def encounter_class(encounter):
    value = encounter.get("class")
    code = value.get("code") if isinstance(value, dict) else None
    return ENCOUNTER_CLASSES.get(code) or concept_text(value)


def medication_name(resource, resources):
    if resource.get("medicationCodeableConcept"):
        return concept_text(resource["medicationCodeableConcept"])
    target = (resource.get("medicationReference") or {}).get("reference")
    medication = resources.get(target)
    return concept_text(medication.get("code")) if medication else target or ""


def label(resource, resources):
    """One line saying what a record is, for lists, links and graphs."""
    kind, get = resource["resourceType"], resource.get
    text = ""
    if kind == "Observation":
        name, value = concept_text(get("code")), value_text(resource)
        text = f"{name}: {value}" if name and value else name or value
    elif kind == "Encounter":
        parts = [encounter_class(resource), concept_text(get("type"))]
        text = " · ".join(filter(None, [*parts, concept_text(get("reasonCode"))]))
    elif kind.startswith("Medication") and kind != "Medication":
        text = medication_name(resource, resources)
    elif kind == "DocumentReference":
        titles = [
            (c.get("attachment") or {}).get("title") for c in get("content") or []
        ]
        text = get("description") or concept_text(get("type")) or concept_text(titles)
    elif kind == "Communication":
        payload = get("payload") or []
        text = concept_text([p.get("contentString", "") for p in payload])
    elif kind == "Provenance":
        count = len(list(references(get("target"))))
        activity = concept_text(get("activity")) or "provenance"
        text = f"{activity} · {count} target{'' if count == 1 else 's'}"
    elif kind == "PractitionerRole":  # named by whom and where, as it is often cited
        parties = [get("practitioner"), get("organization")]
        text = " · ".join(party(p, resources) for p in parties if p)
    elif kind == "Coverage":
        payors = [party(p, resources) for p in get("payor") or []]
        text = concept_text(get("type")) or concept_text(payors)
    for field in LABEL_FIELDS:
        text = text or concept_text(get(field))
    return " ".join(str(text).split())[:LABEL_CHARS]


def status_text(resource):
    for field in ("status", "clinicalStatus", "lifecycleStatus"):
        text = concept_text(resource.get(field))
        if text:
            return text
    if isinstance(resource.get("active"), bool):
        return "active" if resource["active"] else "inactive"
    return ""


def record_date(resource):
    """The store's date sort key (resource_date), else a display-only fallback."""
    collection = resource.get("collection")
    for value in (
        resource_date(resource),
        resource.get("onsetDateTime"),
        resource.get("recordedDate"),
        collection.get("collectedDateTime") if isinstance(collection, dict) else None,
        resource.get("receivedTime"),
        resource.get("created"),
    ):
        if value:
            return str(value)
    return None


def card(resource, resources):
    return {
        "ref": ref(resource),
        "type": resource["resourceType"],
        "date": record_date(resource),
        "label": label(resource, resources),
        "status": status_text(resource),
    }


def link_row(path, target, resources):
    """One end of a reference: the field it sits in and the record it names, if any."""
    resource = resources.get(target)
    relation = field_label(path) or None
    if resource is None:
        kind = None if target.startswith(EXTERNAL) else target.split("/")[0]
        return {
            "path": path,
            "relation": relation,
            "ref": target,
            "type": kind,
            "exists": False,
        }
    return {
        "path": path,
        "relation": relation,
        **card(resource, resources),
        "exists": True,
    }


def party(value, resources):
    """Who a Reference names: the record's label, else its display text."""
    if not isinstance(value, dict):
        return str(value)
    target = resources.get(value.get("reference"))
    name = label(target, resources) if target else ""
    return name or value.get("display") or value.get("reference") or ""


def narrative(element):
    """An element's XHTML narrative (text.div) as plain text."""
    text = element.get("text")
    div = text.get("div") if isinstance(text, dict) else None
    if not isinstance(div, str):
        return ""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", div)).split())


def attachment_view(attachment):
    """An Attachment's metadata and, for text content, its decoded text."""
    content_type = str(attachment.get("contentType") or "")
    mime = content_type.split(";")[0].strip().lower()
    view = {
        "content_type": content_type,
        "title": attachment.get("title"),
        "language": attachment.get("language"),
        "creation": attachment.get("creation"),
        "url": attachment.get("url"),
        "bytes": attachment.get("size"),
        "text": None,
        "truncated": False,
        "note": None,
    }
    data = attachment.get("data")
    if not isinstance(data, str):
        view["note"] = (
            "Not inline: the attachment points to a URL, which the demo does not fetch."
            if view["url"]
            else "No data."
        )
        return view
    try:
        raw = base64.b64decode(data)
    except (binascii.Error, ValueError):
        view["note"] = "The data is not valid base64."
        return view
    view["bytes"] = len(raw)
    textual = mime.startswith("text/") or mime.endswith(("json", "xml"))
    if mime and not textual:
        view["note"] = f"{mime} data ({len(raw):,} bytes); not shown."
        return view
    charset = re.search(r"charset=\"?([\w.:-]+)", content_type, re.IGNORECASE)
    try:
        text = raw.decode(charset.group(1) if charset else "utf-8")
    except (LookupError, UnicodeDecodeError):
        if not textual:  # untyped, and not UTF-8 text either
            view["note"] = f"Untyped data ({len(raw):,} bytes); not shown."
            return view
        text = raw.decode("utf-8", "replace")
    if mime.endswith("json"):
        try:
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except ValueError:
            pass
    view["text"] = text[:TEXT_CHARS]
    view["truncated"] = len(text) > TEXT_CHARS
    return view


def datatype_text(value):
    """Text for a primitive or a common FHIR datatype; None for other structures."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    if not isinstance(value, dict):
        return None
    keys = set(value) - {"id", "extension"}
    number = value.get("value")
    if isinstance(number, (int, float)) and not isinstance(number, bool):
        return quantity_text(value)  # Quantity, Age, Duration, Money
    if keys and keys <= {"start", "end"}:
        return period_text(value)
    if keys and keys <= {"low", "high", "text", "type", "appliesTo", "age"}:
        return value.get("text") or range_text(value.get("low"), value.get("high"))
    if "coding" in value or keys == {"text"} or keys & {"family", "given"}:
        return concept_text(value)  # CodeableConcept, HumanName
    if "code" in value and keys <= CODING:
        return concept_text(value)  # Coding
    if "reference" in value or ("display" in value and keys <= {"display", "type"}):
        return value.get("display") or value.get("reference")
    if isinstance(number, str):
        return number  # Identifier, ContactPoint
    for key in ("text", "contentString"):  # Annotation, Dosage; Communication payload
        if isinstance(value.get(key), str):
            return value[key]
    return None


def describe(value, resources):
    """A field as {"text"} or {"refs"}; None for structures left to the JSON view."""
    items = value if isinstance(value, list) else [value]
    if not items:
        return None
    if all(isinstance(v, dict) and isinstance(v.get("reference"), str) for v in items):
        return {"refs": [link_row(None, v["reference"], resources) for v in items]}
    texts = [datatype_text(v) for v in items]
    if None in texts:
        return None
    text = "; ".join(t for t in texts if t)
    return {"text": text} if text else None


def facts(resource, resources, skip=()):
    """Top-level fields (and one level of plain nesting) as text or reference lists."""
    rows = []
    keys = [k for k in FACTS_FIRST if k in resource]
    keys += [k for k in resource if k not in FACTS_FIRST]
    for key in keys:
        if key in FACTS_SKIP or key in skip or key.startswith("_"):
            continue
        value = resource[key]
        fact = describe(value, resources)
        if fact:
            rows.append({"field": key, "label": field_label(key), **fact})
        elif isinstance(value, dict):
            # A backbone element such as context or collection: one level down.
            for child, item in value.items():
                fact = describe(item, resources)
                if fact:
                    path = f"{key}.{child}"
                    rows.append({"field": path, "label": field_label(path), **fact})
    return rows


def result_rows(targets, resources, depth=0):
    """A report's result Observations (or a panel's members) as table rows.

    A panel's own members follow it one level down, so its values show too.
    """
    rows = []
    for target in targets:
        observation = resources.get(target)
        row = {"ref": target, "exists": observation is not None, "depth": depth}
        rows.append(row)
        if observation is None:
            continue
        ranges = [
            datatype_text(r)
            for r in observation.get("referenceRange") or []
            if isinstance(r, dict)
        ]
        members = list(references(observation.get("hasMember")))
        row.update(
            name=concept_text(observation.get("code")),
            value=value_text(observation),
            flag=concept_text(observation.get("interpretation")),
            range="; ".join(filter(None, ranges)),
            date=record_date(observation),
            status=status_text(observation),
            members=len(members),
        )
        if depth == 0:
            rows += result_rows(members, resources, depth + 1)
    return rows


def section_rows(sections, resources, depth=0):
    """A Composition's sections, depth first: title, narrative and entries."""
    rows = []
    for section in sections or []:
        if not isinstance(section, dict):
            continue
        entries = references(section.get("entry"))
        rows.append(
            {
                "title": section.get("title") or concept_text(section.get("code")),
                "depth": depth,
                "text": narrative(section),
                "entries": [link_row("entry", t, resources) for t in entries],
            }
        )
        rows += section_rows(section.get("section"), resources, depth + 1)
    return rows


def readable(resource, resources):
    """What a record says: its fields, decoded documents, report results, sections."""
    kind = resource["resourceType"]
    view = {"narrative": narrative(resource)}
    if kind == "DocumentReference":
        view["attachments"] = [
            attachment_view(c.get("attachment") or {})
            for c in resource.get("content") or []
            if isinstance(c, dict)
        ]
    elif kind == "DiagnosticReport":
        view["conclusion"] = concept_text(resource.get("conclusion"))
        view["results"] = result_rows(references(resource.get("result")), resources)
        view["attachments"] = [
            attachment_view(a)
            for a in resource.get("presentedForm") or []
            if isinstance(a, dict)
        ]
    elif kind == "Observation" and resource.get("hasMember"):
        view["results"] = result_rows(references(resource.get("hasMember")), resources)
    elif kind == "Composition":
        view["sections"] = section_rows(resource.get("section"), resources)
    skip = {"conclusion"} if kind == "DiagnosticReport" else ()
    view["facts"] = facts(resource, resources, skip)
    if kind == "Observation" and resource.get("component"):
        components = value_text({"component": resource["component"]})
        view["facts"].append(
            {"field": "component", "label": "Components", "text": components}
        )
    return view


def document_card(resource, resources):
    """A report or note for the chart overview: who wrote it, its visit, a first line."""
    kind, get = resource["resourceType"], resource.get
    row = {**card(resource, resources), "kind": DOCUMENTS[kind]}
    encounters = list(references(get("encounter")))
    if kind == "DocumentReference":
        context = get("context") if isinstance(get("context"), dict) else {}
        encounters = list(references(context.get("encounter")))
        authors = get("author") or []
        views = [
            attachment_view(c.get("attachment") or {}) for c in get("content") or []
        ]
        text = next((v["text"] for v in views if v["text"]), "")
    elif kind == "DiagnosticReport":
        authors = [*(get("performer") or []), *(get("resultsInterpreter") or [])]
        results = result_rows(references(get("result")), resources)[:4]
        text = concept_text(get("conclusion")) or "; ".join(
            f"{r['name']}: {r['value']}" if r["value"] else r["name"]
            for r in results
            if r["exists"]
        )
    else:
        authors = get("author") or []
        sections = section_rows(get("section"), resources)
        text = "; ".join(filter(None, (s["title"] for s in sections)))
    row["authors"] = [party(a, resources) for a in authors]
    encounter = encounters[0] if encounters else None
    row["encounter"] = (
        link_row("encounter", encounter, resources) if encounter else None
    )
    row["snippet"] = " ".join(text.split())[:SNIPPET_CHARS]
    return row


def encounter_card(encounter, resources):
    """A visit for the timeline and the summary: when, what kind, why and where."""
    period = encounter.get("period")
    period = period if isinstance(period, dict) else {}
    kind = encounter.get("class")
    places = [item.get("location") for item in encounter.get("location") or []]
    places.append(encounter.get("serviceProvider"))
    return {
        **card(encounter, resources),
        "start": period.get("start"),
        "end": period.get("end"),
        "class": encounter_class(encounter),
        "class_code": kind.get("code") if isinstance(kind, dict) else None,
        "type_text": concept_text(encounter.get("type")),
        "reason": concept_text(encounter.get("reasonCode")),
        "where": " · ".join(party(p, resources) for p in places if p),
    }


def chart_view(session):
    """A patient's whole chart: records by type, encounters, reports and notes.

    The chart is the patient's own records plus the shared ones they reference (such
    as Practitioner or Medication) and those that reference them (such as Provenance).
    """
    resources, _, changes = session.snapshot()
    own = session.patient["ref"]
    owners = {key: owner(resource) for key, resource in resources.items()}
    incoming = backlinks(resources)
    owned = [key for key, who in owners.items() if who == own]
    scope = dict.fromkeys(owned, "own")
    for key in owned:
        for _, target in links(resources[key]):
            if target in owners and owners[target] is None:
                scope.setdefault(target, "referenced")
    for key in owned:
        for source, _ in incoming.get(key, ()):
            if owners[source] is None:
                scope.setdefault(source, "referencing")

    groups = defaultdict(list)
    for key, where in scope.items():
        resource = resources[key]
        groups[where, resource["resourceType"]].append(card(resource, resources))
    rank = {"own": 0, "referenced": 1, "referencing": 2}
    listing = []
    for (where, kind), records in sorted(
        groups.items(), key=lambda item: (rank[item[0][0]], -len(item[1]), item[0][1])
    ):
        records.sort(key=lambda c: (c["date"] or "", c["ref"]), reverse=True)
        listing.append(
            {"scope": where, "type": kind, "count": len(records), "records": records}
        )

    encounters = []
    for key in owned:
        encounter = resources[key]
        if encounter["resourceType"] != "Encounter":
            continue
        sources = {s for s, _ in incoming.get(key, ()) if owners[s] == own}
        encounters.append(
            {
                **encounter_card(encounter, resources),
                # The patient's records that point to this encounter, by type.
                "linked": dict(
                    Counter(resources[s]["resourceType"] for s in sources).most_common()
                ),
            }
        )
    encounters.sort(key=lambda e: (e["start"] or "", e["ref"]), reverse=True)
    documents = [
        document_card(resources[key], resources)
        for key in owned
        if resources[key]["resourceType"] in DOCUMENTS
    ]
    documents.sort(key=lambda d: (d["date"] or "", d["ref"]), reverse=True)
    return {
        "patient": session.patient["id"],
        "as_of": session.patient["as_of"],
        "total": len(scope),
        "groups": listing,
        "encounters": encounters,
        "documents": documents,
        "changes": changes,
    }


def resource_view(session, key):
    """One record: what it says, what it references and what references it."""
    resources, deleted, changes = session.snapshot()
    if key not in resources:
        if key in deleted:
            raise NotFound(f"{key} was deleted in this sandbox")
        raise NotFound(f"No {key} in this patient's shard")
    resource, who = resources[key], owner(resources[key])
    outgoing = [link_row(path, target, resources) for path, target in links(resource)]
    incoming = [
        link_row(path, source, resources)
        for source, path in backlinks(resources).get(key, ())
    ]
    incoming.sort(key=lambda row: row["date"] or "", reverse=True)
    incoming.sort(key=lambda row: (row["type"], row["path"]))
    own = session.patient["ref"]
    return {
        **card(resource, resources),
        "owner": who,
        "scope": "shared" if who is None else "own" if who == own else "other",
        "resource": resource,
        "readable": readable(resource, resources),
        "outgoing": outgoing,
        "incoming": incoming,
        "changes": changes,
    }


# --- Clinical summary ------------------------------------------------------------
# The patient header and summary panel: what a clinician scans first. Read from the
# session's copy, so they follow console and agent writes, and never counted as
# requests. What the chart does not record is shown as not recorded, never inferred.

VITAL_SIGNS = (  # kind, label, codes: LOINC and this corpus's local codes
    ("bp", "Blood pressure", {"85354-9", "55284-4", "35094-2"}),
    ("pulse", "Pulse", {"8867-4", "measured-pulse"}),
    (
        "temperature",
        "Temperature",
        {"8310-5", "8331-1", "measured-temperature", "temperature"},
    ),
    ("respiration", "Respiratory rate", {"9279-1"}),
    ("spo2", "Oxygen saturation", {"59408-5", "2708-6"}),
    ("weight", "Weight", {"29463-7", "3141-9", "measured-weight"}),
    ("height", "Height", {"8302-2"}),
    ("bmi", "BMI", {"39156-5"}),
)
SYSTOLIC, DIASTOLIC = "8480-6", "8462-4"
BP_PARTS = (("systolic", SYSTOLIC), ("diastolic", DIASTOLIC))
VITAL_KIND = {code: kind for kind, _, members in VITAL_SIGNS for code in members}
VITAL_KIND.update({SYSTOLIC: "bp", DIASTOLIC: "bp"})
# Typical adult ranges by code (vital signs by kind): accepted units, then (low, high)
# or one pair per sex. Used only for a value with neither an interpretation nor a
# reference range of its own, and only in these units; the page says which applied.
TYPICAL_RANGES = {
    "718-7": ({"g/dl"}, {"female": (12.0, 15.5), "male": (13.5, 17.5)}),  # hemoglobin
    "4544-3": ({"%"}, {"female": (36, 46), "male": (41, 53)}),  # hematocrit
    "6690-2": ({"10*3/ul", "10^3/ul", "k/ul"}, (4.5, 11.0)),  # leukocytes
    "777-3": ({"10*3/ul", "10^3/ul", "k/ul"}, (150, 400)),  # platelets
    "2951-2": ({"mmol/l", "meq/l"}, (135, 145)),  # sodium
    "2823-3": ({"mmol/l", "meq/l"}, (3.5, 5.0)),  # potassium
    "2075-0": ({"mmol/l", "meq/l"}, (98, 107)),  # chloride
    "2028-9": ({"mmol/l", "meq/l"}, (22, 29)),  # bicarbonate
    "3094-0": ({"mg/dl"}, (7, 20)),  # urea nitrogen
    "2160-0": ({"mg/dl"}, {"female": (0.59, 1.04), "male": (0.74, 1.35)}),  # creatinine
    "17861-6": ({"mg/dl"}, (8.5, 10.5)),  # calcium
    "19123-9": ({"mg/dl"}, (1.7, 2.2)),  # magnesium
    "4548-4": ({"%"}, (None, 5.6)),  # hemoglobin A1c
    "3016-3": ({"miu/l", "uiu/ml"}, (0.4, 4.0)),  # thyrotropin
    "35200-5": ({"mmol/l"}, (None, 5.17)),  # cholesterol
    "2093-3": ({"mg/dl"}, (None, 199)),  # cholesterol
    "35217-9": ({"mmol/l"}, (None, 1.69)),  # triglyceride
    "2571-8": ({"mg/dl"}, (None, 149)),  # triglyceride
    "pulse": ({"/min", "beats/minute", "beats/min", "{beats}/min"}, (60, 100)),
    "temperature": ({"cel", "c", "degreescelsius"}, (35.5, 37.9)),
    "respiration": ({"/min", "breaths/min", "{breaths}/min"}, (12, 20)),
    "spo2": ({"%"}, (95, None)),
    SYSTOLIC: ({"mmhg"}, (90, 139)),
    DIASTOLIC: ({"mmhg"}, (60, 89)),
}
# v3 ObservationInterpretation codes (N is normal), then words in interpretation text.
INTERPRETATIONS = {"H": "H", "HU": "H", ">": "H", "HH": "HH", "N": None}
INTERPRETATIONS |= {"L": "L", "LU": "L", "<": "L", "LL": "LL", "A": "A", "AA": "A"}
INTERPRETATION_WORDS = (
    ("critical high", "HH"),
    ("critical low", "LL"),
    ("high", "H"),
    ("low", "L"),
    ("abnormal", "A"),
    ("normal", None),
)
LIPIDS = {"35200-5", "35217-9", "2093-3", "2571-8", "24331-1", "57698-3"}
LIPIDS.add("selected-lipids")  # this corpus's local lipid panel
NO_KNOWN_ALLERGY = re.compile(r"\s*(nkda|nka|no known)\b", re.IGNORECASE)
NO_KNOWN_ALLERGY_CODES = {"716186003", "409137002", "428607008", "429625007"}
CODE_STATUS = re.compile(
    r"code status|resuscitat|full code|allow natural death"
    r"|\b(dnr|dni|dnar|polst|molst)\b",
    re.IGNORECASE,
)
CODE_STATUS_CODES = {"304252001", "304253006", "dnr", "polst"}  # SNOMED; Consent
VOID = ("refuted", "entered-in-error")  # verification statuses that withdraw a record
RETIRED = ("entered-in-error", "inactive", "cancelled", "rejected")
UPCOMING = {"proposed", "pending", "booked", "arrived", "checked-in", "waitlist"}
OPEN_TASKS = {"draft", "requested", "received", "accepted", "ready", "in-progress"}
OPEN_TASKS.add("on-hold")
INPATIENT = {"IMP", "ACUTE", "NONAC"}
RECENT_DAYS = 42  # "recent labs", as in the hard suite's six-week window
SUMMARY_ROWS = {"encounters": 5, "documents": 6, "points": 12}
# Example questions in three voices. Each needs a fact the chart must have for the
# question to have an answer there (None: any chart); {their} and {them} follow
# Patient.gender.
SUGGESTIONS = {
    "physician": (
        ("Hgb trend: last two values, up or down?", "hemoglobin_series"),
        ("Any Hgb resulted since the last ED visit?", "emergency_visit"),
        ("Trend of Cr since admission?", "creatinine_inpatient"),
        ("Open orders? Any of their reports cancelled?", "open_orders"),
        (
            "Any labs corrected after release? Need the corrected values.",
            "corrected_results",
        ),
        ("Latest value of each lab over the past 6 weeks?", "recent_labs"),
        (
            "Lipids: latest TC and TG, and is the newest lipid order still pending?",
            "lipids",
        ),
        ("Any imaging? What did the reads say, and is f/u still open?", "imaging"),
    ),
    "nurse": (
        ("When was {their} last potassium and was it repleted?", "potassium"),
        ("When was {their} last hemoglobin, and what was it?", "hemoglobin"),
        (
            "Has the pharmacy filled {their} current prescriptions yet?",
            "active_prescriptions",
        ),
        (
            "Were any doses of {their} current medications refused or missed? "
            "Which drug, when, and why?",
            "doses_recorded",
        ),
        ("What were {their} most recent vital signs?", "vitals"),
        ("Is any of {their} lab work waiting on a redraw?", "open_orders"),
        ("Is an interpreter needed when talking with {them}?", "interpreter"),
    ),
    "clerical": (
        ("Does this patient have a follow-up appointment booked?", None),
        ("Do we have a phone number on file for this patient?", "phone"),
        (
            "What insurance is on file for this patient, and is it still active?",
            "coverage",
        ),
        ("Who is on this patient's care team?", "care_team"),
        ("Is there a consent on file to release this patient's records?", "consent"),
        ("Are there any open tasks or callbacks for this patient?", "open_tasks"),
    ),
}
PRONOUNS = {"female": ("her", "her"), "male": ("his", "him")}  # possessive, object


def codings(concept):
    """The codings of a CodeableConcept, or of a list of them."""
    concepts = concept if isinstance(concept, list) else [concept]
    return [
        coding
        for item in concepts
        if isinstance(item, dict)
        for coding in item.get("coding") or []
        if isinstance(coding, dict) and coding.get("code")
    ]


def code_set(concept):
    return {str(coding["code"]) for coding in codings(concept)}


def primary_code(concept):
    """A concept's LOINC code, else its first code, else its text (lowercase)."""
    found = codings(concept)
    loinc = [c for c in found if c.get("system") == LOINC]
    if loinc or found:
        return str((loinc or found)[0]["code"])
    return concept_text(concept).lower()


def status_code(value):
    """A status as a lowercase code: a code string, or a CodeableConcept's first code."""
    if isinstance(value, str):
        return value.lower()
    found = codings(value)
    return str(found[0]["code"] if found else concept_text(value)).lower()


def day(value):
    return str(value or "")[:10]


def unit_key(text):
    """A unit for comparison: lowercase, without spaces, brackets or degree signs."""
    text = str(text or "").replace("µ", "u").replace("μ", "u")
    return re.sub(r"[\s\[\]°]", "", text).lower()


def range_words(low, high, unit):
    unit = f" {unit}" if unit else ""
    if low is not None and high is not None:
        return f"{low}–{high}{unit}"
    return f"≤ {high}{unit}" if high is not None else f"≥ {low}{unit}"


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def compare(value, low, high):
    """H above high, L below low, else None (no flag without a number)."""
    if not numeric(value):
        return None
    if numeric(high) and value > high:
        return "H"
    return "L" if numeric(low) and value < low else None


def interpretation_flag(element):
    """(stated, flag): whether the record interprets its own value, and how."""
    for concept in element.get("interpretation") or []:
        for coding in codings(concept):
            code = str(coding["code"]).upper()
            if code in INTERPRETATIONS:
                return True, INTERPRETATIONS[code]
        text = concept_text(concept).lower()
        for word, flag in INTERPRETATION_WORDS:
            if word in text:
                return True, flag
    return False, None


def flag_of(element, key, gender):
    """(flag, source, range) for one value: flag is H, L, HH, LL, A or None.

    The record's own interpretation decides first, then its reference range, then a
    typical adult range for the code, applied only in that code's usual units.
    """
    quantity = element.get("valueQuantity")
    quantity = quantity if isinstance(quantity, dict) else {}
    value = quantity.get("value")
    units = {unit_key(quantity.get("code")), unit_key(quantity.get("unit"))} - {""}
    stated, verdict = None, None  # the record's own range, and its flag for value
    for item in element.get("referenceRange") or []:
        if not isinstance(item, dict):
            continue
        low, high = item.get("low") or {}, item.get("high") or {}
        bounds = [b for b in (low, high) if numeric(b.get("value"))]
        same = {unit_key(b.get("code") or b.get("unit")) for b in bounds} - {""}
        if bounds and (not same or same & units):
            stated = datatype_text(item) or ""
            verdict = compare(value, low.get("value"), high.get("value"))
            break
        stated = stated or item.get("text")
    interpreted, flag = interpretation_flag(element)
    if interpreted:
        return flag, "record", stated
    if stated is not None:
        return verdict, "record range", stated
    typical = TYPICAL_RANGES.get(key)
    if not typical or not numeric(value) or not units & typical[0]:
        return None, None, None
    bounds = typical[1]
    if isinstance(bounds, dict):  # per sex; the widest range when the sex is unknown
        bounds = bounds.get(gender) or (
            min(low for low, _ in bounds.values()),
            max(high for _, high in bounds.values()),
        )
    unit = quantity.get("unit") or quantity.get("code")
    return compare(value, *bounds), "typical range", range_words(*bounds, unit)


def observed(observation):
    """When a result was observed: effective[x], else issued; '' if undated."""
    period = observation.get("effectivePeriod")
    for value in (
        observation.get("effectiveDateTime"),
        observation.get("effectiveInstant"),
        period.get("start") if isinstance(period, dict) else None,
        observation.get("issued"),
    ):
        if value:
            return str(value)
    return ""


def observation_kind(observation, key, reported):
    """lab, vital or None (surveys, social history, local workflow codes)."""
    categories = code_set(observation.get("category"))
    if key in VITAL_KIND or "vital-signs" in categories:
        return "vital"
    if categories - {"laboratory"} and "laboratory" not in categories:
        return None
    if (
        "laboratory" in categories
        or observation.get("specimen")
        or ref(observation) in reported
        or any(c.get("system") == LOINC for c in codings(observation.get("code")))
    ):
        return "lab"
    return None


def point(observation, element, key, gender):
    """One value of an Observation, or of one of its components."""
    quantity = element.get("valueQuantity")
    quantity = quantity if isinstance(quantity, dict) else {}
    value = quantity.get("value")
    flag, source, normal = flag_of(element, key, gender)
    return {
        "ref": ref(observation),
        "date": observed(observation),
        "value": value if numeric(value) else None,
        "unit": quantity.get("unit") or quantity.get("code") or "",
        "text": quantity_text(quantity) if numeric(value) else value_text(element),
        "status": status_code(observation.get("status")),
        "flag": flag,
        "flag_source": source,
        "range": normal,
    }


def decimals(number):
    text = repr(number) if isinstance(number, float) else str(number)
    return len(text.split(".")[1]) if "." in text and "e" not in text else 0


def series_row(points):
    """The latest value, the one before it, and the change between them."""
    points = sorted(points, key=lambda p: (p["date"], p["ref"]))
    latest, previous = points[-1], points[-2] if len(points) > 1 else None
    trend = change = None
    if (
        previous
        and latest["value"] is not None
        and previous["value"] is not None
        and unit_key(latest["unit"]) == unit_key(previous["unit"])
    ):
        places = max(decimals(latest["value"]), decimals(previous["value"]))
        change = round(latest["value"] - previous["value"], places) + 0  # no -0.0
        trend = "up" if change > 0 else "down" if change < 0 else "same"
    return {
        "latest": latest,
        "previous": previous,
        "trend": trend,
        "change": change,
        "count": len(points),
        "points": points[::-1][: SUMMARY_ROWS["points"]],  # newest first
    }


def blood_pressure(parts):
    """One reading from its systolic and diastolic points (either may be missing)."""
    pair = [(name, parts.get(code)) for name, code in BP_PARTS]
    present = [p for _, p in pair if p]
    flags = {p["flag"] for p in present if p["flag"]}
    if {"H", "L"} <= flags:
        flags = {"A"}
    systolic = parts.get(SYSTOLIC)
    return {
        **present[0],
        "value": systolic["value"] if systolic else None,  # trends follow systolic
        "text": "/".join(reading(p) for _, p in pair),
        "flag": next((f for f in ("HH", "LL", "A", "H", "L") if f in flags), None),
        "flag_source": next((p["flag_source"] for p in present if p["flag"]), None),
        "range": "; ".join(
            f"{name} {p['range']}" for name, p in pair if p and p["range"]
        )
        or None,
    }


def reading(found):
    if not found:
        return "?"
    return str(found["value"]) if found["value"] is not None else found["text"] or "?"


def vital_rank(row):
    order = [kind for kind, _, _ in VITAL_SIGNS]
    return order.index(row["kind"]) if row["kind"] in order else len(order)


def observation_summary(observations, gender, reported):
    """Labs (latest per test, trend, flag) and vital signs (latest per kind)."""
    series = defaultdict(list)  # (kind, key) -> points
    names = {}
    pressures = defaultdict(dict)  # observation time -> {systolic, diastolic}
    for observation in observations:
        if status_code(observation.get("status")) in ("cancelled", "entered-in-error"):
            continue
        key = primary_code(observation.get("code"))
        kind = observation_kind(observation, key, reported)
        if kind is None:
            continue
        elements = [(key, observation)]
        for component in observation.get("component") or []:
            if isinstance(component, dict):
                elements.append((primary_code(component.get("code")), component))
        for code, element in elements:
            if not any(k.startswith("value") for k in element):
                continue  # a grouping record or a panel: its members carry the values
            if code in (SYSTOLIC, DIASTOLIC):
                found = point(observation, element, code, gender)
                pressures[observed(observation)][code] = found
                continue
            vital = VITAL_KIND.get(code) or (code if kind == "vital" else None)
            group = ("vital", vital) if vital else ("lab", code)
            series[group].append(point(observation, element, vital or code, gender))
            names.setdefault(group, concept_text(element.get("code")) or code)
    if pressures:
        series["vital", "bp"] = [blood_pressure(parts) for parts in pressures.values()]
    labs = [
        {"code": key, "name": names[kind, key], **series_row(points)}
        for (kind, key), points in series.items()
        if kind == "lab"
    ]
    labs.sort(key=lambda row: row["name"].lower())
    labs.sort(key=lambda row: day(row["latest"]["date"]), reverse=True)
    known = {kind: text for kind, text, _ in VITAL_SIGNS}
    vitals = [
        {"kind": key, "name": known.get(key) or names[kind, key], **series_row(points)}
        for (kind, key), points in series.items()
        if kind == "vital"
    ]
    vitals.sort(key=vital_rank)
    return labs, vitals


def allergy_list(records, resources):
    """Active allergies, and any 'no known allergies' statements, kept apart."""
    allergies, none_known = [], []
    for record in records:
        verification = status_code(record.get("verificationStatus"))
        if verification in VOID:
            continue
        if status_code(record.get("clinicalStatus")) in ("inactive", "resolved"):
            continue
        text = concept_text(record.get("code")) or "Allergy, substance not named"
        reactions = [
            concept_text(manifestation)
            for reaction in record.get("reaction") or []
            if isinstance(reaction, dict)
            for manifestation in reaction.get("manifestation") or []
        ]
        row = {
            **card(record, resources),
            "text": text,
            "criticality": record.get("criticality"),
            "reactions": [r for r in reactions if r],
            "verification": verification or None,
        }
        codes = code_set(record.get("code"))
        if NO_KNOWN_ALLERGY.match(text) or codes & NO_KNOWN_ALLERGY_CODES:
            none_known.append(row)
        else:
            allergies.append(row)
    return {"items": allergies, "none_known": none_known}


def newest_first(records):
    return sorted(records, key=lambda r: record_date(r) or "", reverse=True)


def problem_list(records, resources):
    """Conditions not resolved, inactive, refuted or entered in error; one per name."""
    rows, seen = [], set()
    for record in newest_first(records):
        if status_code(record.get("verificationStatus")) in VOID:
            continue
        clinical = status_code(record.get("clinicalStatus"))
        text = concept_text(record.get("code"))
        if clinical in ("inactive", "resolved") or not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        rows.append(
            {
                **card(record, resources),
                "text": text,
                "clinical_status": clinical or None,
            }
        )
    return rows


def dose_text(record):
    dosage = record.get("dosageInstruction") or record.get("dosage") or []
    texts = [d.get("text") for d in dosage if isinstance(d, dict)]
    return "; ".join(dict.fromkeys(t.strip() for t in texts if isinstance(t, str)))


def medication_list(mine, resources):
    """Active prescriptions, then active medications the patient reports; one per name."""
    rows, seen = [], {}
    for kind, statuses, source in (
        ("MedicationRequest", {"active", "on-hold"}, "prescription"),
        ("MedicationStatement", {"active", "intended", "on-hold"}, "reported"),
    ):
        for record in newest_first(mine[kind]):
            if status_code(record.get("status")) not in statuses:
                continue
            name = medication_name(record, resources) or "Medication not named"
            if name.lower() in seen:
                seen[name.lower()]["refs"].append(ref(record))
                continue
            seen[name.lower()] = {
                **card(record, resources),
                "text": name,
                "dose": dose_text(record),
                "source": source,
                "refs": [ref(record)],
            }
            rows.append(seen[name.lower()])
    return rows


def code_status(mine, resources):
    """The latest record that states a code status, or None. Never inferred."""
    found = []
    for kind in ("Observation", "Flag", "Consent", "Condition"):
        for record in mine[kind]:
            if status_code(record.get("status")) in RETIRED:
                continue
            concepts = [record.get("code"), record.get("scope")]
            concepts += record.get("category") or []
            text = " ".join(concept_text(c) for c in concepts if c)
            if not (CODE_STATUS.search(text) or code_set(concepts) & CODE_STATUS_CODES):
                continue
            value = value_text(record) if kind == "Observation" else ""
            text = value or label(record, resources) or "Recorded"
            found.append({**card(record, resources), "text": text})
    found.sort(key=lambda row: row["date"] or "")
    return found[-1] if found else None


def appointment_card(appointment, resources, own):
    others = [
        p["actor"]
        for p in appointment.get("participant") or []
        if isinstance(p, dict)
        and isinstance(p.get("actor"), dict)
        and p["actor"].get("reference") != own
    ]
    what = appointment.get("description") or concept_text(
        [
            *(appointment.get("serviceType") or []),
            appointment.get("appointmentType"),
            *(appointment.get("reasonCode") or []),
        ]
    )
    return {
        **card(appointment, resources),
        "start": appointment.get("start"),
        "end": appointment.get("end"),
        "what": what,
        "with": [party(actor, resources) for actor in others],
    }


def chart_facts(mine, record, summary, encounters, as_of):
    """What the chart holds, as the example questions need it (see SUGGESTIONS)."""
    labs = {row["code"]: row for row in summary["labs"]}
    hemoglobin = labs.get(HEMOGLOBIN)
    classes = {e["class_code"] for e in encounters}
    try:
        recent = (date.fromisoformat(as_of) - timedelta(days=RECENT_DAYS)).isoformat()
    except ValueError:
        recent = ""
    statuses = {
        kind: {status_code(r.get("status")) for r in mine[kind]}
        for kind in ("Observation", "MedicationRequest", "Task")
    }
    orders = mine["ServiceRequest"]
    return {
        "hemoglobin": hemoglobin is not None,
        "hemoglobin_series": bool(hemoglobin and hemoglobin["count"] > 1),
        "potassium": "2823-3" in labs,
        "creatinine_inpatient": "2160-0" in labs and bool(classes & INPATIENT),
        "emergency_visit": "EMER" in classes,
        "open_orders": bool(summary["orders"]),
        "corrected_results": "corrected" in statuses["Observation"],
        "recent_labs": any(
            day(row["latest"]["date"]) >= recent for row in labs.values()
        ),
        "lipids": bool(LIPIDS & set(labs))
        or any(code_set(o.get("code")) & LIPIDS for o in orders),
        "imaging": bool(mine["ImagingStudy"]),
        "active_prescriptions": "active" in statuses["MedicationRequest"],
        "doses_recorded": bool(mine["MedicationAdministration"]),
        "vitals": bool(summary["vitals"]),
        "interpreter": any(
            "interpreter" in a["text"].lower() for a in summary["alerts"]
        ),
        "phone": any(
            isinstance(t, dict) and t.get("system") == "phone"
            for t in record.get("telecom") or []
        ),
        "coverage": bool(mine["Coverage"]),
        "care_team": bool(mine["CareTeam"]),
        "consent": bool(mine["Consent"]),
        "open_tasks": bool(statuses["Task"] & OPEN_TASKS),
    }


def suggestions(facts, gender):
    """The example questions this chart can answer, worded for the patient's sex."""
    their, them = PRONOUNS.get(gender, ("their", "them"))
    return [
        {"voice": voice, "question": text.format(their=their, them=them)}
        for voice, questions in SUGGESTIONS.items()
        for text, need in questions
        if need is None or facts.get(need)
    ]


def summary_view(session):
    """The patient header and the clinical summary, from the session's copy."""
    resources, _, changes = session.snapshot()
    info = session.patient
    own, as_of = info["ref"], info["as_of"] or ""
    record = resources.get(own) or {}
    gender = record.get("gender") or info["gender"]
    mine = defaultdict(list)
    for resource in resources.values():
        if resource["resourceType"] != "Patient" and owner(resource) == own:
            mine[resource["resourceType"]].append(resource)
    reported = {
        target
        for report in mine["DiagnosticReport"]
        for target in references(report.get("result"))
    }
    labs, vitals = observation_summary(mine["Observation"], gender, reported)
    encounters = [encounter_card(e, resources) for e in mine["Encounter"]]
    encounters.sort(key=lambda e: (e["start"] or "", e["ref"]), reverse=True)
    documents = [document_card(r, resources) for k in DOCUMENTS for r in mine[k]]
    documents.sort(key=lambda d: (d["date"] or "", d["ref"]), reverse=True)
    appointments = [appointment_card(a, resources, own) for a in mine["Appointment"]]
    upcoming = [
        a
        for a in appointments
        if status_code(a["status"]) in UPCOMING and as_of and day(a["start"]) >= as_of
    ]
    upcoming.sort(key=lambda a: a["start"] or "")
    past = [a for a in appointments if a not in upcoming]
    past.sort(key=lambda a: a["start"] or "", reverse=True)
    reports = defaultdict(list)
    for report in mine["DiagnosticReport"]:
        for target in references(report.get("basedOn")):
            reports[target].append({"ref": ref(report), "status": report.get("status")})
    orders = [
        {
            **card(order, resources),
            "text": concept_text(order.get("code")) or label(order, resources),
            "ordered": order.get("authoredOn"),
            "reports": reports.get(ref(order), []),
        }
        for order in mine["ServiceRequest"]
        if status_code(order.get("status")) in ("active", "on-hold")
    ]
    orders.sort(key=lambda o: o["ordered"] or "", reverse=True)
    summary = {
        "patient": info["id"],
        "as_of": info["as_of"],
        "changes": changes,
        "allergies": allergy_list(mine["AllergyIntolerance"], resources),
        "problems": problem_list(mine["Condition"], resources),
        "medications": medication_list(mine, resources),
        "code_status": code_status(mine, resources),
        "alerts": [
            {**card(flag, resources), "text": concept_text(flag.get("code")) or "Alert"}
            for flag in mine["Flag"]
            if status_code(flag.get("status")) == "active"
        ],
        "labs": labs,
        "vitals": vitals,
        "encounters": {
            "total": len(encounters),
            "recent": encounters[: SUMMARY_ROWS["encounters"]],
        },
        "documents": {
            "total": len(documents),
            "recent": documents[: SUMMARY_ROWS["documents"]],
        },
        "appointments": {
            "upcoming": upcoming,
            "past": past[:3],
            "total": len(appointments),
        },
        "orders": orders,
    }
    facts = chart_facts(mine, record, summary, encounters, as_of)
    return {**summary, "suggestions": suggestions(facts, gender)}


# --- Model endpoint --------------------------------------------------------------


class ModelError(RuntimeError):
    """The chat endpoint failed; the message says what it returned."""


class ChatClient:
    """A minimal OpenAI-compatible chat-completions client on urllib."""

    def __init__(
        self, base_url="", api_key="", sampling=None, max_tokens=None, timeout=600.0
    ):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.sampling = dict(sampling or {})
        self.max_tokens = max_tokens
        self.timeout = timeout

    def display_url(self):
        parts = urlsplit(self.base_url)
        if not parts.netloc:
            return self.base_url
        netloc = parts.hostname or ""
        if parts.port:
            netloc += f":{parts.port}"
        return parts._replace(netloc=netloc).geturl()

    def call(self, method, path, body=None, timeout=None):
        if not self.base_url:
            raise ModelError(
                "No model endpoint configured; start the demo with --base-url"
            )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(
            self.base_url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers=headers,
            method=method,
        )
        url = self.display_url() + path
        try:
            with urlopen(request, timeout=timeout or self.timeout) as response:
                payload = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:4000]
            raise ModelError(f"HTTP {error.code} from {url}: {detail}") from None
        except (URLError, OSError) as error:
            reason = getattr(error, "reason", error)
            raise ModelError(f"Cannot reach {url}: {reason}") from None
        try:
            return json.loads(payload)
        except ValueError:
            raise ModelError(f"{url} returned non-JSON: {payload[:300]!r}") from None

    def models(self):
        data = self.call("GET", "/models", timeout=10)
        return [
            item["id"]
            for item in data.get("data") or []
            if isinstance(item, dict) and item.get("id")
        ]

    def complete(self, model, messages, tools):
        # The harness sends model, messages and tools; sampling mirrors an eval preset.
        body = {"model": model, "messages": messages, "tools": tools, **self.sampling}
        if self.max_tokens:
            body.setdefault("max_tokens", self.max_tokens)
        reply = self.call("POST", "/chat/completions", body)
        choices = reply.get("choices") if isinstance(reply, dict) else None
        if not choices or not isinstance(choices[0], dict):
            raise ModelError("Response has no choices: " + json.dumps(reply)[:1000])
        return reply


# --- Agent loop ------------------------------------------------------------------

THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
UNPARSED_TOOL_CALL = re.compile(
    r"<tool_call>|<function=|\"name\"\s*:\s*\"fhir_request\""
)


def drop_none(value):
    """The harness appends message.model_dump(exclude_none=True): no null fields."""
    if isinstance(value, dict):
        return {k: drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [drop_none(v) for v in value]
    return value


def split_reasoning(message):
    """(reasoning, visible text) from reasoning fields or inline <think> tags."""
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    content = content if isinstance(content, str) else ""
    reasoning = [
        message[key]
        for key in ("reasoning_content", "reasoning", "thinking")
        if isinstance(message.get(key), str)
    ]
    inline = THINK.findall(content)
    if inline:
        reasoning += inline
        content = THINK.sub("", content)
    elif "</think>" in content:  # the chat template opened <think> in the prompt
        head, _, content = content.partition("</think>")
        reasoning.append(head.replace("<think>", "", 1))
    elif content.lstrip().startswith("<think>"):  # reasoning cut off before it closed
        reasoning.append(content.lstrip()[len("<think>") :])
        content = ""
    unique = dict.fromkeys(text.strip() for text in reasoning if text.strip())
    return "\n\n".join(unique), content.strip()


def read_answer(text):
    """(object, form): the reply as the benchmark reads it, else the first JSON object in it."""
    for allow_fence, form in ((False, "json"), (True, "fenced json")):
        try:
            return parse_object(text, allow_fence), form
        except (ValueError, TypeError):
            pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(value, dict):
            return value, "embedded json"
    return None, "text"


def final_answer(text, finish_reason):
    parsed, form = read_answer(text)
    warnings = []
    if finish_reason == "length":
        warnings.append("The reply stopped at max_tokens (finish_reason=length).")
    if UNPARSED_TOOL_CALL.search(text):
        warnings.append(
            "The reply contains tool-call text but the server returned no structured "
            "tool_calls. Enable the server's tool parser (vLLM: --enable-auto-tool-choice "
            "--tool-call-parser qwen3_coder for LFM3; llama.cpp: --jinja)."
        )
    if parsed is None:
        warnings.append("The reply is not a JSON object.")
    elif set(parsed) != {"answer", "evidence"}:
        warnings.append("The benchmark expects exactly the keys answer and evidence.")
    elif form == "embedded json":
        warnings.append(
            "Extra text around the JSON object; the benchmark would reject it."
        )
    evidence = parsed.get("evidence") if isinstance(parsed, dict) else None
    return {
        "text": text,
        "format": form,
        "parsed": parsed,
        "answer": parsed.get("answer") if isinstance(parsed, dict) else None,
        "shown": answer_shown(parsed, text),
        "evidence": [e for e in evidence if isinstance(e, str)]
        if isinstance(evidence, list)
        else [],
        "warnings": warnings,
    }


def describe_result(content):
    """Status, a one-line summary and every reference a fhir_request result returned."""
    try:
        result = json.loads(content)
    except ValueError:
        return None, (content.strip().splitlines() or [""])[0][:300], []
    if not isinstance(result, dict) or "status" not in result:
        return None, "", []
    body = result.get("body")
    refs, summary = [], ""
    if isinstance(body, dict):
        kind = body.get("resourceType")
        if kind == "Bundle":
            entries = [e for e in body.get("entry") or [] if isinstance(e, dict)]
            for entry in entries:
                resource = entry.get("resource")
                if entry.get("fullUrl"):
                    refs.append(entry["fullUrl"])
                elif isinstance(resource, dict) and resource.get("id"):
                    refs.append(f"{resource.get('resourceType')}/{resource['id']}")
            summary = f"Bundle {body.get('type', '')}".strip()
            if "total" in body:
                summary += f", total {body['total']}"
            summary += f", {len(entries)} entr{'y' if len(entries) == 1 else 'ies'}"
        elif kind == "OperationOutcome":
            summary = "; ".join(
                str(issue.get("diagnostics", "")) for issue in body.get("issue") or []
            )
        elif kind and body.get("id"):
            refs = [f"{kind}/{body['id']}"]
            summary = refs[0]
            version = (body.get("meta") or {}).get("versionId")
            if version:
                summary += f" (version {version})"
        else:
            summary = kind or ""
    elif body is None:
        summary = "no body"
    return result["status"], summary, refs


def run_sources(session, retrieved, cited, gold=None):
    """Each resource a run retrieved, cited or (for a compiled task) should have cited.

    retrieved maps references to the numbers of the tool calls whose responses held
    them; gold is None when the question is not a compiled task.
    """
    resources, _, _ = session.snapshot()
    cited, golden = set(cited), set(gold or ())
    rows = []
    for key in dict.fromkeys([*retrieved, *cited, *(gold or ())]):
        resource = resources.get(key)
        if resource is None:
            kind = key.split("/")[0] if "/" in key else None
            row = {"ref": key, "type": kind, "date": None, "label": "", "status": ""}
        else:
            row = card(resource, resources)
        rows.append(
            {
                **row,
                "exists": resource is not None,
                "calls": retrieved.get(key, []),
                "cited": key in cited,
                "gold": None if gold is None else key in golden,
            }
        )
    return rows


# --- Runs in plain words ---------------------------------------------------------
# For the page's answer card and steps: what each request asked and what came back,
# which records back each part of the answer, whether the citations check out, and
# what the run changed. None of it reaches the model.

DATE_TEXT = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T[\d:.]+(?:Z|[+-]\d{2}:\d{2})?)?\b")
NUMBER_TEXT = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
REF_TEXT = re.compile(r"\b[A-Z][A-Za-z]+/[A-Za-z0-9\-.]{1,64}")
DIGIT = re.compile(r"\d")
# Answers that say nothing was found (lowercase, without a final period).
EMPTY_ANSWERS = {"", "none", "none found", "not found", "nothing found", "unknown"}
EMPTY_ANSWERS |= {"n/a", "not available", "not documented", "no data", "no records"}
# Fields whose text names a record (a match there counts in full), and fields whose
# strings are plumbing rather than content (never matched).
NAME_FIELDS = {"text", "display", "description", "title", "name", "conclusion"}
NAME_FIELDS |= {"contentString", "detail", "comment", "valueString", "family"}
PLUMBING = {"reference", "system", "url", "div", "id", "versionId", "profile"}
DATE_PREFIXES = {"eq": "on", "ne": "not on", "gt": "after", "ge": "on or after"}
DATE_PREFIXES |= {"lt": "before", "le": "on or before", "sa": "after", "eb": "before"}
FAILURES = {
    403: "not allowed in this chart",
    404: "not found",
    409: "not saved: other records still point to it",
    412: "not saved: the record changed since it was read, or no version was sent",
    429: "not run: the request limit for this question was reached",
}
WRITES = {"POST": "Created", "PUT": "Updated", "DELETE": "Deleted"}
ATTEMPTS = {"POST": "create", "PUT": "update", "DELETE": "delete"}


def clip(text, chars=160):
    text = " ".join(str(text).split())
    return text if len(text) <= chars else text[: chars - 1] + "…"


def date_words(value):
    """2023-06-14 as Jun 14, 2023; anything else unchanged."""
    try:
        when = date.fromisoformat(str(value)[:10])
    except ValueError:
        return str(value)
    return f"{when:%b} {when.day}, {when.year}"


def safe_label(resource, resources):
    """label() for a record the model wrote, which may not be valid FHIR."""
    try:
        return label(resource, resources)
    except (AttributeError, KeyError, TypeError, ValueError):
        return ""


def code_names(resources):
    """Code -> the text (or display) most often naming it in these records."""
    names, stack = defaultdict(Counter), list(resources.values())
    while stack:
        value = stack.pop()
        if isinstance(value, list):
            stack.extend(value)
        elif isinstance(value, dict):
            text = value.get("text") if isinstance(value.get("text"), str) else ""
            for coding in codings(value):
                name = text.strip() or coding.get("display")
                if name:
                    names[str(coding["code"])][clip(name, 80)] += 1
            stack.extend(v for v in value.values() if isinstance(v, (dict, list)))
    return {code: max(sorted(c), key=c.get) for code, c in names.items()}


def code_words(value, names):
    """A token search value (system|code) by name and code: Hemoglobin (718-7)."""
    code = value.rsplit("|", 1)[-1]
    name = names.get(code)
    return f"{name} ({code})" if name and name.lower() != code.lower() else code


def search_words(key, value, patient, names, resources):
    """One search parameter in plain words; '' for what goes without saying."""
    name = key.split(":")[0]
    values = [v for v in value.split(",") if v]
    if name in ("patient", "subject", "beneficiary") and set(values) <= {
        patient["id"],
        patient["ref"],
    }:
        return ""  # every search here is about this patient
    if name.split(".")[0] in ("patient", "subject") and "." in name:
        return ""  # chained to the patient, such as patient.identifier=MRN
    if name.startswith("_"):
        return {
            "_sort": "newest first" if value.startswith("-") else "oldest first",
            "_count": f"at most {value}",
            "_page": f"page {value}",
            "_include": "with the records they link to",
            "_id": "by record id",
        }.get(name, f"{name} {value}")
    if name == "identifier":
        return "by identifier " + " or ".join(v.rsplit("|", 1)[-1] for v in values)
    if "date" in name or name in ("authored", "issued", "period", "sent", "onset"):
        words = []
        for v in values:
            match = re.fullmatch(r"(eq|ne|gt|ge|lt|le|sa|eb)?(\d{4}-\d{2}-\d{2}.*)", v)
            if match:
                words.append(
                    f"{DATE_PREFIXES[match[1] or 'eq']} {date_words(match[2])}"
                )
        return "dated " + " or ".join(words) if words else f"{name} {value}"
    if "status" in name:
        shown = [v.rsplit("|", 1)[-1].replace("-", " ") for v in values]
        return "with status " + " or ".join(shown)
    if values and all(REF_PATTERN.fullmatch(v) for v in values):
        kinds = {v.split("/")[0] for v in values}
        if len(values) == 1:
            record = resources.get(values[0])
            title = safe_label(record, resources) if record else ""
            return (
                f"linked to {noun(kinds.pop())} {f'“{title}”' if title else values[0]}"
            )
        many = noun(kinds.pop(), True) if len(kinds) == 1 else "records"
        return f"linked to {len(values)} {many}"
    shown = " or ".join(code_words(v, names) for v in values)
    if name == "code":
        return f"for {shown}"
    return f"with {name.replace('-', ' ')} {shown}"


def request_words(arguments, patient, names, resources, refused=False):
    """What one fhir_request call asked of the chart, in plain words.

    A write the chart refused reads as an attempt: Tried to delete ...
    """
    if not isinstance(arguments, dict):
        return "Sent a request the tool could not read"
    method = str(arguments.get("method") or "").upper()
    path = str(arguments.get("path") or "").strip().lstrip("/")
    target, _, query = path.partition("?")
    kind = target.split("/")[0]
    body = arguments.get("body")
    if method == "GET" and target == "metadata":
        return "Checked which searches the chart supports"
    tried = "Tried to " if refused else ""
    if method == "POST" and not target:
        entries = body.get("entry") if isinstance(body, dict) else None
        count = len(entries) if isinstance(entries, list) else 0
        changes = f"{count} change{'' if count == 1 else 's'} in one transaction"
        return f"{tried}save {changes}" if refused else f"Saved {changes}"
    if "/" in target and not query:
        record = resources.get(target)
        title = safe_label(record, resources) if record else ""
        named = f"{noun(kind)} “{title}”" if title else f"{noun(kind)} {target}"
        if method == "GET":
            return (
                "Opened the patient's record"
                if target == patient["ref"]
                else f"Opened {named}"
            )
        if refused:
            return f"Tried to {ATTEMPTS.get(method, method.lower() or 'send')} {named}"
        return f"{WRITES.get(method, method.title() or 'Sent')} {named}"
    if method == "POST" and target:
        title = safe_label(body, resources) if isinstance(body, dict) else ""
        article = "an" if noun(kind)[:1] in "aeiou" else "a"
        what = f"{article} {noun(kind)}" + (f" “{title}”" if title else "")
        return f"{tried}create {what}" if refused else f"Created {what}"
    if method == "GET" and target:
        params = parse_qsl(query, keep_blank_values=True)
        mrn = [
            v.rsplit("|", 1)[-1]
            for k, v in params
            if k == "identifier" and v.startswith(MRN_SYSTEM + "|")
        ]
        if kind == "Patient" and mrn:
            return f"Looked up the patient by MRN {mrn[0]}"
        words = [search_words(k, v, patient, names, resources) for k, v in params]
        words = ", ".join(w for w in words if w)
        return f"Searched {noun(kind, True)}" + (f" {words}" if words else "")
    return f"Sent {method} {path or '(root)'}"


def outcome_words(method, status, content):
    """How the chart answered one request, in plain words."""
    if status is None:
        first = (content.strip().splitlines() or [""])[0]
        return "not run: " + clip(first.removeprefix("error: "))
    try:
        body = json.loads(content).get("body")
    except (ValueError, AttributeError):
        body = None
    if status >= 400:
        issues = body.get("issue") if isinstance(body, dict) else None
        detail = "; ".join(
            str(issue.get("diagnostics") or "")
            for issue in issues or []
            if isinstance(issue, dict)
        )
        reason = FAILURES.get(status, "the chart could not run it")
        return (
            f"{reason}: {clip(detail)}" if detail and status in (400, 403) else reason
        )
    if isinstance(body, dict) and body.get("type") == "searchset":
        total = body.get("total", len(body.get("entry") or []))
        return f"found {total}" if total else "found none"
    if isinstance(body, dict) and body.get("type") == "transaction-response":
        return "saved"
    return {"POST": "created", "PUT": "saved", "DELETE": "deleted"}.get(method, "")


def answer_shown(parsed, text):
    """What the answer card shows: the answer, else the reply without its evidence."""
    if isinstance(parsed, dict):
        if "answer" in parsed:
            return parsed["answer"]
        return {key: value for key, value in parsed.items() if key != "evidence"}
    return text


def answer_entries(answer):
    """The parts of an answer that get a line (and sources) each on the page.

    A list's items; an object's fields, with a list field item by item. The page
    walks an answer the same way (answerEntries in index.html).
    """
    if isinstance(answer, list):
        return [((i,), item) for i, item in enumerate(answer)]
    if isinstance(answer, dict):
        rows = []
        for key, value in answer.items():
            if isinstance(value, list):
                rows += [((key, i), item) for i, item in enumerate(value)]
            else:
                rows.append(((key,), value))
        return rows
    return [((), answer)]


def leaves(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item)
    elif value is not None and not isinstance(value, bool):
        yield value


def stated(value):
    """(references, dates, numbers, texts) one part of an answer states."""
    refs, dates, numbers, texts = set(), set(), set(), set()
    for leaf in leaves(value):
        if numeric(leaf):
            numbers.add(float(leaf))
            continue
        text = str(leaf).strip()
        if REF_PATTERN.fullmatch(text):
            refs.add(text)
        elif DATE_TEXT.fullmatch(text):
            dates.add(text[:10])
        elif len(text) > 40 or (" " in text and DIGIT.search(text)):
            # Prose: what it cites, dates and numbers, and names found in it.
            refs |= set(REF_TEXT.findall(text))
            dates |= {found[:10] for found in DATE_TEXT.findall(text)}
            rest = DATE_TEXT.sub(" ", REF_TEXT.sub(" ", text))
            numbers |= {float(n) for n in NUMBER_TEXT.findall(rest)}
            texts.add(text.lower())
        elif text:
            texts.add(text.lower())
    return refs, dates, numbers, texts


def record_terms(resource, resources):
    """(dates, quantity values, text -> weight) a record states, for matching."""
    dates, numbers, texts = set(), set(), {}

    def add(text, weight):
        text = " ".join(text.split()).lower()
        if text and len(text) <= 300:
            texts[text] = max(texts.get(text, 0), weight)

    def walk(value, key):
        if isinstance(value, dict):
            if numeric(value.get("value")):
                numbers.add(float(value["value"]))  # a Quantity's value
            for child, item in value.items():
                if child != "meta":
                    walk(item, child)
        elif isinstance(value, list):
            for item in value:
                walk(item, key)
        elif isinstance(value, str) and key not in PLUMBING:
            if DATE_TEXT.fullmatch(value.strip()):
                dates.add(value.strip()[:10])
            else:  # identifiers (digits, six characters or more) are distinctive too
                named = key in NAME_FIELDS or (len(value) > 5 and DIGIT.search(value))
                add(value, 1 if named else 0.5)

    walk(resource, "")
    add(safe_label(resource, resources), 1)
    return dates, numbers, texts


def match_score(claim, key, terms):
    """How much of one part of an answer a record states."""
    refs, dates, numbers, texts = claim
    have_dates, have_numbers, have_texts = terms
    score = 3.0 if key in refs else 0.0
    score += 2 * len(dates & have_dates)
    score += 2 * sum(any(abs(n - m) < 1e-9 for m in have_numbers) for n in numbers)
    for text in texts:
        weight = have_texts.get(text)
        if weight is None and len(text) > 3:
            weight = max(
                (
                    w
                    for t, w in have_texts.items()
                    if len(t) > 3 and (text in t or t in text)
                ),
                default=0,
            )
        score += weight
    return score


def answer_claims(answer, cited, retrieved, resources):
    """For each part of the answer, the records that state it.

    Cited records are tried first, then the other records the run read; a part
    links to its best matches (a reference, a date or number, a name). Values the
    answer derives, such as a difference or a direction, match nothing.
    """
    pools = (
        [key for key in dict.fromkeys(cited) if key in resources],
        [key for key in retrieved if key in resources and key not in set(cited)],
    )
    terms, claims = {}, []
    for path, value in answer_entries(answer):
        claim, found, from_cited = stated(value), [], None
        for pool, is_cited in zip(pools, (True, False)):
            if not any(claim):
                break
            scores = {}
            for key in pool:
                if key not in terms:
                    terms[key] = record_terms(resources[key], resources)
                scores[key] = match_score(claim, key, terms[key])
            best = max(scores.values(), default=0)
            if best >= 1:
                found = [k for k, s in scores.items() if s >= max(1, best * 0.6)]
                found = sorted(found, key=lambda k: -scores[k])[:4]
                from_cited = is_cited
                break
        if not found:  # a reference the run neither read nor cited
            found = sorted(k for k in claim[0] if k in resources)[:4]
            from_cited = False if found else None
        claims.append({"path": list(path), "sources": found, "cited": from_cited})
    return claims


def is_empty(value):
    """Whether an answer says nothing was found (false and zero are answers)."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().rstrip(".").lower() in EMPTY_ANSWERS
    if isinstance(value, dict):
        return all(is_empty(v) for v in value.values())
    if isinstance(value, list):
        return all(is_empty(v) for v in value)
    return False


def verification(final, retrieved, resources, patient):
    """How far the chart backs the final answer.

    state is verified (every cited record exists and the run read it), partial (some
    cited records cannot be checked), unsupported (no cited record backs the answer),
    not_found (the answer is empty), unreadable (the reply is not a JSON answer) or
    none (the run ended without one). supporting lists the cited records that back
    the answer: the Patient counts only when part of the answer matched it.
    """
    result = {"state": "none", "supporting": [], "unchecked": [], "patient": False}
    if final is None:
        return result
    cited = list(dict.fromkeys(final["evidence"]))
    for key in cited:
        if key not in resources:
            result["unchecked"].append({"ref": key, "reason": "not in this chart"})
        elif key not in retrieved:
            result["unchecked"].append({"ref": key, "reason": "not read in this run"})
    read = [key for key in cited if key in resources and key in retrieved]
    matched = {key for claim in final.get("claims", ()) for key in claim["sources"]}
    result["supporting"] = [key for key in read if key != patient or key in matched]
    result["patient"] = patient in read
    if final["parsed"] is None:
        result["state"] = "unreadable"
    elif is_empty(final["shown"]):
        result["state"] = "not_found"
    elif result["supporting"]:
        result["state"] = "partial" if result["unchecked"] else "verified"
    else:
        result["state"] = "unsupported"
    return result


def field_words(value, resources):
    """A field's value as short text: its readable form, else compact JSON."""
    if value is None:
        return None
    fact = describe(value, resources)
    if fact and "refs" in fact:
        return ", ".join(row.get("label") or row["ref"] for row in fact["refs"])
    if fact:
        return clip(fact["text"])
    return clip(json.dumps(value, ensure_ascii=False))


def change_view(entry, resources):
    """One sandbox write in plain words: what changed, field by field."""
    before, after = entry.get("before"), entry.get("after")
    record = after or before or {}
    kind = record.get("resourceType") or entry["ref"].split("/")[0]
    fields = []
    if before is None and after is not None:  # created: what the new record says
        for fact in facts(after, resources):
            if fact["field"] in ("subject", "patient", "for", "beneficiary"):
                continue
            refs = fact.get("refs") or []
            text = fact.get("text") or ", ".join(
                r.get("label") or r["ref"] for r in refs
            )
            fields.append(
                {
                    "field": fact["field"],
                    "label": fact["label"],
                    "before": None,
                    "after": clip(text),
                }
            )
    elif before is not None and after is not None:
        keys = [key for key in FACTS_FIRST if key in before or key in after]
        keys += [key for key in {**before, **after} if key not in keys]
        for key in keys:
            if key in FACTS_SKIP or before.get(key) == after.get(key):
                continue
            fields.append(
                {
                    "field": key,
                    "label": field_label(key),
                    "before": field_words(before.get(key), resources),
                    "after": field_words(after.get(key), resources),
                }
            )
    return {
        "method": entry["method"],
        "ref": entry["ref"],
        "type": kind,
        "verb": WRITES.get(entry["method"], entry["method"]),
        "noun": noun(kind),
        "label": safe_label(record, resources) if record else "",
        "fields": fields[:10],
        "exists": entry["ref"] in resources,
    }


def tool_calls(message, turn):
    """The message's tool calls, each given an id if the server omitted one."""
    calls = message.get("tool_calls")
    calls = [c for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []
    for i, call in enumerate(calls):
        if not call.get("id"):
            call["id"] = f"call_{turn}_{i}"
    return calls


def answer_call(session, call, names, budget, turn):
    """One tool call's message content, after the harness's own checks and wording.

    Returns (content, arguments, chart requests made).
    """
    function = call.get("function") or {}
    name, arguments = function.get("name") or "", function.get("arguments")
    if not isinstance(arguments, dict):  # some servers send an object, not JSON text
        try:
            arguments = json.loads(arguments or "{}")
        except (json.JSONDecodeError, TypeError) as e:
            message = f"error: invalid JSON in tool arguments ({e}); resend the call with valid JSON"
            return message, function.get("arguments"), 0
    if not isinstance(arguments, dict):
        kind = type(arguments).__name__
        message = f"error: tool arguments must be a JSON object, got {kind}; resend as an object"
        return message, arguments, 0
    if name not in names:
        return f"error: unknown tool {name!r}", arguments, 0
    content, counted = session.call_tool(name, arguments, budget, turn)
    return content, arguments, counted


def add_usage(total, usage):
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = (usage or {}).get(key)
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value


def run_agent(
    session,
    client,
    model,
    prompt,
    *,
    max_turns=MAX_TURNS,
    max_tool_calls=MAX_TOOL_CALLS,
    preview_chars=PREVIEW_CHARS,
    emit=None,
    task=None,
):
    """One episode: system prompt + user prompt, then model and tool turns until an answer.

    emit receives each event as it happens (start, model_call, step); the returned
    trace holds every step, with tool responses truncated to preview_chars, and the
    run's sources. task (compiled_task's result) only marks gold evidence among them;
    the model never sees it. For the page, each tool step also says in plain words
    what it asked and what came back, and the trace says which records back each
    part of the answer (final.claims), whether the citations check out
    (verification), what the run changed and which writes the chart refused.
    """
    emit = emit or (lambda event: None)
    spec = contract()
    names = {tool["function"]["name"] for tool in spec["tools"]}
    messages = [
        {"role": "system", "content": spec["system_prompt"]},
        {"role": "user", "content": prompt},
    ]
    trace = {
        "id": uuid.uuid4().hex[:12],
        "model": model,
        "patient": session.patient["id"],
        "prompt": prompt,
        "limits": {"max_turns": max_turns, "max_tool_calls": max_tool_calls},
        "steps": [],
        "final": None,
        "stop_reason": None,
        "error": None,
        "turns": 0,
        "tool_calls": 0,
        "chart_requests": 0,
        "usage": {},
        "seconds": None,
        "changes": [],
        "task": task,
        "sources": [],
    }
    retrieved = {}  # reference -> numbers of the tool calls that returned it
    emit(
        {
            "event": "start",
            "trace": {
                k: trace[k] for k in ("id", "model", "patient", "prompt", "limits")
            },
        }
    )
    with session.lock:
        audit_start = len(session.store.audit)
    named = code_names(session.snapshot()[0])  # for plain descriptions of requests
    started = time.perf_counter()
    try:
        for turn in range(1, max_turns + 1):
            emit({"event": "model_call", "turn": turn})
            t0 = time.perf_counter()
            reply = client.complete(model, messages, spec["tools"])
            seconds = time.perf_counter() - t0
            choice = reply["choices"][0]
            message = drop_none(choice.get("message") or {})
            message.setdefault("role", "assistant")
            calls = tool_calls(message, turn)
            messages.append(message)
            usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else None
            add_usage(trace["usage"], usage)
            reasoning, text = split_reasoning(message)
            step = {
                "type": "assistant",
                "turn": turn,
                "seconds": round(seconds, 3),
                "finish_reason": choice.get("finish_reason"),
                "usage": usage,
                "reasoning": reasoning,
                "content": text,
                "tool_calls": [
                    {
                        "id": call["id"],
                        "name": (call.get("function") or {}).get("name"),
                        "arguments": (call.get("function") or {}).get("arguments"),
                    }
                    for call in calls
                ],
                "message": message,
            }
            trace["steps"].append(step)
            trace["turns"] = turn
            emit({"event": "step", "step": step})
            if not calls:
                trace["final"] = final_answer(text, choice.get("finish_reason"))
                trace["stop_reason"] = "final_answer"
                break
            for call in calls:
                before = session.snapshot()[0]  # names records a write replaces
                t1 = time.perf_counter()
                name = (call.get("function") or {}).get("name") or ""
                content, arguments, counted = answer_call(
                    session, call, names, max_tool_calls - trace["chart_requests"], turn
                )
                elapsed = time.perf_counter() - t1
                trace["tool_calls"] += 1
                trace["chart_requests"] += counted
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": content}
                )
                status, summary, refs = describe_result(content)
                for key in dict.fromkeys(refs):
                    retrieved.setdefault(key, []).append(trace["tool_calls"])
                method = (
                    str(arguments.get("method") or "").upper()
                    if isinstance(arguments, dict)
                    else ""
                )
                error = status is None or status >= 400
                tool_step = {
                    "type": "tool",
                    "turn": turn,
                    "call": trace["tool_calls"],
                    "id": call["id"],
                    "name": name,
                    "arguments": arguments,
                    "status": status,
                    "summary": summary,
                    "plain": request_words(
                        arguments,
                        session.patient,
                        named,
                        before,
                        refused=error and method in WRITES,
                    ),
                    "outcome": outcome_words(method, status, content),
                    "write": method in WRITES,
                    "refs": refs[:100],
                    "error": error,
                    "counted": bool(counted),
                    "ms": round(elapsed * 1000, 1),
                    "chars": len(content),
                    "truncated": len(content) > preview_chars,
                    "content": content[:preview_chars],
                }
                trace["steps"].append(tool_step)
                emit({"event": "step", "step": tool_step})
        else:
            trace["stop_reason"] = "max_turns"
    except ModelError as error:
        trace["stop_reason"] = "error"
        trace["error"] = str(error)
    finally:
        trace["seconds"] = round(time.perf_counter() - started, 3)
        with session.lock:
            trace["changes"] = [
                change_view(entry, session.store.resources)
                for entry in session.store.audit[audit_start:]
            ]
            trace["sandbox_changes"] = len(session.store.audit)
    final = trace["final"]
    cited = final["evidence"] if final else []
    gold = task["gold"] if task else None
    trace["sources"] = run_sources(session, retrieved, cited, gold)
    resources, _, _ = session.snapshot()
    if final:
        final["claims"] = answer_claims(final["shown"], cited, retrieved, resources)
        final["names"] = {
            leaf: named[leaf]
            for leaf in leaves(final["shown"])
            if isinstance(leaf, str) and leaf in named
        }
    patient = session.patient["ref"]
    trace["verification"] = verification(final, retrieved, resources, patient)
    trace["refused_changes"] = [
        {key: step[key] for key in ("call", "plain", "outcome", "status")}
        for step in trace["steps"]
        if step["type"] == "tool" and step["write"] and step["error"]
    ]
    return trace


# --- Application -----------------------------------------------------------------


class DemoApp:
    def __init__(
        self,
        index,
        client,
        *,
        model="",
        max_turns=MAX_TURNS,
        max_tool_calls=MAX_TOOL_CALLS,
        preview_chars=PREVIEW_CHARS,
        max_sessions=24,
    ):
        self.index = index
        self.client = client
        self.model = model
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.preview_chars = preview_chars
        self.max_sessions = max_sessions
        self.sessions = OrderedDict()
        self._lock = threading.Lock()
        contract()  # fail at startup, not on the first question

    def session(self, session_id, patient_id):
        if not isinstance(session_id, str) or not 0 < len(session_id) <= 100:
            raise BadRequest("session must be a short string")
        if patient_id not in self.index.patients:
            raise NotFound(f"Unknown patient {patient_id!r}")
        key = (session_id, patient_id)
        with self._lock:
            if key in self.sessions:
                self.sessions.move_to_end(key)
                return self.sessions[key]
        created = ChartSession(self.index, patient_id)  # ~0.1 s, outside the lock
        with self._lock:
            session = self.sessions.setdefault(key, created)
            self.sessions.move_to_end(key)
            while len(self.sessions) > self.max_sessions:
                self.sessions.popitem(last=False)
        return session

    def reset(self, payload):
        with self._lock:
            self.sessions.pop((payload.get("session"), payload.get("patient")), None)
        return {"ok": True, "changes": 0}

    def config(self):
        spec = contract()
        return {
            "model": self.model,
            "base_url": self.client.display_url(),
            "api_key": bool(self.client.api_key),
            "sampling": self.client.sampling,
            "max_tokens": self.client.max_tokens,
            "max_turns": self.max_turns,
            "max_tool_calls": self.max_tool_calls,
            "data_dir": str(self.index.data_dir),
            "split": self.index.split,
            "interface": spec["tool_config"].interface,
            "system_prompt": spec["system_prompt"],
            "tools": spec["tools"],
            "mrn_system": MRN_SYSTEM,
            "search_params": {kind: sorted(params) for kind, params in PARAMS.items()},
            "examples": examples(),
            "type_nouns": {kind: pair[0] for kind, pair in TYPE_NOUNS.items()},
        }

    def models(self):
        try:
            return {"models": self.client.models(), "error": None}
        except ModelError as error:
            return {"models": [], "error": str(error)}

    def console(self, payload):
        session = self.session(payload.get("session"), payload.get("patient"))
        method = str(payload.get("method") or "GET").upper()
        if method not in METHODS:
            raise BadRequest("method must be GET, POST, PUT or DELETE")
        path = payload.get("path")
        if not isinstance(path, str):
            raise BadRequest("path must be a string")
        body = payload.get("body") if method in ("POST", "PUT") else None
        return session.request(
            method,
            path,
            body,
            str(payload.get("if_match") or ""),
            str(payload.get("if_none_exist") or ""),
        )

    def chart(self, payload):
        return chart_view(self.session(payload.get("session"), payload.get("patient")))

    def summary(self, payload):
        session = self.session(payload.get("session"), payload.get("patient"))
        return summary_view(session)

    def resource(self, payload):
        session = self.session(payload.get("session"), payload.get("patient"))
        key = payload.get("ref")
        if not isinstance(key, str) or not REF_PATTERN.fullmatch(key):
            raise BadRequest("ref must be a relative Type/id reference")
        return resource_view(session, key)

    def task(self, patient, family):
        """compiled_task, which must never fail the run it only annotates."""
        try:
            return compiled_task(self.index, patient, family)
        except Exception as error:  # noqa: BLE001 -- report, keep the run
            traceback.print_exc()
            reason = f"could not compile: {type(error).__name__}: {error}"
            return {
                **dict.fromkeys(("suite", "id", "gold", "gold_answer")),
                "family": family,
                "skipped": reason,
            }

    def prepare_ask(self, payload):
        """Validate a question; returns run's arguments, ending with its suite family."""
        session = self.session(payload.get("session"), payload.get("patient"))
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            raise BadRequest("question must be a non-empty string")
        if len(question) > 8000:
            raise BadRequest("question is longer than 8000 characters")
        family = payload.get("family") or None
        if family is not None and not isinstance(family, str):
            raise BadRequest("family must be a string")
        prompt = user_prompt(session.patient, question, family)

        def bounded(key, default, upper):
            value = payload.get(key)
            if value in (None, ""):
                return default
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 1 <= value <= upper
            ):
                raise BadRequest(f"{key} must be an integer from 1 to {upper}")
            return value

        limits = {
            "max_turns": bounded("max_turns", self.max_turns, 100),
            "max_tool_calls": bounded("max_tool_calls", self.max_tool_calls, 1000),
        }
        model = payload.get("model") or self.model
        if not model:
            models = self.client.models()
            if not models:
                raise ModelError("The endpoint lists no models; pass --model")
            model = self.model = models[0]
        return session, model, prompt, limits, question_family(question, family)

    def ask(self, payload, emit=None):
        return self.run(*self.prepare_ask(payload), emit=emit)

    def run(self, session, model, prompt, limits, family=None, emit=None):
        trace = run_agent(
            session,
            self.client,
            model,
            prompt,
            preview_chars=self.preview_chars,
            emit=emit,
            task=self.task(session.patient, family) if family else None,
            **limits,
        )
        print(
            f"ask {session.patient['mrn'] or session.patient['id']}: {trace['stop_reason']}, "
            f"{trace['turns']} turns, {trace['tool_calls']} tool calls, {trace['seconds']} s",
            file=sys.stderr,
        )
        return trace


class Handler(BaseHTTPRequestHandler):
    server_version = "FhirAgentDemo/1"
    max_body = 2 * 1024 * 1024

    @property
    def app(self):
        return self.server.app

    def log_message(self, format, *args):
        if getattr(self.server, "verbose", False):
            super().log_message(format, *args)

    def send_json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            data = (STATIC / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/config":
            self.send_json(200, self.app.config())
        elif path == "/api/patients":
            self.send_json(200, {"patients": self.app.index.listing()})
        elif path == "/api/models":
            self.send_json(200, self.app.models())
        else:
            self.send_json(404, {"error": "Not found"})

    def do_POST(self):
        path = urlsplit(self.path).path
        origin = self.headers.get("Origin")
        # Cross-site pages may not drive the demo (or spend the configured API key).
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.send_json(403, {"error": "Cross-origin request refused"})
        if self.headers.get_content_type() != "application/json":
            return self.send_json(415, {"error": "Send application/json"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= self.max_body:
            return self.send_json(413, {"error": "Missing or oversized request body"})
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise BadRequest("Send a JSON object")
            if path == "/api/ask" and payload.get("stream"):
                return self.stream_ask(payload)
            routes = {
                "/api/fhir": self.app.console,
                "/api/summary": self.app.summary,
                "/api/chart": self.app.chart,
                "/api/resource": self.app.resource,
                "/api/ask": self.app.ask,
                "/api/reset": self.app.reset,
            }
            if path not in routes:
                return self.send_json(404, {"error": "Not found"})
            self.send_json(200, routes[path](payload))
        except NotFound as error:
            self.send_json(404, {"error": str(error)})
        except (BadRequest, json.JSONDecodeError, UnicodeDecodeError) as error:
            self.send_json(400, {"error": str(error)})
        except ModelError as error:
            self.send_json(502, {"error": str(error)})
        except Exception as error:  # noqa: BLE001 -- report, keep serving
            traceback.print_exc()
            self.send_json(500, {"error": f"{type(error).__name__}: {error}"})

    def stream_ask(self, payload):
        """NDJSON: one event per line as the run progresses, then the full trace."""
        session, model, prompt, limits, family = self.app.prepare_ask(payload)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True  # HTTP/1.0: the body ends when the socket closes

        def emit(event):
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()

        try:
            trace = self.app.run(session, model, prompt, limits, family, emit)
            emit({"event": "done", "trace": trace})
        except (BrokenPipeError, ConnectionResetError):
            print("ask: the browser disconnected; run stopped", file=sys.stderr)
        except Exception as error:  # noqa: BLE001 -- headers are sent; report in-band
            traceback.print_exc()
            try:
                emit({"event": "error", "error": f"{type(error).__name__}: {error}"})
            except OSError:
                pass


def make_server(app, host="127.0.0.1", port=8765, verbose=False):
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.app = app
    server.verbose = verbose
    return server


def load_preset(name):
    presets = json.loads(PRESETS.read_text())
    if name not in presets:
        raise SystemExit(f"Unknown preset {name!r}; choose from {', '.join(presets)}")
    return presets[name]


def parse_args(argv=None):
    env = os.environ.get
    p = argparse.ArgumentParser(
        description="Local FHIR agent demo: a chart console plus a tool-calling model.",
    )
    p.add_argument(
        "--base-url",
        default=env("FHIR_DEMO_BASE_URL", ""),
        help="OpenAI-compatible base URL ending in /v1 (env FHIR_DEMO_BASE_URL)",
    )
    p.add_argument(
        "--model",
        default=env("FHIR_DEMO_MODEL", ""),
        help="Model name; default: the first one the endpoint lists (env FHIR_DEMO_MODEL)",
    )
    p.add_argument(
        "--api-key",
        default=env("FHIR_DEMO_API_KEY", ""),
        help="Bearer token, if the endpoint needs one (prefer env FHIR_DEMO_API_KEY)",
    )
    p.add_argument(
        "--preset",
        help="Use a configs/eval/models.json preset's sampling, e.g. lfm3-1.7b",
    )
    p.add_argument(
        "--sampling",
        type=json.loads,
        default=None,
        help="JSON object merged into each request, e.g. '{\"temperature\": 0.1}'",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Completion tokens per model call; 0 leaves it to the server (eval: 16384)",
    )
    p.add_argument(
        "--timeout", type=float, default=600.0, help="Seconds per model call"
    )
    p.add_argument("--data-dir", type=Path, help="Benchmark data root (default: auto)")
    p.add_argument("--split", default="dev")
    p.add_argument("--max-turns", type=int, default=MAX_TURNS)
    p.add_argument("--max-tool-calls", type=int, default=MAX_TOOL_CALLS)
    p.add_argument(
        "--preview-chars",
        type=int,
        default=PREVIEW_CHARS,
        help="Tool response characters kept in the trace (the model sees all of them)",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="Open the page in a browser")
    p.add_argument("--verbose", action="store_true", help="Log every HTTP request")
    args = p.parse_args(argv)
    if args.sampling is not None and not isinstance(args.sampling, dict):
        p.error("--sampling must be a JSON object")
    return args


def main(argv=None):
    args = parse_args(argv)
    # FastMCP configures root logging at INFO when nothing else has; keep the demo quiet.
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    sampling = {
        **(load_preset(args.preset).get("sampling", {}) if args.preset else {}),
        **(args.sampling or {}),
    }
    started = time.perf_counter()
    index = ChartIndex(args.data_dir or default_data_dir(), args.split)
    client = ChatClient(
        args.base_url, args.api_key, sampling, args.max_tokens or None, args.timeout
    )
    app = DemoApp(
        index,
        client,
        model=args.model,
        max_turns=args.max_turns,
        max_tool_calls=args.max_tool_calls,
        preview_chars=args.preview_chars,
    )
    server = make_server(app, args.host, args.port, args.verbose)
    url = f"http://{args.host}:{server.server_port}/"
    endpoint = (
        f"{client.display_url()} model={args.model or '(first listed)'}"
        if client.base_url
        else "none (console only; pass --base-url to ask questions)"
    )
    seconds = time.perf_counter() - started
    lines = [
        f"{len(index.patients)} {index.split} patients from {index.data_dir} ({seconds:.1f} s)",
        f"Model endpoint: {endpoint}",
        *([f"Sampling: {json.dumps(sampling)}"] if sampling else []),
        f"Open {url}  (Ctrl-C to stop)",
    ]
    print("\n".join(lines), flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
