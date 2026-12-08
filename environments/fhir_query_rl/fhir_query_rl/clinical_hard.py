"""Harder clinician-style chart questions: suite 0.6.0-clinical-hard.

Six read-only families over the same frozen charts as 0.5.0-clinical, compiled,
replayed and published by the same pipeline (clinical.build_suite with HARD), so
every builder guarantee carries over. Each family needs FHIR semantics that the
0.5.0 families do not: a four- or five-hop order, report, panel and member chain
with a report-status fallback; a join on a field that has no search parameter;
panel components and hasMember groupings; latest-per-test aggregation over a
window; and, when the answer is empty, a search the scorer accepts as proof of
absence. As in 0.5.0, no resources are generated and a patient is skipped,
never guessed, whenever the contract would not settle the answer.
See docs/clinical-suite.md.
"""

import hashlib
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from .clinical import (
    _HEAD,
    _TAIL,
    CODE_SHA256,
    RESULT_STATUSES,
    Skip,
    Suite,
    _day,
    _first_code,
    _get,
    _has_code,
)
from .dataset import LOCAL_SYSTEM, LOINC
from .validation import patient_ref, ref, references

SUITE_VERSION = "0.6.0-clinical-hard"
FAMILIES = (
    "lipid_panel_followup",
    "recent_lab_summary",
    "imaging_followup",
    "labs_awaiting_redraw",
    "corrected_report_values",
    "doses_not_given",
)
LIPID_PANEL = "selected-lipids"
# Laboratory analytes recorded in the v0.4.0 charts (hemoglobin, HbA1c,
# creatinine, TSH, cholesterol, triglyceride). Blood pressure (85354-9) is also
# LOINC-coded but is a vital sign, so a code list rather than the system decides.
ANALYTES = ("718-7", "4548-4", "2160-0", "3016-3", "35200-5", "35217-9")
WINDOW_DAYS = 42
# A specimen that cannot produce a result: rejected, or never received.
UNUSABLE_SPECIMEN = ("unsatisfactory", "unavailable")
# The reference plans read at most one page of this size per search.
PAGE = 50
EVIDENCE_FIELDS = {
    "Patient": ("identifier",),
    "ServiceRequest": ("authoredOn", "code", "status", "subject"),
    "DiagnosticReport": (
        "basedOn",
        "code",
        "conclusion",
        "effectiveDateTime",
        "imagingStudy",
        "issued",
        "result",
        "status",
        "subject",
    ),
    "Observation": (
        "code",
        "component",
        "effectiveDateTime",
        "hasMember",
        "status",
        "subject",
        "valueQuantity",
    ),
    "Specimen": ("note", "request", "status", "subject"),
    "ImagingStudy": ("basedOn", "description", "started", "status", "subject"),
    "Task": ("focus", "status"),
    "MedicationAdministration": (
        "effectiveDateTime",
        "medicationCodeableConcept",
        "medicationReference",
        "request",
        "status",
        "statusReason",
        "subject",
    ),
    "MedicationRequest": ("status", "subject"),
    "Medication": ("code",),
}

REQUESTS = {
    "lipid_panel_followup": (
        "What did this patient's most recent lipid panel show? If the newest lipid order hasn't resulted, tell me where it stands and give me the last results we have.",
        "I need this patient's latest cholesterol and triglyceride numbers, and whether their most recent lipid order is still outstanding.",
        "Where do things stand with this patient's lipid testing? Give me the status of the latest order and the most recent lipid results on file.",
    ),
    "recent_lab_summary": (
        "What are this patient's latest lab values from the past six weeks? I want the most recent result for each test.",
        "Summarize this patient's labs over the last six weeks, giving only the newest value for each test.",
        "For each lab test this patient has had in the past six weeks, what was the most recent result?",
    ),
    "imaging_followup": (
        "Has this patient had any imaging? For each study, what did the report say, and is the follow-up still open?",
        "Check this patient's imaging: what was done, what did the reads show, and has the follow-up been closed out?",
        "Does this patient have imaging results on file? I need the findings and whether follow-up on each study is still pending.",
    ),
    "labs_awaiting_redraw": (
        "Are any of this patient's open lab orders held up because the sample was rejected or never reached the lab?",
        "Which of this patient's pending labs still need a usable specimen?",
        "Before the visit: is any lab work for this patient stuck waiting on a redraw?",
    ),
    "corrected_report_values": (
        "Which of this patient's lab reports were reissued with corrections, and what do the corrected results say?",
        "Has the lab corrected any of this patient's reports after release? Give me the corrected values on each.",
        "I need every corrected lab report for this patient, with the values as they now stand.",
    ),
    "doses_not_given": (
        "Has this patient refused or missed any doses of their current prescriptions? Tell me which medication, when, and why.",
        "Were any doses of this patient's current medications documented as not given? I need the drug, the date and the reason.",
        "Check whether this patient has gone without any doses of what they're currently prescribed, and why.",
    ),
}

_ENTRY = (
    "code (string: the first code.coding code of that Observation or component), "
    "value (number: valueQuantity.value exactly as recorded) and unit (string: "
    "valueQuantity.unit)"
)
# How a report's values are read, whichever way its panel is structured.
_REPORT_VALUES = (
    "A report's values are the valueQuantity of each Observation in its result, of "
    "each member Observation those reference through hasMember, and of each "
    "component inside them; a grouping Observation without a value of its own "
    "contributes none."
)


def _empty_rests_on(kind):
    """The search the strict scorer accepts as proof that an empty list is right."""
    return (
        f"that answer must rest on a search of this patient's {kind} records "
        "filtered by patient alone (only _count may be added) that returns no records"
    )


CONTRACTS = {
    "lipid_panel_followup": _HEAD
    + "Lipid orders are ServiceRequests coded selected-lipids (system "
    f"{LOCAL_SYSTEM}) authored on or before the as-of date, whatever their "
    'status. answer is {"latest_order": {...}, "results_date": ..., "results": '
    "[...]}. latest_order describes the lipid order with the latest authoredOn "
    "date and has exactly these keys: ordered (string: its authoredOn date, "
    "YYYY-MM-DD), order_status (string: its status) and report_status (string: "
    "the status of the DiagnosticReport linked to it through basedOn, or "
    '"none"). Of the DiagnosticReports linked through basedOn to any lipid order, '
    "the one with status final or corrected and the latest effective date on or "
    "before the as-of date supplies the results; a registered or cancelled report "
    "has none. results_date (string, YYYY-MM-DD) is that report's effective date "
    "and results has one entry for every value it reports, sorted by code. "
    + _REPORT_VALUES
    + " Each entry has exactly these keys: "
    + _ENTRY
    + ". evidence lists the resolved Patient and every record used for the answer "
    "(the latest lipid order, the report linked to it, the report that supplied "
    "the results, every Observation in that report's result and every member "
    "Observation reached through hasMember)" + _TAIL,
    "recent_lab_summary": _HEAD
    + "The laboratory tests are LOINC 718-7 (hemoglobin), 4548-4 (HbA1c), 2160-0 "
    "(creatinine), 3016-3 (TSH), 35200-5 (cholesterol) and 35217-9 "
    "(triglyceride). A value is the valueQuantity of an Observation coded with one "
    "of these tests, or of a component coded with one of them inside another "
    "Observation (a panel, whose status and date then apply). Count a value only "
    "if its Observation has status final or corrected and an effective date on or "
    f"after the as-of date minus {WINDOW_DAYS} days and on or before the as-of "
    'date. answer is {"labs": [...]} with one entry for every test that has such a '
    "value: the value with the latest effective date. Each entry has exactly these "
    "keys: code (string: the LOINC code), date (string: effective date, "
    "YYYY-MM-DD), value (number: valueQuantity.value exactly as recorded) and "
    "unit (string: valueQuantity.unit). Sort entries by code. evidence lists the "
    "resolved Patient and every record used for the answer (each Observation an "
    "entry was read from; for a component, the Observation that contains it)" + _TAIL,
    "imaging_followup": _HEAD
    + 'answer is {"studies": [...]} with one entry for every ImagingStudy of this '
    "patient started on or before the as-of date, oldest first. When there is "
    "none, studies is an empty list, and "
    + _empty_rests_on("ImagingStudy")
    + ". Each entry has exactly these keys: "
    "date (string: the study's started date, YYYY-MM-DD), description (string: "
    "the study's description), report_status (string: the status of the "
    "DiagnosticReport whose imagingStudy references the study, or "
    '"none"), conclusion (string: that report\'s conclusion, or null when there '
    "is no report or no conclusion) and followup (string: the status of the Task "
    "whose focus references the ServiceRequest the study is basedOn, or "
    '"none"). evidence lists the resolved Patient and every record used for the '
    "answer (each listed ImagingStudy, its DiagnosticReport and its Task; only "
    "the Patient when there are no studies)" + _TAIL,
    "labs_awaiting_redraw": _HEAD
    + 'answer is {"blocked_orders": [...]} with one entry for every ServiceRequest '
    "whose status is active and that has a Specimen (one whose request references "
    "the order) with status unsatisfactory or unavailable. Each entry has exactly "
    "these keys: code (string: the order's first code.coding code), ordered "
    "(string: its authoredOn date, YYYY-MM-DD), specimen_status (string: that "
    "Specimen's status), specimen_note (string: the text of that Specimen's first "
    "note, or null when it has none) and report_status (string: the status of the "
    "DiagnosticReport linked to the order through basedOn, or "
    '"none"). Sort entries by ordered, then code, ascending. evidence lists the '
    "resolved Patient and every record used for the answer (each listed "
    "ServiceRequest, its Specimen and its linked DiagnosticReport)" + _TAIL,
    "corrected_report_values": _HEAD
    + 'answer is {"corrected_reports": [...]} with one entry for every '
    "DiagnosticReport whose status is corrected and whose effective date is on or "
    "before the as-of date, sorted by date, then code, ascending. Each entry has "
    "exactly these keys: code (string: the report's first code.coding code), date "
    "(string: its effective date, YYYY-MM-DD), issued (string: its issued date, "
    "YYYY-MM-DD) and results (array: one object for every value the report "
    "carries, sorted by code). "
    + _REPORT_VALUES
    + " Each results object has exactly these keys: "
    + _ENTRY
    + ". evidence lists the resolved Patient and every record used for the answer "
    "(each listed DiagnosticReport, every Observation in its result and every "
    "member Observation reached through hasMember)" + _TAIL,
    "doses_not_given": _HEAD
    + 'answer is {"doses_not_given": [...]} with one entry for every '
    "MedicationAdministration with status not-done, effective on or before the "
    "as-of date, whose request references a MedicationRequest with status active. "
    "When the chart holds no MedicationAdministration for this patient, "
    "doses_not_given is an empty list, and "
    + _empty_rests_on("MedicationAdministration")
    + ". Each entry has exactly these keys: medication (string: the code.text of "
    "the Medication the administration references through medicationReference, or "
    "its medicationCodeableConcept.text), date (string: its effective date, "
    "YYYY-MM-DD) and reason (string: the text of its first statusReason, or null "
    "when it has none). Sort entries by date, then medication, ascending. evidence "
    "lists the resolved Patient and every record used for the answer (each listed "
    "MedicationAdministration, the MedicationRequest it references and each "
    "Medication used for a name; only the Patient when there are none)" + _TAIL,
}


def _number(quantity):
    """(value, unit) of a valueQuantity; a contract entry needs both."""
    value = (quantity or {}).get("value")
    unit = (quantity or {}).get("unit")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Skip("value without a number and unit")
    if not isinstance(unit, str):
        raise Skip("value without a number and unit")
    return value, unit


def _linked(records, field):
    """Index records by every reference held in one of their fields."""
    index = defaultdict(list)
    for record in records:
        for target in references(record.get(field)):
            index[target].append(record)
    return index


def _owned_observation(chart, target):
    observation = chart.index.get(target)
    if (
        observation is None
        or observation["resourceType"] != "Observation"
        or patient_ref(observation) != chart.ref
    ):
        raise Skip("report result missing from the chart")
    if observation.get("status") not in RESULT_STATUSES:
        raise Skip("report result with a status other than final or corrected")
    return observation


def _row(concept, quantity):
    value, unit = _number(quantity)
    return {"code": _first_code(concept), "value": value, "unit": unit}


def _own_values(observation):
    """Rows for an Observation's own valueQuantity and its components."""
    rows = []
    if "valueQuantity" in observation:
        rows.append(_row(observation.get("code"), observation["valueQuantity"]))
    for component in observation.get("component", []):
        if "valueQuantity" not in component:
            raise Skip("panel component without a value")
        rows.append(_row(component.get("code"), component["valueQuantity"]))
    if rows and observation.get("hasMember"):
        raise Skip("panel with both its own values and members")
    return rows


def report_values(chart, report):
    """(rows sorted by code, result Observations, member Observations).

    One level of hasMember is followed. A missing, foreign or nested result, a
    result without any value, or two values with one code would leave the
    contract's answer ambiguous, so the patient is skipped.
    """
    rows, results, members = [], [], []
    for target in references(report.get("result")):
        observation = _owned_observation(chart, target)
        results.append(observation)
        own = _own_values(observation)
        for member_ref in references(observation.get("hasMember")):
            member = _owned_observation(chart, member_ref)
            if member.get("hasMember"):
                raise Skip("nested panel")
            members.append(member)
            own += _own_values(member)
        if not own:
            raise Skip("report result without a value")
        rows += own
    if not rows:
        raise Skip("report without results")
    codes = [row["code"] for row in rows]
    if None in codes or len(set(codes)) != len(codes):
        raise Skip("report values without one code each")
    return sorted(rows, key=lambda row: row["code"]), results, members


def _shape(results, members):
    if members:
        return "members"
    if any(o.get("component") for o in results):
        return "components"
    return "direct"


def _ids(records):
    return ",".join(sorted({r["id"] for r in records}))


def _refs(records):
    return ",".join(sorted({ref(r) for r in records}))


def lipid_panel_followup(chart):
    orders = [
        r
        for r in chart.of("ServiceRequest")
        if _has_code(r.get("code"), LOCAL_SYSTEM, LIPID_PANEL)
    ]
    if not orders:
        raise Skip("no lipid panel ordered")
    if any(not r.get("authoredOn") or not r.get("status") for r in orders):
        raise Skip("lipid order without an authored date or status")
    latest_day = max(_day(r["authoredOn"]) for r in orders)
    latest = [r for r in orders if _day(r["authoredOn"]) == latest_day]
    if len(latest) > 1:
        raise Skip("lipid orders tied on date")
    latest = latest[0]
    by_order = _linked(chart.of("DiagnosticReport"), "basedOn")
    order_reports = by_order.get(ref(latest), [])
    if len(order_reports) > 1:
        raise Skip("lipid order with several linked reports")
    reports = {ref(r): r for order in orders for r in by_order.get(ref(order), [])}
    resulted = [
        r
        for r in reports.values()
        if r.get("status") in RESULT_STATUSES
        and r.get("effectiveDateTime")
        and _day(r["effectiveDateTime"]) <= chart.snapshot
    ]
    if not resulted:
        raise Skip("no resulted lipid report")
    result_day = max(_day(r["effectiveDateTime"]) for r in resulted)
    source = [r for r in resulted if _day(r["effectiveDateTime"]) == result_day]
    if len(source) > 1:
        raise Skip("resulted lipid reports tied on date")
    source = source[0]
    rows, results, members = report_values(chart, source)
    report_status = order_reports[0]["status"] if order_reports else "none"
    earlier = ref(source) not in {ref(r) for r in order_reports}
    steps = [
        chart.mrn_step(),
        _get(
            f"ServiceRequest?patient={chart.pid}&code={LOCAL_SYSTEM}|{LIPID_PANEL}"
            f"&_count={PAGE}"
        ),
        _get(
            f"DiagnosticReport?based-on={_refs(orders)}"
            f"&_include=DiagnosticReport:result&_count={PAGE}"
        ),
    ]
    edges = [
        ("supplied_mrn", "patient"),
        ("patient", "lipid_orders"),
        ("lipid_orders", "lipid_reports"),
        ("lipid_reports", "report_results"),
    ]
    relationships = [["patient", "order"], ["order", "report"], ["report", "result"]]
    if members:
        steps.append(_get(f"Observation?_id={_ids(members)}&_count={PAGE}"))
        edges.append(("report_results", "panel_members"))
        relationships.append(["result", "member"])
    return {
        "answer": {
            "latest_order": {
                "ordered": latest_day,
                "order_status": latest["status"],
                "report_status": report_status,
            },
            "results_date": result_day,
            "results": rows,
        },
        "evidence": [chart.patient, latest, *order_reports, source, *results, *members],
        "steps": steps,
        "edges": edges,
        "relationships": relationships,
        "variant": f"latest-{report_status}:"
        + ("earlier-results" if earlier else "same-order")
        + f":{_shape(results, members)}",
    }


def _analytes(concept):
    return {code for code in ANALYTES if _has_code(concept, LOINC, code)}


def _analyte(concept):
    """The single listed LOINC analyte a code carries, if any."""
    codes = _analytes(concept)
    if len(codes) > 1:
        raise Skip("record coded with several laboratory tests")
    return next(iter(codes), None)


def _lab_values(observation):
    """(code, value, unit) for each listed analyte the Observation reports."""
    values = []
    code = _analyte(observation.get("code"))
    if code:
        if "valueQuantity" not in observation:
            raise Skip("laboratory result without a value")
        values.append((code, *_number(observation["valueQuantity"])))
    for component in observation.get("component", []):
        code = _analyte(component.get("code"))
        if code:
            if "valueQuantity" not in component:
                raise Skip("laboratory component without a value")
            values.append((code, *_number(component["valueQuantity"])))
    return values


def recent_lab_summary(chart):
    start = (
        date.fromisoformat(chart.snapshot) - timedelta(days=WINDOW_DAYS)
    ).isoformat()
    reported = [
        o
        for o in chart.of("Observation")
        if o.get("status") in RESULT_STATUSES and o.get("effectiveDateTime")
    ]
    window = [
        o for o in reported if start <= _day(o["effectiveDateTime"]) <= chart.snapshot
    ]
    if len(window) > PAGE:
        raise Skip("more results in the window than one page")
    by_code = defaultdict(list)
    for observation in window:
        for code, value, unit in _lab_values(observation):
            by_code[code].append(
                (_day(observation["effectiveDateTime"]), value, unit, observation)
            )
    if not by_code:
        raise Skip("no laboratory values in the window")
    rows, evidence = [], [chart.patient]
    for code in sorted(by_code):
        latest_day = max(entry[0] for entry in by_code[code])
        latest = [entry for entry in by_code[code] if entry[0] == latest_day]
        if len(latest) > 1:
            raise Skip("latest values of a test tied on date")
        day, value, unit, observation = latest[0]
        rows.append({"code": code, "date": day, "value": value, "unit": unit})
        evidence.append(observation)
    # Labels only: tests reported before the window but not inside it.
    older = {
        code
        for o in reported
        if _day(o["effectiveDateTime"]) < start
        for concept in [o.get("code")] + [c.get("code") for c in o.get("component", [])]
        for code in _analytes(concept)
    }
    cited = evidence[1:]
    flags = [
        "components" if any(not _analytes(o.get("code")) for o in cited) else "",
        "corrected" if any(o.get("status") == "corrected" for o in cited) else "",
        "window-drops-a-test" if older - set(by_code) else "",
    ]
    return {
        "answer": {"labs": rows},
        "evidence": evidence,
        "steps": [
            chart.mrn_step(),
            _get(
                f"Observation?patient={chart.pid}&status=final,corrected"
                f"&date=ge{start}&date=le{chart.snapshot}&_sort=-date&_count={PAGE}"
            ),
        ],
        "edges": [("supplied_mrn", "patient"), ("patient", "window_results")],
        "relationships": [["patient", "observation"]],
        "variant": "+".join([f"{len(rows)}-tests", *filter(None, flags)]),
    }


def imaging_followup(chart):
    studies = chart.of("ImagingStudy")
    if any(not s.get("started") for s in studies):
        raise Skip("imaging study without a start date")
    if any(_day(s["started"]) > chart.snapshot for s in studies):
        raise Skip("record dated after the as-of date")
    search = _get(f"ImagingStudy?patient={chart.pid}&_count={PAGE}")
    if not studies:
        return {
            "answer": {"studies": []},
            "evidence": [chart.patient],
            "steps": [chart.mrn_step(), search],
            "edges": [("supplied_mrn", "patient"), ("patient", "imaging_search")],
            "relationships": [["patient", "imaging_study"]],
            "variant": "no-imaging",
            "absence_scope": {"resourceType": "ImagingStudy", "patient": chart.ref},
        }
    by_study = _linked(chart.of("DiagnosticReport"), "imagingStudy")
    by_focus = _linked(chart.of("Task"), "focus")
    rows, evidence, orders = [], [chart.patient], set()
    for study in studies:
        based_on = list(references(study.get("basedOn")))
        if len(based_on) != 1:
            raise Skip("imaging study without exactly one order")
        if not study.get("description"):
            raise Skip("imaging study without a description")
        reports = by_study.get(ref(study), [])
        tasks = by_focus.get(based_on[0], [])
        if len(reports) > 1:
            raise Skip("imaging study with several reports")
        if len(tasks) > 1:
            raise Skip("imaging order with several tasks")
        rows.append(
            {
                "date": _day(study["started"]),
                "description": study["description"],
                "report_status": reports[0]["status"] if reports else "none",
                "conclusion": reports[0].get("conclusion") if reports else None,
                "followup": tasks[0]["status"] if tasks else "none",
            }
        )
        evidence += [study, *reports, *tasks]
        orders.add(based_on[0])
    if len({row["date"] for row in rows}) != len(rows):
        raise Skip("imaging studies tied on date")
    rows.sort(key=lambda row: row["date"])
    order_refs = ",".join(sorted(orders))
    return {
        "answer": {"studies": rows},
        "evidence": evidence,
        "steps": [
            chart.mrn_step(),
            search,
            _get(f"DiagnosticReport?based-on={order_refs}&_count={PAGE}"),
            _get(f"Task?focus={order_refs}&_count={PAGE}"),
        ],
        "edges": [
            ("supplied_mrn", "patient"),
            ("patient", "imaging_studies"),
            ("imaging_studies", "study_reports"),
            ("imaging_studies", "followup_tasks"),
        ],
        "relationships": [
            ["patient", "imaging_study"],
            ["imaging_study", "report"],
            ["imaging_study", "order"],
            ["order", "task"],
        ],
        "variant": f"{len(rows)}-studies:"
        + "+".join(sorted({row["followup"] for row in rows})),
    }


def labs_awaiting_redraw(chart):
    orders = [r for r in chart.of("ServiceRequest") if r.get("status") == "active"]
    by_request = _linked(chart.of("Specimen"), "request")
    by_order = _linked(chart.of("DiagnosticReport"), "basedOn")
    rows, evidence, blocked = [], [chart.patient], []
    for order in orders:
        specimens = by_request.get(ref(order), [])
        if not any(s.get("status") in UNUSABLE_SPECIMEN for s in specimens):
            continue
        if len(specimens) > 1:
            # A rejected sample next to a later one: whether it is still held up
            # would be a guess.
            raise Skip("open order with several specimens")
        reports = by_order.get(ref(order), [])
        if len(reports) > 1:
            raise Skip("open order with several linked reports")
        if not order.get("authoredOn") or not _first_code(order.get("code")):
            raise Skip("open order without a code or authored date")
        specimen = specimens[0]
        notes = specimen.get("note") or []
        if notes and not isinstance(notes[0].get("text"), str):
            raise Skip("specimen note without text")
        rows.append(
            {
                "code": _first_code(order["code"]),
                "ordered": _day(order["authoredOn"]),
                "specimen_status": specimen["status"],
                "specimen_note": notes[0]["text"] if notes else None,
                "report_status": reports[0]["status"] if reports else "none",
            }
        )
        evidence += [order, specimen, *reports]
        blocked.append(order)
    if not rows:
        raise Skip("no open order held up by its specimen")
    keys = [(row["ordered"], row["code"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise Skip("blocked orders tied on date and code")
    rows.sort(key=lambda row: (row["ordered"], row["code"]))
    return {
        "answer": {"blocked_orders": rows},
        "evidence": evidence,
        "steps": [
            chart.mrn_step(),
            _get(f"ServiceRequest?patient={chart.pid}&status=active&_count={PAGE}"),
            _get(f"Specimen?patient={chart.pid}&_count={PAGE}"),
            _get(f"DiagnosticReport?based-on={_refs(blocked)}&_count={PAGE}"),
        ],
        "edges": [
            ("supplied_mrn", "patient"),
            ("patient", "open_orders"),
            ("patient", "specimens"),
            ("open_orders", "specimens"),
            ("open_orders", "order_reports"),
        ],
        "relationships": [
            ["patient", "order"],
            ["order", "specimen"],
            ["order", "report"],
        ],
        "variant": "+".join(
            sorted({f"{row['specimen_status']}/{row['report_status']}" for row in rows})
        ),
    }


def corrected_report_values(chart):
    reports = [
        r for r in chart.of("DiagnosticReport") if r.get("status") == "corrected"
    ]
    if any(not r.get("effectiveDateTime") for r in reports):
        raise Skip("corrected report without an effective date")
    reports = [r for r in reports if _day(r["effectiveDateTime"]) <= chart.snapshot]
    if not reports:
        raise Skip("no corrected reports")
    rows, evidence, members, shapes = [], [chart.patient], [], set()
    for report in reports:
        if not report.get("issued") or not _first_code(report.get("code")):
            raise Skip("corrected report without a code or issued date")
        values, results, report_members = report_values(chart, report)
        rows.append(
            {
                "code": _first_code(report["code"]),
                "date": _day(report["effectiveDateTime"]),
                "issued": _day(report["issued"]),
                "results": values,
            }
        )
        evidence += [report, *results, *report_members]
        members += report_members
        shapes.add(_shape(results, report_members))
    keys = [(row["date"], row["code"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise Skip("corrected reports tied on date and code")
    rows.sort(key=lambda row: (row["date"], row["code"]))
    steps = [
        chart.mrn_step(),
        _get(
            f"DiagnosticReport?patient={chart.pid}&status=corrected"
            f"&date=le{chart.snapshot}&_include=DiagnosticReport:result&_count={PAGE}"
        ),
    ]
    edges = [
        ("supplied_mrn", "patient"),
        ("patient", "corrected_reports"),
        ("corrected_reports", "report_results"),
    ]
    relationships = [["patient", "report"], ["report", "result"]]
    if members:
        steps.append(_get(f"Observation?_id={_ids(members)}&_count={PAGE}"))
        edges.append(("report_results", "panel_members"))
        relationships.append(["result", "member"])
    return {
        "answer": {"corrected_reports": rows},
        "evidence": evidence,
        "steps": steps,
        "edges": edges,
        "relationships": relationships,
        "variant": f"{len(rows)}-reports:" + "+".join(sorted(shapes)),
    }


def _owned(chart, target, kind):
    record = chart.index.get(target)
    if record is None or record["resourceType"] != kind:
        return None
    if kind != "Medication" and patient_ref(record) != chart.ref:
        return None
    return record


def doses_not_given(chart):
    administrations = chart.of("MedicationAdministration")
    search = _get(f"MedicationAdministration?patient={chart.pid}&_count={PAGE}")
    if not administrations:
        return {
            "answer": {"doses_not_given": []},
            "evidence": [chart.patient],
            "steps": [chart.mrn_step(), search],
            "edges": [
                ("supplied_mrn", "patient"),
                ("patient", "administration_search"),
            ],
            "relationships": [["patient", "administration"]],
            "variant": "none-on-file",
            "absence_scope": {
                "resourceType": "MedicationAdministration",
                "patient": chart.ref,
            },
        }
    rows, evidence, requests, medications = [], [chart.patient], [], []
    for administration in administrations:
        if administration.get("status") != "not-done":
            continue
        when = _day(administration.get("effectiveDateTime"))
        if not when:
            raise Skip("administration without an effective date")
        if when > chart.snapshot:
            raise Skip("record dated after the as-of date")
        targets = list(references(administration.get("request")))
        request = _owned(chart, targets[0], "MedicationRequest") if targets else None
        if len(targets) != 1 or request is None:
            raise Skip("administration without one request in the chart")
        if request.get("status") != "active":
            continue
        medication = None
        if "medicationReference" in administration:
            target = administration["medicationReference"].get("reference")
            medication = _owned(chart, target, "Medication")
            name = ((medication or {}).get("code") or {}).get("text")
        else:
            name = (administration.get("medicationCodeableConcept") or {}).get("text")
        if not isinstance(name, str) or not name:
            raise Skip("administration without a medication name")
        reasons = administration.get("statusReason") or []
        if reasons and not isinstance(reasons[0].get("text"), str):
            raise Skip("status reason without text")
        rows.append(
            {
                "medication": name,
                "date": when,
                "reason": reasons[0]["text"] if reasons else None,
            }
        )
        evidence += [administration, request, *([medication] if medication else [])]
        requests.append(request)
        medications += [medication] if medication else []
    if not rows:
        # Administrations exist, so no search could prove an empty answer.
        raise Skip("administrations on file, none not given on a current prescription")
    keys = [(row["date"], row["medication"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise Skip("doses not given tied on date and medication")
    rows.sort(key=lambda row: (row["date"], row["medication"]))
    steps = [
        chart.mrn_step(),
        search,
        _get(f"MedicationRequest?_id={_ids(requests)}&_count={PAGE}"),
    ]
    edges = [
        ("supplied_mrn", "patient"),
        ("patient", "administrations"),
        ("administrations", "prescriptions"),
    ]
    if medications:
        steps.append(_get(f"Medication?_id={_ids(medications)}&_count={PAGE}"))
        edges.append(("administrations", "medications"))
    return {
        "answer": {"doses_not_given": rows},
        "evidence": evidence,
        "steps": steps,
        "edges": edges,
        "relationships": [
            ["patient", "administration"],
            ["administration", "prescription"],
            ["administration", "medication"],
        ],
        "variant": f"{len(rows)}-not-given",
    }


COMPILERS = {
    "lipid_panel_followup": lipid_panel_followup,
    "recent_lab_summary": recent_lab_summary,
    "imaging_followup": imaging_followup,
    "labs_awaiting_redraw": labs_awaiting_redraw,
    "corrected_report_values": corrected_report_values,
    "doses_not_given": doses_not_given,
}

HARD = Suite(
    version=SUITE_VERSION,
    families=FAMILIES,
    compilers=COMPILERS,
    requests=REQUESTS,
    contracts=CONTRACTS,
    evidence_fields=EVIDENCE_FIELDS,
    description="Harder clinician-style, read-only chart questions compiled from "
    "the frozen synthetic-hospital charts with the 0.5.0-clinical pipeline; "
    "shards are symlinked, not copied.",
    # The shared pipeline lives in clinical.py, so both files name the generator.
    generator_sha256={
        "fhir_query_rl/clinical.py": CODE_SHA256["fhir_query_rl/clinical.py"],
        "fhir_query_rl/clinical_hard.py": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    },
)
