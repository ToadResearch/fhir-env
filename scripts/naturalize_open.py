#!/usr/bin/env python3
"""Natural-language track v0.2: persona rewrites with an open model, checked for leaks, drift and style.

v0.1 (naturalize_prompts.py) used Claude and sometimes dropped an action the gold
required (a clarification Task became "handle the mismatch appropriately"). Here an
OpenAI-compatible server (e.g., GPT-OSS 120B under vLLM) rewrites each task
in one of three voices:
- physician: terse, clinical jargon and abbreviations;
- nurse: practical and task-oriented;
- clerical: plain everyday words, no clinical jargon.

Each rewrite also has an input-quality style, which keeps the gold answer:
- clean: well-formed;
- typos: one to three realistic misspellings of words the request uses, and at most
  one small grammar slip; the MRN and dates stay exact;
- vague: the person does not know the exact term and describes the need ("her
  kidney numbers"), so the agent must infer the target, which stays unique.

The rewriter sees the task, its required chart changes, and short descriptions of the
records involved (read from the task's chart shard), so it can name a record the way
staff would instead of by id. A task that names its patient by FHIR id gets the
patient's MRN instead.

Checks, each fed back to the rewriter on failure:
- programmatic: the MRN and every date are kept (in any common date format, with the
  year); no record id, FHIR syntax or placeholder; 8-60 words; no answer or chart value
  the task itself does not state (a result, a phone number, a date); for typos, each
  listed misspelling is in the request and is not a correctly spelled word; for vague,
  each vague phrase is in the request, its exact term is not, and the term comes from
  the task;
- a review call: every required change is asked for, and a careful colleague following
  the request would give the same answer and make the same changes as one following the
  original task (typo rewrites are reviewed with the misspellings corrected, so an
  invented drug is caught).

The answer contract is built from the gold answer's keys and types (a false-premise
task's answer_template), so it never carries answer values; every contract ends with the
same instruction to use null for values the chart does not have. A task's must_mention
strings (a false premise's wrong identifier) must stay in the request. Request text is normalized to ASCII punctuation.

    python3 naturalize_open.py TASKS.jsonl OUT.jsonl --base-url http://127.0.0.1:8000/v1 \\
        --model gpt-oss-120b --phrasings families.jsonl --data DATA_DIR \\
        [--personas physician nurse clerical] [--styles clean typos vague] [--cycle N]

Tasks carry "data_root" and "shard" (relative to DATA_DIR/data_root). Standard library
only, so it runs in the serving container.
"""

import argparse
import json
import os
import re
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PERSONAS = {
    "physician": "an attending or resident physician: terse, clinical jargon and standard abbreviations "
                 "(Cr, K, CBC, d/c, f/u, s/p, abx), assumes clinical context",
    "nurse": "a floor nurse or care coordinator: practical, task-oriented, everyday clinical terms",
    "clerical": "a front-desk, scheduling, billing or records clerk: plain everyday words, no clinical "
                "jargon, names things the way they appear on paper or on a schedule",
}
SYSTEM = """You rewrite benchmark task prompts as the request a hospital staff member would type \
to a chart assistant. Write in the given voice, one request of 8-45 words. Use no FHIR vocabulary: \
no resource type names, field names, codes, record ids, URLs or JSON. Identify the patient by the \
given MRN, exactly. Keep every date in the task, written the way that person would type it \
(2023-03-16, 3/16/2023 or Mar 16, 2023), always with the year. Describe other records the way staff \
would (the test, the drug, the visit and its date), never by id; the record details given are true \
and may be used. If the task changes the chart, ask for every required change listed, in plain \
words; do not add changes. Keep every condition that decides the answer (time windows, which source \
to trust, what to leave alone); hints about pitfalls may be dropped. Never state the answer, and \
never state a result, time or other value the task does not give: the assistant must find it."""
STYLES = {
    "clean": ("Write it well-formed.", '{"request": "..."}'),
    "typos": ("Make it realistic but imperfect: misspell one to three words that your request uses (a drug, "
              "test, procedure, department or everyday word) the way busy staff do, and allow at most one small "
              "grammar slip. Never misspell the MRN, dates or times, and never add a drug, test or procedure the "
              "task does not involve. List each misspelling.",
              '{"request": "...", "misspellings": [{"typed": "the misspelled word as typed", "meant": "the correct word"}]}'),
    "vague": ("Write it as someone who does not know the exact term: describe one to three things from the task "
              "in everyday or indirect words (e.g. 'her kidney numbers' for creatinine, 'the heart doctor' for "
              "cardiology), so the target must be inferred, while a careful colleague with the chart could still "
              "tell exactly which record or value is meant. List each vague phrase and the exact term (one to four "
              "words, as the task names it) that the request no longer says.",
              '{"request": "...", "vague": [{"said": "the words you used", "meant": "the exact term, 1-4 words"}]}'),
}
REVIEW = """You check a request that hospital staff typed to a chart assistant, written from a \
precise benchmark task. The reply format and answer fields are added to the request automatically, \
and the assistant finds the patient by MRN (the patient field says which chart record that is). Judge \
outcomes only, as a careful colleague with the chart would carry the request out.
1. For each listed chart change, would that colleague understand that they are asked to make it? \
Exact free text, identifiers, timestamps, and fields a careful colleague would fill in or carry over \
by standard practice need not be spelled out.
2. Would that colleague end with the same answer and the same chart changes as one following the \
original task? Do not require steps (which searches to run, which records to open), hints about \
pitfalls, or the reply format. Flag only differences that would change the answer or the changes: a \
condition, time window, source, target record or exclusion that is missing, changed or contradicted, \
or a fact the request adds that neither the task nor the record details support. Vaguer wording and \
misspellings are fine when the intended records stay clear.
Reply with only a JSON object: {"requested": [true or false for each change, in order], "same": true \
or false, "problems": ["..."]}."""
FHIR_SYNTAX = re.compile(
    r"[A-Z][a-z]+(?:[A-Z][a-z]+)+/|\b[A-Z][a-z]+/[0-9a-f]{6,}|\b(?:ServiceRequest|AllergyIntolerance|"
    r"MedicationRequest|MedicationAdministration|DiagnosticReport|DocumentReference|CommunicationRequest|"
    r"AppointmentResponse|NutritionOrder|CarePlan|CareTeam|EpisodeOfCare|DeviceRequest|"
    r"QuestionnaireResponse|Provenance|Bundle)\b|_include|\?patient=|\bstatus=|\bintent=|\{[a-z_]+\}"
)
ASCII = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": " - ",
                       "―": "-", "‘": "'", "’": "'", "‚": "'", "‛": "'",
                       "“": '"', "”": '"', "„": '"', "‟": '"', " ": " ",
                       "…": "...", " ": " "})
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
REF = re.compile(r"\b([A-Z][A-Za-z]+)/([0-9a-f]{20,})\b")


def ask(base_url, model, system, user, extra, attempts=3):
    body = {"model": model, "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user}], **extra}
    for _ in range(attempts):
        request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                text = json.loads(response.read())["choices"][0]["message"].get("content") or ""
        except OSError:
            continue
        for match in reversed(list(re.finditer(r"\{.*\}", text, re.S))):
            try:
                return json.loads(match.group())
            except ValueError:
                continue
    return None


# ---- charts -------------------------------------------------------------------------------

_CHARTS, _LOCK = {}, threading.Lock()


def chart(data, task):
    """The task's shard: resources by Type/id, and Type/id by business identifier (cached per shard)."""
    path = os.path.join(data, task["data_root"], task["shard"])
    with _LOCK:
        if path not in _CHARTS:
            by_ref, by_identifier = {}, {}
            with open(path) as handle:
                for line in handle:
                    if line.strip():
                        r = json.loads(line)
                        ref = f"{r['resourceType']}/{r['id']}"
                        by_ref[ref] = r
                        for ident in r.get("identifier", []) if isinstance(r.get("identifier"), list) else []:
                            if ident.get("value"):
                                by_identifier.setdefault(str(ident["value"]), ref)
            _CHARTS[path] = (by_ref, by_identifier)
        return _CHARTS[path]


def mrn_of(patient):
    for ident in patient.get("identifier", []):
        if "mrn" in str(ident.get("system", "")).lower() or str(ident.get("value", "")).startswith("SYN-"):
            return ident.get("value")
    return None


def text_of(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (str, int, float)):
        return str(v)
    if isinstance(v, list):
        return ", ".join(t for t in (text_of(x) for x in v[:2]) if t) or None
    if isinstance(v, dict):
        if v.get("text"):
            return v["text"]
        for c in v.get("coding", []):
            if c.get("display"):
                return c["display"]
        if "value" in v:
            return f"{v['value']} {v.get('unit', '')}".strip()
        if v.get("display"):
            return v["display"]
        if v.get("start"):
            return v["start"]
    return None


FIELDS = ["status", "intent", "category", "code", "medicationCodeableConcept", "vaccineCode", "type",
          "serviceType", "specialty", "appointmentType", "description", "valueQuantity", "valueString",
          "valueCodeableConcept", "effectiveDateTime", "issued", "authoredOn", "occurrenceDateTime",
          "start", "end", "sent", "recorded", "period", "identifier"]


def describe(resource):
    parts = [resource["resourceType"]]
    for field in FIELDS:
        if field not in resource:
            continue
        if field == "identifier":
            value = ", ".join(str(i.get("value")) for i in resource["identifier"][:2] if i.get("value"))
        else:
            value = text_of(resource[field])
        if value:
            parts.append(f"{field} {value}")
    return "; ".join(parts)[:300]


def context(task, shard):
    """The patient's MRN(s), patient ids the prompt names, and details of the records involved: those
    the prompt names by id or business identifier, and those the gold changes or points to."""
    records, by_identifier = shard
    prompt, gold = task["prompt"], task["gold"]
    mrns = sorted(set(re.findall(r"SYN-[0-9a-f]{6,}", prompt)))
    patient_ids = sorted({i for t, i in REF.findall(prompt) if t == "Patient"})
    if not mrns:
        mrns = sorted({m for m in (mrn_of(records.get(f"Patient/{i}", {})) for i in patient_ids) if m})
    effects_text = json.dumps([gold.get("updates", []), gold.get("creates", []), gold.get("deletes", [])])
    refs = [f"{t}/{i}" for t, i in REF.findall(prompt + " " + effects_text)]
    refs += [by_identifier[token] for token in re.findall(r"\b[A-Z]{1,4}-[0-9A-Za-z]{6,}\b", prompt)
             if token in by_identifier]
    seen = []
    for ref in refs:
        if not ref.startswith("Patient/") and ref not in seen and ref in records:
            seen.append(ref)
    return mrns, patient_ids, [f"{ref}: {describe(records[ref])}" for ref in seen[:8]]


# ---- checks -------------------------------------------------------------------------------

def dates_in(text):
    """Dates written as 2023-03-16, 3/16/2023, 3/16/23, Mar 16, 2023 or 16 March 2023, as ISO strings."""
    found = set()
    for y, m, d in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})", text):
        found.add(f"{y}-{m}-{d}")
    for m, d, y in re.findall(r"\b(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})\b", text):
        found.add(f"{y if len(y) == 4 else '20' + y}-{int(m):02d}-{int(d):02d}")

    def month(name):
        name = name.lower().rstrip(".")
        hits = [i + 1 for i, full in enumerate(MONTHS) if len(name) >= 3 and full.startswith(name)]
        return hits[0] if hits else None
    for name, d, y in re.findall(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", text):
        if month(name):
            found.add(f"{y}-{month(name):02d}-{int(d):02d}")
    for d, name, y in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})\b", text):
        if month(name):
            found.add(f"{y}-{month(name):02d}-{int(d):02d}")
    return found


def json_type(value):
    if isinstance(value, bool):
        return "true/false"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "date YYYY-MM-DD" if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) else "text"
    if isinstance(value, list):
        return "list of " + (json_type(value[0]) if value else "items")
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {json_type(v)}" for k, v in value.items()) + "}"
    return "null"


NULLS = "Use null for any value the chart does not have."


def contract(task):
    """The answer's shape, never its values. False-premise tasks carry the true task's answer as
    answer_template, so their contract matches the true version's."""
    answer = task.get("answer_template", task["gold"].get("answer"))
    shape = json_type(answer) if answer is not None else "null"
    return ("Reply with only JSON: {\"answer\": " + shape
            + ", \"evidence\": [references of the records you used, Type/id]}. " + NULLS)


def effects(gold, records=None):
    """The chart changes the gold requires, in neutral words for the rewriter and the reviewer;
    with the chart, updates show the current value too."""
    out = []
    for u in gold.get("updates", []):
        what = f"on the {u['ref'].split('/')[0]} record ({u['ref']}), "
        if records and u["ref"] in records and u["field"] in records[u["ref"]]:
            old = json.dumps(records[u["ref"]][u["field"]])[:300]
            out.append(what + f"change {u['field']} from {old} to {json.dumps(u['value'])[:300]}")
        else:
            out.append(what + f"set {u['field']} to {json.dumps(u['value'])}")
    for c in gold.get("creates", []):
        fields = {k: v for k, v in c.items() if k not in ("resourceType", "identifier", "meta", "id")}
        out.append(f"create a new {c.get('resourceType')} record with {json.dumps(fields)[:400]}")
    for d in gold.get("deletes", []):
        out.append(f"delete the {d.split('/')[0]} record ({d})")
    return out


def gold_values(gold):
    """Answer and chart-change values an agent has to find (booleans and None are not values)."""
    out = []

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif not isinstance(v, bool) and v is not None:
            out.append(v)
    walk(gold.get("answer"))
    for u in gold.get("updates", []):
        walk(u.get("value"))
    for c in gold.get("creates", []):
        walk({k: v for k, v in c.items() if k not in ("resourceType", "identifier", "meta", "id")})
    return out


def stated_values(task, request):
    """Values the rewrite gives away: in the gold, in the request, not in the task's own prompt."""
    prompt, problems = task["prompt"], []
    prompt_dates, request_dates = dates_in(prompt), dates_in(request)
    for v in gold_values(task["gold"]):
        s = str(v)
        day = re.match(r"\d{4}-\d{2}-\d{2}", s)
        if day:
            if day.group() not in prompt_dates and day.group() in request_dates:
                problems.append(f"do not state the date {day.group()}: the assistant must find it in the chart")
        elif isinstance(v, (int, float)):
            if len(s) >= 3 and s not in prompt and re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", request):
                problems.append(f"do not state {s}: the assistant must find it in the chart")
        elif len(s) >= 6 and re.search(r"\d", s) and s.lower() not in prompt.lower() and s.lower() in request.lower():
            problems.append(f"do not state {s}: the assistant must find it in the chart")
    return sorted(set(problems))


def leaks(task, request, mrns, patient_ids):
    problems = [f"keep {m} exactly: the request must still name it" for m in task.get("must_mention", [])
                if m.lower() not in request.lower()]
    for mrn in mrns:
        if mrn not in request:
            problems.append(f"identify the patient by MRN {mrn}, exactly")
    if not mrns:  # no MRN on file: the patient's id is the only identifier, so it must stay
        for pid in patient_ids:
            if pid not in request:
                problems.append(f"keep the patient id {pid} exactly")
    have = dates_in(request)
    for date in sorted(dates_in(task["prompt"])):
        if date not in have:
            problems.append(f"mention the date {date} (any common format, with the year)")
    keep = set(patient_ids) if not mrns else set()
    ids = r"\b[0-9a-f]{20,}\b|\b[A-F0-9]{10,}\b"
    for token in set(re.findall(ids, task["prompt"])) | set(re.findall(ids, " ".join(effects(task["gold"])))):
        if token in request and token not in keep:
            problems.append(f"do not include the record id {token}")
    if FHIR_SYNTAX.search(request):
        problems.append("remove FHIR vocabulary, syntax or placeholders: " + FHIR_SYNTAX.search(request).group())
    words = len(request.split())
    if not 8 <= words <= 60:
        problems.append(f"use 8-45 words (now {words})")
    return problems + stated_values(task, request)


def word_in(word, text):
    return re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", text) is not None


def plain(text):
    """Lower case, ASCII punctuation, single spaces, no surrounding quotes or punctuation."""
    return re.sub(r"\s+", " ", str(text).translate(ASCII).lower()).strip(" '\".,;:!?")


def style_problems(style, out, request, source, vocabulary):
    """Checks that the claimed misspellings or vague phrases are real; returns (problems, corrected request)."""
    low = request.lower()
    if style == "typos":
        items = out.get("misspellings") if isinstance(out.get("misspellings"), list) else []
        if not 1 <= len(items) <= 3:
            return ["misspell one to three words and list them in \"misspellings\""], request
        problems, corrected = [], request
        for item in items:
            typed = plain((item or {}).get("typed", ""))
            meant = plain((item or {}).get("meant", ""))
            if not typed or not word_in(typed, low):
                problems.append(f"the misspelling '{typed}' is not in the request")
            elif typed == meant or typed in vocabulary:
                problems.append(f"'{typed}' is not a misspelling")
            else:
                corrected = re.sub(rf"(?<![A-Za-z]){re.escape(typed)}(?![A-Za-z])", meant, corrected, flags=re.I)
        return problems, corrected
    if style == "vague":
        items = out.get("vague") if isinstance(out.get("vague"), list) else []
        if not 1 <= len(items) <= 3:
            return ["make one to three terms vague and list them in \"vague\""], request
        problems = []
        for item in items:
            said = plain((item or {}).get("said", ""))
            meant = plain((item or {}).get("meant", ""))
            if not said or said not in plain(request):
                problems.append(f"the vague phrase '{said}' is not in the request")
            elif not meant or len(meant.split()) > 4:
                problems.append("give \"meant\" as the exact term, one to four words")
            elif word_in(meant, plain(request)):
                problems.append(f"the request still names '{meant}'; describe it instead")
            # Whether the vague phrase stands for something the task involves is the review's call.
        return problems, request
    return [], request


# ---- rewriting ----------------------------------------------------------------------------

def rewrite(args, task, persona, style, family):
    gold = task["gold"]
    shard = chart(args.data, task)
    required = effects(gold, shard[0])
    mrns, patient_ids, details = context(task, shard)
    patient = (f"MRN {mrns[0]} is Patient/{task['patient_id']}" if mrns and task.get("patient_id")
               else None)
    how, shape = STYLES[style]
    base = {
        "voice": PERSONAS[persona],
        "style": how,
        "reply_with_only": shape,
        "patient_mrn": mrns[0] if mrns else None,
        "current_prompt": task["prompt"],
        "record_details": details,
        "facts_needed_for_a_unique_answer": family.get("must_keep", []),
        "required_chart_changes": required,
        "example_requests_for_this_kind_of_task": [p["template"] for p in family.get("phrasings", [])[:2]],
    }
    source = " ".join([task["prompt"], " ".join(required), " ".join(details)]).lower()
    answer = gold.get("answer")
    fields = list(answer) if isinstance(answer, dict) else []
    feedback, attempt, request, notes = [], 0, "", {}
    for attempt in range(1, args.retries + 2):
        user = json.dumps({**base, "fix_these_problems": feedback} if feedback else base, indent=1)
        out = ask(args.base_url, args.model, SYSTEM, user, args.extra) or {}
        request = str(out.get("request", "")).translate(ASCII).strip()
        request = re.sub(r"\s+", " ", request)
        if not request:
            feedback = ["reply with only the JSON object " + shape]
            continue
        feedback = leaks(task, request, mrns, patient_ids)
        style_issues, meaning = style_problems(style, out, request, source, args.vocabulary)
        feedback += style_issues
        if feedback:
            continue
        review = ask(args.base_url, args.model, REVIEW, json.dumps({
            "original_task": task["prompt"], "patient": patient, "record_details": details, "request": meaning,
            "changes": required, "answer_fields": fields}, indent=1), args.check_extra) or {}
        flags = review.get("requested") if isinstance(review.get("requested"), list) else []
        if required:
            missing = [c for c, ok in zip(required, flags) if ok is not True] if len(flags) == len(required) else required
            feedback += [f"also ask for this change in plain words: {c}" for c in missing]
        if review.get("same") is not True:
            problems = [str(p) for p in (review.get("problems") or [])][:4]
            feedback += ["keep the original meaning: " + p for p in problems] or ["keep the original meaning"]
        if not feedback:
            notes = {k: out[k] for k in ("misspellings", "vague") if k in out}
            return {**task, "id": f"{task['id']}-{persona}-{style}", "prompt": request + "\n" + contract(task),
                    "original_prompt": task["prompt"], "track": f"natural-v0.2-{persona}-{style}",
                    "persona": persona, "style": style, "required_changes": required,
                    "record_details": details, "attempts": attempt, **notes}
    return {"id": task["id"], "family": task.get("family"), "persona": persona, "style": style,
            "failed": feedback, "last_request": request, "attempts": attempt}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tasks", help="Keyed tasks (JSONL) with data_root and shard")
    p.add_argument("out")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--phrasings", required=True, help="docs/research/natural-phrasings/families.jsonl")
    p.add_argument("--data", required=True, help="Directory holding the tasks' data roots")
    p.add_argument("--personas", nargs="+", default=list(PERSONAS), choices=list(PERSONAS))
    p.add_argument("--styles", nargs="+", default=["clean"], choices=list(STYLES))
    p.add_argument("--cycle", type=int, default=0,
                   help="N > 0: N (persona, style) pairs per task, rotating, instead of every persona clean "
                        "plus each other style once")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--extra", default='{"temperature": 0.7}', help="Extra request fields for rewrites (JSON)")
    p.add_argument("--check-extra", default='{"temperature": 0}', help="Extra request fields for reviews (JSON)")
    args = p.parse_args()
    args.extra, args.check_extra = json.loads(args.extra), json.loads(args.check_extra)
    families = {}
    for line in open(args.phrasings):
        row = json.loads(line)
        families[row["family"]] = row
    tasks = [json.loads(line) for line in open(args.tasks) if line.strip()]
    # Words seen in any task prompt: a "misspelling" that is one of them is a correctly spelled word.
    args.vocabulary = {w for t in tasks for w in re.findall(r"[a-z]+", t["prompt"].lower())}
    combos = [(p, s) for s in args.styles for p in args.personas]
    if args.cycle:
        jobs = [(t, *combos[(i * args.cycle + k) % len(combos)]) for i, t in enumerate(tasks) for k in range(args.cycle)]
    else:
        # Every persona writes it clean; each other style once, in a rotating persona.
        jobs = []
        for i, t in enumerate(tasks):
            jobs += [(t, p, "clean") for p in args.personas if "clean" in args.styles]
            jobs += [(t, args.personas[(i + k) % len(args.personas)], s)
                     for k, s in enumerate(s for s in args.styles if s != "clean")]
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(lambda job: rewrite(args, job[0], job[1], job[2], families.get(job[0]["family"], {})), jobs))
    good = [r for r in results if "failed" not in r]
    with open(args.out, "w") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in good)
    with open(args.out + ".failed", "w") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in results if "failed" in r)
    words = sorted(len(r["prompt"].split("\n")[0].split()) for r in good)
    print(json.dumps({"rewrites": len(good), "failed": len(results) - len(good),
                      "first_try": sum(r["attempts"] == 1 for r in good),
                      "median_words": words[len(words) // 2] if words else None}))
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
