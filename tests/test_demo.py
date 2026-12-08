"""The local demo (demo/app.py): chart console and agent loop, end to end.

A fake OpenAI-compatible server stands in for the model; charts are the packaged
pilot fixture, served through the environment's own FhirStore.
"""

import asyncio
import base64
import hashlib
import importlib.util
import json
import re
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from fhir_query_rl.clinical import CLINICAL, Chart, _patient_context, compile_task
from fhir_query_rl.dataset import MRN_SYSTEM, load_jsonl
from fhir_query_rl.fhir_query_rl import (
    FhirTask,
    FhirTaskConfig,
    load_environment,
    read_shard,
)
from fhir_query_rl.store import FhirStore
from fhir_query_rl.validation import ref, references
from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fhir_agent_demo", ROOT / "demo/app.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

PILOT = demo.PACKAGE / "pilot"
USAGE = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}


def serve(server):
    # A short poll interval keeps shutdown() at teardown fast.
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    ).start()


class FakeModel:
    """An OpenAI-compatible server that replays scripted assistant messages.

    Each script item is a message dict or a function of the request body returning
    one; every request body is recorded.
    """

    def __init__(self, script=()):
        self.script = list(script)
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.endswith("/models"):
                    self.reply(200, {"object": "list", "data": [{"id": "fake-lfm"}]})
                else:
                    self.reply(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                item = fake.script.pop(0) if fake.script else final({}, [])
                message = item(body) if callable(item) else item
                reason = "tool_calls" if message.get("tool_calls") else "stop"
                self.reply(
                    200,
                    {
                        "object": "chat.completion",
                        "model": body["model"],
                        "choices": [
                            {"index": 0, "message": message, "finish_reason": reason}
                        ],
                        "usage": USAGE,
                    },
                )

            def reply(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        serve(self.server)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"


def tool_call(arguments, call_id="call_1", name="fhir_request"):
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def calls(*items, content=None, reasoning=None):
    message = {"role": "assistant", "content": content, "tool_calls": list(items)}
    if reasoning:
        message["reasoning_content"] = reasoning
    return message


def final(answer, evidence):
    return {
        "role": "assistant",
        "content": json.dumps({"answer": answer, "evidence": evidence}),
        "tool_calls": [],
    }


@pytest.fixture
def stack():
    """A demo server on the pilot dev split, wired to a fake model; yields a helper."""
    started = []

    def start(script=(), *, base_url=None, model="fake-lfm", sampling=None, **options):
        fake = FakeModel(script)
        index = demo.ChartIndex(PILOT, "dev")
        client = demo.ChatClient(
            base_url or fake.base_url, sampling=sampling, max_tokens=512
        )
        app = demo.DemoApp(index, client, model=model, **options)
        server = demo.make_server(app, "127.0.0.1", 0)
        serve(server)
        started.extend([fake.server, server])
        return Stack(f"http://127.0.0.1:{server.server_port}", app, fake)

    yield start
    for server in started:
        server.shutdown()
        server.server_close()


class Stack:
    def __init__(self, url, app, fake):
        self.url, self.app, self.fake = url, app, fake
        self.patient = app.index.listing()[0]

    def get(self, path):
        with urlopen(self.url + path, timeout=30) as response:
            return json.loads(response.read())

    def post(self, path, payload, headers=None):
        request = Request(
            self.url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urlopen(request, timeout=60) as response:
                return response.status, json.loads(response.read())
        except HTTPError as error:
            return error.code, json.loads(error.read())

    def fhir(self, method, path, body=None, session="s1", **headers):
        status, result = self.post(
            "/api/fhir",
            {
                "session": session,
                "patient": self.patient["id"],
                "method": method,
                "path": path,
                "body": body,
                **headers,
            },
        )
        assert status == 200, result
        return result

    def ask(self, question, **options):
        status, trace = self.post(
            "/api/ask",
            {
                "session": "s1",
                "patient": self.patient["id"],
                "question": question,
                **options,
            },
        )
        assert status == 200, trace
        return trace

    def view(self, path, **payload):
        """A chart-browsing endpoint (/api/chart or /api/resource) for session s1."""
        status, result = self.post(
            path, {"session": "s1", "patient": self.patient["id"], **payload}
        )
        assert status == 200, result
        return result

    def chart_records(self):
        """The patient's shard by reference, and the references the patient owns."""
        resources = {ref(r): r for r in load_jsonl(PILOT / self.patient["shard"])}
        owned = {
            k for k, r in resources.items() if demo.owner(r) == self.patient["ref"]
        }
        return resources, owned


def mrn_path(patient):
    return f"Patient?identifier={MRN_SYSTEM}|{patient['mrn']}"


def environment_system_prompt():
    env = load_environment(pilot=True, max_examples=1)
    return next(iter(env.taskset)).data.system_prompt


def environment_tools():
    """What the harness advertises: the default toolset's FastMCP listing."""
    server = FastMCP("schema")
    FhirTask.toolsets(FhirTaskConfig())[0].register(server)
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.inputSchema,
            },
        }
        for t in asyncio.run(server.list_tools())
    ]


def environment_response(patient, method, path):
    """The tool text an episode returns for this request: json.dumps(FhirStore.request)."""
    store = FhirStore(load_jsonl(PILOT / patient["shard"]), interface="v0.5")
    return json.dumps(store.request(method, path, None, {}), ensure_ascii=False)


def test_patients_carry_the_task_mrn_as_of_date_and_counts(stack):
    s = stack()
    patients = s.get("/api/patients")["patients"]
    tasks = load_jsonl(PILOT / "dev/tasks.jsonl")
    assert {p["id"] for p in patients} == {t["patient_id"] for t in tasks}
    for p in patients:
        dates = {t["snapshot_date"] for t in tasks if t["patient_id"] == p["id"]}
        assert p["as_of"] == max(
            d for d in dates if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d)
        )
        assert p["mrn"].startswith("SYN-")
        assert p["counts"]["Patient"] == 1 and sum(p["counts"].values()) == p["total"]
    config = s.get("/api/config")
    assert config["interface"] == "v0.5" and config["max_turns"] == 20
    assert config["max_tool_calls"] == FhirTaskConfig().max_calls
    assert s.get("/api/models") == {"models": ["fake-lfm"], "error": None}


def test_console_reads_through_fhirstore_and_sandboxes_writes(stack):
    s = stack()
    patient = s.patient
    shard = PILOT / patient["shard"]
    on_disk = hashlib.sha256(shard.read_bytes()).hexdigest()

    found = s.fhir("GET", mrn_path(patient))
    assert found["status"] == 200 and found["body"]["total"] == 1
    assert found["body"]["entry"][0]["fullUrl"] == patient["ref"]
    read = s.fhir("GET", patient["ref"])
    assert read["headers"]["ETag"] == 'W/"1"' and read["changes"] == 0
    assert s.fhir("GET", "metadata")["body"]["resourceType"] == "CapabilityStatement"
    bad = s.fhir("GET", f"Observation?subject={patient['ref']}")
    assert bad["status"] == 400
    assert "Observation supports" in bad["body"]["issue"][0]["diagnostics"]

    task = {
        "resourceType": "Task",
        "status": "requested",
        "intent": "order",
        "for": {"reference": patient["ref"]},
        "description": "Demo follow-up",
    }
    created = s.fhir("POST", "Task", task)
    assert created["status"] == 201 and created["changes"] == 1
    location = created["headers"]["Location"]
    assert s.fhir("GET", location)["status"] == 200
    # Other sessions, the cached shard and the file on disk never see the write.
    assert s.fhir("GET", location, session="s2")["status"] == 404
    assert location not in {
        f"Task/{r['id']}" for r in read_shard(str(shard)) if r["resourceType"] == "Task"
    }
    assert hashlib.sha256(shard.read_bytes()).hexdigest() == on_disk
    other = s.app.index.listing()[1]["ref"]
    refused = s.fhir("POST", "Task", {**task, "for": {"reference": other}})
    assert refused["status"] == 403

    status, reset = s.post("/api/reset", {"session": "s1", "patient": patient["id"]})
    assert status == 200 and reset["changes"] == 0
    assert s.fhir("GET", location)["status"] == 404


def test_agent_loop_runs_one_tool_call_then_answers(stack):
    s = stack()
    patient = s.patient
    path = mrn_path(patient)
    answer = {"birth_date": patient["birth_date"]}
    s.fake.script = [
        calls(
            tool_call({"method": "GET", "path": path}),
            reasoning="Resolve the MRN first.",
        ),
        final(answer, [patient["ref"]]),
    ]
    question = "When was this patient born?"
    trace = s.ask(question)

    assert trace["stop_reason"] == "final_answer" and trace["error"] is None
    assert [step["type"] for step in trace["steps"]] == [
        "assistant",
        "tool",
        "assistant",
    ]
    assert (trace["turns"], trace["tool_calls"], trace["chart_requests"]) == (2, 1, 1)
    first, tool, _ = trace["steps"]
    assert first["reasoning"] == "Resolve the MRN first."
    assert first["tool_calls"][0]["name"] == "fhir_request"
    assert tool["status"] == 200 and tool["refs"] == [patient["ref"]]
    assert "total 1" in tool["summary"] and not tool["truncated"]
    assert trace["final"]["answer"] == answer
    assert trace["final"]["evidence"] == [patient["ref"]]
    assert trace["final"]["format"] == "json" and trace["final"]["warnings"] == []
    # Not a suite question, so there is no gold; the one source was retrieved and cited.
    assert trace["task"] is None and tool["call"] == 1
    (source,) = trace["sources"]
    assert source["ref"] == patient["ref"] and source["label"] == patient["name"]
    assert (source["calls"], source["cited"], source["gold"]) == ([1], True, None)
    assert trace["usage"] == {
        "prompt_tokens": 200,
        "completion_tokens": 20,
        "total_tokens": 220,
    }
    assert trace["changes"] == [] and trace["seconds"] >= 0

    # The model saw the environment's own framing, schema and tool output.
    opening, follow_up = s.fake.requests
    assert opening["model"] == "fake-lfm" and opening["max_tokens"] == 512
    assert "tool_choice" not in opening  # as in the harness: the server default
    assert opening["messages"] == [
        {"role": "system", "content": environment_system_prompt()},
        {
            "role": "user",
            "content": f"{question}\nContext: patient MRN {patient['mrn']} (identifier "
            f"system {MRN_SYSTEM}); as-of date {patient['as_of']}, treated as today.",
        },
    ]
    assert opening["tools"] == environment_tools()
    assistant, result = follow_up["messages"][2:]
    assert assistant == {
        "role": "assistant",
        "tool_calls": [tool_call({"method": "GET", "path": path})],
        "reasoning_content": "Resolve the MRN first.",
    }
    assert result == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": environment_response(patient, "GET", path),
    }


def test_streamed_ask_emits_each_step_then_the_trace(stack):
    preset = demo.load_preset("lfm3-1.7b")["sampling"]
    s = stack(sampling=preset)
    s.fake.script = [
        calls(tool_call({"method": "GET", "path": s.patient["ref"]})),
        final({"ok": True}, [s.patient["ref"]]),
    ]
    request = Request(
        s.url + "/api/ask",
        data=json.dumps(
            {
                "session": "s1",
                "patient": s.patient["id"],
                "question": "Hi?",
                "stream": True,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        assert response.headers.get_content_type() == "application/x-ndjson"
        events = [json.loads(line) for line in response.read().decode().splitlines()]
    kinds = [e["event"] + ":" + e.get("step", {}).get("type", "") for e in events]
    assert kinds == [
        "start:",
        "model_call:",
        "step:assistant",
        "step:tool",
        "model_call:",
        "step:assistant",
        "done:",
    ]
    assert events[0]["trace"]["prompt"].startswith("Hi?\nContext: patient MRN ")
    trace = events[-1]["trace"]
    # Preset sampling (from configs/eval/models.json) rides along on every model call.
    assert all(
        {k: body[k] for k in preset} == preset and body["max_tokens"] == 512
        for body in s.fake.requests
    )
    assert trace["stop_reason"] == "final_answer" and trace["final"]["answer"] == {
        "ok": True
    }


def test_turn_and_chart_request_budgets_bound_a_run(stack):
    s = stack()
    s.fake.script = [
        lambda body: calls(
            tool_call(
                {"method": "GET", "path": s.patient["ref"]}, f"c{len(s.fake.requests)}"
            )
        )
    ] * 3
    trace = s.ask("Loop", max_turns=3, max_tool_calls=2)
    assert trace["stop_reason"] == "max_turns" and trace["final"] is None
    assert trace["turns"] == 3 and len(s.fake.requests) == 3
    statuses = [step["status"] for step in trace["steps"] if step["type"] == "tool"]
    assert statuses == [200, 200, 429]
    assert "budget exhausted" in trace["steps"][-1]["summary"]


def test_malformed_tool_calls_get_the_harness_and_fastmcp_errors(stack):
    s = stack()
    s.fake.script = [
        calls(
            tool_call("{not json", "a"),
            tool_call({"method": "GET"}, "b"),
            tool_call({"sql": "SELECT 1"}, "c", name="sql_query"),
        ),
        final({}, []),
    ]
    trace = s.ask("Anything?")
    assert trace["chart_requests"] == 0 and trace["tool_calls"] == 3
    replies = {
        m["tool_call_id"]: m["content"]
        for m in s.fake.requests[1]["messages"]
        if m["role"] == "tool"
    }
    assert replies["a"].startswith("error: invalid JSON in tool arguments")
    assert replies["b"].startswith(
        "Error executing tool fhir_request: 1 validation error"
    )
    assert "path" in replies["b"] and "Field required" in replies["b"]
    assert replies["c"] == "error: unknown tool 'sql_query'"
    assert all(step["error"] for step in trace["steps"] if step["type"] == "tool")


def test_agent_writes_land_in_the_session_sandbox(stack):
    s = stack()
    body = {
        "resourceType": "Task",
        "status": "requested",
        "intent": "order",
        "for": {"reference": s.patient["ref"]},
        "description": "Agent follow-up",
    }
    s.fake.script = [
        calls(tool_call({"method": "POST", "path": "Task", "body": body})),
        final({"task_created": True}, [s.patient["ref"]]),
    ]
    trace = s.ask("Create a follow-up task.")
    (change,) = trace["changes"]
    assert (change["method"], change["ref"]) == ("POST", "Task/created-00001")
    assert (change["verb"], change["noun"], change["label"]) == (
        "Created",
        "task",
        "Agent follow-up",
    )
    assert (
        s.fhir("GET", "Task/created-00001")["body"]["description"] == "Agent follow-up"
    )


def test_chart_overview_covers_the_whole_chart(stack):
    s = stack()
    resources, owned = s.chart_records()
    chart = s.view("/api/chart")
    assert chart["as_of"] == s.patient["as_of"] and chart["changes"] == 0
    groups = {(g["scope"], g["type"]): g for g in chart["groups"]}
    own = {kind: g["count"] for (scope, kind), g in groups.items() if scope == "own"}
    assert own == s.patient["counts"]
    # Shared records come in too: those the chart cites (Practitioner, Medication...)
    # and those pointing into it (Provenance).
    unowned = {k for k, r in resources.items() if demo.owner(r) is None}
    referenced = {t for k in owned for t in references(resources[k])} & unowned
    referencing = {k for k in unowned if set(references(resources[k])) & owned}
    referencing -= referenced
    scoped = {
        scope: {
            r["ref"]
            for (where, _), g in groups.items()
            if where == scope
            for r in g["records"]
        }
        for scope in ("referenced", "referencing")
    }
    assert scoped == {"referenced": referenced, "referencing": referencing}
    assert {r["ref"] for r in groups["referencing", "Provenance"]["records"]} == {
        k for k in referencing if k.startswith("Provenance/")
    }
    assert chart["total"] == len(owned) + len(referenced) + len(referencing)

    # Encounters newest first, each with the patient's records that point to it.
    starts = [e["start"] for e in chart["encounters"]]
    assert len(starts) == own["Encounter"] and starts == sorted(starts, reverse=True)
    for encounter in chart["encounters"]:
        pointing = Counter(
            resources[k]["resourceType"]
            for k in owned
            if encounter["ref"] in references(resources[k])
        )
        assert encounter["linked"] == dict(pointing)

    # Every report and note, each text/plain note decoded.
    documents = {d["ref"]: d for d in chart["documents"]}
    assert len(documents) == sum(own.get(kind, 0) for kind in demo.DOCUMENTS)
    for key, document in documents.items():
        record = resources[key]
        attachment = (record.get("content") or [{}])[0].get("attachment", {})
        if attachment.get("contentType") == "text/plain":
            text = base64.b64decode(attachment["data"]).decode()
            assert document["kind"] == "note"
            assert document["snippet"] == " ".join(text.split())[:240]
        if record["resourceType"] == "DiagnosticReport" and record.get("conclusion"):
            assert document["kind"] == "report"
            assert document["snippet"] == " ".join(record["conclusion"].split())[:240]


def test_resource_view_reads_records_and_follows_links_both_ways(stack):
    s = stack()
    resources, owned = s.chart_records()
    mine = [resources[k] for k in sorted(owned)]

    def links(view, side):
        return {(link["path"], link["ref"]) for link in view[side]}

    # DiagnosticReport -> result Observation -> specimen, with readable results.
    def measured(report):
        first = resources.get(next(references(report.get("result")), None), {})
        return "valueQuantity" in first and "specimen" in first

    report = next(
        r for r in mine if r["resourceType"] == "DiagnosticReport" and measured(r)
    )
    view = s.view("/api/resource", ref=ref(report))
    assert view["scope"] == "own" and view["type"] == "DiagnosticReport"
    result = report["result"][0]["reference"]
    assert ("result", result) in links(view, "outgoing")
    assert all(link["exists"] for link in view["outgoing"])
    observation = resources[result]
    quantity = observation["valueQuantity"]
    row = view["readable"]["results"][0]
    assert row["ref"] == result
    assert (
        row["value"]
        == f"{quantity['value']} {quantity.get('unit') or quantity['code']}"
    )
    back = s.view("/api/resource", ref=result)
    assert ("result", ref(report)) in links(back, "incoming")
    specimen = observation["specimen"]["reference"]
    assert ("specimen", specimen) in links(back, "outgoing")
    assert ("specimen", result) in links(
        s.view("/api/resource", ref=specimen), "incoming"
    )

    # Provenance -> target, from both ends.
    provenance = next(
        r
        for r in resources.values()
        if r["resourceType"] == "Provenance" and ref(report) in references(r["target"])
    )
    assert ("target", ref(provenance)) in links(view, "incoming")
    lineage = s.view("/api/resource", ref=ref(provenance))
    assert lineage["scope"] == "shared" and ("target", ref(report)) in links(
        lineage, "outgoing"
    )

    # MedicationAdministration -> MedicationRequest, from both ends.
    administration = next(
        r for r in mine if r["resourceType"] == "MedicationAdministration"
    )
    request = administration["request"]["reference"]
    assert ("request", request) in links(
        s.view("/api/resource", ref=ref(administration)), "outgoing"
    )
    assert ("request", ref(administration)) in links(
        s.view("/api/resource", ref=request), "incoming"
    )

    # A text/plain note decodes in full; its encounter is a fact and a link.
    note = next(
        r
        for r in mine
        if r["resourceType"] == "DocumentReference"
        and r.get("context", {}).get("encounter")
        and r["content"][0]["attachment"].get("contentType") == "text/plain"
    )
    view = s.view("/api/resource", ref=ref(note))
    attachment = view["readable"]["attachments"][0]
    data = note["content"][0]["attachment"]["data"]
    assert attachment["text"] == base64.b64decode(data).decode()
    encounter = note["context"]["encounter"][0]["reference"]
    facts = {fact["field"]: fact for fact in view["readable"]["facts"]}
    assert [link["ref"] for link in facts["context.encounter"]["refs"]] == [encounter]
    assert ("context.encounter", ref(note)) in links(
        s.view("/api/resource", ref=encounter), "incoming"
    )

    payload = {"session": "s1", "patient": s.patient["id"]}
    status, error = s.post("/api/resource", {**payload, "ref": "Observation?code=x"})
    assert status == 400 and "Type/id" in error["error"]
    status, error = s.post("/api/resource", {**payload, "ref": "Observation/nope"})
    assert status == 404 and "No Observation/nope" in error["error"]
    status, _ = s.post("/api/chart", {**payload, "patient": "nobody"})
    assert status == 404


def test_us_core_clinical_notes_display_from_the_sandbox(stack):
    """A MIMIC-tier note (US Core clinical-note DocumentReference) reads like any other."""
    s = stack()
    encounter = s.view("/api/chart")["encounters"][0]["ref"]
    text = "ADMISSION H&P - MEDICINE\nCC: Abdominal distension, SOB\n\nHPI: Synthetic."
    note = {
        "resourceType": "DocumentReference",
        "status": "current",
        "docStatus": "final",
        "type": {
            "coding": [
                {
                    "system": "http://loinc.org",
                    "code": "34117-2",
                    "display": "History and physical note",
                }
            ]
        },
        "category": [
            {
                "coding": [
                    {
                        "system": "http://hl7.org/fhir/us/core/CodeSystem/us-core-documentreference-category",
                        "code": "clinical-note",
                    }
                ]
            }
        ],
        "subject": {"reference": s.patient["ref"]},
        "date": "2180-06-26T12:00:00-05:00",
        "author": [{"display": "Rachel Okafor, MD"}],
        "description": "Admission History and Physical - Medicine",
        "context": {"encounter": [{"reference": encounter}]},
        "content": [
            {
                "attachment": {
                    "contentType": "text/plain; charset=utf-8",
                    "title": "Admission History and Physical - Medicine",
                    "data": base64.b64encode(text.encode()).decode(),
                }
            }
        ],
    }
    created = s.fhir("POST", "DocumentReference", note)
    assert created["status"] == 201, created["body"]
    key = created["headers"]["Location"]

    chart = s.view("/api/chart")
    assert chart["changes"] == 1 and chart["documents"][0]["ref"] == key  # newest first
    document = chart["documents"][0]
    assert document["label"] == note["description"] and document["kind"] == "note"
    assert document["authors"] == ["Rachel Okafor, MD"]
    assert document["encounter"]["ref"] == encounter
    assert document["snippet"] == " ".join(text.split())
    visit = next(e for e in chart["encounters"] if e["ref"] == encounter)
    assert visit["linked"]["DocumentReference"] >= 1

    view = s.view("/api/resource", ref=key)
    assert view["readable"]["attachments"][0]["text"] == text
    facts = {fact["field"]: fact for fact in view["readable"]["facts"]}
    assert facts["type"]["text"] == "History and physical note"
    assert facts["category"]["text"] == "clinical-note"
    assert facts["author"]["text"] == "Rachel Okafor, MD"
    assert facts["context.encounter"]["refs"][0]["ref"] == encounter
    incoming = s.view("/api/resource", ref=encounter)["incoming"]
    assert ("context.encounter", key) in {(i["path"], i["ref"]) for i in incoming}


def owned_of(s, kind):
    """The patient's own records of one type, from the source shard."""
    resources, owned = s.chart_records()
    return [resources[k] for k in sorted(owned) if resources[k]["resourceType"] == kind]


def coded(s, code):
    """The patient's Observations with this code, oldest first."""
    found = [
        o
        for o in owned_of(s, "Observation")
        if code in demo.code_set(o.get("code")) and "valueQuantity" in o
    ]
    return sorted(found, key=lambda o: o["effectiveDateTime"])


def test_summary_reads_the_patient_header_and_panels_from_the_chart(stack):
    s = stack()
    patient, resources = s.patient, s.chart_records()[0]
    summary = s.view("/api/summary")
    assert summary["as_of"] == patient["as_of"] and summary["changes"] == 0

    # What the chart does not record is reported as not recorded, never inferred.
    assert summary["allergies"] == {"items": [], "none_known": []}
    assert summary["code_status"] is None and summary["problems"] == []
    flags = [f for f in owned_of(s, "Flag") if f["status"] == "active"]
    assert [a["text"] for a in summary["alerts"]] == [f["code"]["text"] for f in flags]
    active = [m for m in owned_of(s, "MedicationRequest") if m["status"] == "active"]
    assert active and len(active) < len(owned_of(s, "MedicationRequest"))  # a draft
    assert [m["text"] for m in summary["medications"]] == [
        demo.medication_name(m, resources) for m in active
    ]

    # Labs: latest hemoglobin, the one before, the change, and a flag from a
    # typical adult range (these results carry no range or interpretation).
    *_, previous, latest = coded(s, demo.HEMOGLOBIN)
    row = next(r for r in summary["labs"] if r["code"] == demo.HEMOGLOBIN)
    assert (row["latest"]["ref"], row["previous"]["ref"]) == (
        ref(latest),
        ref(previous),
    )
    assert row["count"] == len(coded(s, demo.HEMOGLOBIN))
    value = latest["valueQuantity"]["value"]
    change = round(value - previous["valueQuantity"]["value"], 1)
    assert row["change"] == change
    assert row["trend"] == ("up" if change > 0 else "down" if change < 0 else "same")
    low, high = {"male": (13.5, 17.5), "female": (12.0, 15.5)}[patient["gender"]]
    expected = "H" if value > high else "L" if value < low else None
    assert (row["latest"]["flag"], row["latest"]["flag_source"]) == (
        expected,
        "typical range",
    )
    assert row["latest"]["range"] == f"{low}–{high} g/dL"

    # Vital signs: the latest reading of each kind.
    vitals = {v["kind"]: v for v in summary["vitals"]}
    assert {"pulse", "temperature", "weight"} <= set(vitals)
    assert vitals["pulse"]["latest"]["ref"] == ref(coded(s, "measured-pulse")[-1])

    # Visits and notes newest first; appointments after the as-of date, soonest first.
    assert summary["encounters"]["total"] == len(owned_of(s, "Encounter"))
    starts = [e["start"] for e in summary["encounters"]["recent"]]
    assert starts == sorted(starts, reverse=True)
    assert summary["documents"]["total"] == sum(
        len(owned_of(s, kind)) for kind in demo.DOCUMENTS
    )
    booked = [
        a
        for a in owned_of(s, "Appointment")
        if a["status"] == "booked" and a["start"][:10] >= patient["as_of"]
    ]
    upcoming = summary["appointments"]["upcoming"]
    assert booked and [a["ref"] for a in upcoming] == [
        ref(a) for a in sorted(booked, key=lambda a: a["start"])
    ]
    open_orders = [o for o in owned_of(s, "ServiceRequest") if o["status"] == "active"]
    assert {o["ref"] for o in summary["orders"]} == {ref(o) for o in open_orders}

    # Example questions in three voices, only where the chart can answer them.
    questions = {(q["voice"], q["question"]) for q in summary["suggestions"]}
    assert {voice for voice, _ in questions} == {"physician", "nurse", "clerical"}
    assert (
        "clerical",
        "Does this patient have a follow-up appointment booked?",
    ) in questions
    assert ("physician", "Hgb trend: last two values, up or down?") in questions
    assert not any("potassium" in q or "Cr " in q for _, q in questions)
    their = {"male": "his", "female": "her"}[patient["gender"]]
    assert ("nurse", f"When was {their} last hemoglobin, and what was it?") in questions


def test_summary_uses_the_records_own_flags_and_follows_sandbox_writes(stack):
    s = stack()
    me = {"reference": s.patient["ref"]}
    terminology = "http://terminology.hl7.org/CodeSystem/"

    def status(system, code):
        return {"coding": [{"system": terminology + system, "code": code}]}

    def result(code, name, value, unit, **extra):
        return {
            "resourceType": "Observation",
            "status": "final",
            "subject": me,
            "category": [status("observation-category", "laboratory")],
            "code": {
                "coding": [{"system": "http://loinc.org", "code": code}],
                "text": name,
            },
            "effectiveDateTime": "2025-04-02",
            "valueQuantity": {"value": value, "unit": unit},
            **extra,
        }

    def allergy(text, **extra):
        return {
            "resourceType": "AllergyIntolerance",
            "patient": me,
            "code": {"text": text},
            **extra,
        }

    records = [
        allergy(
            "Penicillin",
            clinicalStatus=status("allergyintolerance-clinical", "active"),
            criticality="high",
            reaction=[{"manifestation": [{"text": "Hives"}]}],
        ),
        allergy(
            "Latex",
            verificationStatus=status("allergyintolerance-verification", "refuted"),
        ),
        allergy("NKDA (No Known Drug Allergies)"),
        {
            "resourceType": "Condition",
            "subject": me,
            "code": {"text": "Community-acquired pneumonia"},
            "clinicalStatus": status("condition-clinical", "resolved"),
        },
        {"resourceType": "Condition", "subject": me, "code": {"text": "Heart failure"}},
        {
            "resourceType": "Observation",
            "status": "final",
            "subject": me,
            "code": {"text": "Code status"},
            "effectiveDateTime": "2025-04-01",
            "valueCodeableConcept": {"text": "DNR/DNI"},
        },
        # The record's interpretation decides; then its own reference range.
        result(
            "2823-3",
            "Potassium",
            5.9,
            "mmol/L",
            interpretation=[status("v3-ObservationInterpretation", "H")],
            referenceRange=[{"low": {"value": 3.5}, "high": {"value": 5.1}}],
        ),
        result(
            "2951-2",
            "Sodium",
            128,
            "mmol/L",
            referenceRange=[{"low": {"value": 136}, "high": {"value": 145}}],
        ),
    ]
    for record in records:
        created = s.fhir("POST", record["resourceType"], record)
        assert created["status"] == 201, created["body"]

    summary = s.view("/api/summary")
    assert summary["changes"] == len(records)
    (penicillin,) = summary["allergies"]["items"]  # the refuted allergy is gone
    assert (penicillin["text"], penicillin["criticality"], penicillin["reactions"]) == (
        "Penicillin",
        "high",
        ["Hives"],
    )
    assert [a["text"] for a in summary["allergies"]["none_known"]] == [
        "NKDA (No Known Drug Allergies)"
    ]
    assert [p["text"] for p in summary["problems"]] == ["Heart failure"]
    assert summary["code_status"]["text"] == "DNR/DNI"
    labs = {row["code"]: row["latest"] for row in summary["labs"]}
    assert (labs["2823-3"]["flag"], labs["2823-3"]["flag_source"]) == ("H", "record")
    assert (labs["2951-2"]["flag"], labs["2951-2"]["flag_source"]) == (
        "L",
        "record range",
    )
    their = {"male": "his", "female": "her"}[s.patient["gender"]]
    questions = {q["question"] for q in summary["suggestions"]}
    assert f"When was {their} last potassium and was it repleted?" in questions

    status_, reset = s.post("/api/reset", {"session": "s1", "patient": s.patient["id"]})
    assert status_ == 200 and s.view("/api/summary")["code_status"] is None


def test_answers_link_each_part_to_its_record_and_say_whether_they_check_out(stack):
    s = stack()
    patient = s.patient
    *_, previous, latest = coded(s, demo.HEMOGLOBIN)

    def value(o):
        quantity = o["valueQuantity"]
        return {
            "date": o["effectiveDateTime"][:10],
            "value": quantity["value"],
            "unit": quantity["unit"],
        }

    search = (
        f"Observation?patient={patient['id']}&code=http://loinc.org|718-7"
        "&_sort=-date&_count=2"
    )
    change = round(value(latest)["value"] - value(previous)["value"], 1)
    answer = {
        "latest": value(latest),
        "previous": value(previous),
        "change": change,
        "direction": "increased" if change > 0 else "decreased",
    }
    s.fake.script = [
        calls(
            tool_call({"method": "GET", "path": mrn_path(patient)}, "a"),
            tool_call({"method": "GET", "path": search}, "b"),
        ),
        final(answer, [patient["ref"], ref(latest), ref(previous)]),
    ]
    trace = s.ask("Hgb trend: last two values, up or down?")
    claims = {tuple(c["path"]): c for c in trace["final"]["claims"]}
    assert claims["latest",] == {
        "path": ["latest"],
        "sources": [ref(latest)],
        "cited": True,
    }
    assert claims["previous",]["sources"] == [ref(previous)]
    # Derived values match no record, so they link to none.
    assert claims["change",]["sources"] == [] and claims["direction",]["sources"] == []
    assert trace["final"]["shown"] == answer
    assert trace["verification"] == {
        "state": "verified",
        "supporting": [ref(latest), ref(previous)],  # the Patient only resolved the MRN
        "unchecked": [],
        "patient": True,
    }
    lookup, results = (step for step in trace["steps"] if step["type"] == "tool")
    assert (lookup["plain"], lookup["outcome"]) == (
        f"Looked up the patient by MRN {patient['mrn']}",
        "found 1",
    )
    assert results["plain"] == (
        "Searched results for Hemoglobin (718-7), newest first, at most 2"
    )
    assert results["outcome"] == f"found {len(coded(s, demo.HEMOGLOBIN))}"
    assert not lookup["write"] and trace["refused_changes"] == []

    # Prose answers are matched on the dates and numbers they state.
    s.fake.script = [
        calls(tool_call({"method": "GET", "path": search})),
        final(
            f"Last hemoglobin {value(latest)['value']} g/dL on {value(latest)['date']}.",
            [ref(latest)],
        ),
    ]
    trace = s.ask("When was his last hemoglobin?")
    assert trace["final"]["claims"][0]["sources"] == [ref(latest)]
    assert trace["verification"]["state"] == "verified"

    def state(reply, *script):
        s.fake.script = [*script, reply]
        return s.ask("Anything?")["verification"]

    assert state(final({"results": []}, [patient["ref"]]))["state"] == "not_found"
    assert state(final({"booked": True}, []))["state"] == "unsupported"
    partial = state(
        final({"latest": value(latest)}, [ref(latest), "Observation/made-up"]),
        calls(tool_call({"method": "GET", "path": search})),
    )
    assert partial["state"] == "partial" and partial["supporting"] == [ref(latest)]
    assert partial["unchecked"] == [
        {"ref": "Observation/made-up", "reason": "not in this chart"}
    ]
    unread = state(final({"latest": value(latest)}, [ref(latest)]))
    assert unread["unchecked"] == [
        {"ref": ref(latest), "reason": "not read in this run"}
    ]
    plain = {"role": "assistant", "content": "Her hemoglobin is fine."}
    assert state(plain)["state"] == "unreadable"


def test_chart_changes_and_refused_writes_read_in_plain_words(stack):
    s = stack()
    order = next(o for o in owned_of(s, "ServiceRequest") if o["status"] == "active")
    task = {
        "resourceType": "Task",
        "status": "requested",
        "intent": "order",
        "for": {"reference": s.patient["ref"]},
        "description": "Call about results",
    }
    s.fake.script = [
        calls(
            tool_call(
                {
                    "method": "PUT",
                    "path": ref(order),
                    "body": {**order, "status": "revoked"},
                    "if_match": 'W/"1"',
                },
                "a",
            ),
            tool_call({"method": "POST", "path": "Task", "body": task}, "b"),
            tool_call({"method": "DELETE", "path": ref(order)}, "c"),  # no If-Match
        ),
        final({"cancelled": True}, [ref(order)]),
    ]
    trace = s.ask("Cancel the open order and leave a follow-up task.")
    updated, created = trace["changes"]
    assert (updated["verb"], updated["noun"], updated["ref"]) == (
        "Updated",
        "order",
        ref(order),
    )
    assert updated["fields"] == [
        {"field": "status", "label": "Status", "before": "active", "after": "revoked"}
    ]
    assert (created["verb"], created["noun"], created["label"]) == (
        "Created",
        "task",
        "Call about results",
    )
    assert {
        "field": "status",
        "label": "Status",
        "before": None,
        "after": "requested",
    } in created["fields"]
    (refused,) = trace["refused_changes"]
    assert refused["status"] == 412 and refused["plain"].startswith(
        f"Tried to delete order “{order['code']['text']}”"
    )
    assert refused["outcome"].startswith("not saved")
    assert trace["sandbox_changes"] == 2


def test_requests_read_in_plain_words():
    patient = {"id": "p1", "ref": "Patient/p1", "mrn": "SYN-1"}
    task = {"resourceType": "Task", "id": "t1", "description": "Call back"}

    def words(arguments, refused=False):
        names = {"718-7": "Hemoglobin"}
        return demo.request_words(
            arguments, patient, names, {"Task/t1": task}, refused=refused
        )

    lookup = {"method": "GET", "path": f"Patient?identifier={MRN_SYSTEM}|SYN-1"}
    assert words(lookup) == "Looked up the patient by MRN SYN-1"
    search = (
        "Observation?patient=p1&code=http://loinc.org|718-7&status=final,corrected"
        "&date=le2023-06-14&_sort=-date&_count=2"
    )
    assert words({"method": "GET", "path": search}) == (
        "Searched results for Hemoglobin (718-7), with status final or corrected, "
        "dated on or before Jun 14, 2023, newest first, at most 2"
    )
    assert words({"method": "GET", "path": "metadata"}) == (
        "Checked which searches the chart supports"
    )
    assert (
        words({"method": "GET", "path": "Patient/p1"}) == "Opened the patient's record"
    )
    assert words({"method": "GET", "path": "Task/t1"}) == "Opened task “Call back”"
    create = {"method": "POST", "path": "Task", "body": {**task, "id": None}}
    assert words(create) == "Created a task “Call back”"
    assert words({"method": "DELETE", "path": "Task/t1"}, refused=True) == (
        "Tried to delete task “Call back”"
    )
    bundle = {"resourceType": "Bundle", "type": "transaction", "entry": [{}, {}]}
    assert words({"method": "POST", "path": "", "body": bundle}) == (
        "Saved 2 changes in one transaction"
    )
    assert words("GET everything") == "Sent a request the tool could not read"

    def outcome(method, status, body):
        return demo.outcome_words(
            method, status, json.dumps({"status": status, "body": body})
        )

    issue = {"resourceType": "OperationOutcome", "issue": [{"diagnostics": "bad date"}]}
    searchset = {"resourceType": "Bundle", "type": "searchset", "total": 0}
    assert outcome("GET", 200, searchset) == "found none"
    assert outcome("GET", 400, issue) == "the chart could not run it: bad date"
    assert outcome("GET", 429, issue).startswith("not run: the request limit")
    assert outcome("POST", 201, task) == "created"
    assert demo.outcome_words("GET", None, "error: unknown tool 'x'") == (
        "not run: unknown tool 'x'"
    )


def test_page_is_self_contained_with_the_clinical_layout(stack):
    s = stack()
    with urlopen(s.url + "/", timeout=30) as response:
        page = response.read().decode()
    # No CDN, no remote fonts or scripts: the page works offline.
    assert not re.search(r"(src|href)=\"(https?:)?//|@import|url\((https?:)?//", page)
    for region in (
        'id="banner"',  # patient header
        'id="summary"',  # clinical summary
        'id="ask-form"',
        'id="voice-clerical"',
        'id="advanced"',  # the technical views sit behind this toggle
        'class="tab adv" role="tab" id="tab-console"',
    ):
        assert region in page


def test_agent_sources_mark_retrieved_cited_and_gold_evidence(stack):
    s = stack()
    patient = s.patient
    resources = load_jsonl(PILOT / patient["shard"])
    record = next(
        r
        for r in resources
        if r["resourceType"] == "Patient" and r["id"] == patient["id"]
    )
    snapshots, _ = _patient_context(PILOT, "dev")
    chart = Chart(record, resources, patient["shard"], snapshots[patient["id"]])
    expected = compile_task(chart, "hemoglobin_change", "dev", "dev")
    gold = expected["gold"]["evidence"]
    series = [key for key in gold if key.startswith("Observation/")]
    search = f"Observation?patient={patient['id']}&code=http://loinc.org|718-7"
    s.fake.script = [
        calls(
            tool_call({"method": "GET", "path": mrn_path(patient)}, "a"),
            tool_call({"method": "GET", "path": search}, "b"),
        ),
        final(
            {"direction": "unchanged"},
            [patient["ref"], series[0], "Observation/made-up"],
        ),
    ]
    # A suite request in another of its wordings, without the contract, is still the task.
    trace = s.ask(CLINICAL.requests["hemoglobin_change"][2])
    task = trace["task"]
    assert (task["family"], task["suite"], task["id"]) == (
        "hemoglobin_change",
        CLINICAL.version,
        expected["id"],
    )
    assert task["gold"] == gold and task["gold_answer"] == expected["gold"]["answer"]
    assert [step["call"] for step in trace["steps"] if step["type"] == "tool"] == [1, 2]

    rows = {row["ref"]: row for row in trace["sources"]}
    returned = json.loads(environment_response(patient, "GET", search))["body"]["entry"]
    assert {e["fullUrl"] for e in returned} <= {
        k for k, r in rows.items() if r["calls"] == [2]
    }
    assert set(series) <= {e["fullUrl"] for e in returned}
    marks = {k: (r["calls"], r["cited"], r["gold"]) for k, r in rows.items()}
    assert marks[patient["ref"]] == ([1], True, True)
    assert marks[series[0]] == ([2], True, True)
    assert marks[series[1]] == ([2], False, True)  # gold the reply did not cite
    assert marks["Observation/made-up"] == ([], True, False)
    assert rows["Observation/made-up"]["exists"] is False
    other = [
        r for r in trace["sources"] if r["ref"] not in {*gold, "Observation/made-up"}
    ]
    assert all(r["gold"] is False and not r["cited"] for r in other)

    # A suite question this patient has no task for says why; nothing is marked gold.
    s.fake.script = [final({}, [patient["ref"]])]
    trace = s.ask(
        CLINICAL.requests["results_since_emergency_visit"][0],
        family="results_since_emergency_visit",
    )
    assert (
        trace["task"]["gold"] is None
        and trace["task"]["skipped"] == "no emergency visit"
    )
    assert [r["gold"] for r in trace["sources"]] == [None]


def test_prompt_framing_matches_compiled_clinical_tasks():
    index = demo.ChartIndex(PILOT, "dev")
    snapshots, _ = _patient_context(PILOT, "dev")
    for info in index.listing():
        resources = load_jsonl(PILOT / info["shard"])
        patient = next(
            r
            for r in resources
            if r["resourceType"] == "Patient" and r["id"] == info["id"]
        )
        chart = Chart(patient, resources, info["shard"], snapshots[info["id"]])
        task = compile_task(chart, "hemoglobin_change", "dev", "dev")
        request = task["prompt"].split("\n")[0]
        assert request in CLINICAL.requests["hemoglobin_change"]
        assert demo.user_prompt(info, request, "hemoglobin_change") == task["prompt"]
        # Without the contract: the free-text request the rubric set derives.
        free_text = re.split(r"\s*Answer contract:", task["prompt"])[0].strip()
        assert demo.user_prompt(info, request) == free_text


def test_unreachable_endpoint_is_reported_in_the_trace(stack):
    s = stack(base_url="http://127.0.0.1:9/v1")
    trace = s.ask("Anyone there?")
    assert trace["stop_reason"] == "error" and "Cannot reach" in trace["error"]


def test_cross_origin_and_non_json_posts_are_refused(stack):
    s = stack()
    payload = {"session": "s1", "patient": s.patient["id"], "path": "metadata"}
    status, _ = s.post("/api/fhir", payload, {"Origin": "http://evil.example"})
    assert status == 403
    request = Request(
        s.url + "/api/fhir",
        data=b"path=metadata",
        headers={"Content-Type": "text/plain"},
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request, timeout=30)
    assert error.value.code == 415
    status, result = s.post("/api/fhir", {**payload, "patient": "nobody"})
    assert status == 404 and "Unknown patient" in result["error"]


@pytest.mark.parametrize(
    "message,reasoning,text",
    [
        ({"content": '<think>plan</think>\n{"a": 1}'}, "plan", '{"a": 1}'),
        ({"content": 'plan</think>\n\n{"a": 1}'}, "plan", '{"a": 1}'),
        ({"content": "<think>cut off"}, "cut off", ""),
        ({"content": "{}", "reasoning": "r", "reasoning_content": "r"}, "r", "{}"),
    ],
)
def test_reasoning_is_split_from_the_reply(message, reasoning, text):
    assert demo.split_reasoning(message) == (reasoning, text)


def test_answer_reading_and_warnings():
    assert demo.read_answer('{"answer": 1, "evidence": []}') == (
        {"answer": 1, "evidence": []},
        "json",
    )
    assert demo.read_answer('```json\n{"a": 1}\n```')[1] == "fenced json"
    assert demo.read_answer('Here: {"a": 1} done')[1] == "embedded json"
    assert demo.read_answer("no json") == (None, "text")
    leaked = demo.final_answer("<tool_call>\n<function=fhir_request>", "stop")
    assert any("tool parser" in w for w in leaked["warnings"])
