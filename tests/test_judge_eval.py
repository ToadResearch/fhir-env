"""Judge test set construction, verdict parsing, agreement metrics and the client."""

import importlib.util
import json
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fhir_query_rl.protocol import parse_object
from fhir_query_rl.scoring import answer_equal

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load("build_judge_set", "scripts/build_judge_set.py")
judge_eval = load("judge_eval", "scripts/judge_eval.py")
# decision_judge.py imports judge_eval as its sibling module, as it does in the image.
sys.modules.setdefault("judge_eval", judge_eval)
decision = load("decision_judge", "scripts/decision_judge.py")

ANSWER = {
    "visit_date": "2023-06-14",
    "results": [
        {"date": "2023-06-14", "value": 11.1, "unit": "g/dL"},
        {"date": "2023-06-20", "value": 12, "unit": "g/dL"},
    ],
    "reviewed": True,
    "status": "final",
    "note": "corrected",
}


def test_corruptions_fail_and_equivalents_pass_the_scorer():
    wrong = build.corruptions(ANSWER, random.Random(3))
    assert {"date_off_by_one", "list_item_dropped", "boolean_flipped"} <= set(wrong)
    assert all(not answer_equal(ANSWER, w) for w in wrong.values())
    same = build.equivalents(ANSWER, ["Patient/1"])
    assert {"keys_reordered", "fenced", "integers_as_floats"} <= set(same)
    for text in same.values():
        assert answer_equal(ANSWER, parse_object(text, allow_fence=True)["answer"])


def test_verdict_parsing_prefers_the_json_verdict():
    assert judge_eval.parse('{"verdict": "incorrect"}') is False
    assert judge_eval.parse('Thinking... {"verdict": "correct"}') is True
    # A bare word fallback must not read "incorrect" as "correct".
    assert judge_eval.parse("The answer is incorrect.") is False
    assert judge_eval.parse("no verdict here") is None


def test_agreement_counts_missing_verdicts_as_errors():
    pairs = [(True, True), (True, None), (False, True), (False, False)]
    result = judge_eval.agreement(pairs)
    assert result["accuracy"] == 0.5 and result["missing"] == 0.25
    assert result["false_accept"] == 0.5 and result["false_reject"] == 0.5
    perfect = judge_eval.agreement([(True, True), (False, False)])
    assert perfect["kappa"] == 1.0


def test_client_grades_items_against_a_compatible_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = body["messages"][-1]["content"]
            verdict = "incorrect" if "WRONG" in text else "correct"
            reply = {
                "choices": [{"message": {"content": json.dumps({"verdict": verdict})}}],
                "usage": {"completion_tokens": 5},
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    items = [
        {
            "id": str(i),
            "set": "controlled",
            "transform": "t",
            "question": "q",
            "reference": {"a": 1},
            "candidate": text,
            "label": label,
        }
        for i, (text, label) in enumerate(
            [("fine", True), ("WRONG", False), ("WRONG", True)]
        )
    ]
    try:
        results = judge_eval.judge(
            items, f"http://127.0.0.1:{server.server_port}", "m", {}, concurrency=2
        )
    finally:
        server.shutdown()
    summary = judge_eval.summarize(items, results)
    assert summary["groups"]["all"]["accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["errors"] == 0 and summary["mean_completion_tokens"] == 5


def test_generative_and_decision_judges_share_the_packet_and_rules():
    item = {"question": "q", "reference": {"a": 1}, "candidate": "{}"}
    content = judge_eval.prompt(item)[1]["content"]
    assert content.startswith(judge_eval.packet(item))
    assert content.endswith(judge_eval.INSTRUCTIONS)
    assert judge_eval.INSTRUCTIONS.startswith(judge_eval.RULES)
    assert decision.QUESTION.endswith(judge_eval.RULES)


def test_decision_scores_report_auroc_and_a_held_out_threshold():
    assert decision.auroc([(True, 0.9), (False, 0.1)]) == 1.0
    assert decision.auroc([(True, 0.5), (False, 0.5)]) == 0.5
    assert decision.auroc([(True, 0.9)]) is None
    # Separable only above 0.5: the fitted threshold beats the default.
    pairs = [(True, 0.3 + i / 1000) for i in range(100)] + [
        (False, 0.1 + i / 1000) for i in range(100)
    ]
    calibrated = decision.calibrate(pairs)
    assert 0.1 < calibrated["threshold"] <= 0.3
    assert calibrated["held_out"]["accuracy"] == 1.0
    assert (
        judge_eval.agreement([(lab, p >= 0.5) for lab, p in pairs])["accuracy"] == 0.5
    )


def test_rubric_asks_one_criterion_per_field_plus_no_extra_keys():
    item = {"reference": {"b": [1, 2], "a": "x"}}
    criteria = decision.rubric(item)
    assert list(criteria) == ["field_0", "field_1", "no_extra_keys"]
    assert all(c["type"] == "noul" for c in criteria.values())
    assert '`a` equal to "x"' in criteria["field_0"]["instructions"]
    assert "`b` equal to [1, 2]" in criteria["field_1"]["instructions"]
    assert "`a`, `b`" in criteria["no_extra_keys"]["instructions"]


rubric_set = load("build_rubric_set", "scripts/build_rubric_set.py")


def test_rubric_facts_are_atomic_and_edits_flip_only_their_criteria():
    names = {"718-7": "Hemoglobin"}
    answer = {
        "visit_date": "2023-06-14",
        "labs": [
            {"code": "718-7", "date": "2023-06-20", "unit": "g/dL", "value": 12.8}
        ],
        "doses_not_given": [],
    }
    found = rubric_set.facts(answer, names, root="lab_review")
    assert [f["path"] for f in found] == ["lab_review", "labs", "doses_not_given"]
    assert found[2]["empty"]
    assert (
        rubric_set.criterion(found[0], names)
        == "The answer gives visit date as 2023-06-14."
    )
    nested = rubric_set.facts(
        {"change": -0.9, "latest": {"date": "2023-06-20", "unit": "g/dL", "value": 12.8}},
        names,
        root="hemoglobin_change",
    )
    assert [(f["path"], f.get("scalar")) for f in nested] == [
        ("hemoglobin_change", "change"),
        ("latest", None),
    ]
    text = rubric_set.criterion(found[1], names)
    assert "Hemoglobin (718-7)" in text and "12.8 g/dL" in text and "2023-06-20" in text
    empty = rubric_set.criterion(found[2], names)
    assert "documents no doses not given" in empty and "could not be found" in empty
    wrong = rubric_set.changed(found[1], random.Random(0))
    assert wrong["fields"]["value"] != 12.8
    moved = rubric_set.changed(found[0], random.Random(0))
    assert moved["fields"]["visit_date"] not in ("2023-06-14", None)
    edits = {
        e: (falses, extra, advice)
        for e, _, falses, extra, advice in rubric_set.candidates(
            found, names, random.Random(0)
        )
    }
    assert edits["complete"] == (set(), False, False)
    assert edits["add_invented_result"] == (set(), True, False)
    assert edits["add_advice"] == (set(), False, True)
    assert edits["refuse"][0] == {0, 1, 2}


def test_rubric_verdicts_parse_per_criterion_and_score_answers():
    ids = ["c1", "c2", "c3"]
    assert judge_eval.parse_rubric(
        'ok {"c1": true, "c2": false, "c3": "yes"}', ids
    ) == {
        "c1": True,
        "c2": False,
        "c3": None,
    }
    assert judge_eval.parse_rubric("no json", ids) == dict.fromkeys(ids)
    item = {
        "id": "a",
        "edit": "omit_fact",
        "rubric": [{"id": "c1", "kind": "fact"}, {"id": "c2", "kind": "no_advice"}],
        "labels": {"c1": False, "c2": True},
    }
    exact = judge_eval.summarize_rubric(
        [item], [{"id": "a", "verdicts": {"c1": False, "c2": True}}]
    )
    assert exact["groups"]["all"]["accuracy"] == 1.0 and exact["score_mae"] == 0.0
    lenient = judge_eval.summarize_rubric(
        [item], [{"id": "a", "verdicts": {"c1": True, "c2": True}}]
    )
    assert lenient["groups"]["kind:fact"]["false_accept"] == 1.0
    assert lenient["all_pass"]["false_accept"] == 1.0 and lenient["score_mae"] == 0.5


def test_rubric_items_use_the_rubric_prompt():
    item = {
        "question": "q",
        "candidate": "Hemoglobin 12.8 g/dL.",
        "rubric": [
            {"id": "c1", "kind": "fact", "text": "Reports hemoglobin 12.8 g/dL."}
        ],
    }
    content = judge_eval.rubric_prompt(item)[1]["content"]
    assert "- c1: Reports hemoglobin 12.8 g/dL." in content
    assert content.endswith(judge_eval.RUBRIC_RULES)
    # The decision model asks one yes/no question per written criterion.
    assert decision.questions(item, False, None) == {
        "c1": {"type": "noul", "instructions": "Reports hemoglobin 12.8 g/dL."}
    }
    assert decision.state(item).endswith("## Answer\nHemoglobin 12.8 g/dL.")
