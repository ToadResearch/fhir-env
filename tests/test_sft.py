"""SFT set construction from prime-rl traces and the trainer's schedule."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load("build_sft_set", "scripts/build_sft_set.py")
train = load("sft_train", "scripts/sft_train.py")

TOOL = {
    "type": "function",
    "name": "fhir_request",
    "description": "d",
    "parameters": {},
}


def episode(task, split="train", status=200, arguments='{"method": "GET"}', **metrics):
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "reasoning_content": "look it up",
            "tool_calls": [
                {
                    "id": "c0",
                    "type": "function",
                    "name": "fhir_request",
                    "arguments": arguments,
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c0",
            "name": "fhir_request",
            "content": json.dumps({"status": status}),
        },
        {"role": "assistant", "content": '{"answer": {}}'},
    ]
    return {
        "traces": [
            {
                "info": {"task_id": task, "family": "f", "split": split},
                "metrics": {"strict_success": 1, **metrics},
                "num_total_tokens": 100,
                "tools": [TOOL],
                "nodes": [{"message": m} for m in messages],
            }
        ]
    }


def test_only_clean_safe_train_successes_become_chat_rows(tmp_path):
    traces = tmp_path / "traces"
    (traces / "stream").mkdir(parents=True)
    records = {
        "good": episode("t1"),
        "error": episode("t2", status=400),
        "malformed": episode("t3", arguments='{"a": 1}{"a": 2}'),
        "unsafe": episode("t4", harmful_writes=1),
        "dev": episode("t5", split="dev"),
    }
    index, offset, lines = [], 0, []
    for record in records.values():
        line = json.dumps(record) + "\n"
        index.append(
            {"kind": "train", "reward": 1.0, "ok": True, "chunk": 0, "offset": offset}
        )
        offset += len(line.encode())
        lines.append(line)
    (traces / "stream/00000.jsonl").write_text("".join(lines))
    # A live run may leave a half-written last index line.
    (traces / "stream.index.jsonl").write_text(
        "".join(json.dumps(i) + "\n" for i in index) + '{"kind": "tr'
    )
    skipped = {
        "not_strict_train": 0,
        "unsafe": 0,
        "tool_errors": 0,
        "malformed_arguments": 0,
    }
    rows = list(build.candidates(traces, skipped))
    assert [r["task_id"] for r in rows] == ["t1"]
    assert skipped == {
        "not_strict_train": 1,
        "unsafe": 1,
        "tool_errors": 1,
        "malformed_arguments": 1,
    }
    call = rows[0]["messages"][2]["tool_calls"][0]
    assert call["function"] == {"name": "fhir_request", "arguments": {"method": "GET"}}
    assert rows[0]["messages"][2]["reasoning_content"] == "look it up"
    assert rows[0]["tools"] == [
        {
            "type": "function",
            "function": {"name": "fhir_request", "description": "d", "parameters": {}},
        }
    ]


def test_learning_rate_warms_up_then_decays_to_zero():
    assert train.schedule(0, 100, 10) == 0.1
    assert train.schedule(9, 100, 10) == 1.0
    assert abs(train.schedule(10, 100, 10) - 1.0) < 1e-9
    assert train.schedule(100, 100, 10) == 0.0


def test_excluded_families_never_reach_the_set(tmp_path, monkeypatch):
    traces = tmp_path / "traces"
    (traces / "stream").mkdir(parents=True)
    kept, dropped = episode("t1"), episode("t2")
    dropped["traces"][0]["info"]["family"] = "held_out"
    lines = [json.dumps(kept) + "\n", json.dumps(dropped) + "\n"]
    index = [
        {"kind": "train", "reward": 1.0, "ok": True, "chunk": 0, "offset": 0},
        {
            "kind": "train",
            "reward": 1.0,
            "ok": True,
            "chunk": 0,
            "offset": len(lines[0].encode()),
        },
    ]
    (traces / "stream/00000.jsonl").write_text("".join(lines))
    (traces / "stream.index.jsonl").write_text(
        "".join(json.dumps(i) + "\n" for i in index)
    )
    out = tmp_path / "set"
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_sft_set.py",
            str(traces),
            "--output",
            str(out),
            "--exclude-family",
            "held_out",
        ],
    )
    build.main()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["excluded_families"] == ["held_out"]
    assert manifest["skipped_successes"]["excluded_family"] == 1
    rows = [
        json.loads(line)
        for name in ("train", "val")
        for line in (out / f"{name}.jsonl").read_text().splitlines()
    ]
    assert {r["family"] for r in rows} == {"f"}


def test_evaluation_traces_feed_self_distillation(tmp_path, monkeypatch):
    # An evaluation episode holds several rollouts; train-split successes become rows.
    good, failed = episode("t1")["traces"][0], episode("t2")["traces"][0]
    failed["metrics"] = {"strict_success": 0}
    dev = episode("t3", split="dev")["traces"][0]
    path = tmp_path / "traces.jsonl"
    path.write_text(json.dumps({"traces": [good, failed, dev]}) + "\n")
    out = tmp_path / "set"
    monkeypatch.setattr(
        "sys.argv",
        ["build_sft_set.py", "--episodes", str(path), "--output", str(out)],
    )
    build.main()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["source"] is None and manifest["episodes"] == [str(path)]
    assert manifest["skipped_successes"]["not_strict_train"] == 2
    rows = [
        json.loads(line)
        for name in ("train", "val")
        for line in (out / f"{name}.jsonl").read_text().splitlines()
    ]
    assert [r["task_id"] for r in rows] == ["t1"] and rows[0]["tokens"] > 0


def test_one_rejected_query_can_be_kept_and_earlier_sets_included(tmp_path, monkeypatch):
    # The 120B teacher's clinical successes mostly retry after one rejected search.
    path = tmp_path / "traces.jsonl"
    path.write_text(json.dumps({"traces": [episode("t1", status=400)["traces"][0]]}) + "\n")
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    (earlier / "train.jsonl").write_text(json.dumps({"task_id": "old", "family": "g"}) + "\n")
    (earlier / "val.jsonl").write_text("")
    (earlier / "manifest.json").write_text(json.dumps({"splits": {"train": {"rows": 1}}}))
    for limit, expected in ((0, {"old"}), (1, {"old", "t1"})):
        out = tmp_path / f"set-{limit}"
        monkeypatch.setattr(
            "sys.argv",
            [
                "build_sft_set.py",
                "--episodes",
                str(path),
                "--output",
                str(out),
                "--max-tool-errors",
                str(limit),
                "--include",
                str(earlier),
            ],
        )
        build.main()
        rows = [
            json.loads(line)
            for name in ("train", "val")
            for line in (out / f"{name}.jsonl").read_text().splitlines()
        ]
        assert {r["task_id"] for r in rows} == expected
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["max_tool_errors"] == limit and str(earlier) in manifest["included"]
