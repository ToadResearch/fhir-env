#!/usr/bin/env python3
"""Browser run vs native: replay each turn's prompt ids natively (same engine, same sampling) and compare tokens.
usage: compare.py result.json lfm3-webgpu-binary model.gguf eos_id"""
import json, subprocess, sys, tempfile
res, binary, model, eos = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
r = json.load(open(res))
out = {"model": model.split("/")[-1], "runtime": r.get("runtime"), "load_ms": round(r.get("load_ms", 0)), "info": r.get("info"), "turns": []}
for i, t in enumerate(r["turns"]):
    d = t["debug"]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f: f.write(" ".join(map(str, d["prompt_ids"]))); path = f.name
    nat = subprocess.run([binary, "gen-ids", model, path, "--max", str(len(d["tokens"])), "--rep", "1.1", "--stop", eos],
                         capture_output=True, text=True).stdout.split()
    nat = [int(x) for x in nat]
    match = next((k for k, (a, b) in enumerate(zip(nat, d["tokens"])) if a != b), min(len(nat), len(d["tokens"])))
    m = t["message"]
    out["turns"].append({"turn": i + 1, "finish": t["finish_reason"], "prompt_tokens": t["usage"]["prompt_tokens"], "cached": t["usage"]["cached_tokens"],
        "completion": t["usage"]["completion_tokens"], "ttft_ms": round(t["timings"]["ttft_ms"]), "prefill_tok_s": round(t["timings"].get("prefill_tokens_per_second", 0)),
        "decode_tok_s": round(t["timings"]["tokens_per_second"], 1), "events": t["events"],
        "tool_calls": [c["function"] for c in m.get("tool_calls", [])], "content": (m.get("content") or "")[:160],
        "reasoning_chars": len(m.get("reasoning_content") or ""), "native_match": f"{match}/{len(d['tokens'])}"})
for k in ("sanity", "progress", "long", "cancel", "after_cancel", "first_load", "reload", "storage_usage_mb", "memory", "userAgent"):
    if k in r: out[k] = r[k]
print(json.dumps(out))
