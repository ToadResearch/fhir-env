"""Spot-check GGUF-tokenizer ids (from `lfm3 textcheck --dump-ids`) against llama.cpp's llama-tokenize.

usage: python llama_spot.py <llama-tokenize> <gguf> <ids.jsonl> [n=20]
"""
import ast
import json
import subprocess
import sys

exe, gguf, dump = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 20
rows = [json.loads(l) for l in open(dump)]
# a fixed spread: the first ~half are hand-written edge cases (special tokens, unicode, whitespace), then FHIR JSON / random mixes
picks = [r for r in rows if r["text"]]
step = max(1, len(picks) // n)
picks = picks[::step][:n]
same = 0
for r in picks:
    # exact text: llama-tokenize unescapes \\t, \\n, \\' ... unless --no-escape
    out = subprocess.run([exe, "-m", gguf, "--stdin", "--no-escape", "--ids", "--no-bos", "--log-disable"], input=r["text"], capture_output=True, text=True)
    line = [l for l in out.stdout.splitlines() if l.startswith("[")]
    ids = ast.literal_eval(line[-1]) if line else None
    if ids == r["ids"]:
        same += 1
    else:
        print(f"DIFF text={r['text'][:80]!r}\n  ours  {r['ids'][:24]}\n  llama {ids[:24] if ids else out.stderr[-300:]}")
print(f"llama-tokenize: {same}/{len(picks)} identical")
