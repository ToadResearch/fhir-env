#!/usr/bin/env python3
"""Join the CPU and GPU matrix outputs into one markdown table.
usage: matrix_table.py CPU_DIR GPU_DIR"""
import json, sys, os
cpu, gpu = sys.argv[1], sys.argv[2]
rd = lambda p: [json.loads(l) for l in open(p) if l.strip().startswith("{")] if os.path.exists(p) else []
ours = {d["model"]: d for d in rd(f"{cpu}/ours.jsonl")}
llama = {d["model"]: d for d in rd(f"{cpu}/llama.jsonl")}
par = {}
for d in rd(f"{cpu}/parity.jsonl"):
    par[d["label"].split(" ")[0] + ".gguf"] = d
gb = {d["model"]: d for d in rd(f"{gpu}/bench.jsonl")}
gp = {d["model"]: d for d in rd(f"{gpu}/parity.jsonl")}
print("| GGUF | file GB | CPU ours tok/s | CPU llama.cpp tok/s | CPU ours peak RSS MB | llama.cpp peak RSS MB | KL llama vs ours | GPU tok/s | GPU VRAM GB (total) | KL GPU vs CPU-exact | GPU greedy |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for m, o in ours.items():
    l = llama.get(m, {}); p = par.get(m, {}); g = gb.get(m, {}); q = gp.get(m, {})
    f = lambda v, fmt: (fmt % v) if isinstance(v, (int, float)) else "–"
    print(f"| {m.replace('lfm3-v0235-r32-s200-','').replace('.gguf','')} | {f(o.get('weight_gb'),'%.2f')} | {f(o.get('tg_tok_s'),'%.1f')} | {f(l.get('tg_tok_s'),'%.1f')} | "
          f"{f(o.get('peak_rss_mb'),'%.0f')} | {f(l.get('peak_rss_mb'),'%.0f')} | {f(p.get('kl_mean'),'%.3f')} | {f(g.get('tg_tok_s'),'%.0f')} | "
          f"{f(g.get('vram_total_gb'),'%.2f')} | {f(q.get('kl_mean_cpu_vs_gpu'),'%.1e')} | {q.get('greedy_match','–')} |")
