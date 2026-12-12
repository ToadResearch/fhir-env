#!/usr/bin/env python3
"""Compare two all-position logit dumps (f32 [n_tok][n_vocab]) and two greedy generations.

usage: compare_logits.py REF.f32 OURS.f32 n_vocab REF_GEN.txt OURS_GEN.txt label
prints one JSON line: mean/max KL(ref||ours), top-1 agreement, max |dlogit|, greedy prefix match.
"""
import json, sys
import numpy as np

ref_p, ours_p, nv, rg, og, label = sys.argv[1:7]
nv = int(nv)
a = np.fromfile(ref_p, dtype=np.float32).reshape(-1, nv).astype(np.float64)
b = np.fromfile(ours_p, dtype=np.float32).reshape(-1, nv).astype(np.float64)
assert a.shape == b.shape, (a.shape, b.shape)

def logsoftmax(x):
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))

la, lb = logsoftmax(a), logsoftmax(b)
kl = (np.exp(la) * (la - lb)).sum(axis=1)
gen = lambda p: [int(t) for t in open(p).read().split("gen:")[-1].split()]
ga, gb = gen(rg), gen(og)
match = next((i for i, (x, y) in enumerate(zip(ga, gb)) if x != y), min(len(ga), len(gb)))
print(json.dumps({
    "label": label, "positions": int(a.shape[0]),
    "kl_mean": float(kl.mean()), "kl_p99": float(np.quantile(kl, 0.99)), "kl_max": float(kl.max()),
    "top1_agree": float((a.argmax(1) == b.argmax(1)).mean()),
    "max_abs_dlogit": float(np.abs(a - b).max()),
    "greedy_match": f"{match}/{len(ga)}",
}))
