#!/usr/bin/env python3
"""Bit-exact check: lfm3-rs scalar dequantization vs llama.cpp's gguf-py reference (gguf.quants.dequantize).

usage: dequant_check.py LFM3_BIN OUT_DIR model.gguf...   (one tensor per GGML type per file)
"""
import json, subprocess, sys
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

binary, out = sys.argv[1], sys.argv[2]
seen = set()
for path in sys.argv[3:]:
    r = GGUFReader(path)
    for t in r.tensors:
        ty = t.tensor_type
        if ty.name in seen or len(t.shape) < 2:
            continue
        seen.add(ty.name)
        f = f"{out}/deq-{ty.name}.f32"
        subprocess.run([binary, "dequant", path, t.name, f], check=True, capture_output=True)
        ours = np.fromfile(f, dtype=np.float32)
        ref = dequantize(t.data, ty).astype(np.float32).reshape(-1)
        print(json.dumps({"type": ty.name, "tensor": t.name, "file": path.split("/")[-1], "n": int(ref.size),
                          "bit_exact": bool(np.array_equal(ours.view(np.uint32), ref.view(np.uint32))),
                          "max_abs_diff": float(np.abs(ours.astype(np.float64) - ref).max())}), flush=True)
