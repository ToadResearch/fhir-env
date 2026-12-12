# lowbit: small, fast LFM3 inference (CPU and WebGPU)

Two runtimes for LiquidAI LFM3 1.7B GGUF files, and for every fine-tune of it, built for 1–4-bit weights:

- **`lfm3-rs/`**: a Rust CPU runtime. It needs no C/C++ code, uses AVX2 kernels for every GGUF format below,
  and places weights NUMA-aware. On the same cores it decodes 1.1–1.75× faster than llama.cpp on Zen 5
  (its AVX-512 against our AVX2), and 2–6× on NUMA-scattered Zen 3 allocations.
- **`webgpu/`**: WGSL kernels that read the GGUF blocks packed in VRAM, plus the full LFM3 decode graph. A Rust
  `wgpu` harness runs the same WGSL off-browser for parity checks and benchmarks.

Formats: Q1_0, Q2_0 (PrismML 1-bit / ternary), TQ2_0 (CPU only), Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q8_0, and
F16/BF16/F32 (CPU only). Any mix that `llama-quantize` writes for LFM3 loads unchanged.

Design and prior art: [DESIGN.md](DESIGN.md).

## CPU

```bash
cd lfm3-rs && cargo build --release
./target/release/lfm3 run model.gguf --tokenizer tokenizer.json -p "What is FHIR?" -n 128 -t 16
./target/release/lfm3 bench model.gguf -t 16 --prompt 64 --gen 128
./target/release/lfm3 kcheck model.gguf        # SIMD kernels vs scalar reference on real rows
./target/release/lfm3 logits model.gguf tokens.txt out.f32 --gen 64   # parity dump (llama.cpp: tools/dump_logits.cpp)
```

Environment knobs:

| Variable | Default | Effect |
|---|---|---|
| `LFM3_PLACE` | on | copy weights into per-thread slabs, first-touched by pinned threads (NUMA locality); `0` computes from the mmap |
| `LFM3_PIN` | on | pin worker i to the i-th CPU of the affinity mask |
| `LFM3_SPIN` | 200000 | spin iterations before a worker yields; use 0 on oversubscribed machines |
| `LFM3_SCALAR` | off | force the scalar reference kernels |
| `LFM3_EXACT` | off | float activations (dequantized weights): a slow reference without int8 activation rounding |
| `LFM3_PROFILE` | off | print time split: matvec / attention / activation prep |

## WebGPU

`webgpu/shaders/fmt_*.wgsl` define, per format, `chunk_dot(row, c)` (one 32-weight chunk dotted with x) and
`wval(row, i)`. `webgpu/src/wgsl.rs` assembles kernels from them (GEMV, fused q|k|v|gate GEMV, gate·up SwiGLU,
in_proj + short-conv step, embedding + norm), plus `qkrope.wgsl`, `attn.wgsl` and `argmax.wgsl`. The same
string assembly ports to JS. Each kernel uses at most 8 storage buffers and only core WGSL (no f16 or
subgroup extensions), so it runs under default WebGPU limits.

```bash
cd webgpu && cargo build --release
./target/release/lfm3-webgpu gemv model.gguf          # per-format parity vs CPU dequant + VRAM GB/s
./target/release/lfm3-webgpu bench model.gguf         # full greedy decode tok/s
./target/release/lfm3-webgpu parity model.gguf tokens.txt   # logits vs the CPU runtime
```

## License

MIT OR Apache-2.0. Formats and numerics follow llama.cpp/ggml (MIT); the kernels are written from the block
definitions, and no ggml code is copied.
