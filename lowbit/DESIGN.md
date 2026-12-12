# Low-bit LFM3 inference: design

Status: 2026-11-12, first prototype. Measured numbers live in [REPORT.md](REPORT.md).

## Goal

Make LiquidAI LFM3 1.7B, and every fine-tune or LoRA merge of it, small and fast on device:

- **WebGPU kernels** for 1-, 2- and 3-bit weights, kept packed in VRAM, with fast single-token decode.
- **A Rust CPU runtime** for LFM3 GGUF, covering the K-quants and the low-bit formats, with SIMD and threading
  tuned for decode.

Both are meant to be released publicly. The model code depends only on the architecture, not on a checkpoint,
so any LFM3-1.7B GGUF runs unchanged.

## What LFM3 1.7B needs (from llama.cpp b12098 `src/models/lfm3.cpp`, `lfm-base.cpp`)

| Part | Shape | Notes |
|---|---|---|
| Tied embedding / LM head | 128,000 × 2048 | 262M params, 15% of the model; at ≤2 bits it is 25–35% of the file |
| 13 short-conv layers (0, 1, 3, 5, …, 23) | in_proj 2048→6144, out_proj 2048→2048, depthwise causal conv L=7 | `y = C ⊙ conv(B ⊙ x)`; the decode state is 6 values per channel |
| 11 attention layers (2, 4, …, 22) | q 2048→2048, k/v 2048→512 (16 q heads, 4 kv heads, d=128), gate 2048→16, o 2048→2048 | q/k RMSNorm per head, NEOX RoPE; layers 4, 8, 12, 16, 20 use a 256-token sliding window (base 1e4); the others are full (base 1e6, `rope_freqs` factors = partial rotary 0.5); per-head output gate `sigmoid(W_g x)` |
| FFN, every layer | SwiGLU 2048→7680→2048 | 47M params per layer, 65% of the body |
| Norms | RMSNorm, eps 1e-5 | pre-norm plus sandwich post-norms (`post_attention_norm`, `post_ffw_norm`) |

Decode is one matrix-vector product per weight matrix: 24 × (FFN 3 + mixer 2–5) + the head ≈ 110 GEMVs per
token. Memory traffic is the weight bytes. Every bit per weight on the body costs 184 MB; the head is
262M × bpw.

## One codebase, three backends

One Cargo workspace (`lowbit/Cargo.toml`). The model code and every format definition are shared; the kernels
are per backend.

| Crate | Target | What it adds |
|---|---|---|
| `lfm3-rs` (lib) | everything, wasm32 included | GGUF reader (mmap or owned bytes), format layouts and llama.cpp-exact dequant, the LFM3 graph description |
| `lfm3-rs` (`lfm3` bin, feature `cli`) | native CPU | AVX2 kernels, NUMA slab placement, worker pool, tokenizer, CLI |
| `lfm3-gpu` (`webgpu/`, lib) | native GPU (wgpu: Vulkan, Metal, DX12) and browser | WGSL kernels and the fused decode graph. The API is async: `Gpu::new().await`, `GpuModel::step/decode(..).await` |
| `lfm3-gpu` (`lfm3-webgpu` bin) | native GPU | benchmark and parity harness |
| `lfm3-web` (`web/`) | wasm32 + browser WebGPU | wasm-bindgen API: `Lfm3.load(bytes)`, `prefill(ids)`, `decode(n)`, `reset()` |

The GPU and browser backends run the same WGSL, through the same Rust code. Only device creation differs:
`Backends::BROWSER_WEBGPU` on wasm32, and on native a blocking `device.poll` where the browser resolves the
map callback by itself. The wasm build is 1.6 MB. The CPU backend does not run WGSL. A WGSL-on-CPU path
(lavapipe or SwiftShader) would be several times slower than the int8 SIMD kernels, so the CPU keeps its own
kernels and shares only the formats and the graph.

Memory: the GGUF bytes are not kept twice.

- On CPU, each matrix is copied into its per-thread slab, and that matrix's file pages are released right
  away (`madvise(DONTNEED)`). Peak RSS is about the weights plus one tensor.
- In the browser, the file buffer is dropped once the weights are uploaded.
- The KV cache is f16 on both backends (packed `pack2x16float` pairs on WebGPU).

## Format choices

The weight format sets the size, and the kernel speed is mostly bytes per weight. Ranked candidates:

| Format | bpw | Block | Values | In llama.cpp CPU | In ggml-webgpu | Notes |
|---|---|---|---|---|---|---|
| **Q2_0** (PrismML) | 2.25 | 64, one f16 scale | {−1, 0, +1, +2}·d | yes | yes (MUL_MAT, merged 2026-10-22) | the "ternary plus one level" format Bonsai ships; trivially fast to unpack |
| **Q1_0** (PrismML) | 1.125 | 128, one f16 scale | ±d | yes | yes | binary; only usable after QAT |
| TQ2_0 | 2.06 | 256, one f16 scale | {−1, 0, +1}·d | yes | **no** (ours: yes) | BitNet-style ternary; strided packing |
| **Q2_K** | 2.625 | 256, 4-bit scales/mins per 16 | 0..3 affine | yes | yes | the PTQ 2-bit K-quant |
| **Q3_K** | 3.44 | 256, 6-bit scales per 16 | −4..3 | yes | yes | the PTQ 3-bit K-quant; Q3_K_M mixes it with Q4/Q5/Q6_K |
| Q4_K / Q5_K / Q6_K | 4.5 / 5.5 / 6.56 | 256 | – | yes | yes | needed for protected tensors in mixes (mixers, embedding) |
| IQ1/IQ2/IQ3 | 1.56–3.44 | 256, grid codebooks | – | yes | yes | lattice lookups; the vendored browser runtime repacks them to int8 or 4-bit LUTs in VRAM, so no saving there |

Decisions:

1. **Keep GGUF block formats as the storage and VRAM format.** A file from `llama-quantize` (or a QAT export)
   loads with no conversion, and parity against llama.cpp is exact by construction. For WebGPU, blocks whose
   size is not a multiple of 4 bytes (Q2_0, Q1_0, Q3_K, Q6_K) are split at load into a scale array plus a
   packed-bits array (structure of arrays). That keeps every bit and makes all reads aligned `u32` loads.
2. **First-class formats:** Q2_0, Q1_0, Q2_K, Q3_K, plus Q4_K/Q5_K/Q6_K/Q8_0/Q4_0 for mixed recipes and
   F32/F16/BF16 for reference runs (CPU only). TQ2_0 and Q8_0 run on both backends. Q2_0 at groups of 64 is
   the agreed ternary target (lfm3-quant trains its grid exactly), and Q1_0 at groups of 128 the 1-bit one.
3. **No IQ formats in the WebGPU path for now.** Their win over Q2_K/Q3_K is accuracy at equal size, and that
   needs codebook lookups per 8 weights. Worth a later kernel only if the quant session's KLD screen shows IQ
   clearly ahead at a size we would ship.
4. **The tied head:** decode reads the full head every token. With a 2-bit body the head at Q6_K is a third of
   the bytes, so recipes should drop it to Q4_K or below (lfm3-quant's ranked recipes 4 and 5). The runtimes
   accept any supported format there.

## Rust CPU runtime (`lfm3-rs/`)

Scope of the prototype: correct LFM3 decode for any GGUF made of the formats above, at llama.cpp-class
speed on x86 AVX2, with no C/C++ dependency. Layout:

| File | What |
|---|---|
| `gguf.rs` | GGUF v2/v3 reader over a prefaulted mmap (weights are used in place, no copy) |
| `quant.rs` | block layouts, scalar dequantization mirroring `ggml-quants.c`, int8 activation quantization (ggml `quantize_row_q8_K_ref`, one f32 scale per 256 values) |
| `kernels.rs` | row dot products: AVX2 kernels per format plus the scalar reference |
| `pool.rs` | persistent worker pool: one dispatch per fused matvec group |
| `model.rs` | LFM3 decode step, KV cache (f16, as llama.cpp's default), conv state |
| `main.rs` | `info`, `kcheck` (SIMD vs scalar on real rows), `dequant`, `logits` (parity dump), `bench`, `run` |

Kernel scheme (the same as ggml's CPU backend, written from the format definitions):

- Activations are quantized once per matvec, in parallel, in the format llama.cpp pairs with each weight
  type: Q8_K (per-256 scale and natural-order sums of each 16 values, `bsums`) for K-quants and TQ2_0;
  Q8_0 (per-32 fp16-rounded scale, per-32 sums) for Q8_0, Q4_0, Q2_0 and Q1_0. Using Q8_K everywhere was
  measurably coarser on LFM3, whose activations have outlier channels (Q8_0-weight KL vs llama.cpp
  0.021 → 0.007).
- Each format unpacks a 256-weight super-block into eight 32-byte registers of **unsigned** codes. One
  `maddubs` (u8 × i8 → i16 pairs) plus one `madd` against a vector holding the two 16-value scales gives
  Σ scale · Σ code · act. Code offsets (Q3_K −4, Q6_K −32, Q2_0 −1, Q4_0 −8) and K-quant mins come out of
  `bsums`, so the inner loop has no sign handling.
- Formats with small blocks (Q4_0, Q2_0, Q1_0) read the activations in a **permuted layout**, built once per
  matvec. A Q2_0 block's 16 bytes then unpack with four whole-register shifts (`(v >> 2j) & 3`), and Q1_0's
  with eight (`(v >> j) & 1`), instead of per-byte shuffles. Two blocks share one 256-bit register (one per
  128-bit lane), and their f16 scales are applied per lane in f32.
- Float weights (F32/F16/BF16) use f32 FMA, with activations rounded the way ggml does (bf16 for BF16
  weights), so a BF16 GGUF reproduces llama.cpp's BF16 run.

Threading and memory placement. The biggest single win was NUMA placement, not SIMD. Multi-socket/NPS4
EPYC nodes (8 NUMA domains, 2 memory channels each) often spread a cgroup/cpuset job across 5–7 domains.
Weights read from one mmap live on one node, so every thread streams them remotely (~22 tok/s on Q4_K_M).
Each thread now owns a contiguous slab holding its static row range of every matrix. The slab is allocated
with transparent huge pages and first-touched by that pinned thread, so its pages land on its own NUMA
domain, and matvecs use the same static split (~95 tok/s). llama.cpp's `--numa distribute` does not help
inside a restricted cpuset; it pins as if it owned the machine and degrades sharply.

Additional CPU runtime lessons:

- Decode is ~110 small GEMVs per token, so dispatch latency and any serial work matter more than the
  kernels' peak. One dispatch covers a fused group: q/k/v/gate together, FFN gate and up together with SiLU
  applied per row. Activation quantization is parallel too. Before those two changes, serial SiLU (libm
  `exp` over 7,680 values per layer) and serial quantization set an 8–10 ms floor per token, which capped
  1–2-bit models near 115 tok/s.
- Workers spin briefly, then yield, then sleep. On shared multi-tenant CPU nodes, aggressive spin-waiting
  can slow short inputs by 1.5–3×, so the spin count is a knob (`LFM3_SPIN`, `0` for oversubscribed nodes),
  as is pinning (`LFM3_PIN=1`).
- Runtime CPU-feature dispatch (AVX2/FMA/F16C at startup, scalar fallback) instead of compile-time
  `target-cpu`, so one binary runs across x86_64 CPU generations. Use a node-local `CARGO_TARGET_DIR`
  when building on parallel network filesystems to avoid linker mmap issues.
- No heavy ML framework: unfused CPU framework ops add substantial overhead on a 1.7B decoder, whereas
  the entire inference graph fits in a few hundred lines of Rust.

Next steps for the CPU runtime, in order of payoff: AVX-512 VNNI kernels (`vpdpbusd`, Zen 4/5), batched
prefill (unpack a weight block once for many tokens), an aarch64 NEON/`sdot` port (phones, Apple), a
tokenizer and chat template built in so the binary needs no `tokenizer.json`, and speculative decoding.

## WebGPU kernels (`webgpu/`)

Target: the browser demo's decode. A WebGPU GEMV is bound by VRAM bandwidth as soon as the weights are read
packed, so the win of 2-bit over Q4_K is up to the byte ratio (2.25 vs 4.5 bpw).

Kernel plan (as built):

- **Per format, two WGSL functions:** `chunk_dot(row, c)` (32 weights · x) and `wval(row, i)`. The host
  renames them per matrix, so one kernel reads several matrices of different formats, as the Q4_K_M mixes
  need. f32 activations live in a storage buffer (8–30 KB, cache-resident). A 64-thread workgroup computes 4
  rows for 2048-wide matrices (16 threads per row) or 1 row for 7680-wide ones. Weights are read as `u32` and
  decoded in registers; nothing is expanded in VRAM. Core WGSL only (no f16 or subgroup extensions).
- **Fused decode graph, 170 dispatches per token** (from 311): q|k|v|gate in one GEMV; gate·up with SwiGLU
  in one; in_proj with the short-conv step in one; residual add + sandwich post-norm + the next pre-norm in
  one; embedding + first norm in one; two-stage argmax.
- **Greedy decode stays on the GPU.** argmax writes the next token and position into a small storage buffer
  that the next step's embedding and RoPE read, so several tokens run per submit with one readback. A
  browser streams text the same way, a few tokens behind.
- **Q2_0:** each `u32` holds 16 weights, so one thread decodes 16 weights per load with shifts and masks and
  dots them with 16 activations. The scale is one f16 per 64 weights (stored as a separate packed `u32`
  array). Q1_0 is the same with 32 weights per `u32` (`select(-d, d, bit)`).
- **Q2_K / Q3_K / Q4_K / Q5_K / Q6_K:** one thread per 32-weight chunk, with the 16-group scales unpacked per
  chunk. Q3_K and Q6_K blocks are padded to 112/212 bytes for aligned words (+1–2%).
- The other ops of a decode step are small elementwise kernels (RMSNorm, RoPE + q/k norm, conv step,
  attention over the KV cache, SwiGLU, residual add). The harness runs the whole LFM3 decode on WebGPU so that
  tok/s is end to end, not just the GEMV.

Test harness: a Rust program on `wgpu` runs the same WGSL off-browser. It checks every kernel against the CPU
runtime's scalar dequantization (llama.cpp-exact), then times GEMVs and full decode over Vulkan/Metal.
Browser numbers come from the web test harness.

Relation to the other sessions:

- lfm3-webgpu grafts the webml-community Q3_K/Q2_K transcode kernels into the vendored minified bundle. That is
  the fast path for the current demo. These kernels are separate, readable source, and add the 1–2-bit
  formats no published bundle has (Q2_0, Q1_0 on our runtime family).
- lfm3-quant produces the candidate GGUFs (Q3_K mixes now, Q2_0 after QAT); both runtimes load them as-is.

## Prior art (survey 2026-11-12, sources linked)

PrismML and upstream llama.cpp:

- **Q1_0** (128 per block, fp16 d, LSB-first bits, ±d): x86 SIMD in [llama.cpp PR 21636](https://github.com/ggml-org/llama.cpp/pull/21636)
  (merged 2026-04-20), a dot product against Q8_0 activations. AVX2 Bonsai 1.7B: 74 tok/s decode on a
  Ryzen 7640HS.
- **Q2_0** (64 per block, codes {−1, 0, +1, +2}·d, Bonsai uses only ternary codes):
  - CPU NEON and scalar: [PR 24448](https://github.com/ggml-org/llama.cpp/pull/24448), 117 tok/s on an M4 Pro.
  - Metal: [PR 25419](https://github.com/ggml-org/llama.cpp/pull/25419), 246 tok/s.
  - CUDA: [PR 25707](https://github.com/ggml-org/llama.cpp/pull/25707), 531 tok/s on an L40S.
  - WebGPU: [PR 30914](https://github.com/ggml-org/llama.cpp/pull/30914), 14 → 95 tok/s on an RTX 3060 under Dawn.
  - The AVX-VNNI path is fork-only.
- **Bonsai 2 Hadamard:** [PR 29600](https://github.com/ggml-org/llama.cpp/pull/29600). `prism.hadamard` metadata, with
  a 1024-wide fast Walsh–Hadamard transform applied to activations.
- **PTQ1_0** (base-3 trits at group 128, 1.75 bpw): [PR 29672](https://github.com/ggml-org/llama.cpp/pull/29672), open,
  CPU only.
- **PQ2_0** is fork-only ([PrismML formats](https://docs.prismml.com/download/formats.md)).
- No PrismML vLLM PR was found.
- Models and demos: [Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo).

Lookup-table kernels:

- **BitNet.cpp** ([repo](https://github.com/microsoft/BitNet), MIT; [paper](https://arxiv.org/html/2502.11880)):
  - I2_S: 2-bit multiply-add.
  - TL1/TL2: 2 or 3 weights index a pshufb/tbl table of activation sums, 1.67–2 bpw.
  - Up to 6× over llama.cpp F16 on CPU; TL2 is 1.3–1.65× over TQ1_0.
- **T-MAC** ([repo](https://github.com/microsoft/T-MAC), MIT): bit-plane decomposition and LUTs over groups of 4
  activations, 4–5× over llama.cpp on BitNet-3B. Successor for NPUs: [T-MAN](https://arxiv.org/pdf/2511.11248v1).

Browser and GPU runtimes:

- **llama.cpp ggml-webgpu:**
  - Fused mat-vec on f32 activations ([`mul_mat_vec_acc.tmpl`](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-webgpu/wgsl-shaders/mul_mat_vec_acc.tmpl))
    for Q1_0, Q2_0, K-quants and IQ.
  - A q8_1 + `dot4I8Packed` path ([`mul_mat_vec_q_acc.tmpl`](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-webgpu/wgsl-shaders/mul_mat_vec_q_acc.tmpl)).
    For Q1_0 it spreads bits into bytes with a multiply by `0x00204081`; Q2_0 has no such path yet.
  - Always `enable f16`; optional subgroups.
  - [LlamaWeb](https://arxiv.org/html/2605.20706): Llama-3.2-1B Q4_K_M at ~52 tok/s on an M3 in Chrome.
- **MLC/WebLLM** ([quant formats](https://llm.mlc.ai/docs/compilation/configure_quantization.html),
  [paper](https://arxiv.org/abs/2412.15803), Apache-2.0): q3f16 is the lowest format.
- **onnxruntime-web:** `MatMulNBits` has a 2-bit dp4a path
  ([zero-point fix](https://app.semanticdiff.com/gh/microsoft/onnxruntime/commit/cb1849d37902851a10745899347ee16bdc5a7285)).
- **Transformers.js 4.1:** q1/q2 dtypes ([releases](https://github.com/huggingface/transformers.js/releases)).
- **wllama:** llama.cpp's WebGPU in the browser ([README](https://cdn.jsdelivr.net/npm/@wllama/wllama@3.8.1/README.md)).
- **0xBitNet:** I2_S BitNet in WGSL ([repo](https://github.com/m96-chan/0xBitNet), MIT).
- **Rust:** [candle quantized](https://github.com/huggingface/candle/tree/main/candle-core/src/quantized) has GGUF on
  CPU, CUDA and Metal but no wgpu. [burn 0.19](https://burn.dev/blog/release-0.19.0) has q2/q4 PTQ and no GGUF loader.

What this changes for us. Our formats match upstream exactly; the kernel ideas below are not adopted yet:

1. WGSL `dot4I8Packed` on q8 activations, the next step after f32-activation GEMV. It quarters ALU work in
   the bandwidth-bound regime of laptop and phone GPUs.
2. Subgroup reductions when the adapter has `subgroups`, with the current workgroup-memory fallback.
3. A TL2-style pshufb LUT kernel for ternary on CPU, if `maddubs` decoding becomes compute-bound.
4. FWHT support if a Hadamard-rotated checkpoint is ever trained. Not planned now (agreed with lfm3-quant).

## Earlier prior-art table

| Project | What it does | What we take |
|---|---|---|
| llama.cpp CPU (ggml-cpu, MIT) | K-quant and Q1_0/Q2_0 GEMV with int8 activations; LFM3 graph | the reference for numerics and the activation-quantization scheme; parity target |
| llama.cpp ggml-webgpu (MIT) | WGSL MUL_MAT for Q1_0, Q2_0, Q2_K, Q3_K and IQ; Q2_0 at 95 tok/s on a 1.7B (PR 30914) | dequant formulas; the speed bar for our WebGPU decode |
| PrismML Bonsai | 1-bit (Q1_0) and ternary (Q2_0) Qwen3 models, llama.cpp and WebGPU demos; Bonsai 2 adds a blockwise Hadamard rotation | the formats; the evidence that 2-bit agents work after QAT; Hadamard as a later option (needs an activation transform per GEMV) |
| webml-community LFM3 WebGPU runtime (Apache-2.0) | the demo's minified runtime; generic GEMV templates with q3_k/q2_k/lut2 branches | the browser integration path (lfm3-webgpu session) |
| candle (Apache-2.0/MIT) | Rust ML framework with GGUF k-quant matmul | considered as the CPU base; rejected for decode (unfused elementwise ops and threading overhead) |
| burn (Apache-2.0/MIT) | Rust framework with a wgpu backend and CubeCL kernels | WGSL through `wgpu` is the same path we use for the harness; we keep hand-written WGSL so the browser can load it with no build step |
| bitnet.cpp, T-MAC | LUT-based ternary/1-bit CPU kernels | the next CPU step for Q1_0/TQ2_0 if `maddubs` decoding turns out compute-bound |

## Licensing

- Our code: MIT OR Apache-2.0.
- Formats and numerics follow llama.cpp (MIT). No code is copied verbatim; the kernels are written from the
  block definitions. A NOTICE line credits ggml for the formats and the activation scheme.
- The webml-community kernels (user-approved) are not used here; the lfm3-webgpu session's graft carries them.
