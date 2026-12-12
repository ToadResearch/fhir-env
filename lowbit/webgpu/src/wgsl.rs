//! WGSL generation. Format files (shaders/fmt_*.wgsl) define `chunk_dot` (one 32-weight chunk of a row
//! dotted with x) and `wval` (one weight). `seg` renames them, and the per-matrix helpers, with a suffix so
//! a kernel can read several matrices of different formats. The same string assembly works in JS.
use anyhow::{bail, Result};
use lfm3_rs::quant::*;

pub const COMMON: &str = include_str!("../shaders/common.wgsl");
const WEIGHTS: &str = include_str!("../shaders/weights.wgsl");
pub const QKROPE: &str = include_str!("../shaders/qkrope.wgsl");
pub const ATTN_TILE: &str = include_str!("../shaders/attn_tile.wgsl");
pub const ATTN_MERGE: &str = include_str!("../shaders/attn_merge.wgsl");
pub const SAMPLE1: &str = include_str!("../shaders/sample1.wgsl");
pub const SAMPLE2: &str = include_str!("../shaders/sample2.wgsl");

pub fn fmt_src(ty: u32) -> Result<&'static str> {
    Ok(match ty {
        Q2_0 => include_str!("../shaders/fmt_q2_0.wgsl"),
        Q1_0 => include_str!("../shaders/fmt_q1_0.wgsl"),
        Q2_K => include_str!("../shaders/fmt_q2_k.wgsl"),
        Q3_K => include_str!("../shaders/fmt_q3_k.wgsl"),
        Q4_K => include_str!("../shaders/fmt_q4_k.wgsl"),
        Q5_K => include_str!("../shaders/fmt_q5_k.wgsl"),
        Q6_K => include_str!("../shaders/fmt_q6_k.wgsl"),
        Q8_0 => include_str!("../shaders/fmt_q8_0.wgsl"),
        TQ2_0 => include_str!("../shaders/fmt_tq2_0.wgsl"),
        _ => bail!("no WGSL kernel for {} (supported: Q1_0 Q2_0 TQ2_0 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_0)", type_name(ty)),
    })
}

const RENAME: [&str; 12] = ["W", "BPR", "SOFF", "bt", "soa_scale", "chunk_dot", "chunk_deq", "wval", "smk", "sc3", "sc6", "i8x4"];

fn rename(src: &str, suf: &str) -> String {
    let mut out = String::with_capacity(src.len() + 256);
    let b = src.as_bytes(); let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' { // keep comments verbatim
            let e = src[i..].find('\n').map(|k| i + k).unwrap_or(b.len()); out.push_str(&src[i..e]); i = e; continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let s = i; while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            let id = &src[s..i]; out.push_str(id);
            if RENAME.contains(&id) { out.push_str(suf); }
            continue;
        }
        out.push(c as char); i += 1;
    }
    out
}

/// One weight matrix as seen by a kernel: storage binding `binding`, suffix `_{k}`.
#[derive(Clone, Copy)]
pub struct Seg { pub ty: u32, pub rows: usize, pub cols: usize, pub soff: usize }

pub fn seg_src(s: &Seg, k: usize, binding: usize) -> Result<String> {
    let (be, _) = block_shape(s.ty);
    let suf = format!("_{k}");
    Ok(format!("@group(0) @binding({binding}) var<storage, read> W{suf}: array<u32>;\nconst BPR{suf}: u32 = {}u;\nconst SOFF{suf}: u32 = {}u;\n{}\n{}\n",
        s.cols / be, s.soff, rename(WEIGHTS, &suf), rename(fmt_src(s.ty)?, &suf)))
}


/// rows per 64-thread workgroup: 4 for 2048-wide rows (16 threads x 4 chunks each), 1 for long rows such as
/// ffn_down's 7680 (64 threads x ~4 chunks), so every thread does a similar amount of work
pub fn rpw(cols: usize) -> usize { if cols >= 4096 { tuning("rpw_long", 1) } else { tuning("rpw_short", 4) } }

static TUNING: std::sync::Mutex<Vec<(String, usize)>> = std::sync::Mutex::new(Vec::new());
/// Experimental kernel settings for A/B runs (set before `GpuModel::load`): from `set_tuning` (the browser's
/// `tuning` option), else LFM3_<KEY> on native, else `default`. Keys: rpw_long, rpw_short (GEMV rows per
/// workgroup for >= 4096 / shorter rows; powers of two dividing 64), decode_rows (1 = decode with the
/// row-per-thread kernel instead of the GEMV).
pub fn tuning(key: &str, default: usize) -> usize {
    if let Some(v) = TUNING.lock().unwrap().iter().find(|(k, _)| k == key).map(|(_, v)| *v) { return v; }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(v) = std::env::var(format!("LFM3_{}", key.to_uppercase())).ok().and_then(|v| v.parse().ok()) { return v; }
    default
}
pub fn set_tuning(kv: Vec<(String, usize)>) { *TUNING.lock().unwrap() = kv; }

/// How many tokens a pass handles. `Fixed(n)`: tokens 0..n of the batch buffers, n from the step uniform
/// at run time (n <= nt). `Last`: only the last token of the pass (the head before sampling).
#[derive(Clone, Copy, PartialEq)]
pub enum Tokens { Batch(usize), Last }

const STEP_UNIFORM: &str = "@group(0) @binding(15) var<uniform> st: Step;\n";

/// Y[yoff_k + t * rows_k + r] = W_k X[t] for several matrices sharing the input X (token-major rows of COLS),
/// RPW rows per 64-thread workgroup. Each workgroup decodes its weight chunks once per token from cache.
pub fn gemv(segs: &[Seg], yoffs: &[usize], toks: Tokens) -> Result<String> {
    let cols = segs[0].cols;
    let (rpw, tpr) = (rpw(cols), 64 / rpw(cols));
    let nt = match toks { Tokens::Batch(n) => n, Tokens::Last => 1 };
    let mut s = format!("{COMMON}{STEP_UNIFORM}\n@group(0) @binding(0) var<storage, read> X: array<vec4<f32>>;\n@group(0) @binding(1) var<storage, read_write> Y: array<f32>;\nvar<workgroup> red: array<f32, 64>;\nconst NT: u32 = {nt}u;\n");
    for (k, g) in segs.iter().enumerate() { assert_eq!(g.cols, cols); assert_eq!(g.rows % rpw, 0); s += &seg_src(g, k, 2 + k)?; }
    let (xbase, n) = match toks { Tokens::Batch(_) => ("0u", "st.nt"), Tokens::Last => ("(st.nt - 1u)", "1u") };
    s += &format!("\n@compute @workgroup_size(64)\nfn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {{\n    let lt = li % {tpr}u;\n    let id = (wg.x + wg.y * nw.x) * {rpw}u + li / {tpr}u;\n    let n = min({n}, NT);\n    var acc: array<f32, NT>;\n    var yo = 0xffffffffu; var ys = 0u;\n");
    let mut start = 0;
    for (k, g) in segs.iter().enumerate() {
        let end = start + g.rows;
        // dec_const (tuning): one token -> constant accumulator index, no runtime-indexed private array
        let inner = if nt == 1 && tuning("dec_const", 1) == 1 { format!("xoff = {xbase} * {}u; acc[0] += chunk_dot_{k}(r, c);", cols / 4) }
            else { format!("for (var t = 0u; t < n; t++) {{ xoff = ({xbase} + t) * {}u; acc[t] += chunk_dot_{k}(r, c); }}", cols / 4) };
        s += &format!("    {}if (id < {end}u) {{ let r = id - {start}u; for (var c = lt; c < {}u; c += {tpr}u) {{ {inner} }} yo = {}u + r; ys = {}u; }}\n",
            if k == 0 { "" } else { "else " }, cols / 32, yoffs[k], g.rows);
        start = end;
    }
    s += &format!("    for (var t = 0u; t < NT; t++) {{\n        red[li] = acc[t];\n        workgroupBarrier();\n        for (var s = {}u; s > 0u; s >>= 1u) {{ if (lt < s) {{ red[li] += red[li + s]; }} workgroupBarrier(); }}\n        if (lt == 0u && yo != 0xffffffffu && t < n) {{ Y[yo + t * ys] = red[li]; }}\n        workgroupBarrier();\n    }}\n}}\n", tpr / 2);
    Ok(s)
}

/// act[t] = silu(W_gate x[t]) * (W_up x[t]): RPW rows of both matrices per workgroup, SiLU fused.
pub fn glu(gate: &Seg, up: &Seg, nt: usize) -> Result<String> {
    let n = gate.rows; let cols = gate.cols;
    let (rpw, tpr) = (rpw(cols), 64 / rpw(cols));
    let dc = nt == 1 && tuning("dec_const", 1) == 1;
    // glu_xs (tuning, decode only): stage X in workgroup memory once per workgroup; the format code reads Xw
    let xs = nt == 1 && cols <= 4096 && tuning("glu_xs", 0) == 1;
    let inner = if dc || xs { "xoff = 0u; a[0] += vec2<f32>(chunk_dot_0(r, c), chunk_dot_1(r, c));".to_string() }
        else { format!("for (var t = 0u; t < m; t++) {{ xoff = t * {}u; a[t] += vec2<f32>(chunk_dot_0(r, c), chunk_dot_1(r, c)); }}", cols / 4) };
    let (sg, su) = (seg_src(gate, 0, 2)?, seg_src(up, 1, 3)?);
    let (sg, su) = if xs { (sg.replace("X[xoff", "Xw[xoff"), su.replace("X[xoff", "Xw[xoff")) } else { (sg, su) };
    let stage = if xs { format!("var<workgroup> Xw: array<vec4<f32>, {}>;\n", cols / 4) } else { String::new() };
    let load = if xs { format!("for (var i = li; i < {}u; i += 64u) {{ Xw[i] = X[i]; }}\n    workgroupBarrier();\n    ", cols / 4) } else { String::new() };
    Ok(format!("{COMMON}{STEP_UNIFORM}\n@group(0) @binding(0) var<storage, read> X: array<vec4<f32>>;\n@group(0) @binding(1) var<storage, read_write> Y: array<f32>;\n{stage}{}{}
const NT: u32 = {nt}u;
var<workgroup> red: array<vec2<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let lt = li % {tpr}u;
    let r = wg.x * {rpw}u + li / {tpr}u;
    let m = min(st.nt, NT);
    var a: array<vec2<f32>, NT>;
    {load}if (r < {n}u) {{ for (var c = lt; c < {}u; c += {tpr}u) {{ {inner} }} }}
    for (var t = 0u; t < NT; t++) {{
        red[li] = a[t]; workgroupBarrier();
        for (var s = {}u; s > 0u; s >>= 1u) {{ if (lt < s) {{ red[li] += red[li + s]; }} workgroupBarrier(); }}
        if (lt == 0u && r < {n}u && t < m) {{ let g = red[li].x; Y[t * {n}u + r] = g / (1.0 + exp(-g)) * red[li].y; }}
        workgroupBarrier();
    }}
}}\n", sg, su, cols / 32, tpr / 2))
}

/// short-conv block front half: rows ch, D+ch, 2D+ch of in_proj (B, C, x) for every token, then the causal
/// conv over the pass's tokens in order (state carried in ST).
pub fn convproj(inp: &Seg, d: usize, l: usize, nt: usize) -> Result<String> {
    let inner = if nt == 1 && tuning("dec_const", 1) == 1 { format!("xoff = 0u; a[0] += vec3<f32>(chunk_dot_0(ch, c), chunk_dot_0({d}u + ch, c), chunk_dot_0({}u + ch, c));", 2 * d) }
        else { format!("for (var t = 0u; t < m; t++) {{ xoff = t * {}u; a[t] += vec3<f32>(chunk_dot_0(ch, c), chunk_dot_0({d}u + ch, c), chunk_dot_0({}u + ch, c)); }}", inp.cols / 4, 2 * d) };
    Ok(format!("{COMMON}{STEP_UNIFORM}\n@group(0) @binding(0) var<storage, read> X: array<vec4<f32>>;\n@group(0) @binding(1) var<storage, read_write> Y: array<f32>;\n{}
@group(0) @binding(3) var<storage, read> K: array<f32>;
@group(0) @binding(4) var<storage, read_write> ST: array<f32>;
const NT: u32 = {nt}u;
var<workgroup> red: array<vec3<f32>, 64>;
var<workgroup> bcx: array<vec3<f32>, NT>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let ch = wg.x;
    let m = min(st.nt, NT);
    var a: array<vec3<f32>, NT>;
    for (var c = li; c < {}u; c += 64u) {{ {inner} }}
    for (var t = 0u; t < NT; t++) {{
        red[li] = a[t]; workgroupBarrier();
        for (var s = 32u; s > 0u; s >>= 1u) {{ if (li < s) {{ red[li] += red[li + s]; }} workgroupBarrier(); }}
        if (li == 0u) {{ bcx[t] = red[0]; }}
        workgroupBarrier();
    }}
    if (li == 0u) {{
        let s0 = ch * {}u; let k0 = ch * {l}u;
        for (var t = 0u; t < m; t++) {{
            let bx = bcx[t].x * bcx[t].z;
            var acc = bx * K[k0 + {}u];
            for (var i = 0u; i < {}u; i++) {{ acc += ST[s0 + i] * K[k0 + i]; }}
            for (var i = 0u; i < {}u; i++) {{ ST[s0 + i] = ST[s0 + i + 1u]; }}
            ST[s0 + {}u] = bx;
            Y[t * {d}u + ch] = bcx[t].y * acc;
        }}
    }}
}}\n", seg_src(inp, 0, 2)?, inp.cols / 32, l - 1, l - 1, l - 1, l - 2, l - 2))
}


/// A prefill matmul kernel: one thread per weight row (`Rows`), or a workgroup tile of 64 rows x `bn` tokens
/// with `kc` 32-column chunks per K step staged in workgroup memory (`Tile`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kern { Rows, Tile { bn: usize, kc: usize, wide: bool }, Nat { bn: usize, wide: bool, half: bool } }
impl Kern {
    pub fn name(&self) -> String { match self { Kern::Rows => "rows".into(), Kern::Tile { bn, kc, wide } => format!("tile{bn}x{kc}{}", if *wide { "w" } else { "" }), Kern::Nat { bn, wide, half } => format!("nat{bn}{}{}", if *wide { "w" } else { "" }, if *half { "h" } else { "" }) } }
    /// workgroup memory the kernel needs (bytes)
    pub fn smem(&self) -> usize { match self { Kern::Rows => 0, Kern::Tile { bn, kc, .. } => kc * 32 * 16 * 16 + kc * 32 * bn * 4, Kern::Nat { bn, half, .. } => if *half { 128 * 8 * 8 + bn * 8 * 16 } else { (64 + bn) * 8 * 16 } } }
    /// tokens per workgroup
    pub fn tokens(&self, tn: usize) -> usize { match self { Kern::Rows => tn, Kern::Tile { bn, .. } | Kern::Nat { bn, .. } => *bn } }
    pub fn tile(bn: usize, kc: usize) -> Kern { Kern::Tile { bn, kc, wide: false } }
    pub fn parse(s: &str) -> Option<Kern> {
        if s == "rows" { return Some(Kern::Rows); }
        if s == "tile" { return Some(Kern::tile(32, 1)); }
        if let Some(b) = s.strip_prefix("nat") {
            let (half, b) = match b.strip_suffix('h') { Some(b) => (true, b), None => (false, b) };
            let (wide, b) = match b.strip_suffix('w') { Some(b) => (true, b), None => (false, b) };
            return Some(Kern::Nat { bn: b.parse().ok()?, wide, half });
        }
        let r = s.strip_prefix("tile")?; let (wide, r) = match r.strip_suffix('w') { Some(r) => (true, r), None => (false, r) };
        let (a, b) = r.split_once('x')?;
        Some(Kern::Tile { bn: a.parse().ok()?, kc: b.parse().ok()?, wide })
    }
}

/// Prefill GEMM tile: 128 threads, 64 rows x BN tokens, KC chunks (32 columns each) per K step. Each step the
/// threads dequantize 64 x KC chunks into workgroup memory and stage BN tokens of X; every thread then
/// accumulates 4 rows x (BN / 8) tokens in registers. Plain: Y[yoff_k + t * ys_k + r] = W_k X[t] over several
/// matrices sharing X. GLU (segs = [gate, up]): tile rows alternate gate/up so each thread's four rows are two
/// (gate, up) pairs, and Y[t * rows + r] = silu(gate) * up is formed in registers. Returns (source, row tiles);
/// dispatch row_tiles x ceil(nt / BN) workgroups.
pub fn gemm_tile(segs: &[Seg], yoffs: &[usize], ystrides: &[usize], glu: bool, bn: usize, kc: usize) -> Result<(String, usize)> {
    gemm_tile_split(segs, yoffs, ystrides, glu, bn, kc, 1, 1, 0, false)
}

/// `gemm_tile` with K split `ks` ways (`ntt` token tiles per pass); split k writes partial sums at
/// Y + k * pstride for the consumer to add (see `postnorm_parts`). Dispatch row_tiles x ntt x ks.
/// `wide`: 64 threads with an 8-row x (BN / 8)-token register tile each (two row quads), instead of 128 threads
/// with 4 rows; all 64 threads dequantize, then all stage X.
pub fn gemm_tile_split(segs: &[Seg], yoffs: &[usize], ystrides: &[usize], glu: bool, bn: usize, kc: usize, ks: usize, ntt: usize, pstride: usize, wide: bool) -> Result<(String, usize)> {
    let (nthr, ra) = if wide { (64usize, 2usize) } else { (128, 1) };
    let rq = 16 / ra;
    assert!(bn % 32 == 0 && (kc == 1 || kc == 2) && (!glu || ks == 1));
    let cols = segs[0].cols; let kch = cols / 32; assert!(kch % (kc * ks) == 0);
    let bq = bn / 4; let tj = bq / 8;
    let mut s = format!("{COMMON}{STEP_UNIFORM}\n@group(0) @binding(0) var<storage, read> X: array<vec4<f32>>;\n@group(0) @binding(1) var<storage, read_write> Y: array<f32>;\n");
    for (k, g) in segs.iter().enumerate() { assert_eq!(g.cols, cols); s += &seg_src(g, k, 2 + k)?; }
    let rt = if glu { segs[0].rows.div_ceil(32) } else { segs.iter().map(|g| g.rows.div_ceil(64)).sum() };
    let (mut dec, mut epi) = (String::new(), String::new());
    if glu {
        let n = segs[0].rows;
        dec += &format!("let r = tile * 32u + row / 2u; if (r < {n}u) {{ if (row % 2u == 0u) {{ w = chunk_deq_0(r, c0 + ch); }} else {{ w = chunk_deq_1(r, c0 + ch); }} }}");
        for a in 0..ra { for j in 0..tj {
            let (i0, i1, i2, i3) = (4 * a, 4 * a + 1, 4 * a + 2, 4 * a + 3);
            epi += &format!("    {{ let o0 = a{i0}_{j} / (vec4<f32>(1.0) + exp(-a{i0}_{j})) * a{i1}_{j}; let o1 = a{i2}_{j} / (vec4<f32>(1.0) + exp(-a{i2}_{j})) * a{i3}_{j};
      let r = tile * 32u + 2u * (rx + {}u); let tb = t0 + 4u * (ty + {}u);
      for (var e = 0u; e < 4u; e++) {{ let t = tb + e; if (t < n) {{ if (r < {n}u) {{ Y[t * {n}u + r] = o0[e]; }} if (r + 1u < {n}u) {{ Y[t * {n}u + r + 1u] = o1[e]; }} }} }} }}\n", rq * a, 8 * j);
        } }
    } else {
        let mut t0 = 0;
        epi += "    var rb = 0u; var rows = 0u; var yo = 0u; var ys = 0u;\n    ";
        for (k, g) in segs.iter().enumerate() {
            let t1 = t0 + g.rows.div_ceil(64);
            let els = if k == 0 { "" } else { " else " };
            dec += &format!("{els}if (tile < {t1}u) {{ let r = (tile - {t0}u) * 64u + row; if (r < {}u) {{ w = chunk_deq_{k}(r, c0 + ch); }} }}", g.rows);
            epi += &format!("{els}if (tile < {t1}u) {{ rb = (tile - {t0}u) * 64u; rows = {}u; yo = {}u + ksi * {pstride}u; ys = {}u; }}", g.rows, yoffs[k], ystrides[k]);
            t0 = t1;
        }
        epi += "\n";
        for i in 0..4 * ra { for j in 0..tj {
            epi += &format!("    {{ let r = rb + (rx + {}u) * 4u + {}u; let tb = t0 + 4u * (ty + {}u); if (r < rows) {{ for (var e = 0u; e < 4u; e++) {{ if (tb + e < n) {{ Y[yo + (tb + e) * ys + r] = a{i}_{j}[e]; }} }} }} }}\n", rq * (i / 4), i % 4, 8 * j);
        } }
    }
    let mut decl = String::new(); let mut fma = String::new();
    for a in 0..ra { fma += &format!("            let w{a} = ws4(k * 16u + rx + {}u);\n", rq * a); }
    for j in 0..tj {
        fma += &format!("            let x{j} = xs4(k * {bq}u + ty + {}u);\n", 8 * j);
        for i in 0..4 * ra { decl += &format!("    var a{i}_{j} = vec4<f32>(0.0);\n"); }
    }
    for a in 0..ra { for j in 0..tj { for (c, comp) in ["x", "y", "z", "w"].iter().enumerate() { fma += &format!("            a{}_{j} += w{a}.{comp} * x{j};\n", 4 * a + c); } } }
    s += &format!("
// scalar arrays: four threads fill the four lanes of one vec4 slot, and a per-component store into a shared vec4
// is a read-modify-write of the whole vector on Metal (a data race: garbage on Apple GPUs)
var<workgroup> Ws: array<f32, {wsz4}>; // [k][row quad][lane]
var<workgroup> Xs: array<f32, {xsz4}>; // [k][token quad][lane]
fn ws4(i: u32) -> vec4<f32> {{ let b = i * 4u; return vec4<f32>(Ws[b], Ws[b + 1u], Ws[b + 2u], Ws[b + 3u]); }}
fn xs4(i: u32) -> vec4<f32> {{ let b = i * 4u; return vec4<f32>(Xs[b], Xs[b + 1u], Xs[b + 2u], Xs[b + 3u]); }}
@compute @workgroup_size({nthr})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let id = wg.x + wg.y * nw.x;
    let tile = id % {rt}u; {split}
    let n = st.nt;
    if (t0 >= n) {{ return; }}
    let rx = li % {rq}u; let ty = li / {rq}u;
{decl}    for (var c0 = ksi * {kpart}u; c0 < (ksi + 1u) * {kpart}u; c0 += {kc}u) {{
        workgroupBarrier();
        // KC = 1: threads 0-63 dequantize while 64-127 stage X; KC = 2: all dequantize, then all stage X
        if ({seq}u == 1u || li < 64u) {{ for (var p = li; p < {np}u; p += {nthr}u) {{
            let row = p % 64u; let ch = p / 64u;
            var w: array<vec4<f32>, 8>;
            {dec}
            let q = row / 4u; let e = row % 4u; let kb = ch * 32u;
            for (var m = 0u; m < 8u; m++) {{ let v = w[m]; Ws[((kb + 4u * m) * 16u + q) * 4u + e] = v.x; Ws[((kb + 4u * m + 1u) * 16u + q) * 4u + e] = v.y; Ws[((kb + 4u * m + 2u) * 16u + q) * 4u + e] = v.z; Ws[((kb + 4u * m + 3u) * 16u + q) * 4u + e] = v.w; }}
        }} }}
        if ({seq}u == 1u || li >= 64u) {{ for (var u = li % {xstep}u; u < {nx}u; u += {xstep}u) {{
            let t = u / {m8}u; let m = u % {m8}u;
            var v = vec4<f32>(0.0);
            if (t0 + t < n) {{ v = X[(t0 + t) * {xr}u + c0 * 8u + m]; }}
            let q = t / 4u; let e = t % 4u;
            Xs[((4u * m) * {bq}u + q) * 4u + e] = v.x; Xs[((4u * m + 1u) * {bq}u + q) * 4u + e] = v.y; Xs[((4u * m + 2u) * {bq}u + q) * 4u + e] = v.z; Xs[((4u * m + 3u) * {bq}u + q) * 4u + e] = v.w;
        }} }}
        workgroupBarrier();
        for (var k = 0u; k < {kk}u; k++) {{
{fma}        }}
    }}
{epi}}}\n", wsz4 = kc * 32 * 16 * 4, xsz4 = kc * 32 * bq * 4, np = 64 * kc, nx = bn * kc * 8, m8 = kc * 8, xr = cols / 4, kk = kc * 32,
        kpart = kch / ks, seq = if kc == 2 || wide { 1 } else { 0 }, xstep = if kc == 2 || wide { nthr } else { 64 },
        split = if ks == 1 { format!("let t0 = (id / {rt}u) * {bn}u; let ksi = 0u;") }
                else { format!("let t0 = ((id / {rt}u) % {ntt}u) * {bn}u; let ksi = id / ({rt}u * {ntt}u);") });
    Ok((s, rt))
}

/// Prefill GEMM tile in natural layouts: W chunk rows [row][k] (an XOR swizzle on the vec4 index spreads banks)
/// and X [token][k], so staging is whole-vec4 copies (no transposing scalar stores). 128 threads, 64 rows x BN
/// tokens, one 32-column chunk per step: threads 0-63 dequantize one row each while 64-127 stage X; then each
/// thread forms 4 rows (rx + 16 i) x BN / 8 tokens (ty + 8 j) of vec4 dot products. GLU: tile rows 0-31 are
/// gate, 32-63 up, so thread rows i and i + 2 are a (gate, up) pair. Split-K as in `gemm_tile_split`.
pub fn gemm_nat(segs: &[Seg], yoffs: &[usize], ystrides: &[usize], glu: bool, bn: usize, ks: usize, ntt: usize, pstride: usize) -> Result<(String, usize)> {
    gemm_nat_w(segs, yoffs, ystrides, glu, bn, ks, ntt, pstride, false)
}

/// `gemm_nat`; `wide`: 64 threads with 8 rows (rx + 8 i) x BN / 8 tokens each (16 FMA per workgroup load instead
/// of ~11), all threads dequantizing (one row each) and then all staging X.
pub fn gemm_nat_w(segs: &[Seg], yoffs: &[usize], ystrides: &[usize], glu: bool, bn: usize, ks: usize, ntt: usize, pstride: usize, wide: bool) -> Result<(String, usize)> {
    gemm_nat_x(segs, yoffs, ystrides, glu, bn, ks, ntt, pstride, wide, false)
}

/// `gemm_nat_w`; `half`: the dequantized weight tile is staged as f16 (needs shader-f16), which lets a tile hold
/// 128 rows (256 threads: 128 dequantize, 128 stage X) in 16 KB of workgroup memory, so each staged X tile serves
/// twice the rows. Accumulation stays f32; weights are rounded to f16 (~1e-3 relative), so results are close to,
/// not identical with, the f32 kernels.
pub fn gemm_nat_x(segs: &[Seg], yoffs: &[usize], ystrides: &[usize], glu: bool, bn: usize, ks: usize, ntt: usize, pstride: usize, wide: bool, half: bool) -> Result<(String, usize)> {
    assert!(bn % 8 == 0 && (!glu || ks == 1) && !(wide && half));
    let bm = if half { 128usize } else { 64 };
    let (nthr, rpt, rq) = if wide { (64usize, 8usize, 8usize) } else { (2 * bm, 4, bm / 4) };
    let hb = bm / 2; // GLU: gate rows per tile (and up rows)
    let cols = segs[0].cols; let kch = cols / 32; assert!(kch % ks == 0);
    let tj = bn / 8;
    let mut s = format!("{}{COMMON}{STEP_UNIFORM}\n@group(0) @binding(0) var<storage, read> X: array<vec4<f32>>;\n@group(0) @binding(1) var<storage, read_write> Y: array<f32>;\n", if half { "enable f16;\n" } else { "" });
    for (k, g) in segs.iter().enumerate() { assert_eq!(g.cols, cols); s += &seg_src(g, k, 2 + k)?; }
    let rt = if glu { segs[0].rows.div_ceil(hb) } else { segs.iter().map(|g| g.rows.div_ceil(bm)).sum() };
    let (mut dec, mut epi) = (String::new(), String::new());
    if glu {
        let n = segs[0].rows;
        dec += &format!("let r = tile * {hb}u + (li % {hb}u); if (r < {n}u) {{ if (li < {hb}u) {{ w = chunk_deq_0(r, c); }} else {{ w = chunk_deq_1(r, c); }} }}");
        for h in 0..rpt / 2 { for j in 0..tj {
            epi += &format!("    {{ let r = tile * {hb}u + rx + {}u; let t = t0 + ty + {}u; if (r < {n}u && t < n) {{ let g = a{h}_{j}; Y[t * {n}u + r] = g / (1.0 + exp(-g)) * a{}_{j}; }} }}\n", rq * h, 8 * j, h + rpt / 2);
        } }
    } else {
        let mut t0 = 0;
        epi += "    var rb = 0u; var rows = 0u; var yo = 0u; var ys = 0u;\n    ";
        for (k, g) in segs.iter().enumerate() {
            let t1 = t0 + g.rows.div_ceil(bm);
            let els = if k == 0 { "" } else { " else " };
            dec += &format!("{els}if (tile < {t1}u) {{ let r = (tile - {t0}u) * {bm}u + li; if (r < {}u) {{ w = chunk_deq_{k}(r, c); }} }}", g.rows);
            epi += &format!("{els}if (tile < {t1}u) {{ rb = (tile - {t0}u) * {bm}u; rows = {}u; yo = {}u + ksi * {pstride}u; ys = {}u; }}", g.rows, yoffs[k], ystrides[k]);
            t0 = t1;
        }
        epi += "\n";
        for i in 0..rpt { for j in 0..tj {
            epi += &format!("    {{ let r = rb + rx + {}u; let t = t0 + ty + {}u; if (r < rows && t < n) {{ Y[yo + t * ys + r] = a{i}_{j}; }} }}\n", rq * i, 8 * j);
        } }
    }
    let mut decl = String::new(); let mut fma = String::new();
    for i in 0..rpt { for j in 0..tj { decl += &format!("    var a{i}_{j} = 0.0;\n"); } }
    for i in 0..rpt { fma += &format!("            let w{i} = {}(Ws[(rx + {}u) * 8u + sw]);\n", if half { "vec4<f32>" } else { "" }, rq * i); }
    for j in 0..tj { fma += &format!("            let x{j} = Xs[(ty + {}u) * 8u + m];\n", 8 * j); }
    // nat_fma (tuning, default 1): accumulate as one fma chain (4 ops) instead of a += dot() (mul + 3 fma + add)
    let chain = tuning("nat_fma", 1) == 1;
    for i in 0..rpt { for j in 0..tj {
        if chain { fma += &format!("            a{i}_{j} = fma(w{i}.w, x{j}.w, fma(w{i}.z, x{j}.z, fma(w{i}.y, x{j}.y, fma(w{i}.x, x{j}.x, a{i}_{j}))));\n"); }
        else { fma += &format!("            a{i}_{j} += dot(w{i}, x{j});\n"); }
    } }
    s += &format!("
var<workgroup> Ws: array<vec4<{wt}>, {wsz}>; // [row][k vec4, swizzled by row & 7]
var<workgroup> Xs: array<vec4<f32>, {xsz}>; // [token][k vec4]
@compute @workgroup_size({nthr})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let id = wg.x + wg.y * nw.x;
    let tile = id % {rt}u; {split}
    let n = st.nt;
    if (t0 >= n) {{ return; }}
    let rx = li % {rq}u; let ty = li / {rq}u; let rsw = rx & 7u;
{decl}    for (var c = ksi * {kpart}u; c < (ksi + 1u) * {kpart}u; c++) {{
        workgroupBarrier();
        if (li < {bm}u) {{
            var w: array<vec4<f32>, 8>;
            {dec}
            let sl = li & 7u;
            for (var m = 0u; m < 8u; m++) {{ Ws[li * 8u + (m ^ sl)] = vec4<{wt}>(w[m]); }}
        }}
        if ({wide}u == 1u || li >= {bm}u) {{
            for (var u = li % {nst}u; u < {nx}u; u += {nst}u) {{
                let t = u / 8u; let m = u % 8u;
                var v = vec4<f32>(0.0);
                if (t0 + t < n) {{ v = X[(t0 + t) * {xr}u + c * 8u + m]; }}
                Xs[u] = v;
            }}
        }}
        workgroupBarrier();
        for (var m = 0u; m < 8u; m++) {{
            let sw = m ^ rsw;
{fma}        }}
    }}
{epi}}}\n", xsz = bn * 8, nx = bn * 8, xr = cols / 4, kpart = kch / ks, wide = wide as u32,
        wt = if half { "f16" } else { "f32" }, wsz = bm * 8, nst = if wide { 64 } else { nthr - bm },
        split = if ks == 1 { format!("let t0 = (id / {rt}u) * {bn}u; let ksi = 0u;") }
                else { format!("let t0 = ((id / {rt}u) % {ntt}u) * {bn}u; let ksi = id / ({rt}u * {ntt}u);") });
    Ok((s, rt))
}

/// default tokens per thread in `gemm_rows` (see lib.rs GEMM_TN)
pub const TN_DEFAULT: usize = 16;

/// Prefill matmul with one thread per weight row: each 32-weight chunk is dequantized once into registers
/// and applied to TN tokens whose activations every lane of the warp reads at the same address (an L1
/// broadcast). No workgroup memory, no barriers, no reductions; the token loop is unrolled into named
/// accumulators so nothing is dynamically indexed. Same outputs as `gemm` (Plain or GLU); returns the source
/// and the number of 64-row tiles (dispatch row_tiles x ceil(nt / TN) workgroups).
pub fn gemm_rows(segs: &[Seg], yoffs: &[usize], ystrides: &[usize], glu: bool, tn: usize) -> Result<(String, usize)> {
    gemm_rows_split(segs, yoffs, ystrides, glu, 1, 1, 0, tn)
}

/// `gemm_rows` with the K dimension split `ks` ways for parallelism (`ntt` token tiles per pass): split k
/// writes its partial sums at Y + k * pstride, and the consumer adds the `ks` partials (see `postnorm`).
/// Dispatch row_tiles x ntt x ks workgroups.
pub fn gemm_rows_split(segs: &[Seg], yoffs: &[usize], ystrides: &[usize], glu: bool, ks: usize, ntt: usize, pstride: usize, tn: usize) -> Result<(String, usize)> {
    #[allow(non_snake_case)] let TN = tn;
    assert!(!glu || ks == 1);
    let cols = segs[0].cols; let xr = cols / 4; let kc = cols / 32;
    let mut s = format!("{COMMON}{STEP_UNIFORM}\n@group(0) @binding(0) var<storage, read> X: array<vec4<f32>>;\n@group(0) @binding(1) var<storage, read_write> Y: array<f32>;\n");
    for (k, g) in segs.iter().enumerate() { assert_eq!(g.cols, cols); s += &seg_src(g, k, 2 + k)?; }
    let rt = if glu { segs[0].rows.div_ceil(64) } else { segs.iter().map(|g| g.rows.div_ceil(64)).sum() };
    // x base (vec4 index) of each token of the tile, clamped to the last real token
    let mut xb = String::new();
    for t in 0..TN { xb += &format!("    let x{t} = min(t0 + {t}u, n - 1u) * {xr}u;\n"); }
    let dot = |w: &str, t: usize| -> String {
        (0..8).map(|m| format!("dot({w}[{m}], X[x{t} + cb + {m}u])")).collect::<Vec<_>>().join(" + ")
    };
    let body = |k: usize, accs: &[(&str, usize)]| -> String {
        // accs: (accumulator prefix, segment index) pairs decoded and accumulated per chunk
        let mut b = format!("        for (var c = ks * {kc}u / {ks}u; c < (ks + 1u) * {kc}u / {ks}u; c++) {{\n            let cb = c * 8u;\n");
        for (pre, sk) in accs { b += &format!("            let w{pre} = chunk_deq_{sk}(r, c);\n"); }
        for (pre, _) in accs { for t in 0..TN { b += &format!("            {pre}{t} += {};\n", dot(&format!("w{pre}"), t)); } }
        let _ = k;
        b + "        }\n"
    };
    let decl = |pre: &str| -> String { (0..TN).map(|t| format!("    var {pre}{t} = 0.0;\n")).collect() };
    let mut main = String::new();
    if glu {
        let n = segs[0].rows;
        main += &decl("g"); main += &decl("u");
        main += &format!("    let r = tile * 64u + li;\n    if (r < {n}u) {{\n{}", body(0, &[("g", 0), ("u", 1)]));
        for t in 0..TN { main += &format!("        if (t0 + {t}u < n) {{ Y[(t0 + {t}u) * {n}u + r] = g{t} / (1.0 + exp(-g{t})) * u{t}; }}\n"); }
        main += "    }\n";
    } else {
        main += &decl("a");
        let mut t0 = 0;
        for (k, g) in segs.iter().enumerate() {
            let t1 = t0 + g.rows.div_ceil(64);
            main += &format!("    {}if (tile < {t1}u) {{\n        let r = (tile - {t0}u) * 64u + li;\n        if (r >= {}u) {{ return; }}\n{}",
                if k == 0 { "" } else { "else " }, g.rows, body(k, &[("a", k)]));
            for t in 0..TN { main += &format!("        if (t0 + {t}u < n) {{ Y[{}u + ks * {pstride}u + (t0 + {t}u) * {}u + r] = a{t}; }}\n", yoffs[k], ystrides[k]); }
            main += "    }";
            t0 = t1;
        }
        main += "\n";
    }
    s += &format!("
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let id = wg.x + wg.y * nw.x;
    let tile = id % {rt}u; {split}
    let n = st.nt;
    if (t0 >= n) {{ return; }}
{xb}{main}}}\n", split = if ks == 1 { format!("let t0 = (id / {rt}u) * {TN}u; let ks = 0u;") }
        else { format!("let t0 = ((id / {rt}u) % {ntt}u) * {TN}u; let ks = id / ({rt}u * {ntt}u);") });
    Ok((s, rt))
}

/// in place: G[t * n + r] = silu(G[t * n + r]) * G[off + t * n + r] (gate and up from a two-segment GEMM)
pub fn silu_mul(n: usize, off: usize) -> String {
    format!("{COMMON}{STEP_UNIFORM}
@group(0) @binding(0) var<storage, read_write> G: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {{
    let i = gid.x + gid.y * nw.x * 256u;
    if (i >= st.nt * {n}u) {{ return; }}
    let g = G[i]; G[i] = g / (1.0 + exp(-g)) * G[{off}u + i];
}}\n")
}

/// prefill short-conv back half: BCX holds in_proj rows (B | C | x) per token (from `gemm`); the causal conv
/// over the pass's tokens in order, one thread per channel (state carried in ST).
pub fn conv(d: usize, l: usize) -> String {
    format!("{COMMON}{STEP_UNIFORM}
@group(0) @binding(0) var<storage, read> BCX: array<f32>;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> ST: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let ch = gid.x;
    if (ch >= {d}u) {{ return; }}
    let s0 = ch * {lm}u; let k0 = ch * {l}u;
    for (var t = 0u; t < st.nt; t++) {{
        let b = t * {d3}u;
        let bx = BCX[b + ch] * BCX[b + {d2}u + ch];
        var acc = bx * K[k0 + {lm}u];
        for (var i = 0u; i < {lm}u; i++) {{ acc += ST[s0 + i] * K[k0 + i]; }}
        for (var i = 0u; i < {lm2}u; i++) {{ ST[s0 + i] = ST[s0 + i + 1u]; }}
        ST[s0 + {lm2}u] = bx;
        Y[t * {d}u + ch] = BCX[b + {d}u + ch] * acc;
    }}
}}\n", lm = l - 1, lm2 = l - 2, d2 = 2 * d, d3 = 3 * d)
}

/// per token (one 256-thread workgroup each): x += post_norm(o); h = norm(x) * nw
pub fn postnorm(n: usize, eps: f32, has_post: bool) -> String { postnorm_parts(n, eps, has_post, 1, 0) }

/// `postnorm` where O holds `np` partial sums `ps` floats apart (a split-K matmul's output)
pub fn postnorm_parts(n: usize, eps: f32, has_post: bool, np: usize, ps: usize) -> String {
    format!("{COMMON}{STEP_UNIFORM}const N: u32 = {n}u; const EPS: f32 = {eps:e}; const HAS_POST: bool = {has_post};
const NP: u32 = {np}u; const PS: u32 = {ps}u;
fn ov(i: u32) -> f32 {{ var v = 0.0; for (var p = 0u; p < NP; p++) {{ v += O[p * PS + i]; }} return v; }}
@group(0) @binding(0) var<storage, read> O: array<f32>;
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(2) var<storage, read> PW: array<f32>;
@group(0) @binding(3) var<storage, read> NW: array<f32>;
@group(0) @binding(4) var<storage, read_write> H: array<f32>;
var<workgroup> red: array<f32, 256>;
fn total(li: u32, v: f32) -> f32 {{
    red[li] = v; workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {{ if (li < s) {{ red[li] += red[li + s]; }} workgroupBarrier(); }}
    let t = red[0]; workgroupBarrier(); return t;
}}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let b = wg.x * N;
    if (wg.x >= st.nt) {{ return; }}
    var ss = 0.0;
    for (var i = li; i < N; i += 256u) {{ let v = ov(b + i); ss += v * v; }}
    let r1 = select(1.0, inverseSqrt(total(li, ss) / f32(N) + EPS), HAS_POST);
    var sx = 0.0;
    for (var i = li; i < N; i += 256u) {{ let v = X[b + i] + ov(b + i) * r1 * select(1.0, PW[i], HAS_POST); X[b + i] = v; sx += v * v; }}
    let r2 = inverseSqrt(total(li, sx) / f32(N) + EPS);
    for (var i = li; i < N; i += 256u) {{ H[b + i] = X[b + i] * r2 * NW[i]; }}
}}\n")
}

/// per token: x = embedding row of TOK[t]; h = norm(x) * nw
pub fn embednorm(parts: &[Seg], eps: f32) -> Result<String> {
    let n = parts[0].cols;
    // the embedding may be split by rows into several buffers (bindings 4..): pick the part holding `tok`
    let mut pick = String::new(); let mut r0 = 0; let mut segs = String::new();
    for (k, p) in parts.iter().enumerate() {
        let r1 = r0 + p.rows;
        pick += &format!("    {}if (tok < {r1}u) {{ for (var i = li; i < N; i += 256u) {{ let v = wval_{k}(tok - {r0}u, i); X[b + i] = v; ss += v * v; }} }}\n", if k == 0 { "" } else { "else " });
        segs += &seg_src(p, k, 4 + k)?.replace("X[xoff", "Xv[xoff");
        r0 = r1;
    }
    Ok(format!("{COMMON}{STEP_UNIFORM}
const N: u32 = {n}u; const EPS: f32 = {eps:e};
@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> NW: array<f32>;
@group(0) @binding(2) var<storage, read_write> H: array<f32>;
@group(0) @binding(3) var<storage, read> TOK: array<u32>;
{segs}
var<private> Xv: array<vec4<f32>, 1>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    if (wg.x >= st.nt) {{ return; }}
    let b = wg.x * N; let tok = TOK[wg.x];
    var ss = 0.0;
{pick}    red[li] = ss; workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {{ if (li < s) {{ red[li] += red[li + s]; }} workgroupBarrier(); }}
    let r = inverseSqrt(red[0] / f32(N) + EPS);
    for (var i = li; i < N; i += 256u) {{ H[b + i] = X[b + i] * r * NW[i]; }}
}}\n"))
}
