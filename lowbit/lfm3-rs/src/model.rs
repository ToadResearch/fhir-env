//! LFM3 decoder (llama.cpp arch "lfm3", src/models/lfm3.cpp + lfm-base.cpp at b12098):
//! short-conv blocks (in_proj -> B*x -> causal depthwise conv (L=7) -> C*conv -> out_proj) and GQA
//! attention blocks (q/k RMSNorm, NEOX RoPE with per-layer base and optional rope_freqs, sliding window on
//! SWA layers, per-head sigmoid output gate), each followed by a SwiGLU FFN; optional sandwich norms.
use crate::attn;
use crate::gguf::{Gguf, TensorInfo};
use crate::kernels::{self, Prepared};
use crate::pool::Pool;
use crate::quant::{self, F32};
use anyhow::{bail, Context, Result};
use half::f16;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)]
pub struct W<'a> {
    pub ty: u32,
    pub cols: usize, // input length (ggml ne0)
    pub rows: usize, // output length (ggml ne1)
    pub row_bytes: usize,
    pub data: &'a [u8],
    /// NUMA placement: per-thread pointer to that thread's row range (see `Model::place`)
    pub parts: Parts,
}

#[derive(Clone, Copy)]
pub struct Parts(pub *const *const u8, pub usize);
unsafe impl Send for Parts {}
unsafe impl Sync for Parts {}
impl Parts { const NONE: Parts = Parts(std::ptr::null(), 0); }

/// rows of thread t out of n (static schedule, same split for placement and compute)
#[inline] pub fn part(t: usize, n: usize, rows: usize) -> (usize, usize) { (rows * t / n, rows * (t + 1) / n) }
impl<'a> W<'a> {
    fn from(g: &'a Gguf, t: &TensorInfo) -> Result<Self> {
        if !quant::supported(t.ty) { bail!("tensor {} has unsupported type {}", t.name, t.ty); }
        let cols = t.dims[0] as usize; let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
        Ok(W { ty: t.ty, cols, rows, row_bytes: quant::row_bytes(t.ty, cols), data: g.bytes(t), parts: Parts::NONE })
    }
    #[inline] pub fn row(&self, r: usize) -> &'a [u8] { &self.data[r * self.row_bytes..(r + 1) * self.row_bytes] }
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) { quant::dequant_row(self.ty, self.row(r), out) }
}

fn vecf(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("missing {name}"))?;
    let n: usize = t.dims.iter().product::<u64>() as usize;
    let mut v = vec![0f32; n];
    quant::dequant_row(t.ty, g.bytes(t), &mut v);
    Ok(v)
}

pub enum Mixer<'a> {
    Conv { in_proj: W<'a>, out_proj: W<'a>, kernel: Vec<f32> /* [d][L] */ },
    Attn { q: W<'a>, k: W<'a>, v: W<'a>, gate: W<'a>, o: W<'a>, q_norm: Vec<f32>, k_norm: Vec<f32>,
           n_kv: usize, swa: bool, base: f32, freq_factors: Option<Vec<f32>> },
}

pub struct Layer<'a> {
    pub attn_norm: Vec<f32>, pub ffn_norm: Vec<f32>,
    pub post_attn_norm: Option<Vec<f32>>, pub post_ffn_norm: Option<Vec<f32>>,
    pub mixer: Mixer<'a>,
    pub ffn_gate: W<'a>, pub ffn_up: W<'a>, pub ffn_down: W<'a>,
}

pub struct Config {
    pub n_embd: usize, pub n_ff: usize, pub n_head: usize, pub head_dim: usize, pub n_layer: usize,
    pub n_vocab: usize, pub eps: f32, pub l_cache: usize, pub n_swa: usize, pub n_rot: usize,
    pub bos: u32, pub eos: u32,
}

pub struct Model<'a> {
    pub cfg: Config,
    pub tok_embd: W<'a>,
    pub output: W<'a>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Layer<'a>>,
}

impl<'a> Model<'a> {
    pub fn load(g: &'a Gguf) -> Result<Self> {
        let arch = g.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "lfm3" { bail!("architecture {arch:?} is not lfm3"); }
        let ku = |k: &str| g.get(&format!("lfm3.{k}")).and_then(|v| v.as_u64()).with_context(|| format!("missing lfm3.{k}"));
        let kf = |k: &str| g.get(&format!("lfm3.{k}")).and_then(|v| v.as_f32()).with_context(|| format!("missing lfm3.{k}"));
        let n_layer = ku("block_count")? as usize;
        let n_embd = ku("embedding_length")? as usize;
        let n_head = ku("attention.head_count")? as usize;
        let head_dim = ku("attention.key_length")? as usize;
        let n_rot = ku("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim);
        let kv_arr: Vec<usize> = match g.get("lfm3.attention.head_count_kv") {
            Some(v) if v.as_arr().is_some() => v.as_arr().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
            Some(v) => vec![v.as_u64().unwrap() as usize; n_layer],
            None => bail!("missing head_count_kv"),
        };
        let swa_arr: Vec<bool> = g.get("lfm3.attention.sliding_window_pattern").and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) != 0).collect()).unwrap_or(vec![false; n_layer]);
        let base = kf("rope.freq_base")?;
        let base_swa = kf("rope.freq_base_swa").unwrap_or(base);
        let tok_embd = W::from(g, g.tensor("token_embd.weight").context("token_embd")?)?;
        let output = match g.tensor("output.weight") { Some(t) => W::from(g, t)?, None => tok_embd };
        let rope_freqs = if g.tensor("rope_freqs.weight").is_some() { Some(vecf(g, "rope_freqs.weight")?) } else { None };
        let opt = |n: String| -> Result<Option<Vec<f32>>> { if g.tensor(&n).is_some() { Ok(Some(vecf(g, &n)?)) } else { Ok(None) } };
        let wt = |n: String| -> Result<W<'a>> { W::from(g, g.tensor(&n).with_context(|| format!("missing {n}"))?) };
        let mut layers = vec![];
        for il in 0..n_layer {
            let p = |s: &str| format!("blk.{il}.{s}.weight");
            let mixer = if kv_arr[il] == 0 {
                Mixer::Conv { in_proj: wt(p("shortconv.in_proj"))?, out_proj: wt(p("shortconv.out_proj"))?,
                              kernel: vecf(g, &p("shortconv.conv"))? }
            } else {
                let swa = swa_arr.get(il).copied().unwrap_or(false);
                Mixer::Attn { q: wt(p("attn_q"))?, k: wt(p("attn_k"))?, v: wt(p("attn_v"))?, gate: wt(p("attn_gate"))?,
                    o: wt(p("attn_output"))?, q_norm: vecf(g, &p("attn_q_norm"))?, k_norm: vecf(g, &p("attn_k_norm"))?,
                    n_kv: kv_arr[il], swa, base: if swa { base_swa } else { base },
                    freq_factors: if swa { None } else { rope_freqs.clone() } }
            };
            layers.push(Layer {
                attn_norm: vecf(g, &p("attn_norm"))?, ffn_norm: vecf(g, &p("ffn_norm"))?,
                post_attn_norm: opt(p("post_attention_norm"))?, post_ffn_norm: opt(p("post_ffw_norm"))?,
                mixer, ffn_gate: wt(p("ffn_gate"))?, ffn_up: wt(p("ffn_up"))?, ffn_down: wt(p("ffn_down"))?,
            });
        }
        let l_cache = ku("shortconv.l_cache")? as usize;
        let cfg = Config {
            n_embd, n_ff: ku("feed_forward_length")? as usize, n_head, head_dim, n_layer,
            n_vocab: tok_embd.rows, eps: kf("attention.layer_norm_rms_epsilon")?, l_cache,
            n_swa: ku("attention.sliding_window").unwrap_or(0) as usize, n_rot,
            bos: g.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            eos: g.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
        };
        Ok(Model { cfg, tok_embd, output, output_norm: vecf(g, "output_norm.weight")?, layers })
    }

    fn matvec_weights_mut(&mut self) -> Vec<&mut W<'a>> {
        let mut v: Vec<&mut W<'a>> = vec![];
        for l in self.layers.iter_mut() {
            match &mut l.mixer {
                Mixer::Conv { in_proj, out_proj, .. } => { v.push(in_proj); v.push(out_proj); }
                Mixer::Attn { q, k, v: vv, gate, o, .. } => { v.push(q); v.push(k); v.push(vv); v.push(gate); v.push(o); }
            }
            v.push(&mut l.ffn_gate); v.push(&mut l.ffn_up); v.push(&mut l.ffn_down);
        }
        v.push(&mut self.output);
        v
    }

    /// NUMA-aware placement: every thread gets one contiguous slab holding its static row range of every
    /// matrix, allocated and first-touched by that (pinned) thread so the pages land on its memory node.
    /// Matvecs then run with the same static split. Memory: one extra copy of the weights (anonymous).
    pub fn place(&mut self, pool: &Pool, g: &Gguf) {
        let n = pool.n;
        let ws: Vec<(u32, usize, usize, usize, usize)> = self.matvec_weights_mut().iter()
            .map(|w| (w.ty, w.rows, w.row_bytes, w.data.as_ptr() as usize, w.data.len())).collect();
        // per-thread byte offsets of each matrix inside the thread's slab
        let mut offs = vec![vec![0usize; ws.len()]; n]; let mut sizes = vec![0usize; n];
        for t in 0..n { let mut o = 0; for (i, &(_, rows, rb, _, _)) in ws.iter().enumerate() {
            offs[t][i] = o; let (r0, r1) = part(t, n, rows); o += (r1 - r0) * rb; o = o.div_ceil(64) * 64; } sizes[t] = o; }
        // reserve every slab untouched (no memory yet); pages are placed by the first touch below
        let slabs: Vec<usize> = (0..n).map(|t| unsafe { alloc_slab(sizes[t].max(4096)) } as usize).collect();
        // one matrix at a time, then drop its file pages: peak memory stays ~1x the weights
        let range = |i: usize| unsafe { std::slice::from_raw_parts(ws[i].3 as *const u8, ws[i].4) };
        if !ws.is_empty() { g.prefetch(range(0)); }
        for (i, &(_, rows, rb, src, len)) in ws.iter().enumerate() {
            if i + 1 < ws.len() { g.prefetch(range(i + 1)); }
            pool.run(|t, _| {
                let (r0, r1) = part(t, n, rows);
                unsafe { std::ptr::copy_nonoverlapping((src as *const u8).add(r0 * rb), (slabs[t] as *mut u8).add(offs[t][i]), (r1 - r0) * rb); }
            });
            g.release(unsafe { std::slice::from_raw_parts(src as *const u8, len) });
        }
        for (i, w) in self.matvec_weights_mut().into_iter().enumerate() {
            let ptrs: Vec<*const u8> = (0..n).map(|t| (slabs[t] + offs[t][i]) as *const u8).collect();
            let leaked: &'static [*const u8] = Box::leak(ptrs.into_boxed_slice());
            w.parts = Parts(leaked.as_ptr(), n);
        }
    }

    /// one token's embedding: from the placed head when it is the tied embedding (its file pages are released)
    fn embed(&self, tok: usize, out: &mut [f32]) {
        let w = &self.output;
        if w.parts.1 > 0 && std::ptr::eq(w.data.as_ptr(), self.tok_embd.data.as_ptr()) {
            let n = w.parts.1;
            let t = (0..n).find(|&t| { let (a, b) = part(t, n, w.rows); tok >= a && tok < b }).unwrap();
            let (r0, _) = part(t, n, w.rows);
            let row = unsafe { std::slice::from_raw_parts((*w.parts.0.add(t)).add((tok - r0) * w.row_bytes), w.row_bytes) };
            quant::dequant_row(w.ty, row, out);
        } else { self.tok_embd.dequant_row(tok, out); }
    }

    pub fn weight_bytes(&self) -> usize {
        let mut s = self.tok_embd.data.len();
        if !std::ptr::eq(self.output.data.as_ptr(), self.tok_embd.data.as_ptr()) { s += self.output.data.len(); }
        for l in &self.layers {
            s += l.ffn_gate.data.len() + l.ffn_up.data.len() + l.ffn_down.data.len();
            match &l.mixer {
                Mixer::Conv { in_proj, out_proj, .. } => s += in_proj.data.len() + out_proj.data.len(),
                Mixer::Attn { q, k, v, gate, o, .. } => s += q.data.len() + k.data.len() + v.data.len() + gate.data.len() + o.data.len(),
            }
        }
        s
    }
}

/// Per-sequence state: KV cache (f16, like llama.cpp's default) and conv state.
pub struct State {
    pub pos: usize,
    kv: Vec<(Vec<f16>, Vec<f16>)>,  // per layer: [pos][n_kv*head_dim]
    conv: Vec<Vec<f32>>,            // per layer: [d][L-1], oldest first
    max_ctx: usize,
    // scratch
    x: Vec<f32>, h: Vec<f32>, bcx: Vec<f32>, y: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, g: Vec<f32>,
    att: Vec<f32>, o: Vec<f32>, ff_g: Vec<f32>,
    pe: Prepared, pf: Prepared,
    pub logits: Vec<f32>,
    /// prefill scratch for up to BATCH tokens (allocated on first use)
    batch: Option<Box<Batch>>,
}

/// tokens per batched prefill pass on the CPU
pub const BATCH: usize = 32;

/// token-major scratch for `Model::forward` / `step_batch`
pub struct Batch { x: Vec<f32>, h: Vec<f32>, bcx: Vec<f32>, y: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, g: Vec<f32>,
               att: Vec<f32>, o: Vec<f32>, ff: Vec<f32>, pe: Vec<Prepared>, pf: Vec<Prepared>, logits: Vec<f32> }
impl Batch {
    fn new(c: &Config) -> Self {
        let (d, n, qd) = (c.n_embd, BATCH, c.n_head * c.head_dim);
        Batch { x: vec![0.; n * d], h: vec![0.; n * d], bcx: vec![0.; n * 3 * d], y: vec![0.; n * d], q: vec![0.; n * qd],
                k: vec![0.; n * d], v: vec![0.; n * d], g: vec![0.; n * c.n_head], att: vec![0.; n * qd], o: vec![0.; n * d],
                ff: vec![0.; n * c.n_ff], pe: (0..n).map(|_| Prepared::new(d.max(qd))).collect(), pf: (0..n).map(|_| Prepared::new(c.n_ff)).collect(), logits: vec![] }
    }
}

impl State {
    pub fn new(m: &Model, max_ctx: usize) -> Self {
        let c = &m.cfg;
        let kv = m.layers.iter().map(|l| match &l.mixer {
            Mixer::Attn { n_kv, .. } => (Vec::with_capacity(max_ctx.min(4096) * n_kv * c.head_dim), Vec::with_capacity(max_ctx.min(4096) * n_kv * c.head_dim)),
            _ => (vec![], vec![]),
        }).collect();
        let conv = m.layers.iter().map(|l| match &l.mixer { Mixer::Conv { .. } => vec![0f32; c.n_embd * (c.l_cache - 1)], _ => vec![] }).collect();
        let d = c.n_embd;
        State { pos: 0, kv, conv, max_ctx,
            x: vec![0.; d], h: vec![0.; d], bcx: vec![0.; 3 * d], y: vec![0.; d], q: vec![0.; c.n_head * c.head_dim],
            k: vec![0.; d], v: vec![0.; d], g: vec![0.; c.n_head], att: vec![0.; c.n_head * c.head_dim], o: vec![0.; d],
            ff_g: vec![0.; c.n_ff],
            pe: Prepared::new(d), pf: Prepared::new(c.n_ff), logits: vec![0.; c.n_vocab], batch: None }
    }
    pub fn reset(&mut self) {
        self.pos = 0;
        for (k, v) in &mut self.kv { k.clear(); v.clear(); }
        for c in &mut self.conv { c.iter_mut().for_each(|x| *x = 0.0); }
    }
    pub fn max_ctx(&self) -> usize { self.max_ctx }
    /// drop positions >= `pos` from the attention KV caches (the conv state must be restored separately)
    pub fn truncate(&mut self, pos: usize) {
        for (k, v) in &mut self.kv { if !k.is_empty() { let w = k.len() / self.pos.max(1); k.truncate(pos * w); v.truncate(pos * w); } }
        self.pos = pos;
    }
    /// a copy of the short-conv layers' state (for resuming at this position later)
    pub fn conv_state(&self) -> Vec<Vec<f32>> { self.conv.clone() }
    pub fn set_conv_state(&mut self, c: &[Vec<f32>]) { for (a, b) in self.conv.iter_mut().zip(c) { a.copy_from_slice(b); } }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() { out[i] = x[i] * s * w[i]; }
}
fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() { x[i] = x[i] * s * w[i]; }
}

/// NEOX RoPE (ggml rope_neox, ext_factor 0): pairs (i, i + n_rot/2)
fn rope(x: &mut [f32], pos: usize, n_rot: usize, base: f32, ff: Option<&[f32]>) {
    let half = n_rot / 2;
    let theta_scale = base.powf(-2.0 / n_rot as f32);
    let mut theta = pos as f32;
    for i in 0..half {
        let t = match ff { Some(f) => theta / f[i], None => theta };
        let (s, c) = t.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
        theta *= theta_scale;
    }
}

/// A matvec to run as part of a fused dispatch.
pub struct Task<'w, 'o> { pub w: W<'w>, pub inp: &'o Prepared, pub out: *mut f32 }
unsafe impl Send for Task<'_, '_> {}
unsafe impl Sync for Task<'_, '_> {}

const CHUNK: usize = 16;

/// LFM3_PROFILE=1: accumulate wall time per phase (matvec dispatches, attention, activation prep)
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub static MATVEC: AtomicU64 = AtomicU64::new(0);
    pub static ATTN: AtomicU64 = AtomicU64::new(0);
    pub static PREP: AtomicU64 = AtomicU64::new(0);
    pub static TOTAL: AtomicU64 = AtomicU64::new(0);
    pub fn on() -> bool { static O: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *O.get_or_init(|| std::env::var_os("LFM3_PROFILE").is_some()) }
    pub fn reset() { for c in [&MATVEC, &ATTN, &PREP, &TOTAL] { c.store(0, Relaxed); } }
    pub fn add(c: &AtomicU64, t: std::time::Instant) { if on() { c.fetch_add(t.elapsed().as_nanos() as u64, Relaxed); } }
    pub fn report() -> String {
        let f = |c: &AtomicU64| c.load(Relaxed) as f64 / 1e6;
        let t = f(&TOTAL);
        format!("profile ms: total {:.1} matvec {:.1} ({:.0}%) attn {:.1} prep {:.1} other {:.1}", t, f(&MATVEC), 100.0 * f(&MATVEC) / t.max(1e-9), f(&ATTN), f(&PREP), t - f(&MATVEC) - f(&ATTN) - f(&PREP))
    }
}

/// Run several matvecs as one dispatch: rows of all tasks are split into chunks claimed dynamically.
pub fn matvecs(pool: &Pool, tasks: &[Task]) {
    let t0 = std::time::Instant::now();
    if tasks.iter().all(|t| t.w.parts.1 == pool.n) {
        pool.run(|tid, n| {
            for t in tasks {
                let (r0, r1) = part(tid, n, t.w.rows);
                let base = unsafe { *t.w.parts.0.add(tid) };
                for r in r0..r1 { unsafe {
                    let row = std::slice::from_raw_parts(base.add((r - r0) * t.w.row_bytes), t.w.row_bytes);
                    *t.out.add(r) = kernels::dot(t.w.ty, row, t.inp); } }
            }
        });
        prof::add(&prof::MATVEC, t0);
        return;
    }
    let mut starts = Vec::with_capacity(tasks.len() + 1);
    let mut total = 0;
    for t in tasks { starts.push(total); total += t.w.rows.div_ceil(CHUNK); }
    starts.push(total);
    let next = AtomicUsize::new(0);
    pool.run(|_, _| loop {
        let c = next.fetch_add(1, Ordering::Relaxed);
        if c >= total { break; }
        let ti = match starts.binary_search(&c) { Ok(i) => i, Err(i) => i - 1 };
        let t = &tasks[ti];
        let r0 = (c - starts[ti]) * CHUNK; let r1 = (r0 + CHUNK).min(t.w.rows);
        for r in r0..r1 { unsafe { *t.out.add(r) = kernels::dot(t.w.ty, t.w.row(r), t.inp); } }
    });
    prof::add(&prof::MATVEC, t0);
}

/// out[r] = silu(gate_r . x) * (up_r . x): both rows on the same thread, SiLU fused (no serial pass)
pub fn matvec_glu(pool: &Pool, gate: W, up: W, inp: &Prepared, out: *mut f32) {
    let t0 = std::time::Instant::now();
    let out = SendPtr(out);
    fn row<'a>(w: &W<'a>, n: usize, tid: usize, r: usize, r0: usize) -> &'a [u8] {
        if w.parts.1 == n { unsafe { std::slice::from_raw_parts((*w.parts.0.add(tid)).add((r - r0) * w.row_bytes), w.row_bytes) } } else { w.row(r) }
    }
    pool.run(|tid, n| {
        let (r0, r1) = part(tid, n, gate.rows);
        for r in r0..r1 {
            let g = kernels::dot(gate.ty, row(&gate, n, tid, r, r0), inp);
            let u = kernels::dot(up.ty, row(&up, n, tid, r, r0), inp);
            unsafe { *out.get().add(r) = g / (1.0 + (-g).exp()) * u; }
        }
    });
    prof::add(&prof::MATVEC, t0);
}

/// A matmul over a batch: out[t * stride + r] = row_r . inp[t] for every token t.
pub struct TaskB<'w, 'o> { pub w: W<'w>, pub inp: &'o [Prepared], pub out: *mut f32, pub stride: usize }
unsafe impl Send for TaskB<'_, '_> {}
unsafe impl Sync for TaskB<'_, '_> {}

fn row_of<'a>(w: &W<'a>, n: usize, tid: usize, r: usize, r0: usize) -> &'a [u8] {
    if w.parts.1 == n { unsafe { std::slice::from_raw_parts((*w.parts.0.add(tid)).add((r - r0) * w.row_bytes), w.row_bytes) } } else { w.row(r) }
}

/// `matvecs` for a batch of tokens: each weight row is read once (from L1) for all tokens, so prefill is
/// compute-bound rather than bound by streaming the weights once per token.
pub fn matmuls(pool: &Pool, tasks: &[TaskB]) {
    let t0 = std::time::Instant::now();
    pool.run(|tid, n| {
        for t in tasks {
            let (r0, r1) = part(tid, n, t.w.rows);
            let mut v = vec![0f32; t.inp.len()];
            for r in r0..r1 {
                kernels::dot_n(t.w.ty, row_of(&t.w, n, tid, r, r0), t.inp, &mut v);
                for (k, x) in v.iter().enumerate() { unsafe { *t.out.add(k * t.stride + r) = *x; } }
            }
        }
    });
    prof::add(&prof::MATVEC, t0);
}

/// `matvec_glu` for a batch: out[t * gate.rows + r]
pub fn matmul_glu(pool: &Pool, gate: W, up: W, inp: &[Prepared], out: *mut f32) {
    let t0 = std::time::Instant::now();
    let out = SendPtr(out);
    pool.run(|tid, n| {
        let (r0, r1) = part(tid, n, gate.rows);
        let (mut gv, mut uv) = (vec![0f32; inp.len()], vec![0f32; inp.len()]);
        for r in r0..r1 {
            kernels::dot_n(gate.ty, row_of(&gate, n, tid, r, r0), inp, &mut gv);
            kernels::dot_n(up.ty, row_of(&up, n, tid, r, r0), inp, &mut uv);
            for k in 0..inp.len() { let (g, u) = (gv[k], uv[k]); unsafe { *out.get().add(k * gate.rows + r) = g / (1.0 + (-g).exp()) * u; } }
        }
    });
    prof::add(&prof::MATVEC, t0);
}

struct SendPrep(*mut Prepared);
unsafe impl Send for SendPrep {}
unsafe impl Sync for SendPrep {}
impl SendPrep { #[inline] fn get(&self) -> *mut Prepared { self.0 } }

/// prepare token t's activations xs[t * dim ..] into ps[t], tokens spread over the pool
fn prep_batch(pool: &Pool, xs: &[f32], dim: usize, ps: &mut [Prepared], types: &[u32]) {
    let t0 = std::time::Instant::now();
    let n = ps.len(); let pp = SendPrep(ps.as_mut_ptr());
    pool.run(|tid, nth| { let mut t = tid; while t < n { unsafe { (*pp.get().add(t)).prepare(&xs[t * dim..(t + 1) * dim], types); } t += nth; } });
    prof::add(&prof::PREP, t0);
}

/// LFM3_NO_BATCH=1: prefill one token at a time (A/B against `step_batch`)
pub fn batch_on() -> bool { static O: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *O.get_or_init(|| std::env::var("LFM3_NO_BATCH").map(|v| v != "1").unwrap_or(true)) }

impl<'a> Model<'a> {
    /// Run a prompt: BATCH tokens per pass (or one at a time with LFM3_NO_BATCH=1); logits of the last
    /// token in st.logits when `want_logits`. Same result as calling `step` per token.
    pub fn prefill(&self, pool: &Pool, st: &mut State, toks: &[u32], want_logits: bool) {
        if !batch_on() { for (i, &t) in toks.iter().enumerate() { self.step(pool, st, t, want_logits && i + 1 == toks.len()); } return; }
        let n = toks.len();
        for (i, ch) in toks.chunks(BATCH).enumerate() { self.step_batch(pool, st, ch, want_logits && (i + 1) * BATCH >= n); }
    }

    /// Up to BATCH tokens of one sequence through the network at once (token-major scratch); each token's
    /// arithmetic is that of `step`, so the logits match it exactly.
    pub fn step_batch(&self, pool: &Pool, st: &mut State, toks: &[u32], want_logits: bool) {
        let mut b = st.batch.take().unwrap_or_else(|| Box::new(Batch::new(&self.cfg)));
        let items: Vec<(usize, u32)> = toks.iter().map(|&t| (0, t)).collect();
        self.forward(pool, &mut b, &mut [&mut *st], &items, if want_logits { &[0] } else { &[] });
        st.batch = Some(b);
    }

    /// scratch for `forward` (up to BATCH tokens per call)
    pub fn scratch(&self) -> Box<Batch> { Box::new(Batch::new(&self.cfg)) }

    /// Up to BATCH tokens from several sequences through the network at once: `items` are (sequence index into
    /// `states`, token), each sequence's tokens consecutive and in order (a prompt chunk, or the next token of
    /// every decoding slot: continuous batching). Every weight row is applied to all items while it is in L1;
    /// attention, conv state and positions are per sequence. Each item's arithmetic is that of `step`.
    /// Afterwards each sequence's state has advanced by its item count, and `logits_for` sequences have the
    /// logits of their last item in `logits`.
    pub fn forward(&self, pool: &Pool, b: &mut Batch, states: &mut [&mut State], items: &[(usize, u32)], logits_for: &[usize]) {
        let c = &self.cfg; let d = c.n_embd; let eps = c.eps; let n = items.len();
        assert!(n >= 1 && n <= BATCH);
        let t_step = std::time::Instant::now();
        let (hd, nh) = (c.head_dim, c.n_head); let qd = nh * hd;
        // position of each item: its sequence's position plus how many earlier items it has in this call
        let mut seen = vec![0usize; states.len()];
        let pos: Vec<usize> = items.iter().map(|&(si, _)| { let p = states[si].pos + seen[si]; seen[si] += 1; p }).collect();
        for (si, &k) in seen.iter().enumerate() { assert!(states[si].pos + k <= states[si].max_ctx, "context full"); }
        for (t, &(_, tok)) in items.iter().enumerate() { self.embed(tok as usize, &mut b.x[t * d..(t + 1) * d]); }
        for (il, l) in self.layers.iter().enumerate() {
            for t in 0..n { rmsnorm(&b.x[t * d..(t + 1) * d], &l.attn_norm, eps, &mut b.h[t * d..(t + 1) * d]); }
            match &l.mixer {
                Mixer::Conv { in_proj, out_proj, kernel } => {
                    prep_batch(pool, &b.h, d, &mut b.pe[..n], &[in_proj.ty]);
                    matmuls(pool, &[TaskB { w: *in_proj, inp: &b.pe[..n], out: b.bcx.as_mut_ptr(), stride: 3 * d }]);
                    let lc = c.l_cache; let ds = lc - 1;
                    for t in 0..n {
                        let cs = &mut states[items[t].0].conv[il];
                        let bcx = &b.bcx[t * 3 * d..(t + 1) * 3 * d];
                        for ch in 0..d {
                            let bx = bcx[ch] * bcx[2 * d + ch];
                            let s = &mut cs[ch * ds..(ch + 1) * ds];
                            let k = &kernel[ch * lc..(ch + 1) * lc];
                            let mut acc = 0f32;
                            for i in 0..ds { acc += s[i] * k[i]; }
                            acc += bx * k[ds];
                            s.copy_within(1.., 0); s[ds - 1] = bx;
                            b.y[t * d + ch] = bcx[d + ch] * acc;
                        }
                    }
                    prep_batch(pool, &b.y, d, &mut b.pe[..n], &[out_proj.ty]);
                    matmuls(pool, &[TaskB { w: *out_proj, inp: &b.pe[..n], out: b.o.as_mut_ptr(), stride: d }]);
                }
                Mixer::Attn { q, k, v, gate, o, q_norm, k_norm, n_kv, swa, base, freq_factors } => {
                    let nkv = *n_kv; let kvd = nkv * hd;
                    prep_batch(pool, &b.h, d, &mut b.pe[..n], &[q.ty, k.ty, v.ty, gate.ty]);
                    matmuls(pool, &[
                        TaskB { w: *q, inp: &b.pe[..n], out: b.q.as_mut_ptr(), stride: qd },
                        TaskB { w: *k, inp: &b.pe[..n], out: b.k.as_mut_ptr(), stride: kvd },
                        TaskB { w: *v, inp: &b.pe[..n], out: b.v.as_mut_ptr(), stride: kvd },
                        TaskB { w: *gate, inp: &b.pe[..n], out: b.g.as_mut_ptr(), stride: nh },
                    ]);
                    let ff = freq_factors.as_deref();
                    for t in 0..n {
                        let p = pos[t];
                        for hh in 0..nh { let s = &mut b.q[t * qd + hh * hd..t * qd + (hh + 1) * hd]; rmsnorm_inplace(s, q_norm, eps); rope(s, p, c.n_rot, *base, ff); }
                        for hh in 0..nkv { let s = &mut b.k[t * kvd + hh * hd..t * kvd + (hh + 1) * hd]; rmsnorm_inplace(s, k_norm, eps); rope(s, p, c.n_rot, *base, ff); }
                        let (kc, vc) = &mut states[items[t].0].kv[il];
                        kc.extend(b.k[t * kvd..(t + 1) * kvd].iter().map(|&x| f16::from_f32(x)));
                        vc.extend(b.v[t * kvd..(t + 1) * kvd].iter().map(|&x| f16::from_f32(x)));
                    }
                    // runs of consecutive items of one sequence; each run's K/V cache now holds all its positions
                    let mut runs = vec![];
                    let mut t0 = 0;
                    for t in 1..=n { if t == n || items[t].0 != items[t0].0 {
                        let (kc, vc) = &states[items[t0].0].kv[il];
                        runs.push(attn::Run { t0, t1: t, kc: kc.as_ptr(), vc: vc.as_ptr() }); t0 = t; } }
                    let shape = attn::Shape { n_head: nh, n_kv: nkv, head_dim: hd, window: if *swa { c.n_swa } else { 0 }, scale: 1.0 / (hd as f32).sqrt() };
                    let t_att = std::time::Instant::now();
                    attn::attention(pool, &shape, &b.q[..n * qd], &b.g[..n * nh], &pos, &runs, &mut b.att[..n * qd]);
                    prof::add(&prof::ATTN, t_att);
                    prep_batch(pool, &b.att, qd, &mut b.pe[..n], &[o.ty]);
                    matmuls(pool, &[TaskB { w: *o, inp: &b.pe[..n], out: b.o.as_mut_ptr(), stride: d }]);
                }
            }
            for t in 0..n {
                let (o, x) = (&mut b.o[t * d..(t + 1) * d], &mut b.x[t * d..(t + 1) * d]);
                if let Some(w) = &l.post_attn_norm { rmsnorm_inplace(o, w, eps); }
                for i in 0..d { x[i] += o[i]; }
                rmsnorm(x, &l.ffn_norm, eps, &mut b.h[t * d..(t + 1) * d]);
            }
            prep_batch(pool, &b.h, d, &mut b.pe[..n], &[l.ffn_gate.ty, l.ffn_up.ty]);
            matmul_glu(pool, l.ffn_gate, l.ffn_up, &b.pe[..n], b.ff.as_mut_ptr());
            prep_batch(pool, &b.ff, c.n_ff, &mut b.pf[..n], &[l.ffn_down.ty]);
            matmuls(pool, &[TaskB { w: l.ffn_down, inp: &b.pf[..n], out: b.o.as_mut_ptr(), stride: d }]);
            for t in 0..n {
                let (o, x) = (&mut b.o[t * d..(t + 1) * d], &mut b.x[t * d..(t + 1) * d]);
                if let Some(w) = &l.post_ffn_norm { rmsnorm_inplace(o, w, eps); }
                for i in 0..d { x[i] += o[i]; }
            }
        }
        // advance each sequence; keep its last hidden state
        for t in 0..n {
            let si = items[t].0;
            if t + 1 == n || items[t + 1].0 != si { states[si].x.copy_from_slice(&b.x[t * d..(t + 1) * d]); }
        }
        for (si, &k) in seen.iter().enumerate() { states[si].pos += k; }
        // logits: one head pass over every requested sequence's last hidden state
        if !logits_for.is_empty() {
            let m = logits_for.len();
            for (j, &si) in logits_for.iter().enumerate() { rmsnorm(&states[si].x, &self.output_norm, eps, &mut b.h[j * d..(j + 1) * d]); }
            prep_batch(pool, &b.h, d, &mut b.pe[..m], &[self.output.ty]);
            if m == 1 {
                let si = logits_for[0];
                matmuls(pool, &[TaskB { w: self.output, inp: &b.pe[..1], out: states[si].logits.as_mut_ptr(), stride: 0 }]);
            } else {
                let v = c.n_vocab;
                if b.logits.len() < m * v { b.logits.resize(m * v, 0.0); }
                matmuls(pool, &[TaskB { w: self.output, inp: &b.pe[..m], out: b.logits.as_mut_ptr(), stride: v }]);
                for (j, &si) in logits_for.iter().enumerate() { states[si].logits.copy_from_slice(&b.logits[j * v..(j + 1) * v]); }
            }
        }
        prof::add(&prof::TOTAL, t_step);
    }

    /// One token through the network; returns logits (in st.logits) when `want_logits`.
    pub fn step(&self, pool: &Pool, st: &mut State, tok: u32, want_logits: bool) {
        let c = &self.cfg; let d = c.n_embd; let eps = c.eps;
        let t_step = std::time::Instant::now();
        assert!(st.pos < st.max_ctx, "context full");
        self.embed(tok as usize, &mut st.x);
        for (il, l) in self.layers.iter().enumerate() {
            rmsnorm(&st.x, &l.attn_norm, eps, &mut st.h);
            match &l.mixer {
                Mixer::Conv { in_proj, out_proj, kernel } => {
                    st.pe.prepare_par(&st.h, &[in_proj.ty], Some(pool));
                    matvecs(pool, &[Task { w: *in_proj, inp: &st.pe, out: st.bcx.as_mut_ptr() }]);
                    let lc = c.l_cache; let ds = lc - 1;
                    let cs = &mut st.conv[il];
                    for ch in 0..d {
                        let bx = st.bcx[ch] * st.bcx[2 * d + ch];
                        let s = &mut cs[ch * ds..(ch + 1) * ds];
                        let k = &kernel[ch * lc..(ch + 1) * lc];
                        let mut acc = 0f32;
                        for i in 0..ds { acc += s[i] * k[i]; }
                        acc += bx * k[ds];
                        s.copy_within(1.., 0); s[ds - 1] = bx;
                        st.y[ch] = st.bcx[d + ch] * acc;
                    }
                    st.pe.prepare_par(&st.y, &[out_proj.ty], Some(pool));
                    matvecs(pool, &[Task { w: *out_proj, inp: &st.pe, out: st.o.as_mut_ptr() }]);
                }
                Mixer::Attn { q, k, v, gate, o, q_norm, k_norm, n_kv, swa, base, freq_factors } => {
                    let hd = c.head_dim; let nkv = *n_kv; let kvd = nkv * hd;
                    st.pe.prepare_par(&st.h, &[q.ty, k.ty, v.ty, gate.ty], Some(pool));
                    matvecs(pool, &[
                        Task { w: *q, inp: &st.pe, out: st.q.as_mut_ptr() },
                        Task { w: *k, inp: &st.pe, out: st.k.as_mut_ptr() },
                        Task { w: *v, inp: &st.pe, out: st.v.as_mut_ptr() },
                        Task { w: *gate, inp: &st.pe, out: st.g.as_mut_ptr() },
                    ]);
                    let ff = freq_factors.as_deref();
                    for hh in 0..c.n_head { let s = &mut st.q[hh * hd..(hh + 1) * hd]; rmsnorm_inplace(s, q_norm, eps); rope(s, st.pos, c.n_rot, *base, ff); }
                    for hh in 0..nkv { let s = &mut st.k[hh * hd..(hh + 1) * hd]; rmsnorm_inplace(s, k_norm, eps); rope(s, st.pos, c.n_rot, *base, ff); }
                    let (kc, vc) = &mut st.kv[il];
                    kc.extend(st.k[..kvd].iter().map(|&x| f16::from_f32(x))); // once per token, small
                    vc.extend(st.v[..kvd].iter().map(|&x| f16::from_f32(x)));
                    let shape = attn::Shape { n_head: c.n_head, n_kv: nkv, head_dim: hd, window: if *swa { c.n_swa } else { 0 }, scale: 1.0 / (hd as f32).sqrt() };
                    let runs = [attn::Run { t0: 0, t1: 1, kc: kc.as_ptr(), vc: vc.as_ptr() }];
                    let t_att = std::time::Instant::now();
                    attn::attention(pool, &shape, &st.q, &st.g, &[st.pos], &runs, &mut st.att);
                    prof::add(&prof::ATTN, t_att);
                    st.pe.prepare_par(&st.att, &[o.ty], Some(pool));
                    matvecs(pool, &[Task { w: *o, inp: &st.pe, out: st.o.as_mut_ptr() }]);
                }
            }
            if let Some(w) = &l.post_attn_norm { rmsnorm_inplace(&mut st.o, w, eps); }
            for i in 0..d { st.x[i] += st.o[i]; }
            rmsnorm(&st.x, &l.ffn_norm, eps, &mut st.h);
            st.pe.prepare_par(&st.h, &[l.ffn_gate.ty, l.ffn_up.ty], Some(pool));
            matvec_glu(pool, l.ffn_gate, l.ffn_up, &st.pe, st.ff_g.as_mut_ptr());
            st.pf.prepare_par(&st.ff_g, &[l.ffn_down.ty], Some(pool));
            matvecs(pool, &[Task { w: l.ffn_down, inp: &st.pf, out: st.o.as_mut_ptr() }]);
            if let Some(w) = &l.post_ffn_norm { rmsnorm_inplace(&mut st.o, w, eps); }
            for i in 0..d { st.x[i] += st.o[i]; }
        }
        st.pos += 1;
        if want_logits {
            rmsnorm(&st.x, &self.output_norm, eps, &mut st.h);
            st.pe.prepare_par(&st.h, &[self.output.ty], Some(pool));
            matvecs(pool, &[Task { w: self.output, inp: &st.pe, out: st.logits.as_mut_ptr() }]);
        }
        prof::add(&prof::TOTAL, t_step);
    }
}

/// anonymous memory, not touched here (first touch decides the NUMA node); transparent huge pages if available
unsafe fn alloc_slab(sz: usize) -> *mut u8 {
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    {
        let p = libc::mmap(std::ptr::null_mut(), sz, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
        assert!(p != libc::MAP_FAILED, "mmap {sz} bytes failed");
        #[cfg(target_os = "linux")]
        libc::madvise(p, sz, libc::MADV_HUGEPAGE);
        p as *mut u8
    }
    #[cfg(not(all(unix, not(target_arch = "wasm32"))))]
    { Box::leak(vec![0u8; sz].into_boxed_slice()).as_mut_ptr() }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
impl SendPtr { #[inline] fn get(&self) -> *mut f32 { self.0 } }
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

pub fn argmax(v: &[f32]) -> usize { let mut b = 0; for i in 1..v.len() { if v[i] > v[b] { b = i; } } b }

#[allow(dead_code)]
pub fn is_float(ty: u32) -> bool { ty == F32 || ty == quant::F16 || ty == quant::BF16 }
