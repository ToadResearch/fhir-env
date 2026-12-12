//! lfm3-gpu: LFM3 inference on WebGPU (wgpu: Vulkan, Metal, DX12 natively; the browser's WebGPU on wasm32).
//!
//! - Every weight stays in its packed GGUF block format in VRAM; WGSL kernels decode it in registers.
//! - Weights stream in one tensor at a time through [`Fetch`] (a file natively, HTTP ranges or a cache in the
//!   browser), so the host never holds the whole file.
//! - Two graphs share the weights: prefill (up to `PREFILL` tokens per pass) and decode (one token per pass,
//!   the sampled token fed back on the GPU so several steps run per submit).
//! - Sampling (repetition / frequency / presence penalties, min_tokens, temperature, min_p, top_k, top_p, a
//!   seeded draw) runs on the GPU with vLLM's order and semantics over the exact top 64.
//! - [`GpuModel::generate`] reuses the KV cache across calls: the longest common prefix with the previous
//!   sequence is kept, and the short-conv state is restored from a checkpoint when the sequence rewinds.
//!
//! The API is async so the same code runs in the browser; native callers can block with `pollster`.
use anyhow::{anyhow, bail, Context, Result};
use lfm3_rs::gguf::{Gguf, TensorInfo};
use lfm3_rs::quant::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use wgpu::util::DeviceExt;

pub mod wgsl;
use wgsl::{Kern, Seg, Tokens};

/// tokens per prefill pass (a WGSL constant of the prefill graph)
pub const PREFILL: usize = 128;
/// prefill pass size: PREFILL, or LFM3_PREFILL on native (for A/B runs)
fn prefill_n() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    { std::env::var("LFM3_PREFILL").ok().and_then(|v| v.parse().ok()).unwrap_or(PREFILL) }
    #[cfg(target_arch = "wasm32")]
    { PREFILL }
}
/// tokens per decode submit at most
pub const MAX_BATCH: usize = 64;
const CHECKPOINTS: usize = 4;

/// GGUF blocks -> u32 words for VRAM, keeping every bit: AoS with 4-byte padding (K-quants), or SoA for the
/// small blocks (all codes, then the f16 scales in pairs from word `soff`). Returns (words, soff).
pub fn repack(ty: u32, data: &[u8], rows: usize, cols: usize) -> Result<(Vec<u32>, usize)> {
    let (be, bb) = block_shape(ty);
    let nb = rows * (cols / be);
    if data.len() < nb * bb { bail!("tensor data truncated: {} < {}", data.len(), nb * bb); }
    let words = |b: &[u8]| -> Vec<u32> { b.chunks(4).map(|c| { let mut a = [0u8; 4]; a[..c.len()].copy_from_slice(c); u32::from_le_bytes(a) }).collect() };
    let soa = |code_bytes: usize| {
        let mut w = Vec::with_capacity(nb * code_bytes / 4 + nb / 2 + 1); let mut sc: Vec<u16> = Vec::with_capacity(nb + 1);
        for b in data[..nb * bb].chunks_exact(bb) { sc.push(u16::from_le_bytes([b[0], b[1]])); w.extend(words(&b[2..2 + code_bytes])); }
        if sc.len() % 2 == 1 { sc.push(0); }
        let soff = w.len();
        w.extend(sc.chunks(2).map(|p| p[0] as u32 | (p[1] as u32) << 16));
        (w, soff)
    };
    Ok(match ty {
        Q2_0 | Q1_0 => soa(16),
        Q8_0 => soa(32),
        Q2_K | Q4_K | Q5_K => (words(&data[..nb * bb]), 0),
        Q3_K => {
            // 110 -> 116 bytes: hmask[32] qs[64], then the 16 six-bit scales unpacked to one byte each (sc + 32),
            // then d; the shader reads a scale with one byte extract instead of re-assembling it from 12 packed bytes
            let mut out = Vec::with_capacity(nb * 29);
            for b in data[..nb * bb].chunks_exact(bb) {
                let mut v = Vec::with_capacity(116);
                v.extend_from_slice(&b[..96]);
                v.extend(lfm3_rs::quant::q3k_scales(&b[96..108]).iter().map(|&x| (x as i16 + 32) as u8));
                v.extend_from_slice(&b[108..110]); v.extend_from_slice(&[0, 0]);
                out.extend(words(&v));
            }
            (out, 0)
        }
        Q6_K | TQ2_0 => {
            let pad = bb.div_ceil(4) * 4;
            let mut out = Vec::with_capacity(nb * pad / 4);
            for b in data[..nb * bb].chunks_exact(bb) { let mut v = b.to_vec(); v.resize(pad, 0); out.extend(words(&v)); }
            (out, 0)
        }
        _ => { wgsl::fmt_src(ty)?; unreachable!() }
    })
}

/// Source of tensor bytes: `fetch(offset, len)` returns that byte range of the GGUF file.
pub trait Fetch {
    fn fetch<'a>(&'a mut self, offset: u64, len: u64) -> Pin<Box<dyn Future<Output = Result<Vec<u8>>> + 'a>>;
}

/// A GGUF file on disk (native).
#[cfg(not(target_arch = "wasm32"))]
pub struct FileFetch(pub std::fs::File);
#[cfg(not(target_arch = "wasm32"))]
impl Fetch for FileFetch {
    fn fetch<'a>(&'a mut self, offset: u64, len: u64) -> Pin<Box<dyn Future<Output = Result<Vec<u8>>> + 'a>> {
        Box::pin(async move {
            use std::io::{Read, Seek, SeekFrom};
            self.0.seek(SeekFrom::Start(offset))?;
            let mut v = vec![0u8; len as usize];
            self.0.read_exact(&mut v)?;
            Ok(v)
        })
    }
}

/// Parse the GGUF header (metadata, vocabulary, tensor index) from the start of the file, fetching more until
/// it is complete. The tensor data is not read.
pub async fn read_header(f: &mut dyn Fetch, file_len: u64) -> Result<Gguf> {
    let mut n = (8u64 << 20).min(file_len);
    loop {
        let b = f.fetch(0, n).await?;
        match Gguf::from_bytes(b) {
            Ok(g) => return Ok(g),
            Err(e) if n < file_len && e.to_string().contains("truncated") => n = (n * 2).min(file_len),
            Err(e) => return Err(e),
        }
    }
}

pub struct Gpu {
    pub device: wgpu::Device, pub queue: wgpu::Queue, pub info: wgpu::AdapterInfo,
    cache: RefCell<HashMap<String, wgpu::ComputePipeline>>,
    /// bytes of every buffer created through this Gpu (weights, KV cache, activations)
    pub allocated: Cell<u64>,
    /// largest single buffer created (bytes): must fit maxBufferSize / maxStorageBufferBindingSize
    pub max_buf: Cell<u64>,
    /// prefill matmul kernel to use without tuning (a `Kern::name` remembered from an earlier load), if any
    pub kernel_hint: RefCell<Option<String>>,
}

impl Gpu {
    pub async fn new() -> Result<Gpu> {
        #[cfg(target_arch = "wasm32")]
        let backends = wgpu::Backends::BROWSER_WEBGPU;
        #[cfg(not(target_arch = "wasm32"))]
        let backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all());
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends, ..Default::default() });
        let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: None })
            .await.context("no WebGPU adapter")?;
        let info = adapter.get_info();
        let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("lfm3"), required_limits: adapter.limits(),
            required_features: adapter.features() & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::SHADER_F16), ..Default::default() }).await?;
        Ok(Gpu { device, queue, info, cache: RefCell::new(HashMap::new()), allocated: Cell::new(0), max_buf: Cell::new(0), kernel_hint: RefCell::new(None) })
    }
    /// compiled once per distinct WGSL source (24 layers share most kernels)
    pub fn pipeline(&self, src: &str, label: &str) -> wgpu::ComputePipeline {
        if let Some(p) = self.cache.borrow().get(src) { return p.clone(); }
        let m = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label), layout: None, module: &m, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        self.cache.borrow_mut().insert(src.to_string(), p.clone());
        p
    }
    pub fn buf_usage(&self, data: &[u8], label: &str, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.allocated.set(self.allocated.get() + data.len() as u64); self.max_buf.set(self.max_buf.get().max(data.len() as u64));
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage })
    }
    pub fn buf(&self, data: &[u8], label: &str) -> wgpu::Buffer {
        self.buf_usage(data, label, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST)
    }
    pub fn f32buf(&self, v: &[f32], label: &str) -> wgpu::Buffer { self.buf(bytemuck::cast_slice(v), label) }
    pub fn zeros(&self, n: usize, label: &str) -> wgpu::Buffer {
        let size = (n.max(4) * 4) as u64;
        self.allocated.set(self.allocated.get() + size); self.max_buf.set(self.max_buf.get().max(size));
        self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }
    fn readback(&self, n_bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n_bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }
    /// map a MAP_READ buffer and copy its first n bytes out
    pub async fn map_read(&self, rb: &wgpu::Buffer, n: u64) -> Vec<u8> {
        let s = rb.slice(..n);
        let (tx, rx) = futures_channel::oneshot::channel();
        s.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        #[cfg(not(target_arch = "wasm32"))]
        let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.await.expect("map callback dropped").expect("buffer map failed");
        let v = s.get_mapped_range().to_vec(); rb.unmap(); v
    }
    pub async fn read(&self, b: &wgpu::Buffer, n_bytes: u64) -> Vec<u8> {
        let rb = self.readback(n_bytes);
        let mut e = self.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(b, 0, &rb, 0, n_bytes);
        self.queue.submit([e.finish()]);
        self.map_read(&rb, n_bytes).await
    }
}

/// native A/B switch: LFM3_NO_GEMM=1 keeps the batched-gemv prefill kernels
fn use_gemm() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    { std::env::var("LFM3_NO_GEMM").map(|v| v != "1").unwrap_or(true) }
    #[cfg(target_arch = "wasm32")]
    { true }
}
/// tokens per thread in the prefill row GEMM (LFM3_TN on native); fewer = fewer registers per thread
pub const GEMM_TN: usize = 16;
fn gemm_tn() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    { std::env::var("LFM3_TN").ok().and_then(|v| v.parse().ok()).unwrap_or(GEMM_TN) }
    #[cfg(target_arch = "wasm32")]
    { GEMM_TN }
}
/// prefill GLU as a two-segment row GEMM into `act` plus a SiLU-multiply pass (LFM3_GLU=fused keeps the fused one)
fn glu_split() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    { std::env::var("LFM3_GLU").map(|v| v != "fused").unwrap_or(true) }
    #[cfg(target_arch = "wasm32")]
    { true }
}
/// largest weight buffer: WebGPU's default maxStorageBufferBindingSize (128 MiB)
const MAX_BINDING: usize = 128 << 20;
/// prefill matmul kernels to try at load (`tune` keeps the fastest; the best one differs by GPU), limited to
/// what fits the device's workgroup memory. LFM3_GEMM=rows,tile64x2,... (native) sets the list.
fn gemm_variants(g: &Gpu) -> Vec<Kern> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(v) = std::env::var("LFM3_GEMM") { return v.split(',').filter_map(Kern::parse).collect(); }
    let smem = g.device.limits().max_compute_workgroup_storage_size as usize;
    let f16 = g.device.features().contains(wgpu::Features::SHADER_F16);
    // nat64h (f16-staged weights, close to but not bit-identical with the f32 kernels) only where shader-f16 exists
    let all: Vec<Kern> = [Kern::Rows, Kern::Nat { bn: 64, wide: false, half: false }, Kern::tile(32, 1), Kern::Nat { bn: 64, wide: false, half: true }]
        .into_iter().filter(|k| k.smem() <= smem && (f16 || !matches!(k, Kern::Nat { half: true, .. }))).collect();
    // a remembered pick skips tuning only if it names one of these candidates exactly (an alias or an unknown
    // name means it did not come from `tune` on this build: re-tune everything)
    if let Some(h) = g.kernel_hint.borrow().as_deref() { if let Some(&k) = all.iter().find(|k| k.name() == h) { return vec![k]; } }
    all
}
/// K splits of the prefill matmuls that write `o` (out_proj, o, ffn_down: 2048 rows, too few to fill a GPU)
const KSPLIT: usize = 4;
/// attention work split for a pass of `nt` tokens: (tokens per workgroup, split-K chunks)
fn attn_split(nt: usize) -> (usize, usize) { if nt == 1 { (1, wgsl::tuning("attn_ns_decode", 32)) } else { (8, 16) } }
fn cu(n: &str, v: usize) -> String { format!("const {n}: u32 = {v}u;\n") }
fn cf(n: &str, v: f32) -> String { format!("const {n}: f32 = {v:e};\n") }
fn cb(n: &str, v: bool) -> String { format!("const {n}: bool = {v};\n") }

/// a weight matrix in VRAM
pub struct GW { pub seg: Seg, pub buf: wgpu::Buffer, pub bytes: usize }

/// a binding: whole buffer or a sub-range (offset, size in bytes)
#[derive(Clone)]
pub enum B<'a> { All(&'a wgpu::Buffer), Range(&'a wgpu::Buffer, u64, u64) }

pub struct Op { pub pipe: wgpu::ComputePipeline, pub bg: wgpu::BindGroup, pub wg: (u32, u32), pub label: String }

/// A dispatch: bindings 0..n in order, plus the step uniform at binding 15 when `step` is given.
pub fn op(g: &Gpu, src: &str, label: &str, binds: &[B], step: Option<&wgpu::Buffer>, wg: usize) -> Op {
    let pipe = g.pipeline(src, label);
    let mut entries: Vec<wgpu::BindGroupEntry> = binds.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: match b {
        B::All(b) => b.as_entire_binding(),
        B::Range(b, o, n) => wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: *o, size: std::num::NonZeroU64::new(*n) }),
    } }).collect();
    if let Some(s) = step { entries.push(wgpu::BindGroupEntry { binding: 15, resource: s.as_entire_binding() }); }
    let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout: &pipe.get_bind_group_layout(0), entries: &entries });
    let wg = wg.max(1) as u32;
    Op { pipe, bg, wg: (wg.min(65535), wg.div_ceil(65535)), label: label.to_string() }
}

/// Model shape from the GGUF header (llama.cpp arch "lfm3").
#[derive(Clone, Debug)]
pub struct Spec {
    pub n_embd: usize, pub n_ff: usize, pub n_head: usize, pub head_dim: usize, pub n_vocab: usize,
    pub eps: f32, pub l_cache: usize, pub n_swa: usize, pub n_rot: usize,
    /// per layer: None = short-conv, Some((n_kv, swa)) = attention
    pub layers: Vec<Option<(usize, bool)>>,
    pub base: f32, pub base_swa: f32,
}

impl Spec {
    pub fn from_gguf(g: &Gguf) -> Result<Spec> {
        let arch = g.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "lfm3" { bail!("architecture {arch:?} is not lfm3"); }
        let ku = |k: &str| g.get(&format!("lfm3.{k}")).and_then(|v| v.as_u64()).with_context(|| format!("missing lfm3.{k}"));
        let kf = |k: &str| g.get(&format!("lfm3.{k}")).and_then(|v| v.as_f32()).with_context(|| format!("missing lfm3.{k}"));
        let n_layer = ku("block_count")? as usize;
        let head_dim = ku("attention.key_length")? as usize;
        let kv: Vec<usize> = match g.get("lfm3.attention.head_count_kv") {
            Some(v) if v.as_arr().is_some() => v.as_arr().unwrap().iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect(),
            Some(v) => vec![v.as_u64().unwrap_or(0) as usize; n_layer],
            None => bail!("missing head_count_kv"),
        };
        let swa: Vec<bool> = g.get("lfm3.attention.sliding_window_pattern").and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) != 0).collect()).unwrap_or(vec![false; n_layer]);
        let base = kf("rope.freq_base")?;
        let emb = g.tensor("token_embd.weight").context("token_embd")?;
        Ok(Spec {
            n_embd: ku("embedding_length")? as usize, n_ff: ku("feed_forward_length")? as usize,
            n_head: ku("attention.head_count")? as usize, head_dim, n_vocab: emb.dims[1] as usize,
            eps: kf("attention.layer_norm_rms_epsilon")?, l_cache: ku("shortconv.l_cache")? as usize,
            n_swa: ku("attention.sliding_window").unwrap_or(0) as usize,
            n_rot: ku("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim),
            layers: (0..n_layer).map(|i| if kv[i] == 0 { None } else { Some((kv[i], swa.get(i).copied().unwrap_or(false))) }).collect(),
            base, base_swa: kf("rope.freq_base_swa").unwrap_or(base),
        })
    }
}

/// Streams tensors out of a GGUF through a Fetch, counting bytes for progress.
struct Loader<'f> { hdr: &'f Gguf, f: &'f mut dyn Fetch, done: u64, total: u64, progress: &'f mut dyn FnMut(u64, u64) }

impl<'f> Loader<'f> {
    fn info(&self, name: &str) -> Result<TensorInfo> { self.hdr.tensor(name).cloned().with_context(|| format!("missing tensor {name}")) }
    fn has(&self, name: &str) -> bool { self.hdr.tensor(name).is_some() }
    async fn bytes(&mut self, t: &TensorInfo) -> Result<Vec<u8>> {
        let n = row_bytes(t.ty, t.dims[0] as usize) * t.dims[1..].iter().product::<u64>() as usize;
        let b = self.f.fetch(self.hdr.data_start as u64 + t.offset, n as u64).await?;
        self.done += n as u64; (self.progress)(self.done, self.total);
        Ok(b)
    }
    async fn vecf(&mut self, name: &str) -> Result<Vec<f32>> {
        let t = self.info(name)?;
        let n: usize = t.dims.iter().product::<u64>() as usize;
        let b = self.bytes(&t).await?;
        let mut v = vec![0f32; n]; dequant_row(t.ty, &b, &mut v); Ok(v)
    }
    /// A matrix split by rows into parts whose GPU buffers stay within `max_bytes` (WebGPU's default
    /// maxStorageBufferBindingSize is 128 MiB; the 128K-row embedding is larger). Part sizes are multiples of 64 rows.
    async fn weight_parts(&mut self, g: &Gpu, name: &str, max_bytes: usize) -> Result<Vec<GW>> {
        let t = self.info(name)?;
        if !supported(t.ty) { bail!("{name}: unsupported type {}", t.ty); }
        wgsl::fmt_src(t.ty).with_context(|| format!("tensor {name}"))?;
        let (cols, rows) = (t.dims[0] as usize, t.dims.get(1).copied().unwrap_or(1) as usize);
        let rb = row_bytes(t.ty, cols);
        let b = self.bytes(&t).await?;
        let words_per_row = repack(t.ty, &b[..rb * 64], 64, cols)?.0.len() as f64 / 64.0;
        let parts = ((rows as f64 * words_per_row * 4.0) / (max_bytes as f64 * 0.98)).ceil().max(1.0) as usize;
        let per = rows.div_ceil(parts).div_ceil(64) * 64;
        let mut out = vec![];
        let mut r0 = 0;
        while r0 < rows {
            let n = per.min(rows - r0);
            let (words, soff) = repack(t.ty, &b[r0 * rb..(r0 + n) * rb], n, cols)?;
            out.push(GW { seg: Seg { ty: t.ty, rows: n, cols, soff }, buf: g.buf(bytemuck::cast_slice(&words), name), bytes: words.len() * 4 });
            r0 += n;
        }
        Ok(out)
    }
    async fn weight(&mut self, g: &Gpu, name: &str) -> Result<GW> {
        let t = self.info(name)?;
        if !supported(t.ty) { bail!("{name}: unsupported type {}", t.ty); }
        wgsl::fmt_src(t.ty).with_context(|| format!("tensor {name}"))?;
        let (cols, rows) = (t.dims[0] as usize, t.dims.get(1).copied().unwrap_or(1) as usize);
        let b = self.bytes(&t).await?;
        let (words, soff) = repack(t.ty, &b, rows, cols)?;
        drop(b);
        Ok(GW { seg: Seg { ty: t.ty, rows, cols, soff }, buf: g.buf(bytemuck::cast_slice(&words), name), bytes: words.len() * 4 })
    }
}

/// Sampling options (vLLM semantics; see shaders/sample1.wgsl and sample2.wgsl).
#[derive(Clone, Debug)]
pub struct Params {
    /// 0 = greedy
    pub temperature: f32,
    /// 0 = all 64 candidates
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u32,
    /// 1 = off
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub min_tokens: u32,
    /// stop token ids (up to 4 are masked by min_tokens)
    pub stop: Vec<u32>,
}
impl Default for Params {
    fn default() -> Self { Params { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 0, repetition_penalty: 1.0,
        frequency_penalty: 0.0, presence_penalty: 0.0, min_tokens: 0, stop: vec![] } }
}

/// Why a generation stopped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Finish { Stop, Length, Cancelled }

/// Result of [`GpuModel::generate`].
#[derive(Debug)]
pub struct Generation {
    /// generated tokens (including the stop token when one ended it)
    pub tokens: Vec<u32>,
    pub finish: Finish,
    pub prompt_tokens: usize,
    /// prompt tokens whose KV and conv state were reused from the previous call
    pub cached_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

struct Graph { body: Vec<Op>, tail: Vec<Op> }

struct SeqState {
    /// tokens whose K/V and conv state the GPU holds, in order (state position == seq.len())
    seq: Vec<u32>,
    /// conv-state snapshots: (position, slot)
    checkpoints: Vec<(usize, usize)>,
    next_slot: usize,
}

pub struct GpuModel {
    pub spec: Spec,
    /// prefill graphs, one per matmul kernel in `kinds`; `pick` is the one in use
    prefills: Vec<Graph>, kinds: Vec<Kern>, pick: Cell<usize>,
    /// the last `tune` report: (kernel[:check], max diff or pass ms)
    pub tuned: RefCell<Vec<(String, f64)>>,
    decode: Graph,
    step: wgpu::Buffer, tok: wgpu::Buffer, sp: wgpu::Buffer, logits: wgpu::Buffer, tok_rb: wgpu::Buffer,
    /// short-conv states (zeroed on reset; snapshotted for prefix reuse)
    conv_state: Vec<wgpu::Buffer>,
    state_bytes: u64,
    ckpt: Vec<Vec<wgpu::Buffer>>,
    st: RefCell<SeqState>,
    pub vram_weights: usize, pub vram_total: u64, pub max_ctx: usize,
    /// tokens per prefill pass
    pub pt: usize,
    words_bitmap: usize,
}

fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    { js_sys::Date::now() }
    #[cfg(not(target_arch = "wasm32"))]
    { use std::time::{SystemTime, UNIX_EPOCH}; SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64() * 1e3 }
}

impl GpuModel {
    /// Stream the weights from `f` (header already parsed) and build both graphs. `progress(bytes_done, total)`.
    pub async fn load(g: &Gpu, hdr: &Gguf, f: &mut dyn Fetch, max_ctx: usize, progress: &mut dyn FnMut(u64, u64)) -> Result<Self> {
        let spec = Spec::from_gguf(hdr)?;
        let total: u64 = hdr.tensors.iter().map(|t| (row_bytes(t.ty, t.dims[0] as usize) * t.dims[1..].iter().product::<u64>() as usize) as u64).sum();
        let mut ld = Loader { hdr, f, done: 0, total, progress };
        let alloc0 = g.allocated.get();
        let c = &spec; let d = c.n_embd; let hd = c.head_dim; let nh = c.n_head; let pt = prefill_n();
        let mut vram = 0usize;
        let su = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let step = g.buf_usage(&[0u8; 16], "step", su);
        let tok = g.buf(&vec![0u8; 4 * pt], "tokens");
        let tok_rb = g.readback(4 * MAX_BATCH as u64);
        // activations for PREFILL tokens (the decode graph uses token slot 0)
        // `o` holds KSPLIT partial sums in prefill (split-K matmuls feeding postnorm)
        let (x, h, y, o, att) = (g.zeros(pt * d, "x"), g.zeros(pt * d, "h"), g.zeros(pt * d, "y"), g.zeros(KSPLIT * pt * d, "o"), g.zeros(pt * nh * hd, "att"));
        // GLU output; or the prefill in_proj (B | C | x); or the split GLU's gate | up halves
        let act = g.zeros(pt * (2 * c.n_ff).max(3 * d), "act");
        let logits = g.zeros(c.n_vocab, "logits");
        let ntile = c.n_vocab.div_ceil(256);
        let wbits = c.n_vocab.div_ceil(32);
        let sp = g.zeros(32 + wbits + c.n_vocab, "sampler");
        let (cv, ci) = (g.zeros(ntile * 64, "cand_v"), g.zeros(ntile * 64, "cand_i"));
        let one = g.f32buf(&vec![1.0; d], "one");
        // split-K attention partials (sized for the larger of the two graphs' NS x tokens)
        let parts = (attn_split(pt).1 * pt).max(attn_split(1).1);
        let po = g.zeros(parts * nh * hd, "attn_partials");
        let pml = g.zeros(parts * nh * 2, "attn_ml");

        // weights, layer by layer (one tensor in host memory at a time)
        // the embedding (and an untied head) in row parts of <= 128 MiB, so default-limit adapters can bind them
        let emb = ld.weight_parts(g, "token_embd.weight", MAX_BINDING).await?; vram += emb.iter().map(|w| w.bytes).sum::<usize>();
        let out_norm = ld.vecf("output_norm.weight").await?;
        let rope_freqs = if ld.has("rope_freqs.weight") { Some(ld.vecf("rope_freqs.weight").await?) } else { None };
        struct L { attn_norm: Vec<f32>, ffn_norm: Vec<f32>, pa: Option<Vec<f32>>, pf: Option<Vec<f32>>,
                   mix: Mix, gate: GW, up: GW, down: GW }
        enum Mix { Conv { ip: GW, op: GW, kernel: Vec<f32> }, Attn { w: [GW; 4], o: GW, qn: Vec<f32>, kn: Vec<f32>, n_kv: usize, swa: bool } }
        let mut ls: Vec<L> = vec![];
        for (il, kind) in c.layers.iter().enumerate() {
            let p = |s: &str| format!("blk.{il}.{s}.weight");
            let mix = match kind {
                None => Mix::Conv { ip: ld.weight(g, &p("shortconv.in_proj")).await?, op: ld.weight(g, &p("shortconv.out_proj")).await?,
                                    kernel: ld.vecf(&p("shortconv.conv")).await? },
                Some((n_kv, swa)) => Mix::Attn {
                    w: [ld.weight(g, &p("attn_q")).await?, ld.weight(g, &p("attn_k")).await?, ld.weight(g, &p("attn_v")).await?, ld.weight(g, &p("attn_gate")).await?],
                    o: ld.weight(g, &p("attn_output")).await?, qn: ld.vecf(&p("attn_q_norm")).await?, kn: ld.vecf(&p("attn_k_norm")).await?,
                    n_kv: *n_kv, swa: *swa },
            };
            let pa = if ld.has(&p("post_attention_norm")) { Some(ld.vecf(&p("post_attention_norm")).await?) } else { None };
            let pf = if ld.has(&p("post_ffw_norm")) { Some(ld.vecf(&p("post_ffw_norm")).await?) } else { None };
            let l = L { attn_norm: ld.vecf(&p("attn_norm")).await?, ffn_norm: ld.vecf(&p("ffn_norm")).await?, pa, pf, mix,
                gate: ld.weight(g, &p("ffn_gate")).await?, up: ld.weight(g, &p("ffn_up")).await?, down: ld.weight(g, &p("ffn_down")).await? };
            vram += l.gate.bytes + l.up.bytes + l.down.bytes + match &l.mix { Mix::Conv { ip, op, .. } => ip.bytes + op.bytes,
                Mix::Attn { w, o, .. } => w.iter().map(|x| x.bytes).sum::<usize>() + o.bytes };
            ls.push(l);
        }
        let head = if ld.has("output.weight") { let w = ld.weight_parts(g, "output.weight", MAX_BINDING).await?; vram += w.iter().map(|w| w.bytes).sum::<usize>(); Some(w) } else { None };
        let head = head.as_ref().unwrap_or(&emb);
        let (emb_segs, head_segs): (Vec<Seg>, Vec<Seg>) = (emb.iter().map(|w| w.seg).collect(), head.iter().map(|w| w.seg).collect());
        let head_offs: Vec<usize> = head_segs.iter().scan(0, |a, s| { let o = *a; *a += s.rows; Some(o) }).collect();

        // per-layer buffers shared by both graphs
        let norm = |v: &[f32]| g.f32buf(v, "norm");
        let mut conv_state = vec![];
        struct LB { an: wgpu::Buffer, fnb: wgpu::Buffer, pa: wgpu::Buffer, pf: wgpu::Buffer, next: wgpu::Buffer,
                    kind: LBK }
        enum LBK { Conv { k: wgpu::Buffer, st: wgpu::Buffer }, Attn { qkvg: wgpu::Buffer, offs: [usize; 4], kc: wgpu::Buffer, vc: wgpu::Buffer, pb: wgpu::Buffer } }
        let al = |n: usize| (n * 4).div_ceil(256) * 256;
        let mut lbs: Vec<LB> = vec![];
        let onb = norm(&out_norm);
        for (il, l) in ls.iter().enumerate() {
            let kind = match &l.mix {
                Mix::Conv { kernel, .. } => {
                    let stb = g.zeros(d * (c.l_cache - 1), "conv_state"); conv_state.push(stb.clone());
                    LBK::Conv { k: g.f32buf(kernel, "conv_k"), st: stb }
                }
                Mix::Attn { qn, kn, n_kv, .. } => {
                    let kvd = n_kv * hd;
                    // q | k | v | gate regions for PREFILL tokens each, 256-byte aligned
                    let (oq, ok) = (0, al(pt * nh * hd)); let ov = ok + al(pt * kvd); let og = ov + al(pt * kvd);
                    let qkvg = g.zeros((og + al(pt * nh)) / 4, "qkvg");
                    let mut pv = qn.clone(); pv.extend(kn); pv.extend(rope_freqs.clone().unwrap_or(vec![1.0; c.n_rot / 2]));
                    LBK::Attn { qkvg, offs: [oq, ok, ov, og], kc: g.zeros(max_ctx * kvd / 2, "kcache"), vc: g.zeros(max_ctx * kvd / 2, "vcache"), pb: g.f32buf(&pv, "qk_norm_ff") }
                }
            };
            lbs.push(LB { an: norm(&l.attn_norm), fnb: norm(&l.ffn_norm), pa: l.pa.as_ref().map(|w| norm(w)).unwrap_or_else(|| one.clone()),
                pf: l.pf.as_ref().map(|w| norm(w)).unwrap_or_else(|| one.clone()),
                next: if il + 1 < ls.len() { norm(&ls[il + 1].attn_norm) } else { onb.clone() }, kind });
        }

        // the graph for `nt` tokens per pass
        let build = |nt: usize, kern: Kern| -> Result<Graph> {
            let mut body = vec![];
            let s = Some(&step);
            // decode (nt = 1) normally uses the GEMV kernels; tuning decode_rows=1 runs it on the row GEMM instead
            let gm = (nt > 1 && use_gemm()) || (nt == 1 && wgsl::tuning("decode_rows", 0) == 1);
            let tn = if nt == 1 { 1 } else { gemm_tn() };
            let tt = nt.div_ceil(kern.tokens(tn));
            let tile = kern != Kern::Rows;
            let gemm = |segs: &[Seg], offs: &[usize], ys: &[usize], glu: bool| -> Result<(String, usize)> {
                match kern { Kern::Rows => wgsl::gemm_rows(segs, offs, ys, glu, tn), Kern::Tile { bn, kc, wide } => wgsl::gemm_tile_split(segs, offs, ys, glu, bn, kc, 1, 1, 0, wide),
                    Kern::Nat { bn, wide, half } => wgsl::gemm_nat_x(segs, offs, ys, glu, bn, 1, 1, 0, wide, half) } };
            // Y = W X for every token: GEMM in prefill, gemv in decode
            // split-K (into `o`'s partials) only with gemm_rows
            let np = if gm { KSPLIT } else { 1 };
            let mm = |segs: &[Seg], offs: &[usize], label: &str, binds: &[B], ks: usize| -> Result<Op> {
                Ok(if gm {
                    let ys: Vec<usize> = segs.iter().map(|g| g.rows).collect();
                    if ks > 1 && np > 1 {
                        let (src, rt) = match kern {
                            Kern::Rows => wgsl::gemm_rows_split(segs, offs, &ys, false, ks, tt, pt * d, tn)?,
                            Kern::Tile { bn, kc, wide } => wgsl::gemm_tile_split(segs, offs, &ys, false, bn, kc, ks, tt, pt * d, wide)?,
                            Kern::Nat { bn, wide, half } => wgsl::gemm_nat_x(segs, offs, &ys, false, bn, ks, tt, pt * d, wide, half)?,
                        };
                        return Ok(op(g, &src, label, binds, s, rt * tt * ks));
                    }
                    let (src, rt) = gemm(segs, offs, &ys, false)?;
                    op(g, &src, label, binds, s, rt * tt)
                } else {
                    op(g, &wgsl::gemv(segs, offs, Tokens::Batch(nt))?, label, binds, s, segs.iter().map(|g| g.rows).sum::<usize>() / wgsl::rpw(segs[0].cols))
                })
            };
            let mut eb = vec![B::All(&x), B::All(&lbs[0].an), B::All(&h), B::All(&tok)];
            eb.extend(emb.iter().map(|w| B::All(&w.buf)));
            body.push(op(g, &wgsl::embednorm(&emb_segs, c.eps)?, "embednorm", &eb, s, nt));
            for (il, (l, lb)) in ls.iter().zip(&lbs).enumerate() {
                match (&l.mix, &lb.kind) {
                    (Mix::Conv { ip, op: opw, .. }, LBK::Conv { k, st }) => {
                        if gm { // in_proj GEMM into `act` (B | C | x rows per token), then the conv
                            body.push(mm(&[ip.seg], &[0], "in_proj", &[B::All(&h), B::All(&act), B::All(&ip.buf)], 1)?);
                            body.push(op(g, &wgsl::conv(d, c.l_cache), "conv", &[B::All(&act), B::All(&y), B::All(k), B::All(st)], s, d.div_ceil(64)));
                        } else {
                            body.push(op(g, &wgsl::convproj(&ip.seg, d, c.l_cache, nt)?, "convproj", &[B::All(&h), B::All(&y), B::All(&ip.buf), B::All(k), B::All(st)], s, d));
                        }
                        body.push(mm(&[opw.seg], &[0], "out_proj", &[B::All(&y), B::All(&o), B::All(&opw.buf)], KSPLIT)?);
                    }
                    (Mix::Attn { w, o: wo, n_kv, swa, .. }, LBK::Attn { qkvg, offs, kc, vc, pb }) => {
                        let kvd = n_kv * hd;
                        let segs: Vec<Seg> = w.iter().map(|w| w.seg).collect();
                        body.push(mm(&segs, &offs.map(|v| v / 4), "qkvg",
                            &[B::All(&h), B::All(qkvg), B::All(&w[0].buf), B::All(&w[1].buf), B::All(&w[2].buf), B::All(&w[3].buf)], 1)?);
                        let [oq, ok, ov, og] = *offs;
                        let (rq, rk, rv, rg) = (B::Range(qkvg, oq as u64, (pt * nh * hd * 4) as u64), B::Range(qkvg, ok as u64, (pt * kvd * 4) as u64),
                                                B::Range(qkvg, ov as u64, (pt * kvd * 4) as u64), B::Range(qkvg, og as u64, (pt * nh * 4) as u64));
                        let base = if *swa { c.base_swa } else { c.base };
                        let has_ff = !*swa && rope_freqs.is_some();
                        let qr = format!("{}{}{}{}{}{}{}{}{}", cu("NH", nh), cu("NKV", *n_kv), cu("HD", hd), cu("NROT", c.n_rot),
                            cf("BASE", base), cf("EPS", c.eps), cu("KVD", kvd), cb("HAS_FF", has_ff), wgsl::QKROPE);
                        body.push(op(g, &qr, "qkrope", &[rq.clone(), rk, rv, B::All(pb), B::All(kc), B::All(vc)], s, (nh + n_kv) * nt));
                        let (tg, ns) = attn_split(nt);
                        let ac = format!("{}{}{}{}{}{}{}{}{}", cu("NH", nh), cu("NKV", *n_kv), cu("HD", hd), cu("KVD", kvd),
                            cu("SWA", if *swa { c.n_swa } else { 0 }), cu("TG", tg), cu("NS", ns), cu("MB", nt), cu("NTG", nt.div_ceil(tg)));
                        body.push(op(g, &format!("{ac}{}{}", cf("SCALE", 1.0 / (hd as f32).sqrt()), wgsl::ATTN_TILE), "attn",
                            &[rq, B::All(kc), B::All(vc), B::All(&po), B::All(&pml)], s, n_kv * nt.div_ceil(tg) * ns));
                        body.push(op(g, &format!("{ac}{}", wgsl::ATTN_MERGE), "attn_merge", &[B::All(&po), B::All(&pml), rg, B::All(&att)], s, nh * nt));
                        body.push(mm(&[wo.seg], &[0], "o", &[B::All(&att), B::All(&o), B::All(&wo.buf)], KSPLIT)?);
                    }
                    _ => unreachable!(),
                }
                body.push(op(g, &wgsl::postnorm_parts(d, c.eps, l.pa.is_some(), np, pt * d), "postnorm", &[B::All(&o), B::All(&x), B::All(&lb.pa), B::All(&lb.fnb), B::All(&h)], s, nt));
                let gb = [B::All(&h), B::All(&act), B::All(&l.gate.buf), B::All(&l.up.buf)];
                if gm && !tile && glu_split() {
                    let nf = c.n_ff;
                    body.push(mm(&[l.gate.seg, l.up.seg], &[0, pt * nf], "glu", &gb, 1)?);
                    body.push(op(g, &wgsl::silu_mul(nf, pt * nf), "silu_mul", &[B::All(&act)], s, (pt * nf).div_ceil(256)));
                } else { body.push(if gm {
                    let (src, rt) = gemm(&[l.gate.seg, l.up.seg], &[0, 0], &[0, 0], true)?;
                    op(g, &src, "glu", &gb, s, rt * tt)
                } else { op(g, &wgsl::glu(&l.gate.seg, &l.up.seg, nt)?, "glu", &gb, s, c.n_ff / wgsl::rpw(l.gate.seg.cols)) }); }
                body.push(mm(&[l.down.seg], &[0], "ffn_down", &[B::All(&act), B::All(&o), B::All(&l.down.buf)], KSPLIT)?);
                body.push(op(g, &wgsl::postnorm_parts(d, c.eps, l.pf.is_some(), np, pt * d), "postnorm", &[B::All(&o), B::All(&x), B::All(&lb.pf), B::All(&lb.next), B::All(&h)], s, nt));
                let _ = il;
            }
            let mut tail = vec![];
            let mut hb = vec![B::All(&h), B::All(&logits)];
            hb.extend(head.iter().map(|w| B::All(&w.buf)));
            tail.push(op(g, &wgsl::gemv(&head_segs, &head_offs, Tokens::Last)?, "head", &hb, s, c.n_vocab / wgsl::rpw(head_segs[0].cols)));
            let sconst = format!("{}{}{}", cu("V", c.n_vocab), cu("NTILE", ntile), cu("W", wbits));
            tail.push(op(g, &format!("{sconst}{}", wgsl::SAMPLE1), "sample", &[B::All(&logits), B::All(&sp), B::All(&cv), B::All(&ci)], None, ntile));
            tail.push(op(g, &format!("{sconst}{}", wgsl::SAMPLE2), "sample", &[B::All(&cv), B::All(&ci), B::All(&sp), B::All(&tok), B::All(&step)], None, 1));
            Ok(Graph { body, tail })
        };
        let kinds = gemm_variants(g);
        if kinds.is_empty() { bail!("no prefill kernel selected (LFM3_GEMM)"); }
        let prefills = kinds.iter().map(|&k| build(pt, k)).collect::<Result<Vec<_>>>()?;
        let decode = build(1, Kern::Rows)?;
        let state_bytes = (d * (c.l_cache - 1) * 4) as u64;
        let ckpt: Vec<Vec<wgpu::Buffer>> = (0..CHECKPOINTS).map(|_| conv_state.iter().map(|_| g.zeros(d * (c.l_cache - 1), "checkpoint")).collect()).collect();
        let vram_total = g.allocated.get() - alloc0;
        Ok(GpuModel { spec, prefills, kinds, pick: Cell::new(0), tuned: RefCell::new(vec![]), decode, step, tok, sp, logits, tok_rb, conv_state, state_bytes, ckpt,
            st: RefCell::new(SeqState { seq: vec![], checkpoints: vec![], next_slot: 0 }), vram_weights: vram, vram_total, max_ctx, pt, words_bitmap: wbits })
    }

    /// tokens currently held in the KV cache (the conversation so far)
    pub fn seq_len(&self) -> usize { self.st.borrow().seq.len() }

    /// forget the sequence (the next call starts from position 0)
    pub fn reset(&self, g: &Gpu) {
        for b in &self.conv_state { g.queue.write_buffer(b, 0, &vec![0u8; self.state_bytes as usize]); }
        let mut s = self.st.borrow_mut(); s.seq.clear(); s.checkpoints.clear();
    }

    fn write_step(&self, g: &Gpu, pos: usize, nt: usize) { g.queue.write_buffer(&self.step, 0, bytemuck::cast_slice(&[pos as u32, nt as u32, 0, 0])); }

    fn encode(e: &mut wgpu::CommandEncoder, ops: &[Op]) {
        let mut p = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        for op in ops { p.set_pipeline(&op.pipe); p.set_bind_group(0, &op.bg, &[]); p.dispatch_workgroups(op.wg.0, op.wg.1, 1); }
    }

    /// set the sampler for one request: header, seen bitmap from the prompt, counts cleared when used
    fn set_sampler(&self, g: &Gpu, p: &Params, prompt: &[u32]) {
        let mut h = [0u32; 32];
        h[0] = p.repetition_penalty.to_bits(); h[1] = p.top_k; h[2] = p.temperature.max(0.0).to_bits();
        h[3] = p.top_p.to_bits(); h[4] = p.min_p.to_bits(); h[5] = p.seed; h[6] = 0;
        let mut flags = 0u32;
        if p.min_tokens > 0 && !p.stop.is_empty() { flags |= 1; }
        if p.repetition_penalty != 1.0 { flags |= 2; }
        if p.frequency_penalty != 0.0 || p.presence_penalty != 0.0 { flags |= 4; }
        h[7] = flags; h[8] = p.frequency_penalty.to_bits(); h[9] = p.presence_penalty.to_bits(); h[10] = p.min_tokens;
        h[11] = p.stop.len().min(4) as u32; for (i, s) in p.stop.iter().take(4).enumerate() { h[12 + i] = *s; }
        let mut bm = vec![0u32; self.words_bitmap];
        for &t in prompt { if (t as usize) < self.spec.n_vocab { bm[t as usize / 32] |= 1 << (t % 32); } }
        g.queue.write_buffer(&self.sp, 0, bytemuck::cast_slice(&h));
        g.queue.write_buffer(&self.sp, 128, bytemuck::cast_slice(&bm));
        if flags & 4 != 0 { g.queue.write_buffer(&self.sp, (128 + 4 * self.words_bitmap) as u64, &vec![0u8; 4 * self.spec.n_vocab]); }
    }

    fn save_checkpoint(&self, g: &Gpu, pos: usize) {
        let mut s = self.st.borrow_mut();
        if s.checkpoints.iter().any(|&(p, _)| p == pos) { return; }
        let slot = if s.checkpoints.len() < CHECKPOINTS { s.checkpoints.len() } else {
            let i = s.next_slot % CHECKPOINTS; s.next_slot += 1; let slot = s.checkpoints[i].1; s.checkpoints.remove(i); slot };
        let mut e = g.device.create_command_encoder(&Default::default());
        for (src, dst) in self.conv_state.iter().zip(&self.ckpt[slot]) { e.copy_buffer_to_buffer(src, 0, dst, 0, self.state_bytes); }
        g.queue.submit([e.finish()]);
        s.checkpoints.push((pos, slot));
    }

    /// Choose where to resume for `prompt`: keep the common prefix with the GPU's sequence when the state is
    /// at its end, else restore the latest checkpoint inside the common prefix, else start over.
    fn resume_point(&self, g: &Gpu, prompt: &[u32]) -> usize {
        let mut s = self.st.borrow_mut();
        let lcp = s.seq.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1));
        if lcp == s.seq.len() && lcp > 0 { return lcp; }
        if let Some(&(pos, slot)) = s.checkpoints.iter().filter(|(p, _)| *p <= lcp && *p > 0).max_by_key(|(p, _)| *p) {
            let mut e = g.device.create_command_encoder(&Default::default());
            for (dst, src) in self.conv_state.iter().zip(&self.ckpt[slot]) { e.copy_buffer_to_buffer(src, 0, dst, 0, self.state_bytes); }
            g.queue.submit([e.finish()]);
            s.seq.truncate(pos);
            s.checkpoints.retain(|(p, _)| *p <= pos);
            return pos;
        }
        drop(s);
        self.reset(g);
        0
    }

    /// Logits after `toks` computed one token per step through the decode graph (GEMV kernels, independent of
    /// the prefill matmul): the reference for the prefill self-check. Clobbers the sequence state.
    async fn decode_ref(&self, g: &Gpu, toks: &[u32]) -> Vec<f32> {
        self.reset(g);
        for (i, &t) in toks.iter().enumerate() {
            g.queue.write_buffer(&self.tok, 0, bytemuck::bytes_of(&t));
            self.write_step(g, i, 1);
            let mut e = g.device.create_command_encoder(&Default::default());
            Self::encode(&mut e, &self.decode.body);
            if i + 1 == toks.len() { Self::encode(&mut e, &self.decode.tail); }
            g.queue.submit([e.finish()]);
        }
        self.logits(g).await
    }

    /// Self-check and tune the prefill matmul, run at load:
    /// - every candidate kernel's last-token logits after a fixed 40-token prompt must match the decode path's
    ///   (same argmax, max |difference| within 2% of the largest logit). Kernels that disagree are dropped; this
    ///   is what catches a kernel the GPU's shader compiler gets wrong;
    /// - among those that pass, one full prefill pass of each is timed and the fastest kept.
    /// Errors (loudly, instead of producing garbage) if no kernel passes. Resets the sequence.
    /// Returns (kernel, check max-diff or pass ms) entries for logging.
    pub async fn tune(&self, g: &Gpu) -> Result<Vec<(String, f64)>> {
        let mut out = vec![];
        let check: Vec<u32> = (0..40u32).map(|i| 1000 + (i * 37) % 30000).collect();
        let reference = self.decode_ref(g, &check).await;
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        let scale = reference.iter().fold(0f32, |m, x| m.max(x.abs()));
        if !scale.is_finite() || scale == 0.0 { bail!("self-check: decode path produced invalid logits (max |logit| {scale})"); }
        let mut ok = vec![];
        for k in 0..self.prefills.len() {
            self.pick.set(k); self.reset(g);
            let _ = self.prefill_at(g, &check, 0, true).await;
            let l = self.logits(g).await;
            let d = l.iter().zip(&reference).fold(0f32, |m, (a, b)| if (a - b).abs().is_nan() { f32::INFINITY } else { m.max((a - b).abs()) });
            out.push((format!("{}:check", self.kinds[k].name()), d as f64));
            if am(&l) == am(&reference) && d <= 0.02 * scale { ok.push(k); }
        }
        if ok.is_empty() {
            self.reset(g);
            bail!("self-check failed: no prefill kernel matches the decode path on this GPU ({out:?})");
        }
        if ok.len() > 1 {
            let toks: Vec<u32> = (0..self.pt as u32).map(|i| 1000 + i).collect();
            let mut best = (f64::MAX, ok[0]);
            for &k in &ok {
                self.pick.set(k); self.reset(g);
                let _ = self.prefill_at(g, &toks, 0, true).await;          // compile + warm
                let t0 = now_ms();
                let _ = self.prefill_at(g, &toks, 0, true).await;
                let ms = now_ms() - t0;
                out.push((self.kinds[k].name(), ms));
                if ms < best.0 { best = (ms, k); }
            }
            self.pick.set(best.1);
        } else { self.pick.set(ok[0]); }
        self.reset(g);
        *self.tuned.borrow_mut() = out.clone();
        Ok(out)
    }
    /// use the prefill kernel named `name` (one of those built at load); false if it was not built
    pub fn set_prefill_kernel(&self, name: &str) -> bool {
        match self.kinds.iter().position(|k| k.name() == name) { Some(i) => { self.pick.set(i); true } None => false }
    }
    /// the prefill matmul kernel in use: "rows" or "tile{tokens}x{chunks}"
    pub fn prefill_kernel(&self) -> String { self.kinds[self.pick.get()].name() }

    /// Prefill `toks` starting at position `pos0` (state must be at pos0); returns the sampled next token.
    async fn prefill_at(&self, g: &Gpu, toks: &[u32], pos0: usize, sample: bool) -> Option<u32> {
        let n = toks.len();
        let mut i = 0;
        while i < n {
            let m = (n - i).min(self.pt);
            let last = i + m == n;
            g.queue.write_buffer(&self.tok, 0, bytemuck::cast_slice(&toks[i..i + m]));
            self.write_step(g, pos0 + i, m);
            let mut e = g.device.create_command_encoder(&Default::default());
            let pf = &self.prefills[self.pick.get()];
            Self::encode(&mut e, &pf.body);
            if last && sample { Self::encode(&mut e, &pf.tail); e.copy_buffer_to_buffer(&self.tok, 0, &self.tok_rb, 0, 4); }
            g.queue.submit([e.finish()]);
            i += m;
        }
        if !sample { return None; }
        Some(bytemuck::cast_slice::<u8, u32>(&g.map_read(&self.tok_rb, 4).await)[0])
    }

    /// k decode steps in one submit, continuing from the sampled token on the GPU; returns the k new tokens
    async fn decode_k(&self, g: &Gpu, k: usize) -> Vec<u32> {
        let mut e = g.device.create_command_encoder(&Default::default());
        for t in 0..k {
            Self::encode(&mut e, &self.decode.body); Self::encode(&mut e, &self.decode.tail);
            e.copy_buffer_to_buffer(&self.tok, 0, &self.tok_rb, 4 * t as u64, 4);
        }
        g.queue.submit([e.finish()]);
        bytemuck::cast_slice(&g.map_read(&self.tok_rb, 4 * k as u64).await).to_vec()
    }

    /// Generate up to `max_new` tokens after `prompt` (the whole conversation; its common prefix with the
    /// previous call is reused). `on_tokens(new)` is called after every decode chunk; returning false cancels.
    pub async fn generate(&self, g: &Gpu, prompt: &[u32], p: &Params, max_new: usize, chunk: usize,
                          on_tokens: &mut dyn FnMut(&[u32]) -> bool) -> Result<Generation> {
        if prompt.is_empty() { bail!("empty prompt"); }
        if prompt.len() + 1 > self.max_ctx { bail!("prompt of {} tokens exceeds the context ({})", prompt.len(), self.max_ctx); }
        let t0 = now_ms();
        let start = self.resume_point(g, prompt);
        self.set_sampler(g, p, prompt);
        let first = self.prefill_at(g, &prompt[start..], start, true).await.ok_or_else(|| anyhow!("prefill produced no token"))?;
        { self.st.borrow_mut().seq = prompt.to_vec(); }
        self.save_checkpoint(g, prompt.len());
        let t1 = now_ms();
        let budget = max_new.max(1).min(self.max_ctx - prompt.len());
        // `all`: every sampled token in order (including decode overshoot past a stop, which the GPU still
        // processed); `out`: what the caller gets. Step i of a decode chunk processes all[i] and samples all[i+1].
        let mut all = vec![first];
        let mut out = vec![first];
        let mut processed = 0usize;
        let cont = on_tokens(&[first]);
        let finish = if p.stop.contains(&first) { Finish::Stop } else if out.len() >= budget { Finish::Length }
            else if !cont { Finish::Cancelled } else {
            loop {
                let k = chunk.max(1).min(MAX_BATCH).min(budget - out.len());
                let new = self.decode_k(g, k).await;
                processed += k;
                all.extend_from_slice(&new);
                let stop_at = new.iter().position(|t| p.stop.contains(t));
                let take = stop_at.map(|i| i + 1).unwrap_or(k);
                out.extend_from_slice(&new[..take]);
                let cont = on_tokens(&new[..take]);
                if stop_at.is_some() { break Finish::Stop; }
                if out.len() >= budget { break Finish::Length; }
                if !cont { break Finish::Cancelled; }
            }
        };
        self.st.borrow_mut().seq.extend_from_slice(&all[..processed]);
        let t2 = now_ms();
        Ok(Generation { tokens: out, finish, prompt_tokens: prompt.len(), cached_tokens: start, prefill_ms: t1 - t0, decode_ms: t2 - t1 })
    }

    /// Low level, for tests: prefill `toks` from position `pos0` (single tokens if `one_by_one`), sampling the
    /// next token with `p`; afterwards [`Self::logits`] holds the last token's logits.
    pub async fn prefill_raw(&self, g: &Gpu, toks: &[u32], pos0: usize, p: &Params, one_by_one: bool) -> u32 {
        if pos0 == 0 { self.reset(g); }
        self.set_sampler(g, p, toks);
        let mut last = 0;
        if one_by_one { for (i, &t) in toks.iter().enumerate() { last = self.prefill_at(g, &[t], pos0 + i, true).await.unwrap(); } }
        else { last = self.prefill_at(g, toks, pos0, true).await.unwrap(); }
        { let mut s = self.st.borrow_mut(); s.seq.truncate(pos0); s.seq.extend_from_slice(toks); }
        last
    }
    /// Low level, for tests: k more decode steps after prefill_raw.
    pub async fn decode_raw(&self, g: &Gpu, k: usize) -> Vec<u32> {
        let v = self.decode_k(g, k).await;
        self.st.borrow_mut().seq.extend_from_slice(&v);
        v
    }

    /// GPU time per kernel kind for one decode step, or (`prefill`) one full prefill pass at the
    /// current position (one compute pass per op, timestamps around each). Clobbers the KV after seq_len.
    pub async fn profile(&self, g: &Gpu, prefill: bool) -> Result<Vec<(String, f64, usize)>> { self.profile_at(g, prefill, None).await }
    /// `profile` with the pass placed at position `at` (attention then reads `at` cached positions; their
    /// contents are whatever the KV cache holds, which does not change the cost)
    pub async fn profile_at(&self, g: &Gpu, prefill: bool, at: Option<usize>) -> Result<Vec<(String, f64, usize)>> {
        if !g.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) { bail!("adapter has no timestamp queries"); }
        let gr = if prefill { &self.prefills[self.pick.get()] } else { &self.decode };
        let nt = if prefill { self.pt } else { 1 };
        let pos = at.unwrap_or(self.seq_len()).min(self.max_ctx - nt) as u32;
        g.queue.write_buffer(&self.step, 0, bytemuck::cast_slice(&[pos, nt as u32, 0u32, 0u32]));
        let ops: Vec<&Op> = gr.body.iter().chain(&gr.tail).collect();
        let n = ops.len() as u32;
        let qs = g.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 * n });
        let rb = g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16 * n as u64, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let mut e = g.device.create_command_encoder(&Default::default());
        for (i, op) in ops.iter().enumerate() {
            let mut p = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &qs, beginning_of_pass_write_index: Some(2 * i as u32), end_of_pass_write_index: Some(2 * i as u32 + 1) }) });
            p.set_pipeline(&op.pipe); p.set_bind_group(0, &op.bg, &[]); p.dispatch_workgroups(op.wg.0, op.wg.1, 1);
        }
        e.resolve_query_set(&qs, 0..2 * n, &rb, 0);
        g.queue.submit([e.finish()]);
        let ts: Vec<u64> = bytemuck::cast_slice(&g.read(&rb, 16 * n as u64).await).to_vec();
        let period = g.queue.get_timestamp_period() as f64;
        let mut agg: Vec<(String, f64, usize)> = vec![];
        for (i, op) in ops.iter().enumerate() {
            let us = (ts[2 * i + 1].saturating_sub(ts[2 * i])) as f64 * period / 1e3;
            match agg.iter_mut().find(|a| a.0 == op.label) { Some(a) => { a.1 += us; a.2 += 1; } None => agg.push((op.label.clone(), us, 1)) }
        }
        agg.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        // the same ops as one compute pass (as generate runs them): the gap to the per-op sum is per-dispatch cost
        let qs1 = g.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 });
        let rb1 = g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let mut best = f64::MAX;
        for _ in 0..3 {
            let mut e = g.device.create_command_encoder(&Default::default());
            {
                let mut p = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &qs1, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1) }) });
                for op in &ops { p.set_pipeline(&op.pipe); p.set_bind_group(0, &op.bg, &[]); p.dispatch_workgroups(op.wg.0, op.wg.1, 1); }
            }
            e.resolve_query_set(&qs1, 0..2, &rb1, 0);
            g.queue.submit([e.finish()]);
            let t: Vec<u64> = bytemuck::cast_slice(&g.read(&rb1, 16).await).to_vec();
            best = best.min(t[1].saturating_sub(t[0]) as f64 * period / 1e3);
        }
        agg.insert(0, ("<one pass>".to_string(), best, n as usize));
        Ok(agg)
    }
    pub fn n_ops(&self) -> usize { self.decode.body.len() + self.decode.tail.len() }
    pub async fn logits(&self, g: &Gpu) -> Vec<f32> { bytemuck::cast_slice(&g.read(&self.logits, (self.spec.n_vocab * 4) as u64).await).to_vec() }
}
