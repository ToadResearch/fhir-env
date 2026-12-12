//! Browser build of lfm3-gpu (wasm32 + WebGPU). The JS layer (`web/js/lfm3.js`) wraps this into the demo's
//! `Lfm3ForCausalLM` API; this crate exposes the engine at the level of token ids and bytes:
//!   const m = await Engine.load(fetchRange, fileLen, maxCtx, onProgress);   // fetchRange(off, len) -> Promise<Uint8Array>
//!   const r = await m.generate(Uint32Array.from(ids), JSON.stringify(params), maxNew, chunk, onTokens);
//! Weights stream in one tensor at a time, so the page never holds the whole file in wasm memory.
use lfm3_gpu::{read_header, Fetch, Finish, Gpu, GpuModel, Params};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

fn js_err(e: impl std::fmt::Display) -> JsValue { JsError::new(&e.to_string()).into() }

struct JsFetch { f: js_sys::Function }

impl Fetch for JsFetch {
    fn fetch<'a>(&'a mut self, offset: u64, len: u64) -> Pin<Box<dyn Future<Output = anyhow::Result<Vec<u8>>> + 'a>> {
        let p = self.f.call2(&JsValue::NULL, &JsValue::from_f64(offset as f64), &JsValue::from_f64(len as f64));
        Box::pin(async move {
            let p = p.map_err(|e| anyhow::anyhow!("fetch({offset}, {len}) threw: {e:?}"))?;
            let v = JsFuture::from(js_sys::Promise::from(p)).await.map_err(|e| anyhow::anyhow!("fetch({offset}, {len}) failed: {e:?}"))?;
            let a = js_sys::Uint8Array::new(&v);
            if a.length() as u64 != len { anyhow::bail!("fetch({offset}, {len}) returned {} bytes", a.length()); }
            Ok(a.to_vec())
        })
    }
}

use lfm3_rs::text::{parse_assistant, ChatTemplate, Delta, StreamDecoder, StreamParser, Tokenizer};
use serde_json::{json, Value};

struct Inner { g: Gpu, m: GpuModel, header: lfm3_rs::gguf::Gguf, tok: Tokenizer, tmpl: ChatTemplate }

fn parse_json(s: &str) -> Result<Value, JsValue> { serde_json::from_str(s).map_err(js_err) }

/// Streamed assistant text: token ids in, routed reasoning / text deltas out (JSON).
#[wasm_bindgen]
pub struct TextStream { dec: StreamDecoder, parser: StreamParser, text: String, skip: Vec<u32>, think_close: Option<u32>,
                        in_think: bool, reasoning_tokens: usize }

fn deltas_json(ds: Vec<Delta>) -> String {
    let v: Vec<Value> = ds.into_iter().filter_map(|d| match d {
        Delta::Reasoning(t) => Some(json!({"type": "reasoning", "text": t})),
        Delta::Content(t) => Some(json!({"type": "text", "text": t})),
        _ => None, // tool calls are reported once, parsed from the whole reply
    }).collect();
    Value::Array(v).to_string()
}

#[wasm_bindgen]
impl TextStream {
    /// feed generated ids; returns a JSON array of {type: "reasoning"|"text", text}
    pub fn push(&mut self, ids: Vec<u32>) -> String {
        let mut out = vec![];
        for id in ids {
            if self.skip.contains(&id) { continue; }
            if self.in_think { self.reasoning_tokens += 1; if Some(id) == self.think_close { self.in_think = false; } }
            let t = self.dec.push(id);
            if !t.is_empty() { self.text.push_str(&t); out.extend(self.parser.push(&t)); }
        }
        deltas_json(out)
    }
    pub fn finish(&mut self) -> String {
        let t = self.dec.finish();
        let mut out = vec![];
        if !t.is_empty() { self.text.push_str(&t); out.extend(self.parser.push(&t)); }
        out.extend(self.parser.finish());
        deltas_json(out)
    }
    /// everything generated so far, as text (markup included)
    pub fn full_text(&self) -> String { self.text.clone() }
    pub fn reasoning_tokens(&self) -> usize { self.reasoning_tokens }
}

#[wasm_bindgen]
pub struct Engine { inner: Rc<Inner> }

fn num(o: &serde_json::Value, k: &str) -> Option<f64> { o.get(k).and_then(|v| v.as_f64()) }

/// Sampling options from JSON (the demo's GenerateOptions names).
fn params(json: &str) -> Result<Params, JsValue> {
    let o: serde_json::Value = serde_json::from_str(json).map_err(js_err)?;
    let mut p = Params::default();
    let sampling = ["temperature", "top_k", "top_p", "min_p"].iter().any(|k| o.get(*k).is_some());
    p.temperature = if sampling { num(&o, "temperature").unwrap_or(1.0) as f32 } else { 0.0 };
    p.top_k = num(&o, "top_k").map(|v| if v <= 0.0 { 0 } else { v as u32 }).unwrap_or(0);
    p.top_p = num(&o, "top_p").unwrap_or(1.0) as f32;
    p.min_p = num(&o, "min_p").unwrap_or(0.0) as f32;
    p.seed = num(&o, "seed").map(|v| v as u32).unwrap_or_else(|| (js_sys::Math::random() * 4294967295.0) as u32);
    p.repetition_penalty = num(&o, "repetition_penalty").unwrap_or(1.0) as f32;
    p.frequency_penalty = num(&o, "frequency_penalty").unwrap_or(0.0) as f32;
    p.presence_penalty = num(&o, "presence_penalty").unwrap_or(0.0) as f32;
    p.min_tokens = num(&o, "min_tokens").unwrap_or(0.0) as u32;
    p.stop = match o.get("stop_ids") { Some(serde_json::Value::Array(a)) => a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect(), _ => vec![] };
    Ok(p)
}

#[wasm_bindgen]
impl Engine {
    /// Stream the GGUF through `fetch_range(offset, len) -> Promise<Uint8Array>` onto the GPU.
    /// `on_progress(done_bytes, total_bytes)` is called after every tensor.
    /// `prefill_kernel`: a kernel name from an earlier load's `prefill_kernel()` on this GPU, to skip tuning.
    pub async fn load(fetch_range: js_sys::Function, file_len: f64, max_ctx: usize, on_progress: js_sys::Function,
                      prefill_kernel: Option<String>, tuning_json: Option<String>) -> Result<Engine, JsValue> {
        // experimental kernel settings for A/B runs ({"rpw_long": 2, ...}); empty = defaults
        let kv: Vec<(String, usize)> = match tuning_json.as_deref().map(serde_json::from_str::<serde_json::Map<String, Value>>) {
            Some(Ok(m)) => m.into_iter().filter_map(|(k, v)| v.as_u64().map(|v| (k, v as usize))).collect(),
            Some(Err(e)) => return Err(js_err(e)),
            None => vec![],
        };
        lfm3_gpu::wgsl::set_tuning(kv);
        let g = Gpu::new().await.map_err(js_err)?;
        *g.kernel_hint.borrow_mut() = prefill_kernel;
        let mut f = JsFetch { f: fetch_range };
        let header = read_header(&mut f, file_len as u64).await.map_err(js_err)?;
        let m = GpuModel::load(&g, &header, &mut f, max_ctx, &mut |d, t| {
            let _ = on_progress.call2(&JsValue::NULL, &JsValue::from_f64(d as f64), &JsValue::from_f64(t as f64));
        }).await.map_err(js_err)?;
        // warm-up: one prefill pass and one decode step compile every pipeline now, not on the first turn
        let _ = m.prefill_raw(&g, &[0], 0, &Params::default(), false).await;
        let _ = m.decode_raw(&g, 1).await;
        m.reset(&g);
        // pick the faster prefill matmul for this GPU (one full pass of each; also compiles both)
        // and check it: errors here ("self-check failed") rather than generate garbage
        m.tune(&g).await.map_err(js_err)?;
        let tok = Tokenizer::from_gguf(&header).map_err(js_err)?;
        let tmpl = ChatTemplate::from_gguf(&header).map_err(js_err)?;
        Ok(Engine { inner: Rc::new(Inner { g, m, header, tok, tmpl }) })
    }

    /// Generate after `prompt` (the whole conversation; its common prefix with the previous call is reused).
    /// `on_tokens(Uint32Array) -> bool` after every chunk of `chunk` tokens (false cancels). Resolves to
    /// `{tokens: Uint32Array, finish: "stop"|"length"|"cancelled", prompt_tokens, cached_tokens, prefill_ms, decode_ms}`.
    pub fn generate(&self, prompt: Vec<u32>, params_json: String, max_new: usize, chunk: usize, on_tokens: js_sys::Function) -> js_sys::Promise {
        let s = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let p = params(&params_json)?;
            let mut cb = |t: &[u32]| -> bool {
                on_tokens.call1(&JsValue::NULL, &js_sys::Uint32Array::from(t).into()).map(|v| v.as_bool() != Some(false)).unwrap_or(false)
            };
            let r = s.m.generate(&s.g, &prompt, &p, max_new, chunk, &mut cb).await.map_err(js_err)?;
            let o = js_sys::Object::new();
            let set = |k: &str, v: JsValue| { let _ = js_sys::Reflect::set(&o, &k.into(), &v); };
            set("tokens", js_sys::Uint32Array::from(&r.tokens[..]).into());
            set("finish", match r.finish { Finish::Stop => "stop", Finish::Length => "length", Finish::Cancelled => "cancelled" }.into());
            set("prompt_tokens", (r.prompt_tokens as f64).into());
            set("cached_tokens", (r.cached_tokens as f64).into());
            set("prefill_ms", r.prefill_ms.into());
            set("decode_ms", r.decode_ms.into());
            Ok(o.into())
        })
    }

    /// Render the GGUF's chat template (messages and tools as JSON text), with the generation prompt.
    pub fn render_chat(&self, messages_json: &str, tools_json: Option<String>, enable_thinking: bool) -> Result<String, JsValue> {
        let msgs = parse_json(messages_json)?;
        let tools = match tools_json { Some(t) => Some(parse_json(&t)?), None => None };
        self.inner.tmpl.render(&msgs, tools.as_ref(), true, enable_thinking).map_err(js_err)
    }
    /// Tokenize text (special tokens parsed, no BOS added: the template writes it).
    pub fn encode(&self, text: &str) -> Vec<u32> { self.inner.tok.encode(text) }
    pub fn decode(&self, ids: Vec<u32>, skip_special: bool) -> String { self.inner.tok.decode(&ids, skip_special) }
    pub fn token_id(&self, token: &str) -> Option<u32> { self.inner.tok.id(token) }
    /// A streaming splitter for one reply. `in_think`: the prompt ended with `<think>`. `stop_ids` are not decoded.
    pub fn new_stream(&self, in_think: bool, tools_json: Option<String>, stop_ids: Vec<u32>) -> Result<TextStream, JsValue> {
        let tools = match tools_json { Some(t) => Some(parse_json(&t)?), None => None };
        Ok(TextStream { dec: self.inner.tok.stream_decoder(false), parser: StreamParser::new(in_think, tools), text: String::new(),
            skip: stop_ids, think_close: self.inner.tok.id("</think>"), in_think, reasoning_tokens: 0 })
    }
    /// Parse a whole reply into {reasoning, content, tool_calls: [{name, arguments, errors?}], errors} (JSON).
    pub fn parse_reply(&self, text: &str, tools_json: Option<String>) -> Result<String, JsValue> {
        let tools = match tools_json { Some(t) => Some(parse_json(&t)?), None => None };
        let p = parse_assistant(text, tools.as_ref());
        let calls: Vec<Value> = p.tool_calls.iter().map(|c| json!({"name": c.name, "arguments": c.arguments})).collect();
        Ok(json!({"reasoning": p.reasoning, "content": p.content, "tool_calls": calls, "errors": p.errors}).to_string())
    }

    /// GPU time per kernel kind (needs timestamp-query): one decode step, or (`prefill`) one full prefill pass.
    /// Resolves to JSON {us_per_pass, ops, by_kernel: [[label, us, count], ...]}. Clobbers the sequence (reset).
    pub fn profile(&self, prefill: bool, at: Option<usize>) -> js_sys::Promise {
        let s = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let p = s.m.profile_at(&s.g, prefill, at).await.map_err(js_err)?;
            s.m.reset(&s.g);
            let tot: f64 = p.iter().filter(|a| !a.0.starts_with('<')).map(|a| a.1).sum();
            let v: Vec<Value> = p.iter().map(|(l, us, k)| json!([l, us, k])).collect();
            Ok(JsValue::from_str(&json!({"us_per_pass": tot, "ops": s.m.n_ops(), "by_kernel": v}).to_string()))
        })
    }

    /// Start a new sequence (drop the KV prefix).
    pub fn reset(&self) { self.inner.m.reset(&self.inner.g); }
    pub fn seq_len(&self) -> usize { self.inner.m.seq_len() }
    pub fn max_ctx(&self) -> usize { self.inner.m.max_ctx }
    /// bytes allocated on the GPU (weights + KV cache + activations)
    pub fn vram_bytes(&self) -> f64 { self.inner.m.vram_total as f64 }
    /// the prefill matmul kernel `load` picked for this GPU: "rows" or "tile"
    pub fn prefill_kernel(&self) -> String { self.inner.m.prefill_kernel() }
    /// what the load-time self-check and tuning measured: [[kernel or kernel:check, ms or max diff], ...] (JSON)
    pub fn tune_report(&self) -> String { serde_json::to_string(&*self.inner.m.tuned.borrow()).unwrap_or_default() }
    pub fn adapter(&self) -> String { format!("{} ({:?})", self.inner.g.info.name, self.inner.g.info.backend) }
    /// a GGUF metadata value as JSON-ish text (e.g. "tokenizer.chat_template")
    pub fn meta_str(&self, key: &str) -> Option<String> { self.inner.header.get(key).and_then(|v| v.as_str()).map(|s| s.to_string()) }
}
