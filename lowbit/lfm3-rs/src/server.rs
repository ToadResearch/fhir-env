//! OpenAI-compatible chat server on the CPU runtime, a drop-in for the llama-server the evals run behind
//! `sampling_proxy.py`: POST /v1/chat/completions (tools, LFM3 tool-call parsing, reasoning_content), GET /v1/models
//! and /health. Accepts llama-server's request fields (repeat_penalty, repeat_last_n, max_tokens, top_k, top_p,
//! min_p, seed, chat_template_kwargs) and the vLLM ones (repetition_penalty, max_completion_tokens).
//!
//! One engine thread owns the model and `slots` sequences and does continuous batching: every forward pass
//! carries the next token of each decoding slot plus a chunk of one slot's prompt (up to BATCH items), so the
//! weights are streamed once for all slots. A slot keeps its KV cache and a conv-state snapshot at the end of
//! its last prompt, so a follow-up turn that extends that prompt only prefills the new part.
//! HTTP is std-only: one thread per connection, HTTP/1.1 with keep-alive, Content-Length bodies.
use crate::gguf::Gguf;
use crate::model::{self, Model, State, BATCH};
use crate::pool::Pool;
use crate::text::{parse_assistant, ChatTemplate, Tokenizer};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::Instant;

pub struct Opts {
    pub model: String, pub host: String, pub port: u16, pub alias: Option<String>, pub threads: usize,
    pub slots: usize, pub ctx: usize,
    // server defaults for sampling (requests override)
    pub temp: f32, pub top_k: usize, pub top_p: f32, pub min_p: f32, pub max_tokens: usize,
    pub repeat_penalty: f32, pub repeat_last_n: i64,
    /// enable_thinking when the request does not say (None: the template's own default)
    pub thinking: Option<bool>,
}

/// Sampling for one request (llama-server semantics with top_p / min_p explicit; the eval's settings make the
/// chain penalties -> top_k -> temperature -> draw, as vLLM).
#[derive(Clone, Debug)]
struct Sampling { temp: f32, top_k: usize, top_p: f32, min_p: f32, rep: f32, rep_last_n: i64, presence: f32, frequency: f32, seed: u64, max_tokens: usize }

struct Request { prompt: Vec<u32>, s: Sampling, stop_ids: Vec<u32>, reply: Sender<Finished> }
struct Finished { tokens: Vec<u32>, finish: &'static str, prompt_tokens: usize, cached_tokens: usize, prefill_ms: f64, decode_ms: f64 }

struct Slot {
    st: State,
    /// tokens the KV cache holds, in order
    seq: Vec<u32>,
    /// conv state at the end of the last prompt (position, per-layer copies), for prefix reuse
    ckpt: Option<(usize, Vec<Vec<f32>>)>,
    job: Option<Job>,
    last_used: u64,
}
struct Job { req: Request, pending: Vec<u32>, out: Vec<u32>, rng: u64, cached: usize, t0: Instant, t_first: Option<Instant>, prompt_len: usize }

pub fn run(o: Opts) -> Result<()> {
    let g: &'static Gguf = Box::leak(Box::new(Gguf::open(&o.model)?));
    let tok = Tokenizer::from_gguf(g)?;
    let tmpl = ChatTemplate::from_gguf(g)?;
    let name = o.alias.clone().unwrap_or_else(|| std::path::Path::new(&o.model).file_name().unwrap().to_string_lossy().into_owned());
    let eos: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.id(t)).collect();
    let (tx, rx) = channel::<Request>();
    let (threads, slots, ctx) = (o.threads, o.slots, o.ctx);
    std::thread::spawn(move || {
        let mut m = Model::load(g).expect("model");
        let pool = Pool::new(threads);
        if std::env::var_os("LFM3_NO_PLACE").is_none() { m.place(&pool, g); }
        engine(&m, &pool, rx, slots, ctx);
    });
    let listener = TcpListener::bind((o.host.as_str(), o.port))?;
    eprintln!("lfm3 server: {} on {}:{} ({} slots x {} ctx, {} threads)", name, o.host, o.port, slots, ctx, threads);
    let shared = std::sync::Arc::new((tok, tmpl, name, eos, o));
    for conn in listener.incoming() {
        let Ok(conn) = conn else { continue };
        let (tx, sh) = (tx.clone(), shared.clone());
        std::thread::spawn(move || { let _ = serve_conn(conn, &tx, &sh.0, &sh.1, &sh.2, &sh.3, &sh.4); });
    }
    Ok(())
}

// ---------------------------------------------------------------- engine

fn engine(m: &Model, pool: &Pool, rx: Receiver<Request>, nslots: usize, ctx: usize) {
    let mut slots: Vec<Slot> = (0..nslots).map(|_| Slot { st: State::new(m, ctx), seq: vec![], ckpt: None, job: None, last_used: 0 }).collect();
    let mut queue: std::collections::VecDeque<Request> = Default::default();
    let mut b = m.scratch();
    let mut clock = 0u64;
    // LFM3_PROFILE=1: every 256 passes, log where the engine's time went (forward by phase, sampling, the rest)
    let (mut t_fwd, mut t_samp, mut passes, mut nitems, mut t_mark) = (0f64, 0f64, 0usize, 0usize, Instant::now());
    loop {
        // take new requests (block when idle)
        if slots.iter().all(|s| s.job.is_none()) && queue.is_empty() {
            match rx.recv() { Ok(r) => queue.push_back(r), Err(_) => return }
        }
        while let Ok(r) = rx.try_recv() { queue.push_back(r); }
        // assign queued requests to free slots: the one that can resume furthest into the prompt (its own earlier
        // turn), else an empty slot, else the least recently used. Scored by the reusable prefix, not the raw common
        // prefix: every Lc prompt shares the system prompt and tools, and a slot holding another conversation can't
        // resume there (its conv state is past it), so picking it would only evict that conversation.
        while let Some(r) = queue.front() {
            let free: Vec<usize> = (0..nslots).filter(|&i| slots[i].job.is_none()).collect();
            if free.is_empty() { break; }
            let best = *free.iter().max_by_key(|&&i| (resume_at(&slots[i], &r.prompt), slots[i].seq.is_empty(), u64::MAX - slots[i].last_used)).unwrap();
            let r = queue.pop_front().unwrap();
            clock += 1; slots[best].last_used = clock;
            start(m, &mut slots[best], r);
        }
        // one forward pass: every decoding slot's next token, then prompt chunks up to BATCH items
        let mut items: Vec<(usize, u32)> = vec![]; let mut want: Vec<usize> = vec![];
        for (i, s) in slots.iter().enumerate() {
            if let Some(j) = &s.job { if j.pending.is_empty() { items.push((i, *j.out.last().unwrap())); want.push(i); } }
        }
        for (i, s) in slots.iter_mut().enumerate() {
            let room = BATCH - items.len();
            if room == 0 { break; }
            if let Some(j) = &mut s.job {
                if !j.pending.is_empty() {
                    let k = room.min(j.pending.len());
                    let chunk: Vec<u32> = j.pending.drain(..k).collect();
                    items.extend(chunk.iter().map(|&t| (i, t)));
                    if j.pending.is_empty() { want.push(i); }
                }
            }
        }
        if items.is_empty() { continue; }
        // sequences in `states` order: map slot index -> position in the states slice
        let mut order: Vec<usize> = items.iter().map(|&(i, _)| i).collect(); order.dedup();
        let mut uniq = order.clone(); uniq.sort(); uniq.dedup();
        // items must group each sequence's tokens together: they do (decode tokens first, one per slot; prompt chunks after)
        let idx = |i: usize| uniq.iter().position(|&u| u == i).unwrap();
        let mapped: Vec<(usize, u32)> = items.iter().map(|&(i, t)| (idx(i), t)).collect();
        let want_m: Vec<usize> = want.iter().map(|&i| idx(i)).collect();
        {
            let mut refs: Vec<&mut State> = vec![];
            let mut rest: &mut [Slot] = &mut slots;
            let mut base = 0;
            for &u in &uniq { let (_, r) = rest.split_at_mut(u - base); let (a, r2) = r.split_at_mut(1); refs.push(&mut a[0].st); rest = r2; base = u + 1; }
            let t = Instant::now();
            m.forward(pool, &mut b, &mut refs, &mapped, &want_m);
            t_fwd += t.elapsed().as_secs_f64();
        }
        passes += 1; nitems += items.len();
        if model::prof::on() && passes % 256 == 0 {
            let wall = t_mark.elapsed().as_secs_f64();
            eprintln!("engine: {passes} passes, {:.1} items/pass; last 256: wall {:.1} ms/pass, forward {:.1}, sampling {:.1}; {}",
                nitems as f64 / 256.0, wall * 1e3 / 256.0, t_fwd * 1e3 / 256.0, t_samp * 1e3 / 256.0, model::prof::report());
            model::prof::reset(); t_fwd = 0.0; t_samp = 0.0; nitems = 0; t_mark = Instant::now();
        }
        let t_s = Instant::now();
        for &(i, t) in &items { slots[i].seq.push(t); }
        // a slot that just finished its prompt: snapshot the conv state there (prefix reuse for the next turn)
        for &i in &want {
            let s = &mut slots[i];
            let j = s.job.as_mut().unwrap();
            if j.out.is_empty() {
                s.ckpt = Some((s.st.pos, s.st.conv_state()));
                j.t_first = Some(Instant::now());
            }
            let next = sample(&s.st.logits, &s.seq, &j.req.s, &mut j.rng, &j.out);
            j.out.push(next);
            let done = if j.req.stop_ids.contains(&next) { Some("stop") }
                else if j.out.len() >= j.req.s.max_tokens { Some("length") }
                else if s.st.pos + 1 >= s.st.max_ctx() { Some("length") } else { None };
            if let Some(f) = done {
                let j = s.job.take().unwrap();
                let tf = j.t_first.unwrap_or(j.t0);
                let mut toks = j.out; if f == "stop" { toks.pop(); }
                let _ = j.req.reply.send(Finished { tokens: toks, finish: f, prompt_tokens: j.prompt_len, cached_tokens: j.cached,
                    prefill_ms: (tf - j.t0).as_secs_f64() * 1e3, decode_ms: tf.elapsed().as_secs_f64() * 1e3 });
            }
        }
        t_samp += t_s.elapsed().as_secs_f64();
    }
}

fn common(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(x, y)| x == y).count() }

/// where a slot can resume a prompt. The conv layers are recurrent: their state can only resume at its end, or at
/// the snapshot taken at the end of the previous prompt; attention KV can be truncated anywhere.
fn resume_at(s: &Slot, prompt: &[u32]) -> usize {
    let p = common(&s.seq, prompt);
    if p == s.seq.len() && p == s.st.pos && p < prompt.len() { p }
    else if let Some((cp, _)) = &s.ckpt { if *cp <= p && *cp < prompt.len() { *cp } else { 0 } } else { 0 }
}

/// set up a slot for a request: reuse the cached prefix where the KV cache and conv state allow it
fn start(m: &Model, s: &mut Slot, r: Request) {
    let resume = resume_at(s, &r.prompt);
    if resume == 0 { s.st.reset(); s.seq.clear(); }
    else if resume < s.st.pos {
        let (cp, conv) = s.ckpt.as_ref().unwrap();
        debug_assert_eq!(*cp, resume);
        s.st.truncate(resume); s.st.set_conv_state(conv); s.seq.truncate(resume);
    }
    let _ = m;
    let seed = r.s.seed;
    let pending = r.prompt[resume..].to_vec();
    s.job = Some(Job { prompt_len: r.prompt.len(), pending, out: vec![], rng: seed ^ 0x9E37_79B9_7F4A_7C15, cached: resume, t0: Instant::now(), t_first: None, req: r });
}

fn xorshift(s: &mut u64) -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s }

/// penalties over the context window -> top_k -> temperature softmax -> min_p / top_p -> draw (greedy at T <= 0)
fn sample(logits: &[f32], seq: &[u32], s: &Sampling, rng: &mut u64, out: &[u32]) -> u32 {
    let mut l: Vec<f32> = logits.to_vec();
    let all: Vec<u32> = seq.iter().copied().collect();
    if s.rep != 1.0 || s.presence != 0.0 || s.frequency != 0.0 {
        let win = if s.rep_last_n < 0 { all.len() } else { (s.rep_last_n as usize).min(all.len()) };
        let mut seen = std::collections::HashMap::<u32, u32>::new();
        for &t in &all[all.len() - win..] { *seen.entry(t).or_default() += 1; }
        let _ = out;
        for (&t, &c) in &seen {
            let v = &mut l[t as usize];
            if s.rep != 1.0 { *v = if *v > 0.0 { *v / s.rep } else { *v * s.rep }; }
            *v -= s.frequency * c as f32 + if c > 0 { s.presence } else { 0.0 };
        }
    }
    if s.temp <= 0.0 { return model::argmax(&l) as u32; }
    let k = if s.top_k == 0 { l.len() } else { s.top_k.min(l.len()) };
    let mut idx: Vec<u32> = (0..l.len() as u32).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| l[b as usize].partial_cmp(&l[a as usize]).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    idx.sort_by(|&a, &b| l[b as usize].partial_cmp(&l[a as usize]).unwrap().then(a.cmp(&b)));
    let mx = l[idx[0] as usize];
    let mut p: Vec<f64> = idx.iter().map(|&i| (((l[i as usize] - mx) / s.temp) as f64).exp()).collect();
    let sum: f64 = p.iter().sum(); p.iter_mut().for_each(|x| *x /= sum);
    let mut keep = p.len();
    if s.min_p > 0.0 { keep = p.iter().position(|&x| x < s.min_p as f64 * p[0]).unwrap_or(keep).max(1); }
    if s.top_p > 0.0 && s.top_p < 1.0 { let mut acc = 0.0; for (i, &x) in p[..keep].iter().enumerate() { acc += x; if acc >= s.top_p as f64 { keep = i + 1; break; } } }
    let tot: f64 = p[..keep].iter().sum();
    let u = (xorshift(rng) >> 11) as f64 / (1u64 << 53) as f64 * tot;
    let mut c = 0.0;
    for i in 0..keep { c += p[i]; if u < c { return idx[i]; } }
    idx[keep - 1]
}

// ---------------------------------------------------------------- HTTP

struct Http { method: String, path: String, body: Vec<u8>, keep_alive: bool }

fn read_req(r: &mut BufReader<TcpStream>) -> Result<Option<Http>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 { return Ok(None); }
    let mut it = line.split_whitespace();
    let (method, path, ver) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string(), it.next().unwrap_or("HTTP/1.1").to_string());
    let (mut len, mut keep_alive, mut chunked) = (0usize, ver != "HTTP/1.0", false);
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 { break; }
        let h = h.trim_end();
        if h.is_empty() { break; }
        if let Some((k, v)) = h.split_once(':') {
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
            match k.as_str() {
                "content-length" => len = v.parse().unwrap_or(0),
                "connection" => keep_alive = !v.eq_ignore_ascii_case("close"),
                "transfer-encoding" => chunked = v.to_ascii_lowercase().contains("chunked"),
                _ => {}
            }
        }
    }
    let mut body = vec![];
    if chunked {
        loop {
            let mut sz = String::new(); r.read_line(&mut sz)?;
            let n = usize::from_str_radix(sz.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            if n == 0 { let mut crlf = String::new(); r.read_line(&mut crlf)?; break; }
            let mut buf = vec![0u8; n]; r.read_exact(&mut buf)?; body.extend(buf);
            let mut crlf = [0u8; 2]; r.read_exact(&mut crlf)?;
        }
    } else { body = vec![0u8; len]; r.read_exact(&mut body)?; }
    Ok(Some(Http { method, path, body, keep_alive }))
}

fn respond(w: &mut TcpStream, code: u16, body: &str, keep_alive: bool) -> Result<()> {
    let reason = match code { 200 => "OK", 400 => "Bad Request", 404 => "Not Found", _ => "Internal Server Error" };
    write!(w, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n{body}",
           body.len(), if keep_alive { "keep-alive" } else { "close" })?;
    w.flush()?;
    Ok(())
}

fn err_json(msg: &str, code: u16) -> String { json!({"error": {"code": code, "message": msg, "type": if code == 400 { "invalid_request_error" } else { "server_error" }}}).to_string() }

fn serve_conn(conn: TcpStream, tx: &Sender<Request>, tok: &Tokenizer, tmpl: &ChatTemplate, name: &str, eos: &[u32], o: &Opts) -> Result<()> {
    let mut w = conn.try_clone()?;
    let mut r = BufReader::new(conn);
    while let Some(req) = read_req(&mut r)? {
        let path = req.path.split('?').next().unwrap_or("").trim_end_matches('/').to_string();
        let ka = req.keep_alive;
        match (req.method.as_str(), path.as_str()) {
            ("GET", "/health") => respond(&mut w, 200, r#"{"status":"ok"}"#, ka)?,
            ("GET", "/v1/models") | ("GET", "/models") => respond(&mut w, 200,
                &json!({"object": "list", "data": [{"id": name, "object": "model", "owned_by": "lfm3-rs"}]}).to_string(), ka)?,
            ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
                match chat(&req.body, tx, tok, tmpl, name, eos, o) {
                    Ok((body, stream)) => if stream { sse(&mut w, &body, ka)? } else { respond(&mut w, 200, &body, ka)? },
                    Err((code, msg)) => respond(&mut w, code, &err_json(&msg, code), ka)?,
                }
            }
            ("POST", "/apply-template") => {
                let v: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                match render(&v, tmpl, o) { Ok(p) => respond(&mut w, 200, &json!({"prompt": p}).to_string(), ka)?, Err(e) => respond(&mut w, 400, &err_json(&e.to_string(), 400), ka)? }
            }
            ("POST", "/tokenize") => {
                let v: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let ids = tok.encode(v["content"].as_str().unwrap_or(""));
                respond(&mut w, 200, &json!({"tokens": ids}).to_string(), ka)?
            }
            _ => respond(&mut w, 404, &err_json("not found", 404), ka)?,
        }
        if !ka { break; }
    }
    Ok(())
}

/// an OpenAI chat-completion object as one SSE chunk (for clients that asked to stream), then [DONE]
fn sse(w: &mut TcpStream, body: &str, ka: bool) -> Result<()> {
    let v: Value = serde_json::from_str(body)?;
    let msg = &v["choices"][0]["message"];
    let mut delta = msg.clone();
    if let Some(tc) = delta.get_mut("tool_calls").and_then(|t| t.as_array_mut()) { for (i, c) in tc.iter_mut().enumerate() { c["index"] = json!(i); } }
    let chunk = json!({"id": v["id"], "object": "chat.completion.chunk", "created": v["created"], "model": v["model"],
        "choices": [{"index": 0, "delta": delta, "finish_reason": v["choices"][0]["finish_reason"]}], "usage": v["usage"]});
    write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: {}\r\n\r\n",
           if ka { "keep-alive" } else { "close" })?;
    for part in [format!("data: {chunk}\n\n"), "data: [DONE]\n\n".to_string()] { write!(w, "{:x}\r\n{part}\r\n", part.len())?; }
    write!(w, "0\r\n\r\n")?; w.flush()?;
    Ok(())
}

/// messages as llama-server templates them: tool-call arguments given as JSON strings become objects
fn render(v: &Value, tmpl: &ChatTemplate, o: &Opts) -> Result<String> {
    let mut msgs = v.get("messages").cloned().ok_or_else(|| anyhow!("no messages"))?;
    if let Some(a) = msgs.as_array_mut() {
        for m in a {
            if let Some(tc) = m.get_mut("tool_calls").and_then(|t| t.as_array_mut()) {
                for c in tc {
                    if let Some(f) = c.get_mut("function") {
                        if let Some(s) = f.get("arguments").and_then(|x| x.as_str()) {
                            let parsed = serde_json::from_str::<Value>(s).unwrap_or(Value::String(s.to_string()));
                            f["arguments"] = parsed;
                        }
                    }
                }
            }
            if m.get("content").map(|c| c.is_null()).unwrap_or(false) { m["content"] = json!(""); }
        }
    }
    let tools = v.get("tools").filter(|t| t.as_array().map(|a| !a.is_empty()).unwrap_or(false));
    let think = v.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")).and_then(|b| b.as_bool()).or(o.thinking);
    tmpl.render_opts(&msgs, tools, crate::text::template::RenderOpts { add_generation_prompt: true, enable_thinking: think, preserve_thinking: None })
}

fn chat(body: &[u8], tx: &Sender<Request>, tok: &Tokenizer, tmpl: &ChatTemplate, name: &str, eos: &[u32], o: &Opts)
        -> std::result::Result<(String, bool), (u16, String)> {
    let v: Value = serde_json::from_slice(body).map_err(|e| (400, format!("bad JSON: {e}")))?;
    let prompt_text = render(&v, tmpl, o).map_err(|e| (400, e.to_string()))?;
    let prompt = tok.encode(&prompt_text);
    if prompt.len() + 1 > o.ctx { return Err((400, format!("the request exceeds the available context size ({} tokens, context {})", prompt.len(), o.ctx))); }
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let rep = f("repeat_penalty").or(f("repetition_penalty")).unwrap_or(o.repeat_penalty as f64) as f32;
    let rep_last_n = v.get("repeat_last_n").and_then(|x| x.as_i64()).unwrap_or(o.repeat_last_n);
    let max_tokens = f("max_tokens").or(f("max_completion_tokens")).map(|x| x as usize).unwrap_or(o.max_tokens).min(o.ctx - prompt.len() - 1);
    let s = Sampling { temp: f("temperature").unwrap_or(o.temp as f64) as f32, top_k: f("top_k").map(|x| x as usize).unwrap_or(o.top_k),
        top_p: f("top_p").unwrap_or(o.top_p as f64) as f32, min_p: f("min_p").unwrap_or(o.min_p as f64) as f32,
        rep, rep_last_n: if rep_last_n == 0 { 0 } else { rep_last_n }, presence: f("presence_penalty").unwrap_or(0.0) as f32,
        frequency: f("frequency_penalty").unwrap_or(0.0) as f32,
        seed: v.get("seed").and_then(|x| x.as_u64()).unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64),
        max_tokens: max_tokens.max(1) };
    let s = if s.rep_last_n == 0 { Sampling { rep: 1.0, ..s } } else { s };
    let (rtx, rrx) = channel();
    tx.send(Request { prompt: prompt.clone(), s, stop_ids: eos.to_vec(), reply: rtx }).map_err(|_| (500, "engine gone".to_string()))?;
    let done = rrx.recv().map_err(|_| (500, "engine gone".to_string()))?;
    // the reply as the model wrote it; a prompt that ends inside <think> means the reply starts in reasoning
    let text = tok.decode(&done.tokens, false);
    let thinking_open = prompt_text.trim_end().ends_with("<think>");
    let tools = v.get("tools").filter(|t| t.as_array().map(|a| !a.is_empty()).unwrap_or(false));
    let p = parse_assistant(&format!("{}{}", if thinking_open { "<think>" } else { "" }, text), tools);
    let calls: Vec<Value> = p.tool_calls.iter().enumerate().map(|(i, c)| json!({"id": format!("call_{:x}_{i}", xorshift(&mut (done.tokens.len() as u64 ^ 0x5bd1e995 ^ prompt.len() as u64))),
        "type": "function", "function": {"name": c.name, "arguments": Value::Object(c.arguments.clone()).to_string()}})).collect();
    let finish = if done.finish == "length" { "length" } else if !calls.is_empty() { "tool_calls" } else { "stop" };
    let mut msg = json!({"role": "assistant", "content": if p.content.trim().is_empty() && !calls.is_empty() { Value::Null } else { json!(p.content) }});
    if let Some(r) = p.reasoning { msg["reasoning_content"] = json!(r); }
    if !calls.is_empty() { msg["tool_calls"] = json!(calls); }
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let n = done.tokens.len() + if done.finish == "stop" { 1 } else { 0 };
    let body = json!({"id": format!("chatcmpl-{created:x}{:x}", prompt.len()), "object": "chat.completion", "created": created, "model": name,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": done.prompt_tokens, "completion_tokens": n, "total_tokens": done.prompt_tokens + n,
                  "prompt_tokens_details": {"cached_tokens": done.cached_tokens}},
        "timings": {"prompt_n": done.prompt_tokens - done.cached_tokens, "prompt_ms": done.prefill_ms, "predicted_n": n, "predicted_ms": done.decode_ms}});
    Ok((body.to_string(), v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false)))
}
