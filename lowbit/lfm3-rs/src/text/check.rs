//! `lfm3 textcheck`: parity of the GGUF-built tokenizer / template / tool parser against tokenizer.json and
//! reference renders (Python jinja2 with HF's settings) stored in a cases.jsonl.
//!
//! cases.jsonl lines:
//!   {"kind": "tok", "text": "..."}
//!   {"kind": "chat", "name": "...", "messages": [...], "tools": [...]|null, "add_generation_prompt": bool,
//!    "enable_thinking": bool|null, "expected": "..."} or "expected_error": "..." instead of "expected"
use super::{parse_assistant, ChatTemplate, RenderOpts, Tokenizer};
use crate::gguf::Gguf;
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::io::Write;

fn first_diff<T: PartialEq>(a: &[T], b: &[T]) -> usize { a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len())) }

/// returns true when everything matched
pub fn run(gguf: &str, tokjson: &str, cases: &str, dump: Option<&str>) -> Result<bool> {
    let g = Gguf::open(gguf)?;
    let t0 = std::time::Instant::now();
    let tok = Tokenizer::from_gguf(&g)?;
    println!("tokenizer from gguf: {} tokens in {:.0} ms", tok.vocab_size(), t0.elapsed().as_secs_f64() * 1e3);
    let rf = tokenizers::Tokenizer::from_file(tokjson).map_err(|e| anyhow!("{e}"))?;
    let tpl = ChatTemplate::from_gguf(&g)?;
    let mut ok = true;

    // 1. configuration: vocab, added tokens and their flags
    let rv = rf.get_vocab_size(true);
    let mut vocab_bad = 0;
    for id in 0..rv.max(tok.vocab_size()) as u32 {
        if rf.id_to_token(id) != tok.hf.id_to_token(id) { vocab_bad += 1; }
    }
    let ra = rf.get_added_tokens_decoder();
    let oa = tok.hf.get_added_tokens_decoder();
    let mut added_bad = 0;
    for (id, a) in ra.iter() {
        match oa.get(id) {
            Some(b) if a.content == b.content && a.special == b.special && a.normalized == b.normalized && a.lstrip == b.lstrip
                && a.rstrip == b.rstrip && a.single_word == b.single_word => {}
            other => { added_bad += 1; println!("  added token {id} differs: ref {a:?} ours {other:?}"); }
        }
    }
    added_bad += oa.keys().filter(|k| !ra.contains_key(k)).count();
    println!("config: gguf tokens {}, built vocab {} (ref {}) mismatched ids {}; added tokens ref {} ours {} mismatched {}; model vocab ref {} ours {}", tok.vocab_size(),
        tok.hf.get_vocab_size(true), rv, vocab_bad, ra.len(), oa.len(), added_bad, rf.get_vocab_size(false), tok.hf.get_vocab_size(false));
    let cfg = |t: &tokenizers::Tokenizer| -> Value {
        let mut v: Value = serde_json::from_str(&t.to_string(false).unwrap()).unwrap();
        for k in ["added_tokens", "model"] { v.as_object_mut().unwrap().remove(k); }
        v
    };
    let (cr, co) = (cfg(&rf), cfg(&tok.hf));
    let rm: Value = serde_json::from_str(&rf.to_string(false).unwrap()).unwrap();
    let om: Value = serde_json::from_str(&tok.hf.to_string(false).unwrap()).unwrap();
    let strip_model = |m: &Value| { let mut m = m["model"].clone(); for k in ["vocab", "merges"] { m.as_object_mut().unwrap().remove(k); } m };
    let merges_eq = rm["model"]["merges"] == om["model"]["merges"];
    let model_eq = strip_model(&rm) == strip_model(&om);
    println!("config: normalizer/pre_tokenizer/post_processor/decoder identical: {}; model params identical: {}; merges identical: {} ({})",
        cr == co, model_eq, merges_eq, om["model"]["merges"].as_array().map(|a| a.len()).unwrap_or(0));
    if cr != co { println!("  ref  {cr}\n  ours {co}"); }
    if vocab_bad > 0 || added_bad > 0 || cr != co || !merges_eq || !model_eq { ok = false; }

    // 2. cases
    let text = std::fs::read_to_string(cases).with_context(|| format!("read {cases}"))?;
    let mut dumpf = match dump { Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)), None => None };
    let (mut tok_n, mut tok_ok, mut dec_ok, mut stream_ok) = (0, 0, 0, 0);
    let (mut chat_n, mut chat_ok, mut chat_tok_ok, mut chat_rendered, mut rt_n, mut rt_ok) = (0, 0, 0, 0, 0, 0);
    let tok_case = |s: &str, label: &str, tok_n: &mut usize, tok_ok: &mut usize, dec_ok: &mut usize, stream_ok: &mut usize| -> bool {
        *tok_n += 1;
        let a = tok.encode(s);
        let b = rf.encode_fast(s, false).map(|e| e.get_ids().to_vec()).unwrap_or_default();
        let same = a == b;
        if same { *tok_ok += 1 } else {
            let k = first_diff(&a, &b);
            println!("  TOK MISMATCH {label}: {} vs {} ids, first diff at {k}: ours {:?} ref {:?} text {:?}", a.len(), b.len(),
                &a[k..(k + 5).min(a.len())], &b[k..(k + 5).min(b.len())], s.chars().take(80).collect::<String>());
        }
        let d_same = [false, true].iter().all(|&sk| tok.decode(&a, sk) == rf.decode(&b, sk).unwrap_or_default());
        if d_same { *dec_ok += 1 } else { println!("  DECODE MISMATCH {label}"); }
        let mut sd = tok.stream_decoder(false);
        let mut st: String = a.iter().map(|&i| sd.push(i)).collect();
        st.push_str(&sd.finish());
        let s_same = st == tok.decode(&a, false);
        if s_same { *stream_ok += 1 } else { println!("  STREAM DECODE MISMATCH {label}"); }
        same && d_same && s_same
    };
    for (ln, line) in text.lines().enumerate() {
        if line.trim().is_empty() { continue; }
        let c: Value = serde_json::from_str(line).with_context(|| format!("{cases}:{}", ln + 1))?;
        match c["kind"].as_str() {
            Some("tok") => {
                let s = c["text"].as_str().context("tok case without text")?;
                if !tok_case(s, &format!("line {}", ln + 1), &mut tok_n, &mut tok_ok, &mut dec_ok, &mut stream_ok) { ok = false; }
                if let Some(f) = dumpf.as_mut() { writeln!(f, "{}", json!({"text": s, "ids": tok.encode(s)}))?; }
            }
            Some("chat") => {
                chat_n += 1;
                let name = c["name"].as_str().unwrap_or("?").to_string();
                let tools = if c["tools"].is_null() { None } else { Some(&c["tools"]) };
                let o = RenderOpts { add_generation_prompt: c["add_generation_prompt"].as_bool().unwrap_or(false),
                    enable_thinking: c["enable_thinking"].as_bool(), preserve_thinking: c["preserve_thinking"].as_bool() };
                let r = tpl.render_opts(&c["messages"], tools, o);
                let good = match (&r, c["expected"].as_str(), c["expected_error"].as_str()) {
                    (Ok(s), Some(e), _) if s == e => true,
                    (Ok(s), Some(e), _) => {
                        let k = s.char_indices().zip(e.chars()).position(|((_, x), y)| x != y).unwrap_or(s.len().min(e.len()));
                        println!("  CHAT MISMATCH {name}: at char {k}\n    ours {:?}\n    ref  {:?}", s.chars().skip(k.saturating_sub(40)).take(120).collect::<String>(),
                            e.chars().skip(k.saturating_sub(40)).take(120).collect::<String>());
                        false
                    }
                    (Err(err), _, Some(e)) => { let m = err.to_string().contains(e); if !m { println!("  CHAT {name}: error {err} lacks {e:?}"); } m }
                    (Ok(_), None, Some(_)) => { println!("  CHAT {name}: expected an error, rendered fine"); false }
                    (Err(err), _, _) => { println!("  CHAT {name}: render error {err}"); false }
                    _ => false,
                };
                if good { chat_ok += 1 } else { ok = false; }
                if let Ok(s) = &r {
                    chat_rendered += 1;
                    let (mut a, mut b, mut cc, mut d) = (0, 0, 0, 0);
                    if tok_case(s, &format!("chat {name}"), &mut a, &mut b, &mut cc, &mut d) { chat_tok_ok += 1 } else { ok = false; }
                    // tool-call round trip: render each assistant turn with tool_calls, cut out the generated span, parse it back
                    let msgs = c["messages"].as_array().cloned().unwrap_or_default();
                    for (i, m) in msgs.iter().enumerate() {
                        let Some(calls) = m["tool_calls"].as_array() else { continue };
                        if calls.is_empty() || calls.iter().any(|tc| tc["function"]["arguments"].is_string()) { continue; }
                        rt_n += 1;
                        let sub = Value::Array(msgs[..=i].to_vec());
                        let r = tpl.render_opts(&sub, tools, RenderOpts { add_generation_prompt: false, ..o })?;
                        let start = r.rfind("<|im_start|>assistant\n").unwrap() + "<|im_start|>assistant\n".len();
                        let gen = r[start..].strip_suffix("<|im_end|>\n").unwrap_or(&r[start..]);
                        let p = parse_assistant(gen, tools);
                        let want: Vec<(String, Value)> = calls.iter().map(|tc| { let f = tc.get("function").unwrap_or(tc);
                            (f["name"].as_str().unwrap_or("").to_string(), f["arguments"].clone()) }).collect();
                        let got: Vec<(String, Value)> = p.tool_calls.iter().map(|t| (t.name.clone(), Value::Object(t.arguments.clone()))).collect();
                        let want_content = m["content"].as_str().unwrap_or("");
                        let content_ok = want_content.contains("</think>") || p.content == want_content;
                        if want == got && content_ok && p.errors.is_empty() { rt_ok += 1 } else {
                            ok = false;
                            println!("  ROUNDTRIP MISMATCH {name} msg {i}: errors {:?}\n    want {want:?} content {want_content:?}\n    got  {got:?} content {:?}", p.errors, p.content);
                        }
                    }
                }
            }
            k => return Err(anyhow!("{cases}:{}: unknown kind {k:?}", ln + 1)),
        }
    }
    println!("tokenizer: {tok_ok}/{tok_n} identical ids, {dec_ok}/{tok_n} identical decodes, {stream_ok}/{tok_n} stream decodes == decode");
    println!("template: {chat_ok}/{chat_n} identical renders; rendered prompts tokenized identically {chat_tok_ok}/{chat_rendered} ({} expected-error cases)", chat_n - chat_rendered);
    println!("tool calls: {rt_ok}/{rt_n} round trips exact");
    println!("RESULT {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}
