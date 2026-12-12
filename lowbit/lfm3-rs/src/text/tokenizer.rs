//! LFM3 tokenizer built from the GGUF alone (no tokenizer.json), on top of HF `tokenizers`
//! so the semantics match transformers exactly (onig regex natively, fancy-regex on wasm32).
use crate::gguf::{Gguf, Value};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::sync::Arc;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{Vocab, BPE};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::processors::byte_level::ByteLevel as ByteLevelPost;
use tokenizers::{AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior};

/// the LFM2/LFM3 pre-tokenizer split regex (`tokenizer.ggml.pre` = "lfm2")
pub const SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// GGUF token types (llama.cpp `llama_token_type`)
const TT_CONTROL: i64 = 3;
const TT_USER_DEFINED: i64 = 4;
const TT_UNUSED: i64 = 5;
/// CONTROL tokens in the GGUF that HF's tokenizer.json marks `special: false` (kept by skip_special decode)
const NOT_SPECIAL: [&str; 2] = ["<|tool_call_start|>", "<|tool_call_end|>"];

fn str_arr<'a>(g: &'a Gguf, k: &str) -> Result<Vec<&'a str>> {
    g.get(k).and_then(Value::as_arr).with_context(|| format!("gguf: missing {k}"))?
        .iter().map(|v| v.as_str().ok_or_else(|| anyhow!("gguf: {k} is not a string array"))).collect()
}

/// GPT-2 byte-level alphabet: char -> byte (inverse of `bytes_char`)
fn char_bytes() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..=255u32 {
        if !bs.contains(&b) { bs.push(b); cs.push(256 + n); n += 1; }
    }
    bs.into_iter().zip(cs).map(|(b, c)| (char::from_u32(c).unwrap(), b as u8)).collect()
}

pub struct Tokenizer {
    pub hf: tokenizers::Tokenizer,
    tokens: Arc<Vec<String>>,
    /// raw bytes of each token (byte-level decoded; added tokens as their text), for streaming decode
    bytes: Arc<Vec<Vec<u8>>>,
    special: Arc<Vec<bool>>,
    by_str: HashMap<String, u32>,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let model = g.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("");
        if model != "gpt2" { bail!("tokenizer: unsupported tokenizer.ggml.model {model:?} (want gpt2 byte-level BPE)"); }
        let tokens = str_arr(g, "tokenizer.ggml.tokens")?;
        let merges = str_arr(g, "tokenizer.ggml.merges")?;
        let types: Vec<i64> = match g.get("tokenizer.ggml.token_type").and_then(Value::as_arr) {
            Some(a) => a.iter().map(|v| v.as_u64().map(|x| x as i64).unwrap_or(1)).collect(),
            None => vec![1; tokens.len()],
        };
        if types.len() != tokens.len() { bail!("tokenizer: {} token types for {} tokens", types.len(), tokens.len()); }
        let is_added = |t: i64| t == TT_CONTROL || t == TT_USER_DEFINED;
        // HF keeps added tokens out of the BPE vocab; their ids follow the model vocab, in id order.
        // That only reproduces the GGUF ids if the added tokens form the tail; otherwise keep them in the vocab too.
        // UNUSED padding rows ([PADn], to round the embedding up) are not in tokenizer.json: left out entirely.
        let first_added = types.iter().position(|&t| is_added(t)).unwrap_or(tokens.len());
        let tail = types[first_added..].iter().all(|&t| is_added(t) || t == TT_UNUSED)
            && types[first_added..].iter().skip_while(|&&t| t != TT_UNUSED).all(|&t| t == TT_UNUSED);
        let n_model = if tail { first_added } else { tokens.len() };
        let mut vocab: Vocab = Default::default();
        vocab.reserve(n_model);
        for (i, t) in tokens[..n_model].iter().enumerate() { vocab.insert((*t).to_string(), i as u32); }
        let merges: Vec<(String, String)> = merges.iter().map(|m| {
            // byte-level tokens never contain a raw space, so the first space past index 0 separates the pair
            let c0 = m.chars().next().map(char::len_utf8).unwrap_or(0);
            let k = m[c0..].find(' ').map(|k| k + c0).ok_or_else(|| anyhow!("tokenizer: bad merge {m:?}"))?;
            Ok((m[..k].to_string(), m[k + 1..].to_string()))
        }).collect::<Result<_>>()?;
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).ignore_merges(true).byte_fallback(false)
            .build().map_err(|e| anyhow!("tokenizer: bpe: {e}"))?;
        let mut hf = tokenizers::Tokenizer::new(bpe);
        let split = Split::new(SplitPattern::Regex(SPLIT_REGEX.into()), SplitDelimiterBehavior::Isolated, false)
            .map_err(|e| anyhow!("tokenizer: split regex: {e}"))?;
        let pre = Sequence::new(vec![PreTokenizerWrapper::Split(split), PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, false))]);
        hf.with_pre_tokenizer(Some(pre));
        hf.with_post_processor(Some(ByteLevelPost::new(true, false, true)));
        hf.with_decoder(Some(ByteLevelDecoder::new(true, true, true)));
        // added tokens: CONTROL -> special, USER_DEFINED -> not special (tokenizer.json marks <think>, <tool_call>, ... special=false)
        let added: Vec<AddedToken> = (0..tokens.len()).filter(|&i| is_added(types[i])).map(|i| {
            AddedToken::from(tokens[i], types[i] == TT_CONTROL && !NOT_SPECIAL.contains(&tokens[i])).normalized(false).single_word(false).lstrip(false).rstrip(false)
        }).collect();
        hf.add_tokens(&added);
        // verify every id round-trips (catches any id shift in the added vocabulary)
        for (i, t) in tokens.iter().enumerate() {
            if types[i] == TT_UNUSED && i >= n_model { continue; }
            if hf.token_to_id(t) != Some(i as u32) { bail!("tokenizer: id mismatch for {t:?}: gguf {i}, built {:?}", hf.token_to_id(t)); }
        }
        let cb = char_bytes();
        let bytes = tokens.iter().enumerate().map(|(i, t)| {
            if is_added(types[i]) { return t.as_bytes().to_vec(); }
            if types[i] == TT_UNUSED && i >= n_model { return vec![]; } // HF decode drops unknown ids
            // same rule as the ByteLevel decoder: map every char, else keep the token's UTF-8 as-is
            t.chars().map(|c| cb.get(&c).copied()).collect::<Option<Vec<u8>>>().unwrap_or_else(|| t.as_bytes().to_vec())
        }).collect();
        let special = types.iter().zip(&tokens).map(|(&t, s)| t == TT_CONTROL && !NOT_SPECIAL.contains(s)).collect();
        let by_str = tokens.iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        Ok(Tokenizer {
            hf, tokens: Arc::new(tokens.iter().map(|s| s.to_string()).collect()), bytes: Arc::new(bytes),
            special: Arc::new(special), by_str,
        })
    }

    /// token ids for `text`; special/added tokens in the text are parsed, no BOS is added
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.hf.encode_fast(text, false).map(|e| e.get_ids().to_vec()).unwrap_or_default()
    }
    pub fn try_encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.hf.encode_fast(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec())
    }
    /// text of `ids`; `skip_special` drops CONTROL tokens (<|im_end|>, ...) as HF's skip_special_tokens does
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        self.hf.decode(ids, skip_special).unwrap_or_default()
    }
    /// the raw vocabulary string of a token (byte-level form, e.g. "Ġthe")
    pub fn token_str(&self, id: u32) -> Option<&str> { self.tokens.get(id as usize).map(|s| s.as_str()) }
    pub fn id(&self, token: &str) -> Option<u32> { self.by_str.get(token).copied() }
    pub fn vocab_size(&self) -> usize { self.tokens.len() }
    pub fn is_special(&self, id: u32) -> bool { self.special.get(id as usize).copied().unwrap_or(false) }
    pub fn stream_decoder(&self, skip_special: bool) -> StreamDecoder {
        StreamDecoder { bytes: self.bytes.clone(), special: self.special.clone(), skip_special, pending: vec![] }
    }
}

/// Incremental decoder for streaming: each `push` returns only newly completed UTF-8 text.
/// Bytes of a multi-byte character split across tokens are held until the character completes;
/// invalid bytes come out as U+FFFD exactly like the full `decode`.
pub struct StreamDecoder {
    bytes: Arc<Vec<Vec<u8>>>,
    special: Arc<Vec<bool>>,
    skip_special: bool,
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, id: u32) -> String {
        let i = id as usize;
        if i >= self.bytes.len() || (self.skip_special && self.special[i]) { return String::new(); }
        self.pending.extend_from_slice(&self.bytes[i]);
        self.drain(false)
    }
    /// flush whatever is held (an incomplete trailing character becomes U+FFFD)
    pub fn finish(&mut self) -> String { self.drain(true) }

    fn drain(&mut self, all: bool) -> String {
        let mut out = String::new();
        let mut p = 0;
        loop {
            match std::str::from_utf8(&self.pending[p..]) {
                Ok(s) => { out.push_str(s); p = self.pending.len(); break; }
                Err(e) => {
                    let ok = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[p..p + ok]).unwrap());
                    p += ok;
                    match e.error_len() {
                        Some(n) => { out.push('\u{FFFD}'); p += n; }
                        None => { // incomplete sequence at the end: wait for more bytes
                            if all { out.push('\u{FFFD}'); p = self.pending.len(); }
                            break;
                        }
                    }
                }
            }
        }
        self.pending.drain(..p);
        out
    }
}
