//! Chat-template rendering with minijinja, matching HF transformers' `apply_chat_template`
//! (jinja2 ImmutableSandboxedEnvironment, trim_blocks + lstrip_blocks, loopcontrols, tojson = json.dumps(ensure_ascii=False)).
use crate::gguf::{Gguf, Value as GValue};
use anyhow::{anyhow, Context, Result};
use minijinja::{context, Environment, Error, ErrorKind, Value};
use serde::Serialize;
use std::io;

pub const BOS: &str = "<|startoftext|>";
pub const EOS: &str = "<|im_end|>";
pub const PAD: &str = "<|pad|>";

pub struct ChatTemplate {
    env: Environment<'static>,
}

/// Options beyond the common ones; `None` leaves the variable undefined (the template's `default(...)` applies).
#[derive(Default, Clone, Copy)]
pub struct RenderOpts {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
}

impl ChatTemplate {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let src = g.get("tokenizer.chat_template").and_then(GValue::as_str).context("gguf: no tokenizer.chat_template")?;
        Self::new(src)
    }

    pub fn new(src: &str) -> Result<Self> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_keep_trailing_newline(false);
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        // `{{ x }}` of a float prints Python's str(float) (e.g. 1e-05, not 0.00001)
        env.set_formatter(|out, state, v| {
            if v.kind() == minijinja::value::ValueKind::Number && !v.is_integer() {
                if let Ok(x) = f64::try_from(v.clone()) { return out.write_str(&py_float(x)).map_err(Error::from); }
            }
            minijinja::escape_formatter(out, state, v)
        });
        env.add_function("raise_exception", |msg: String| -> std::result::Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template_owned("chat", strip_generation(src)).map_err(|e| anyhow!("chat template: {e:#}"))?;
        Ok(ChatTemplate { env })
    }

    /// Render OpenAI-style `messages` (a JSON array) with optional `tools` (a JSON array).
    pub fn render(&self, messages: &serde_json::Value, tools: Option<&serde_json::Value>, add_generation_prompt: bool,
                  enable_thinking: bool) -> Result<String> {
        self.render_opts(messages, tools, RenderOpts { add_generation_prompt, enable_thinking: Some(enable_thinking), preserve_thinking: None })
    }

    pub fn render_opts(&self, messages: &serde_json::Value, tools: Option<&serde_json::Value>, o: RenderOpts) -> Result<String> {
        let t = self.env.get_template("chat").map_err(|e| anyhow!("{e}"))?;
        let undef = Value::UNDEFINED;
        let ctx = context! {
            messages => Value::from_serialize(messages),
            tools => tools.map(Value::from_serialize).unwrap_or(Value::from(())),
            documents => Value::from(()),
            add_generation_prompt => o.add_generation_prompt,
            enable_thinking => o.enable_thinking.map(Value::from).unwrap_or(undef.clone()),
            preserve_thinking => o.preserve_thinking.map(Value::from).unwrap_or(undef),
            bos_token => BOS, eos_token => EOS, pad_token => PAD,
        };
        t.render(ctx).map_err(|e| {
            // surface raise_exception's message plainly
            if e.kind() == ErrorKind::InvalidOperation { anyhow!("chat template: {}", e.detail().unwrap_or("error")) } else { anyhow!("chat template: {e:#}") }
        })
    }
}

/// HF's `{% generation %}...{% endgeneration %}` (AssistantTracker) only marks the assistant span and renders its body
/// unchanged. Rewrite the tags to `if true` / `endif`, keeping their whitespace-control dashes so trimming is identical.
pub fn strip_generation(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(k) = rest.find("{%") {
        out.push_str(&rest[..k]);
        let tag = &rest[k..];
        let Some(end) = tag.find("%}") else { out.push_str(tag); rest = ""; break; };
        let inner = &tag[2..end];
        let (l, body) = inner.strip_prefix(['-', '+']).map(|b| (&inner[..1], b)).unwrap_or(("", inner));
        let (body, r) = body.strip_suffix(['-', '+']).map(|b| (b, &body[b.len()..])).unwrap_or((body, ""));
        let word = body.trim();
        let rep = match word { "generation" => Some("if true"), "endgeneration" => Some("endif"), _ => None };
        match rep {
            Some(w) => { out.push_str("{%"); out.push_str(l); out.push(' '); out.push_str(w); out.push(' '); out.push_str(r); out.push_str("%}"); }
            None => out.push_str(&tag[..end + 2]),
        }
        rest = &tag[end + 2..];
    }
    out.push_str(rest);
    out
}

/// `json.dumps(x, ensure_ascii=False)`: ", " / ": " separators, no HTML escaping, insertion order, Python float repr
fn tojson(v: Value) -> std::result::Result<String, Error> {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PyFormatter);
    v.serialize(&mut ser).map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    Ok(String::from_utf8(buf).expect("json is utf-8"))
}

/// Python's `repr(float)`: shortest round-trip digits; scientific when exp < -4 or exp >= 16
pub fn py_float(v: f64) -> String {
    if v.is_nan() { return "NaN".into(); }
    if v.is_infinite() { return if v > 0.0 { "Infinity".into() } else { "-Infinity".into() }; }
    if v == 0.0 { return if v.is_sign_negative() { "-0.0".into() } else { "0.0".into() }; }
    let s = format!("{:e}", v); // shortest digits, e.g. "-1.2345e-5"
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let (neg, mant) = mant.strip_prefix('-').map(|m| (true, m)).unwrap_or((false, mant));
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let sign = if neg { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let n = digits.len() as i32;
        if exp >= n - 1 { // integer valued: digits then zeros, plus ".0"
            format!("{sign}{digits}{}.0", "0".repeat((exp - (n - 1)) as usize))
        } else if exp >= 0 {
            let p = (exp + 1) as usize;
            format!("{sign}{}.{}", &digits[..p], &digits[p..])
        } else {
            format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    } else {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

struct PyFormatter;
impl serde_json::ser::Formatter for PyFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_key<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> { w.write_all(b": ") }
    fn write_f64<W: ?Sized + io::Write>(&mut self, w: &mut W, v: f64) -> io::Result<()> { w.write_all(py_float(v).as_bytes()) }
    fn write_f32<W: ?Sized + io::Write>(&mut self, w: &mut W, v: f32) -> io::Result<()> { self.write_f64(w, v as f64) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn floats() {
        for (v, s) in [(1.5, "1.5"), (3.0, "3.0"), (1e-5, "1e-05"), (1e16, "1e+16"), (1234.5678, "1234.5678"), (0.0001, "0.0001"),
                       (-2.5e-7, "-2.5e-07"), (1e15, "1000000000000000.0"), (98.6, "98.6"), (1.7976931348623157e308, "1.7976931348623157e+308")] {
            assert_eq!(py_float(v), s);
        }
    }
    #[test]
    fn generation_tags() {
        assert_eq!(strip_generation("a{%- generation -%}b{% endgeneration %}c{{ x }}"), "a{%- if true -%}b{% endif %}c{{ x }}");
    }
}
