//! Parse LFM3 assistant output: `<think>reasoning</think>content<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
//! Parameter values are typed from the tool's JSON schema, like vLLM's qwen3_coder parser.
use serde_json::{Map, Value};

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const CALL_OPEN: &str = "<tool_call>";
pub const CALL_CLOSE: &str = "</tool_call>";

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParsedAssistant {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub errors: Vec<String>,
}

/// Parse one complete assistant generation. Reasoning is everything before `</think>`, with or without the
/// opening `<think>` (the prompt usually ends with `<think>`, so the generation starts inside the reasoning).
pub fn parse_assistant(text: &str, tools: Option<&Value>) -> ParsedAssistant {
    let mut out = ParsedAssistant::default();
    let rest = match text.find(THINK_CLOSE) {
        Some(k) => {
            let r = &text[..k];
            let r = r.strip_prefix(THINK_OPEN).unwrap_or(r);
            if !r.is_empty() { out.reasoning = Some(r.to_string()); }
            &text[k + THINK_CLOSE.len()..]
        }
        None => match text.strip_prefix(THINK_OPEN) {
            Some(r) => { // reasoning never closed (truncated generation)
                out.errors.push("unterminated <think>".into());
                if !r.is_empty() { out.reasoning = Some(r.to_string()); }
                ""
            }
            None => text,
        },
    };
    let mut rest = rest;
    match rest.find(CALL_OPEN) {
        None => { out.content = rest.to_string(); return out; }
        Some(k) => { out.content = rest[..k].to_string(); rest = &rest[k..]; }
    }
    while let Some(k) = rest.find(CALL_OPEN) {
        let between = &rest[..k];
        if !between.trim().is_empty() { out.content.push_str(between); }
        let body_start = k + CALL_OPEN.len();
        let (body, next) = match rest[body_start..].find(CALL_CLOSE) {
            Some(e) => (&rest[body_start..body_start + e], &rest[body_start + e + CALL_CLOSE.len()..]),
            None => { out.errors.push("unterminated <tool_call>".into()); (&rest[body_start..], "") }
        };
        match parse_call_body(body, tools, &mut out.errors) { Some(c) => out.tool_calls.push(c), None => {} }
        rest = next;
    }
    if !rest.trim().is_empty() { out.content.push_str(rest); }
    out
}

/// strip exactly one leading and one trailing "\n" (the template wraps names and values in newlines)
fn strip_nl(s: &str) -> &str {
    let s = s.strip_prefix('\n').unwrap_or(s);
    s.strip_suffix('\n').unwrap_or(s)
}

/// parse the inside of one `<tool_call>...</tool_call>` block
pub fn parse_call_body(body: &str, tools: Option<&Value>, errors: &mut Vec<String>) -> Option<ToolCall> {
    let Some(f) = body.find("<function=") else { errors.push(format!("tool_call without <function=: {:?}", trunc(body))); return None; };
    let after = &body[f + "<function=".len()..];
    let Some(gt) = after.find('>') else { errors.push("unterminated <function= tag".into()); return None; };
    let name = after[..gt].trim().to_string();
    let mut fbody = &after[gt + 1..];
    match fbody.find("</function>") { Some(e) => fbody = &fbody[..e], None => errors.push(format!("{name}: missing </function>")) }
    let props = schema_props(tools, &name);
    if tools.is_some() && props.is_none() { errors.push(format!("unknown tool {name:?}")); }
    let mut arguments = Map::new();
    let mut p = fbody;
    while let Some(s) = p.find("<parameter=") {
        let a = &p[s + "<parameter=".len()..];
        let Some(gt) = a.find('>') else { errors.push(format!("{name}: unterminated <parameter= tag")); break; };
        let arg = a[..gt].trim().to_string();
        let v = &a[gt + 1..];
        // value ends at </parameter>, or (malformed) at the next <parameter= / end of the function
        let (raw, next) = match v.find("</parameter>") {
            Some(e) => (&v[..e], &v[e + "</parameter>".len()..]),
            None => {
                errors.push(format!("{name}.{arg}: missing </parameter>"));
                match v.find("<parameter=") { Some(e) => (&v[..e], &v[e..]), None => (v, "") }
            }
        };
        let ty = props.and_then(|pr| pr.get(&arg)).and_then(|s| s.get("type"));
        if props.is_some() && props.and_then(|pr| pr.get(&arg)).is_none() { errors.push(format!("{name}: unknown parameter {arg:?}")); }
        let val = convert_value(strip_nl(raw), ty, &format!("{name}.{arg}"), errors);
        arguments.insert(arg, val);
        p = next;
    }
    Some(ToolCall { name, arguments })
}

fn trunc(s: &str) -> &str { match s.char_indices().nth(80) { Some((i, _)) => &s[..i], None => s } }

/// `properties` of the named tool's parameter schema (tools in OpenAI form `{type, function: {name, parameters}}` or bare)
fn schema_props<'a>(tools: Option<&'a Value>, name: &str) -> Option<&'a Map<String, Value>> {
    tools?.as_array()?.iter().map(|t| t.get("function").unwrap_or(t))
        .find(|f| f.get("name").and_then(Value::as_str) == Some(name))
        .map(|f| f.get("parameters").and_then(|p| p.get("properties")).and_then(Value::as_object))
        .map(|p| p.unwrap_or_else(|| { static E: std::sync::OnceLock<Map<String, Value>> = std::sync::OnceLock::new(); E.get_or_init(Map::new) }))
}

fn is_string_type(t: &str) -> bool { matches!(t.to_ascii_lowercase().as_str(), "string" | "str" | "text" | "varchar" | "char" | "enum") }

fn json_kind_ok(v: &Value, t: &str) -> bool {
    match t.to_ascii_lowercase().as_str() {
        "null" => v.is_null(),
        "boolean" | "bool" => v.is_boolean(),
        "integer" | "int" => v.is_i64() || v.is_u64(),
        "number" | "float" | "double" => v.is_number(),
        "array" | "list" => v.is_array(),
        "object" | "dict" => v.is_object(),
        _ => true,
    }
}

/// Type a raw parameter value. String-typed: raw text. Other types: JSON, falling back to the raw string with an error.
/// No schema: JSON if it parses, else the raw string.
pub fn convert_value(raw: &str, ty: Option<&Value>, what: &str, errors: &mut Vec<String>) -> Value {
    let types: Vec<&str> = match ty {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
        _ => vec![],
    };
    if types.is_empty() {
        return serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
    }
    let others: Vec<&str> = types.iter().copied().filter(|t| !is_string_type(t)).collect();
    if others.len() < types.len() {
        // string allowed: keep raw text unless it is JSON of another allowed type (e.g. ["string","null"] with "null")
        if let Ok(v) = serde_json::from_str::<Value>(raw) {
            if !v.is_string() && others.iter().any(|t| json_kind_ok(&v, t)) { return v; }
        }
        return Value::String(raw.to_string());
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(v) => {
            if !others.iter().any(|t| json_kind_ok(&v, t)) { errors.push(format!("{what}: value {:?} does not match type {:?}", trunc(raw), types)); }
            v
        }
        Err(e) => { errors.push(format!("{what}: not valid JSON for type {types:?} ({e}); kept as string")); Value::String(raw.to_string()) }
    }
}

/// A piece of streamed assistant output, routed by kind.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum St { Start, Think, Text, Tools }

/// Streaming splitter: feed decoded text deltas, get reasoning / content deltas as they become unambiguous.
/// Markup that might be the start of `</think>` or `<tool_call>` is held back until it resolves; tool calls come out
/// whole, when their `</tool_call>` arrives.
pub struct StreamParser {
    st: St,
    buf: String,
    tools: Option<Value>,
}

/// length of the longest suffix of `s` that is a proper prefix of `tag` (on a char boundary)
fn partial_suffix(s: &str, tag: &str) -> usize {
    for n in (1..tag.len().min(s.len() + 1)).rev() {
        if s.is_char_boundary(s.len() - n) && tag.starts_with(&s[s.len() - n..]) { return n; }
    }
    0
}

impl StreamParser {
    /// `in_think`: the prompt ended with `<think>` (generation starts inside reasoning)
    pub fn new(in_think: bool, tools: Option<Value>) -> Self {
        StreamParser { st: if in_think { St::Think } else { St::Start }, buf: String::new(), tools }
    }

    pub fn push(&mut self, delta: &str) -> Vec<Delta> {
        self.buf.push_str(delta);
        let mut out = vec![];
        loop {
            match self.st {
                St::Start => {
                    if let Some(r) = self.buf.strip_prefix(THINK_OPEN) { self.buf = r.to_string(); self.st = St::Think; }
                    else if THINK_OPEN.starts_with(self.buf.as_str()) { break; }
                    else { self.st = St::Text; }
                }
                St::Think => match self.buf.find(THINK_CLOSE) {
                    Some(k) => {
                        if k > 0 { out.push(Delta::Reasoning(self.buf[..k].to_string())); }
                        self.buf.drain(..k + THINK_CLOSE.len());
                        self.st = St::Text;
                    }
                    None => { self.emit_held(THINK_CLOSE, true, &mut out); break; }
                },
                St::Text => match self.buf.find(CALL_OPEN) {
                    Some(k) => {
                        if k > 0 { out.push(Delta::Content(self.buf[..k].to_string())); }
                        self.buf.drain(..k);
                        self.st = St::Tools;
                    }
                    None => { self.emit_held(CALL_OPEN, false, &mut out); break; }
                },
                St::Tools => {
                    let t = self.buf.trim_start();
                    if t.is_empty() || (t.len() < CALL_OPEN.len() && CALL_OPEN.starts_with(t)) { break; }
                    if !t.starts_with(CALL_OPEN) { // ordinary text after the calls
                        self.buf = t.to_string(); self.st = St::Text; continue;
                    }
                    let Some(e) = self.buf.find(CALL_CLOSE) else { break };
                    let s = self.buf.find(CALL_OPEN).unwrap();
                    let body = self.buf[s + CALL_OPEN.len()..e].to_string();
                    self.buf.drain(..e + CALL_CLOSE.len());
                    let mut errs = vec![];
                    if let Some(c) = parse_call_body(&body, self.tools.as_ref(), &mut errs) { out.push(Delta::ToolCall(c)); }
                    out.extend(errs.into_iter().map(Delta::Error));
                }
            }
        }
        out
    }

    fn emit_held(&mut self, tag: &str, reasoning: bool, out: &mut Vec<Delta>) {
        let hold = partial_suffix(&self.buf, tag);
        let n = self.buf.len() - hold;
        if n > 0 {
            let s: String = self.buf.drain(..n).collect();
            out.push(if reasoning { Delta::Reasoning(s) } else { Delta::Content(s) });
        }
    }

    /// end of generation: flush held text; an unfinished tool call is parsed best-effort with an error
    pub fn finish(&mut self) -> Vec<Delta> {
        let buf = std::mem::take(&mut self.buf);
        let mut out = vec![];
        match self.st {
            St::Start | St::Text => if !buf.is_empty() { out.push(Delta::Content(buf)); },
            St::Think => {
                if !buf.is_empty() { out.push(Delta::Reasoning(buf)); }
                out.push(Delta::Error("unterminated <think>".into()));
            }
            St::Tools => {
                let t = buf.trim_start();
                if let Some(b) = t.strip_prefix(CALL_OPEN) {
                    let mut errs = vec!["unterminated <tool_call>".to_string()];
                    if let Some(c) = parse_call_body(b, self.tools.as_ref(), &mut errs) { out.push(Delta::ToolCall(c)); }
                    out.extend(errs.into_iter().map(Delta::Error));
                } else if !t.is_empty() { out.push(Delta::Content(t.to_string())); }
            }
        }
        self.st = St::Text;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const GEN: &str = "plan it</think>Checking.<tool_call>\n<function=get_obs>\n<parameter=code>\n8867-4\n</parameter>\n<parameter=limit>\n5\n</parameter>\n<parameter=filter>\n{\"a\": [1, 2]}\n</parameter>\n</function>\n</tool_call>\n\n<tool_call>\n<function=noop>\n</function>\n</tool_call>";

    fn tools() -> Value {
        json!([{"type": "function", "function": {"name": "get_obs", "parameters": {"type": "object", "properties": {
            "code": {"type": "string"}, "limit": {"type": "integer"}, "filter": {"type": "object"}}}}},
            {"type": "function", "function": {"name": "noop", "parameters": {"type": "object", "properties": {}}}}])
    }

    #[test]
    fn parse_full() {
        let t = tools();
        let p = parse_assistant(GEN, Some(&t));
        assert_eq!(p.reasoning.as_deref(), Some("plan it"));
        assert_eq!(p.content, "Checking.");
        assert_eq!(p.tool_calls.len(), 2);
        assert_eq!(Value::Object(p.tool_calls[0].arguments.clone()), json!({"code": "8867-4", "limit": 5, "filter": {"a": [1, 2]}}));
        assert!(p.errors.is_empty(), "{:?}", p.errors);
        let p2 = parse_assistant(&format!("<think>{GEN}"), Some(&t));
        assert_eq!(p, p2);
    }

    #[test]
    fn stream_matches_full() {
        let t = tools();
        for step in [1, 2, 3, 7, 1000] {
            let mut sp = StreamParser::new(true, Some(t.clone()));
            let chars: Vec<char> = GEN.chars().collect();
            let mut ds = vec![];
            for c in chars.chunks(step) { ds.extend(sp.push(&c.iter().collect::<String>())); }
            ds.extend(sp.finish());
            let r: String = ds.iter().filter_map(|d| if let Delta::Reasoning(s) = d { Some(s.as_str()) } else { None }).collect();
            let c: String = ds.iter().filter_map(|d| if let Delta::Content(s) = d { Some(s.as_str()) } else { None }).collect();
            let calls: Vec<&ToolCall> = ds.iter().filter_map(|d| if let Delta::ToolCall(c) = d { Some(c) } else { None }).collect();
            assert_eq!((r.as_str(), c.as_str(), calls.len()), ("plan it", "Checking.", 2), "step {step}: {ds:?}");
            assert!(!ds.iter().any(|d| matches!(d, Delta::Error(_))));
        }
    }
}
