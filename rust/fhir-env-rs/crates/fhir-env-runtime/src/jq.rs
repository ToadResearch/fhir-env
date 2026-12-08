use base64::Engine as _;
use regex::RegexBuilder;
use serde_json::{json, Map, Value};
use std::cmp::Ordering;

/// Bounded, zero-shell, in-process jq-subset filter engine for `Budget-Fold v3` `read_artifact`.
/// Enforces strict step & output caps so hostile/runaway filters never DoS an RL worker.
pub struct JqLimits {
    pub max_steps: usize,
    pub max_depth: usize,
    pub max_results: usize,
    /// Cumulative JSON node allocation budget (prevents exponential amplification DoS like `[.,.]|[.,.]|...`).
    pub max_nodes: usize,
}

impl Default for JqLimits {
    fn default() -> Self {
        Self {
            max_steps: 250_000,
            max_depth: 32,
            max_results: 4096,
            max_nodes: 200_000,
        }
    }
}

struct EvalCtx {
    steps: usize,
    nodes: usize,
    limits: JqLimits,
}

impl EvalCtx {
    fn tick(&mut self) -> Result<(), String> {
        self.steps += 1;
        if self.steps > self.limits.max_steps {
            return Err(format!(
                "jq filter exceeded step budget ({})",
                self.limits.max_steps
            ));
        }
        Ok(())
    }

    fn charge_nodes(&mut self, count: usize) -> Result<(), String> {
        self.nodes = self.nodes.saturating_add(count);
        if self.nodes > self.limits.max_nodes {
            return Err(format!(
                "jq filter exceeded node allocation budget ({})",
                self.limits.max_nodes
            ));
        }
        Ok(())
    }

    fn charge_value(&mut self, v: &Value) -> Result<(), String> {
        let mut stack = vec![v];
        while let Some(cur) = stack.pop() {
            let cost = match cur {
                Value::String(s) => 1 + (s.len() / 64),
                _ => 1,
            };
            self.charge_nodes(cost)?;
            match cur {
                Value::Array(arr) => {
                    for item in arr {
                        stack.push(item);
                    }
                }
                Value::Object(map) => {
                    for val in map.values() {
                        stack.push(val);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Evaluate a jq filter string against a root JSON `Value`, returning a JSON `Value`
/// (single value if 1 output, array if multiple outputs, `null` if 0 outputs).
pub fn eval_jq(filter: &str, input: &Value, limits: JqLimits) -> Result<Value, String> {
    let trimmed = filter.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(input.clone());
    }
    let mut ctx = EvalCtx {
        steps: 0,
        nodes: 0,
        limits,
    };
    let results = eval_pipe(trimmed, vec![input.clone()], &mut ctx, 0)?;
    match results.len() {
        0 => Ok(Value::Null),
        1 => Ok(results.into_iter().next().unwrap()),
        _ => Ok(Value::Array(results)),
    }
}

fn eval_pipe(
    expr: &str,
    mut stream: Vec<Value>,
    ctx: &mut EvalCtx,
    depth: usize,
) -> Result<Vec<Value>, String> {
    if depth > ctx.limits.max_depth {
        return Err("jq filter exceeded max recursion depth".into());
    }
    let stages = split_top_level(expr, '|')?;
    for stage in stages {
        let st = stage.trim();
        if st.is_empty() {
            continue;
        }
        let mut next = Vec::new();
        for val in stream {
            ctx.tick()?;
            let out = eval_stage(st, &val, ctx, depth + 1)?;
            for item in out {
                if next.len() >= ctx.limits.max_results {
                    return Err(format!(
                        "jq filter exceeded max output items ({})",
                        ctx.limits.max_results
                    ));
                }
                ctx.charge_value(&item)?;
                next.push(item);
            }
        }
        stream = next;
    }
    Ok(stream)
}

fn eval_stage(
    stage: &str,
    input: &Value,
    ctx: &mut EvalCtx,
    depth: usize,
) -> Result<Vec<Value>, String> {
    ctx.tick()?;
    let s = strip_outer_parens(stage.trim());

    // Comma union at top level (`a, b`)
    let comma_parts = split_top_level(s, ',')?;
    if comma_parts.len() > 1 {
        let mut out = Vec::new();
        for part in comma_parts {
            ctx.charge_value(input)?;
            let part_out = eval_pipe(part.trim(), vec![input.clone()], ctx, depth + 1)?;
            for item in part_out {
                if out.len() >= ctx.limits.max_results {
                    return Err(format!(
                        "jq filter exceeded max output items ({})",
                        ctx.limits.max_results
                    ));
                }
                ctx.charge_value(&item)?;
                out.push(item);
            }
        }
        return Ok(out);
    }

    // `try <expr>` or `try <expr> catch <fallback>` (suppresses runtime errors cleanly)
    if let Some(rest) = s.strip_prefix("try ") {
        let rest_t = rest.trim();
        let (body, fallback) = match split_top_level_keyword(rest_t, "catch") {
            Some((a, b)) => (a, Some(b)),
            None => (rest_t, None),
        };
        return match eval_pipe(body, vec![input.clone()], ctx, depth + 1) {
            Ok(v) => Ok(v),
            Err(_) => {
                if let Some(fb) = fallback {
                    eval_pipe(fb, vec![input.clone()], ctx, depth + 1)
                } else {
                    Ok(Vec::new())
                }
            }
        };
    }

    // Alternative operator `lhs // rhs` (jq fallback when lhs is null/false/empty)
    if let Some((lhs, rhs)) = split_top_level_op(s, "//") {
        let lv = eval_pipe(lhs, vec![input.clone()], ctx, depth + 1)?;
        let truthy: Vec<Value> = lv.into_iter().filter(is_truthy).collect();
        if !truthy.is_empty() {
            return Ok(truthy);
        }
        return eval_pipe(rhs, vec![input.clone()], ctx, depth + 1);
    }

    // Boolean `or` / `and`
    if let Some((lhs, rhs)) = split_top_level_keyword(s, "or") {
        let lv = eval_single(lhs, input, ctx, depth + 1)?;
        if is_truthy(&lv) {
            return Ok(vec![Value::Bool(true)]);
        }
        let rv = eval_single(rhs, input, ctx, depth + 1)?;
        return Ok(vec![Value::Bool(is_truthy(&rv))]);
    }
    if let Some((lhs, rhs)) = split_top_level_keyword(s, "and") {
        let lv = eval_single(lhs, input, ctx, depth + 1)?;
        if !is_truthy(&lv) {
            return Ok(vec![Value::Bool(false)]);
        }
        let rv = eval_single(rhs, input, ctx, depth + 1)?;
        return Ok(vec![Value::Bool(is_truthy(&rv))]);
    }

    // Comparison operators (`==`, `!=`, `<=`, `>=`, `<`, `>`)
    for op in ["==", "!=", "<=", ">=", "<", ">"] {
        if let Some((lhs, rhs)) = split_top_level_op(s, op) {
            let lv = eval_single(lhs, input, ctx, depth + 1)?;
            let rv = eval_single(rhs, input, ctx, depth + 1)?;
            let b = match op {
                "==" => lv == rv,
                "!=" => lv != rv,
                "<" => compare_json(&lv, &rv) == Ordering::Less,
                "<=" => compare_json(&lv, &rv) != Ordering::Greater,
                ">" => compare_json(&lv, &rv) == Ordering::Greater,
                ">=" => compare_json(&lv, &rv) != Ordering::Less,
                _ => false,
            };
            return Ok(vec![Value::Bool(b)]);
        }
    }

    // Binary `+` concatenation / addition (`a + b`)
    if let Some((lhs, rhs)) = split_top_level_op(s, "+") {
        if !lhs.is_empty() && !rhs.is_empty() {
            let lv = eval_single(lhs, input, ctx, depth + 1)?;
            let rv = eval_single(rhs, input, ctx, depth + 1)?;
            let combined = jq_add(&lv, &rv)?;
            return Ok(vec![combined]);
        }
    }

    // Trailing optional suppression `(expr)?` or `fn(...)?`
    if let Some(inner_opt) = s.strip_suffix('?') {
        if !s.starts_with('.') && !inner_opt.trim().is_empty() {
            return match eval_pipe(inner_opt.trim(), vec![input.clone()], ctx, depth + 1) {
                Ok(v) => Ok(v),
                Err(_) => Ok(Vec::new()),
            };
        }
    }

    // Array constructor `[...]`
    if s.starts_with('[') && s.ends_with(']') {
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(vec![Value::Array(Vec::new())]);
        }
        let items = eval_pipe(inner, vec![input.clone()], ctx, depth + 1)?;
        return Ok(vec![Value::Array(items)]);
    }

    // Object constructor `{k: expr, ...}`
    if s.starts_with('{') && s.ends_with('}') {
        let inner = s[1..s.len() - 1].trim();
        let mut map = Map::new();
        if !inner.is_empty() {
            for pair in split_top_level(inner, ',')? {
                let p = pair.trim();
                if p.is_empty() {
                    continue;
                }
                if let Some((k_raw, v_expr)) = split_top_level_colon(p) {
                    let key = unquote_key(k_raw.trim());
                    let val = eval_single(v_expr.trim(), input, ctx, depth + 1)?;
                    map.insert(key, val);
                } else {
                    // Shorthand `{id, status}` -> `{id: .id, status: .status}`
                    let key = unquote_key(p);
                    let val = input.get(&key).cloned().unwrap_or(Value::Null);
                    map.insert(key, val);
                }
            }
        }
        return Ok(vec![Value::Object(map)]);
    }

    // Literals
    if s == "null" {
        return Ok(vec![Value::Null]);
    }
    if s == "true" {
        return Ok(vec![Value::Bool(true)]);
    }
    if s == "false" {
        return Ok(vec![Value::Bool(false)]);
    }
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        let parsed: Value = serde_json::from_str(s)
            .map_err(|e| format!("Invalid jq string literal {s}: {e}"))?;
        return Ok(vec![parsed]);
    }
    if let Ok(num) = s.parse::<i64>() {
        return Ok(vec![json!(num)]);
    }
    if let Ok(num) = s.parse::<f64>() {
        if !s.starts_with('.') {
            return Ok(vec![json!(num)]);
        }
    }

    // Built-in functions
    match s {
        "." => return Ok(vec![input.clone()]),
        "length" => {
            let n = match input {
                Value::Array(a) => a.len(),
                Value::Object(m) => m.len(),
                Value::String(st) => st.chars().count(),
                Value::Null => 0,
                _ => return Err("length cannot be applied to number/bool".into()),
            };
            return Ok(vec![json!(n)]);
        }
        "keys" => {
            let ks: Vec<Value> = match input {
                Value::Object(m) => {
                    let mut v: Vec<String> = m.keys().cloned().collect();
                    v.sort();
                    v.into_iter().map(Value::String).collect()
                }
                Value::Array(a) => (0..a.len()).map(|i| json!(i)).collect(),
                _ => return Err("keys requires object or array".into()),
            };
            return Ok(vec![Value::Array(ks)]);
        }
        "values" => {
            if input.is_null() {
                return Ok(Vec::new());
            }
            return Ok(vec![input.clone()]);
        }
        "type" => {
            let t = match input {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            };
            return Ok(vec![Value::String(t.into())]);
        }
        "not" => return Ok(vec![Value::Bool(!is_truthy(input))]),
        "reverse" => {
            if let Value::Array(arr) = input {
                let mut v = arr.clone();
                v.reverse();
                return Ok(vec![Value::Array(v)]);
            }
            return Err("reverse requires array".into());
        }
        "first" => {
            if let Value::Array(arr) = input {
                return Ok(vec![arr.first().cloned().unwrap_or(Value::Null)]);
            }
            return Ok(vec![input.clone()]);
        }
        "last" => {
            if let Value::Array(arr) = input {
                return Ok(vec![arr.last().cloned().unwrap_or(Value::Null)]);
            }
            return Ok(vec![input.clone()]);
        }
        "unique" => {
            if let Value::Array(arr) = input {
                let mut sorted = arr.clone();
                sorted.sort_by(compare_json);
                sorted.dedup();
                return Ok(vec![Value::Array(sorted)]);
            }
            return Err("unique requires array".into());
        }
        "min" => {
            if let Value::Array(arr) = input {
                let m = arr
                    .iter()
                    .min_by(|a, b| compare_json(a, b))
                    .cloned()
                    .unwrap_or(Value::Null);
                return Ok(vec![m]);
            }
            return Err("min requires array".into());
        }
        "max" => {
            if let Value::Array(arr) = input {
                let m = arr
                    .iter()
                    .max_by(|a, b| compare_json(a, b))
                    .cloned()
                    .unwrap_or(Value::Null);
                return Ok(vec![m]);
            }
            return Err("max requires array".into());
        }
        "add" => {
            if let Value::Array(arr) = input {
                if arr.is_empty() {
                    return Ok(vec![Value::Null]);
                }
                if arr.iter().all(Value::is_number) {
                    let sum: f64 = arr.iter().filter_map(Value::as_f64).sum();
                    return Ok(vec![json!(sum)]);
                }
                if arr.iter().all(Value::is_string) {
                    let joined: String = arr.iter().filter_map(Value::as_str).collect();
                    return Ok(vec![Value::String(joined)]);
                }
                return Err("add supports arrays of numbers or strings".into());
            }
            return Err("add requires array".into());
        }
        "tostring" => {
            let st = match input {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            return Ok(vec![Value::String(st)]);
        }
        "tonumber" => {
            let n = match input {
                Value::Number(n) => Value::Number(n.clone()),
                Value::String(st) => st
                    .trim()
                    .parse::<f64>()
                    .map(|f| json!(f))
                    .map_err(|_| format!("Cannot convert {st:?} to number"))?,
                _ => return Err("tonumber requires string or number".into()),
            };
            return Ok(vec![n]);
        }
        "ascii_downcase" => {
            return match input {
                Value::String(st) => Ok(vec![Value::String(st.to_ascii_lowercase())]),
                Value::Null => Ok(vec![Value::String(String::new())]),
                _ => Err("ascii_downcase requires string".into()),
            };
        }
        "ascii_upcase" => {
            return match input {
                Value::String(st) => Ok(vec![Value::String(st.to_ascii_uppercase())]),
                Value::Null => Ok(vec![Value::String(String::new())]),
                _ => Err("ascii_upcase requires string".into()),
            };
        }
        "sort" => {
            if let Value::Array(arr) = input {
                let mut sorted = arr.clone();
                sorted.sort_by(compare_json);
                return Ok(vec![Value::Array(sorted)]);
            }
            return Err("sort requires array".into());
        }
        "empty" => return Ok(Vec::new()),
        "any" => {
            if let Value::Array(arr) = input {
                return Ok(vec![Value::Bool(arr.iter().any(is_truthy))]);
            }
            return Err("any requires array".into());
        }
        "all" => {
            if let Value::Array(arr) = input {
                return Ok(vec![Value::Bool(arr.iter().all(is_truthy))]);
            }
            return Err("all requires array".into());
        }
        "fromjson" => {
            if let Value::String(st) = input {
                let v: Value = serde_json::from_str(st)
                    .map_err(|e| format!("fromjson parse error: {e}"))?;
                return Ok(vec![v]);
            }
            return Err("fromjson requires string".into());
        }
        "tojson" => {
            let st = serde_json::to_string(input).map_err(|e| e.to_string())?;
            return Ok(vec![Value::String(st)]);
        }
        "@base64d" => {
            if let Value::String(st) = input {
                let compact: String = st.chars().filter(|c| !c.is_whitespace()).collect();
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(compact.as_bytes())
                    .map_err(|e| format!("@base64d decode error: {e}"))?;
                let decoded = String::from_utf8_lossy(&bytes).into_owned();
                return Ok(vec![Value::String(decoded)]);
            }
            return Err("@base64d requires string".into());
        }
        "@base64" => {
            let raw = match input {
                Value::String(st) => st.clone(),
                other => other.to_string(),
            };
            let enc = base64::engine::general_purpose::STANDARD.encode(raw.as_bytes());
            return Ok(vec![Value::String(enc)]);
        }
        _ => {}
    }

    // Parameterized builtins: `select`, `map`, `map_values`, `sort_by`, `unique_by`, `group_by`,
    // `min_by`, `max_by`, `has`, `contains`, `startswith`, `endswith`, `test`, `join`, `split`,
    // `index`, `rindex`, `any`, `all`, `IN`
    if let Some((fname, arg)) = parse_call(s) {
        match fname {
            "select" => {
                let cond = eval_single(arg, input, ctx, depth + 1)?;
                return if is_truthy(&cond) {
                    Ok(vec![input.clone()])
                } else {
                    Ok(Vec::new())
                };
            }
            "map" => {
                let Value::Array(arr) = input else {
                    return Err("map() requires an array input".into());
                };
                let mut out = Vec::new();
                for item in arr {
                    ctx.tick()?;
                    let mapped = eval_pipe(arg, vec![item.clone()], ctx, depth + 1)?;
                    for m in mapped {
                        if out.len() >= ctx.limits.max_results {
                            return Err(format!(
                                "jq filter exceeded max output items ({})",
                                ctx.limits.max_results
                            ));
                        }
                        ctx.charge_value(&m)?;
                        out.push(m);
                    }
                }
                return Ok(vec![Value::Array(out)]);
            }
            "map_values" => match input {
                Value::Object(map) => {
                    let mut out = Map::new();
                    for (k, v) in map {
                        ctx.tick()?;
                        let mv = eval_pipe(arg, vec![v.clone()], ctx, depth + 1)?;
                        if let Some(first) = mv.into_iter().next() {
                            ctx.charge_value(&first)?;
                            out.insert(k.clone(), first);
                        }
                    }
                    return Ok(vec![Value::Object(out)]);
                }
                Value::Array(arr) => {
                    let mut out = Vec::new();
                    for item in arr {
                        ctx.tick()?;
                        let mv = eval_pipe(arg, vec![item.clone()], ctx, depth + 1)?;
                        if let Some(first) = mv.into_iter().next() {
                            ctx.charge_value(&first)?;
                            out.push(first);
                        }
                    }
                    return Ok(vec![Value::Array(out)]);
                }
                _ => return Err("map_values() requires array or object".into()),
            },
            "sort_by" => {
                let Value::Array(arr) = input else {
                    return Err("sort_by() requires an array input".into());
                };
                let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(arr.len());
                for item in arr {
                    ctx.tick()?;
                    let k = eval_single(arg, item, ctx, depth + 1)?;
                    keyed.push((k, item.clone()));
                }
                keyed.sort_by(|(a, _), (b, _)| compare_json(a, b));
                return Ok(vec![Value::Array(
                    keyed.into_iter().map(|(_, v)| v).collect(),
                )]);
            }
            "unique_by" => {
                let Value::Array(arr) = input else {
                    return Err("unique_by() requires an array input".into());
                };
                let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(arr.len());
                for item in arr {
                    ctx.tick()?;
                    let k = eval_single(arg, item, ctx, depth + 1)?;
                    keyed.push((k, item.clone()));
                }
                keyed.sort_by(|(a, _), (b, _)| compare_json(a, b));
                let mut out: Vec<Value> = Vec::new();
                let mut prev_k: Option<Value> = None;
                for (k, v) in keyed {
                    if prev_k.as_ref().is_none_or(|pk| compare_json(pk, &k) != Ordering::Equal) {
                        out.push(v);
                        prev_k = Some(k);
                    }
                }
                return Ok(vec![Value::Array(out)]);
            }
            "group_by" => {
                let Value::Array(arr) = input else {
                    return Err("group_by() requires an array input".into());
                };
                let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(arr.len());
                for item in arr {
                    ctx.tick()?;
                    let k = eval_single(arg, item, ctx, depth + 1)?;
                    keyed.push((k, item.clone()));
                }
                keyed.sort_by(|(a, _), (b, _)| compare_json(a, b));
                let mut groups: Vec<Value> = Vec::new();
                let mut cur_k: Option<Value> = None;
                let mut cur_grp: Vec<Value> = Vec::new();
                for (k, v) in keyed {
                    if cur_k.as_ref().is_some_and(|ck| compare_json(ck, &k) == Ordering::Equal) {
                        cur_grp.push(v);
                    } else {
                        if !cur_grp.is_empty() {
                            groups.push(Value::Array(std::mem::take(&mut cur_grp)));
                        }
                        cur_k = Some(k);
                        cur_grp.push(v);
                    }
                }
                if !cur_grp.is_empty() {
                    groups.push(Value::Array(cur_grp));
                }
                return Ok(vec![Value::Array(groups)]);
            }
            "min_by" => {
                let Value::Array(arr) = input else {
                    return Err("min_by() requires an array input".into());
                };
                let mut best: Option<(Value, Value)> = None;
                for item in arr {
                    ctx.tick()?;
                    let k = eval_single(arg, item, ctx, depth + 1)?;
                    if best.as_ref().is_none_or(|(bk, _)| compare_json(&k, bk) == Ordering::Less) {
                        best = Some((k, item.clone()));
                    }
                }
                return Ok(vec![best.map(|(_, v)| v).unwrap_or(Value::Null)]);
            }
            "max_by" => {
                let Value::Array(arr) = input else {
                    return Err("max_by() requires an array input".into());
                };
                let mut best: Option<(Value, Value)> = None;
                for item in arr {
                    ctx.tick()?;
                    let k = eval_single(arg, item, ctx, depth + 1)?;
                    if best.as_ref().is_none_or(|(bk, _)| compare_json(&k, bk) == Ordering::Greater) {
                        best = Some((k, item.clone()));
                    }
                }
                return Ok(vec![best.map(|(_, v)| v).unwrap_or(Value::Null)]);
            }
            "test" => {
                let Value::String(haystack) = input else {
                    return Ok(vec![Value::Bool(false)]);
                };
                let parts = split_top_level(arg, ';')?;
                if parts.is_empty() || parts.len() > 2 {
                    return Err("test() expects test(pattern) or test(pattern; flags)".into());
                }
                let pat_val = eval_single(parts[0].trim(), input, ctx, depth + 1)?;
                let Some(pat) = pat_val.as_str() else {
                    return Err("test() pattern must be a string".into());
                };
                let flags_str = if parts.len() == 2 {
                    let fv = eval_single(parts[1].trim(), input, ctx, depth + 1)?;
                    fv.as_str().unwrap_or("").to_string()
                } else {
                    String::new()
                };
                let mut builder = RegexBuilder::new(pat);
                builder.size_limit(64 * 1024).dfa_size_limit(64 * 1024);
                for ch in flags_str.chars() {
                    match ch {
                        'i' => {
                            builder.case_insensitive(true);
                        }
                        'm' => {
                            builder.multi_line(true);
                        }
                        's' => {
                            builder.dot_matches_new_line(true);
                        }
                        'x' => {
                            builder.ignore_whitespace(true);
                        }
                        'g' | 'n' => {}
                        _ => {}
                    }
                }
                let re = builder
                    .build()
                    .map_err(|e| format!("Invalid regex in test(): {e}"))?;
                return Ok(vec![Value::Bool(re.is_match(haystack))]);
            }
            "join" => {
                let Value::Array(arr) = input else {
                    return Err("join() requires an array input".into());
                };
                let sep_v = eval_single(arg, input, ctx, depth + 1)?;
                let Some(sep) = sep_v.as_str() else {
                    return Err("join() separator must be a string".into());
                };
                let mut parts = Vec::with_capacity(arr.len());
                for item in arr {
                    match item {
                        Value::Null => parts.push(String::new()),
                        Value::String(st) => parts.push(st.clone()),
                        Value::Number(n) => parts.push(n.to_string()),
                        Value::Bool(b) => parts.push(b.to_string()),
                        _ => return Err("join() elements must be strings, numbers, booleans, or null".into()),
                    }
                }
                return Ok(vec![Value::String(parts.join(sep))]);
            }
            "split" => {
                let Value::String(st) = input else {
                    return Err("split() requires a string input".into());
                };
                let sep_v = eval_single(arg, input, ctx, depth + 1)?;
                let Some(sep) = sep_v.as_str() else {
                    return Err("split() separator must be a string".into());
                };
                let parts: Vec<Value> = st
                    .split(sep)
                    .map(|p| Value::String(p.to_string()))
                    .collect();
                return Ok(vec![Value::Array(parts)]);
            }
            "index" | "rindex" => {
                let needle = eval_single(arg, input, ctx, depth + 1)?;
                let pos: Option<usize> = match (input, &needle) {
                    (Value::String(h), Value::String(n)) => {
                        if fname == "index" {
                            h.find(n.as_str()).map(|b| h[..b].chars().count())
                        } else {
                            h.rfind(n.as_str()).map(|b| h[..b].chars().count())
                        }
                    }
                    (Value::Array(arr), other) => {
                        if fname == "index" {
                            arr.iter().position(|x| x == other)
                        } else {
                            arr.iter().rposition(|x| x == other)
                        }
                    }
                    _ => None,
                };
                return Ok(vec![pos.map(|i| json!(i)).unwrap_or(Value::Null)]);
            }
            "any" => {
                let parts = split_top_level(arg, ';')?;
                if parts.len() == 2 {
                    let gen = eval_pipe(parts[0].trim(), vec![input.clone()], ctx, depth + 1)?;
                    for item in gen {
                        ctx.tick()?;
                        let cond = eval_single(parts[1].trim(), &item, ctx, depth + 1)?;
                        if is_truthy(&cond) {
                            return Ok(vec![Value::Bool(true)]);
                        }
                    }
                    return Ok(vec![Value::Bool(false)]);
                }
                if let Value::Array(arr) = input {
                    for item in arr {
                        ctx.tick()?;
                        let cond = eval_single(arg, item, ctx, depth + 1)?;
                        if is_truthy(&cond) {
                            return Ok(vec![Value::Bool(true)]);
                        }
                    }
                    return Ok(vec![Value::Bool(false)]);
                }
                let gen = eval_pipe(arg, vec![input.clone()], ctx, depth + 1)?;
                return Ok(vec![Value::Bool(gen.iter().any(is_truthy))]);
            }
            "all" => {
                let parts = split_top_level(arg, ';')?;
                if parts.len() == 2 {
                    let gen = eval_pipe(parts[0].trim(), vec![input.clone()], ctx, depth + 1)?;
                    for item in gen {
                        ctx.tick()?;
                        let cond = eval_single(parts[1].trim(), &item, ctx, depth + 1)?;
                        if !is_truthy(&cond) {
                            return Ok(vec![Value::Bool(false)]);
                        }
                    }
                    return Ok(vec![Value::Bool(true)]);
                }
                if let Value::Array(arr) = input {
                    for item in arr {
                        ctx.tick()?;
                        let cond = eval_single(arg, item, ctx, depth + 1)?;
                        if !is_truthy(&cond) {
                            return Ok(vec![Value::Bool(false)]);
                        }
                    }
                    return Ok(vec![Value::Bool(true)]);
                }
                let gen = eval_pipe(arg, vec![input.clone()], ctx, depth + 1)?;
                return Ok(vec![Value::Bool(gen.iter().all(is_truthy))]);
            }
            "IN" => {
                let candidates = eval_pipe(arg, vec![input.clone()], ctx, depth + 1)?;
                return Ok(vec![Value::Bool(candidates.iter().any(|c| c == input))]);
            }
            "has" => {
                let key_v = eval_single(arg, input, ctx, depth + 1)?;
                let ok = match (input, key_v) {
                    (Value::Object(m), Value::String(k)) => m.contains_key(&k),
                    (Value::Array(a), Value::Number(n)) => {
                        n.as_u64().is_some_and(|i| (i as usize) < a.len())
                    }
                    _ => false,
                };
                return Ok(vec![Value::Bool(ok)]);
            }
            "contains" => {
                let needle = eval_single(arg, input, ctx, depth + 1)?;
                let ok = match (input, &needle) {
                    (Value::String(h), Value::String(n)) => h.contains(n.as_str()),
                    (Value::Array(arr), other) => arr.contains(other),
                    _ => false,
                };
                return Ok(vec![Value::Bool(ok)]);
            }
            "startswith" => {
                let needle = eval_single(arg, input, ctx, depth + 1)?;
                let ok = match (input, needle) {
                    (Value::String(h), Value::String(n)) => h.starts_with(&n),
                    _ => false,
                };
                return Ok(vec![Value::Bool(ok)]);
            }
            "endswith" => {
                let needle = eval_single(arg, input, ctx, depth + 1)?;
                let ok = match (input, needle) {
                    (Value::String(h), Value::String(n)) => h.ends_with(&n),
                    _ => false,
                };
                return Ok(vec![Value::Bool(ok)]);
            }
            _ => return Err(format!("Unsupported jq function: {fname}")),
        }
    }

    // Path navigation starting with `.` (`.entry[].resource.code.coding[0].code`, `.[0:5]`, `.["k"]?`)
    if s.starts_with('.') {
        return eval_path(s, input, ctx);
    }

    Err(format!("Unsupported jq expression: {s}"))
}

fn eval_single(
    expr: &str,
    input: &Value,
    ctx: &mut EvalCtx,
    depth: usize,
) -> Result<Value, String> {
    let v = eval_pipe(expr, vec![input.clone()], ctx, depth)?;
    Ok(v.into_iter().next().unwrap_or(Value::Null))
}

fn eval_path(path: &str, input: &Value, ctx: &mut EvalCtx) -> Result<Vec<Value>, String> {
    let bytes = path.as_bytes();
    let mut i = 1; // skip leading '.'
    let mut cur = vec![input.clone()];

    while i < bytes.len() {
        ctx.tick()?;
        match bytes[i] {
            b'.' => {
                i += 1;
            }
            b'?' => {
                i += 1;
            }
            b'[' => {
                let close = find_matching_bracket(path, i)
                    .ok_or_else(|| format!("Unclosed '[' in jq path: {path}"))?;
                let inner = path[i + 1..close].trim();
                i = close + 1;
                let optional = bytes.get(i) == Some(&b'?');
                if optional {
                    i += 1;
                }

                let mut next = Vec::new();
                if inner.is_empty() {
                    // `.[]` iterate array elements or object values
                    for v in cur {
                        match v {
                            Value::Array(arr) => {
                                if next.len().saturating_add(arr.len()) > ctx.limits.max_results {
                                    return Err(format!(
                                        "jq filter exceeded max output items ({})",
                                        ctx.limits.max_results
                                    ));
                                }
                                for elem in arr {
                                    ctx.charge_value(&elem)?;
                                    next.push(elem);
                                }
                            }
                            Value::Object(map) => {
                                if next.len().saturating_add(map.len()) > ctx.limits.max_results {
                                    return Err(format!(
                                        "jq filter exceeded max output items ({})",
                                        ctx.limits.max_results
                                    ));
                                }
                                for val in map.into_values() {
                                    ctx.charge_value(&val)?;
                                    next.push(val);
                                }
                            }
                            Value::Null if optional => {}
                            _ if optional => {}
                            _ => return Err("Cannot iterate over scalar with []".into()),
                        }
                    }
                } else if inner.starts_with('"') && inner.ends_with('"') && inner.len() >= 2 {
                    let key: String = serde_json::from_str(inner)
                        .map_err(|e| format!("Invalid bracket key {inner}: {e}"))?;
                    for v in cur {
                        next.push(v.get(&key).cloned().unwrap_or(Value::Null));
                    }
                } else if let Some((a_s, b_s)) = inner.split_once(':') {
                    // Slice `.[start:end]`
                    let a_opt = if a_s.trim().is_empty() {
                        None
                    } else {
                        Some(a_s.trim().parse::<isize>().map_err(|_| "Invalid slice start")?)
                    };
                    let b_opt = if b_s.trim().is_empty() {
                        None
                    } else {
                        Some(b_s.trim().parse::<isize>().map_err(|_| "Invalid slice end")?)
                    };
                    for v in cur {
                        match v {
                            Value::Array(arr) => {
                                let len = arr.len() as isize;
                                let s_idx = resolve_idx(a_opt.unwrap_or(0), len);
                                let e_idx = resolve_idx(b_opt.unwrap_or(len), len);
                                if s_idx <= e_idx {
                                    next.push(Value::Array(arr[s_idx..e_idx].to_vec()));
                                } else {
                                    next.push(Value::Array(Vec::new()));
                                }
                            }
                            Value::String(st) => {
                                let chars: Vec<char> = st.chars().collect();
                                let len = chars.len() as isize;
                                let s_idx = resolve_idx(a_opt.unwrap_or(0), len);
                                let e_idx = resolve_idx(b_opt.unwrap_or(len), len);
                                if s_idx <= e_idx {
                                    next.push(Value::String(
                                        chars[s_idx..e_idx].iter().collect(),
                                    ));
                                } else {
                                    next.push(Value::String(String::new()));
                                }
                            }
                            _ => next.push(Value::Null),
                        }
                    }
                } else {
                    let idx: isize = inner
                        .parse()
                        .map_err(|_| format!("Invalid array index [{inner}]"))?;
                    for v in cur {
                        if let Value::Array(arr) = v {
                            let len = arr.len() as isize;
                            let real = if idx < 0 { len + idx } else { idx };
                            if real >= 0 && (real as usize) < arr.len() {
                                next.push(arr[real as usize].clone());
                            } else {
                                next.push(Value::Null);
                            }
                        } else {
                            next.push(Value::Null);
                        }
                    }
                }
                if next.len() > ctx.limits.max_results {
                    return Err(format!(
                        "jq filter exceeded max output items ({})",
                        ctx.limits.max_results
                    ));
                }
                cur = next;
            }
            _ => {
                // Field identifier up to next `.`, `[`, `?`
                let start = i;
                while i < bytes.len()
                    && bytes[i] != b'.'
                    && bytes[i] != b'['
                    && bytes[i] != b'?'
                {
                    i += 1;
                }
                let field = &path[start..i];
                if bytes.get(i) == Some(&b'?') {
                    i += 1;
                }
                let mut next = Vec::with_capacity(cur.len());
                for v in cur {
                    next.push(v.get(field).cloned().unwrap_or(Value::Null));
                }
                cur = next;
            }
        }
    }
    Ok(cur)
}

fn resolve_idx(i: isize, len: isize) -> usize {
    let adjusted = if i < 0 { len + i } else { i };
    adjusted.clamp(0, len) as usize
}

fn jq_add(a: &Value, b: &Value) -> Result<Value, String> {
    match (a, b) {
        (Value::Null, other) | (other, Value::Null) => Ok(other.clone()),
        (Value::Number(na), Value::Number(nb)) => {
            if let (Some(ia), Some(ib)) = (na.as_i64(), nb.as_i64()) {
                Ok(json!(ia.saturating_add(ib)))
            } else {
                Ok(json!(na.as_f64().unwrap_or(0.0) + nb.as_f64().unwrap_or(0.0)))
            }
        }
        (Value::String(sa), Value::String(sb)) => Ok(Value::String(format!("{sa}{sb}"))),
        (Value::Array(aa), Value::Array(ab)) => {
            let mut v = aa.clone();
            v.extend(ab.iter().cloned());
            Ok(Value::Array(v))
        }
        (Value::Object(oa), Value::Object(ob)) => {
            let mut m = oa.clone();
            for (k, v) in ob {
                m.insert(k.clone(), v.clone());
            }
            Ok(Value::Object(m))
        }
        _ => Err(format!("Cannot add {a} and {b}")),
    }
}

fn is_truthy(v: &Value) -> bool {
    !matches!(v, Value::Null | Value::Bool(false))
}

fn compare_json(a: &Value, b: &Value) -> Ordering {
    let rank = |v: &Value| -> u8 {
        match v {
            Value::Null => 0,
            Value::Bool(false) => 1,
            Value::Bool(true) => 2,
            Value::Number(_) => 3,
            Value::String(_) => 4,
            Value::Array(_) => 5,
            Value::Object(_) => 6,
        }
    };
    let ra = rank(a);
    let rb = rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => na
            .as_f64()
            .unwrap_or(0.0)
            .partial_cmp(&nb.as_f64().unwrap_or(0.0))
            .unwrap_or(Ordering::Equal),
        (Value::String(sa), Value::String(sb)) => sa.cmp(sb),
        _ => a.to_string().cmp(&b.to_string()),
    }
}

fn strip_outer_parens(mut s: &str) -> &str {
    loop {
        if !(s.starts_with('(') && s.ends_with(')')) {
            return s;
        }
        let mut depth = 0i32;
        let mut in_str = false;
        let mut esc = false;
        let mut wraps_all = true;
        for (i, ch) in s.char_indices() {
            if in_str {
                if esc {
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    in_str = false;
                }
                continue;
            }
            match ch {
                '"' => in_str = true,
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 && i < s.len() - 1 {
                        wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_all && depth == 0 {
            s = s[1..s.len() - 1].trim();
        } else {
            return s;
        }
    }
}

fn split_top_level(s: &str, delim: char) -> Result<Vec<&str>, String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, ch) in s.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '(' => p += 1,
            ')' => p -= 1,
            '[' => b += 1,
            ']' => b -= 1,
            '{' => c += 1,
            '}' => c -= 1,
            x if x == delim && p == 0 && b == 0 && c == 0 => {
                out.push(&s[start..i]);
                start = i + ch.len_utf8();
            }
            _ => {}
        }
    }
    if in_str || p != 0 || b != 0 || c != 0 {
        return Err(format!("Unbalanced delimiters in jq expression: {s}"));
    }
    out.push(&s[start..]);
    Ok(out)
}

fn split_top_level_colon(s: &str) -> Option<(&str, &str)> {
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, ch) in s.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '(' => p += 1,
            ')' => p -= 1,
            '[' => b += 1,
            ']' => b -= 1,
            '{' => c += 1,
            '}' => c -= 1,
            ':' if p == 0 && b == 0 && c == 0 => return Some((&s[..i], &s[i + 1..])),
            _ => {}
        }
    }
    None
}

fn split_top_level_op<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let opb = op.as_bytes();
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if ch == b'\\' {
                esc = true;
            } else if ch == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match ch {
            b'"' => in_str = true,
            b'(' => p += 1,
            b')' => p -= 1,
            b'[' => b += 1,
            b']' => b -= 1,
            b'{' => c += 1,
            b'}' => c -= 1,
            _ if p == 0 && b == 0 && c == 0 && bytes[i..].starts_with(opb) => {
                // Avoid matching `<` inside `<=` or `>` inside `>=`
                if op.len() == 1 && bytes.get(i + 1) == Some(&b'=') {
                    i += 2;
                    continue;
                }
                return Some((s[..i].trim(), s[i + op.len()..].trim()));
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn split_top_level_keyword<'a>(s: &'a str, kw: &str) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let kwb = kw.as_bytes();
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if ch == b'\\' {
                esc = true;
            } else if ch == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match ch {
            b'"' => in_str = true,
            b'(' => p += 1,
            b')' => p -= 1,
            b'[' => b += 1,
            b']' => b -= 1,
            b'{' => c += 1,
            b'}' => c -= 1,
            _ if p == 0 && b == 0 && c == 0 && bytes[i..].starts_with(kwb) => {
                let left_ok = i > 0 && bytes[i - 1].is_ascii_whitespace();
                let right_ok =
                    i + kwb.len() < bytes.len() && bytes[i + kwb.len()].is_ascii_whitespace();
                if left_ok && right_ok {
                    return Some((s[..i].trim(), s[i + kwb.len()..].trim()));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn parse_call(s: &str) -> Option<(&str, &str)> {
    let open = s.find('(')?;
    if !s.ends_with(')') {
        return None;
    }
    let fname = s[..open].trim();
    if fname.is_empty() || !fname.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    // Verify the `(` at `open` matches the final `)`
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, ch) in s[open..].char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 && open + i < s.len() - 1 {
                    return None;
                }
            }
            _ => {}
        }
    }
    if depth == 0 {
        Some((fname, s[open + 1..s.len() - 1].trim()))
    } else {
        None
    }
}

fn find_matching_bracket(s: &str, open_idx: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (offset, ch) in s[open_idx..].char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open_idx + offset);
                }
            }
            _ => {}
        }
    }
    None
}

fn unquote_key(raw: &str) -> String {
    if raw.starts_with('"') && raw.ends_with('"') && raw.len() >= 2 {
        serde_json::from_str(raw).unwrap_or_else(|_| raw[1..raw.len() - 1].to_string())
    } else {
        raw.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_and_projects_fhir_bundle_in_process() {
        let bundle = json!({
            "resourceType": "Bundle",
            "entry": [
                {"resource": {"resourceType": "Observation", "id": "o1", "status": "final", "valueQuantity": {"value": 11.4, "unit": "g/dL"}}},
                {"resource": {"resourceType": "Observation", "id": "o2", "status": "entered-in-error", "valueQuantity": {"value": 4.0, "unit": "g/dL"}}},
                {"resource": {"resourceType": "Observation", "id": "o3", "status": "final", "valueQuantity": {"value": 12.1, "unit": "g/dL"}}}
            ]
        });
        let res = eval_jq(
            r#"[.entry[].resource | select(.status != "entered-in-error") | {id: .id, val: .valueQuantity.value}]"#,
            &bundle,
            JqLimits::default(),
        )
        .unwrap();
        assert_eq!(res, json!([{"id": "o1", "val": 11.4}, {"id": "o3", "val": 12.1}]));
    }

    #[test]
    fn exponential_memory_amplification_dos_is_blocked_cleanly() {
        let bomb = vec!["[.,.]"; 20].join("|");
        let err = eval_jq(&bomb, &json!({"x": 1}), JqLimits::default())
            .expect_err("exponential jq bomb must error before OOM");
        assert!(
            err.contains("node allocation budget"),
            "unexpected jq DoS error message: {err}"
        );
    }

    #[test]
    fn supports_test_regex_ascii_downcase_alternative_sort_group_join_any_in_base64d() {
        let bundle = json!({
            "resourceType": "Bundle",
            "entry": [
                {"resource": {"id": "o1", "code": {"text": "Estimated GFR (eGFR)", "coding": [{"code": "62238-1", "display": "eGFR"}]}, "status": "final", "val": 42}},
                {"resource": {"id": "o2", "code": {"coding": [{"code": "50954", "display": "Lactate Dehydrogenase (LDH)"}]}, "status": "final", "val": 130}},
                {"resource": {"id": "o3", "code": {"text": "Potassium"}, "status": "preliminary", "val": 4.1}}
            ]
        });

        // 1. `//` alternative + `test(...; "i")` (the #1 failing query in BF3 evals!)
        let egfr = eval_jq(
            r#"[.entry[].resource | select((.code.text // .code.coding[0].display // "") | test("egfr|ldh"; "i")) | .id]"#,
            &bundle,
            JqLimits::default(),
        )
        .unwrap();
        assert_eq!(egfr, json!(["o1", "o2"]));

        // 2. `ascii_downcase | contains(...)`
        let ldh = eval_jq(
            r#"[.entry[].resource | select((.code.coding[0].display // "") | ascii_downcase | contains("dehydrogenase")) | .id]"#,
            &bundle,
            JqLimits::default(),
        )
        .unwrap();
        assert_eq!(ldh, json!(["o2"]));

        // 3. `sort`, `unique_by`, `group_by`, `join`, `IN`, `any`, `@base64d`, `+`
        assert_eq!(
            eval_jq(r#"[3, 1, 2] | sort"#, &json!(null), JqLimits::default()).unwrap(),
            json!([1, 2, 3])
        );
        assert_eq!(
            eval_jq(r#"[.entry[].resource] | unique_by(.status) | map(.status)"#, &bundle, JqLimits::default()).unwrap(),
            json!(["final", "preliminary"])
        );
        assert_eq!(
            eval_jq(r#"[.entry[].resource] | group_by(.status) | map(length)"#, &bundle, JqLimits::default()).unwrap(),
            json!([2, 1])
        );
        assert_eq!(
            eval_jq(r#"[.entry[].resource.id] | join(", ")"#, &bundle, JqLimits::default()).unwrap(),
            json!("o1, o2, o3")
        );
        assert_eq!(
            eval_jq(r#"[.entry[].resource | select(.status | IN("final", "amended")) | .id]"#, &bundle, JqLimits::default()).unwrap(),
            json!(["o1", "o2"])
        );
        assert_eq!(
            eval_jq(r#"[.entry[].resource] | any(.val > 100)"#, &bundle, JqLimits::default()).unwrap(),
            json!(true)
        );
        assert_eq!(
            eval_jq(r#""SGVsbG8gd29ybGQ=" | @base64d"#, &json!(null), JqLimits::default()).unwrap(),
            json!("Hello world")
        );
        assert_eq!(
            eval_jq(r#".entry[0].resource | .id + ":" + .status"#, &bundle, JqLimits::default()).unwrap(),
            json!("o1:final")
        );
    }
}
