"""Generate cases.jsonl for `lfm3 textcheck`: tokenizer strings plus chat conversations rendered by Python jinja2
with HF transformers' apply_chat_template settings (the reference the Rust minijinja renderer must match byte for byte).

usage: python gen_cases.py <chat_template.jinja> <out.jsonl>
"""
import json
import random
import sys

import jinja2
import jinja2.ext
import jinja2.nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment


class AssistantTracker(jinja2.ext.Extension):
    """HF's {% generation %} extension, minus the index tracking: renders its body unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_generation_support"), [], [], body).set_lineno(lineno)

    @jinja2.pass_eval_context
    def _generation_support(self, context, caller):
        return caller()


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def make_env():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[AssistantTracker, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


# ---------------------------------------------------------------- tokenizer strings
R = random.Random(1234)

FIRST = ["María", "José", "Zoë", "Øystein", "李", "Анна", "محمد", "John", "O'Brien", "Nguyễn", "Ålesund", "Siobhán"]
LAST = ["Smith", "García", "Müller", "王", "Иванов", "Dupont", "Kowalski", "D'Angelo", "Ng", "Ōtsuka"]
LOINC = [("8867-4", "Heart rate", "/min"), ("8480-6", "Systolic blood pressure", "mm[Hg]"), ("2339-0", "Glucose [Mass/volume] in Blood", "mg/dL"),
         ("29463-7", "Body weight", "kg"), ("8310-5", "Body temperature", "Cel"), ("4548-4", "Hemoglobin A1c/Hemoglobin.total in Blood", "%")]
SNOMED = [("44054006", "Diabetes mellitus type 2"), ("38341003", "Hypertensive disorder"), ("195967001", "Asthma"), ("49436004", "Atrial fibrillation")]


def rdate():
    return f"{R.randint(1930, 2026):04d}-{R.randint(1, 12):02d}-{R.randint(1, 28):02d}"


def rdt():
    return rdate() + f"T{R.randint(0, 23):02d}:{R.randint(0, 59):02d}:{R.randint(0, 59):02d}" + R.choice(["Z", "+00:00", "-05:00", ".123Z"])


def patient():
    return {"resourceType": "Patient", "id": f"pat-{R.randint(1, 99999)}", "active": R.random() < .8,
            "name": [{"use": "official", "family": R.choice(LAST), "given": [R.choice(FIRST)]}],
            "gender": R.choice(["male", "female", "other", "unknown"]), "birthDate": rdate(),
            "telecom": [{"system": "phone", "value": f"+1 ({R.randint(200, 999)}) {R.randint(200, 999)}-{R.randint(1000, 9999)}"}],
            "address": [{"line": [f"{R.randint(1, 9999)} Main St\tApt {R.randint(1, 40)}"], "city": "Gainesville", "state": "FL", "postalCode": "32611"}]}


def observation():
    code, disp, unit = R.choice(LOINC)
    return {"resourceType": "Observation", "id": f"obs-{R.randint(1, 10**6)}", "status": "final",
            "code": {"coding": [{"system": "http://loinc.org", "code": code, "display": disp}]},
            "subject": {"reference": f"Patient/pat-{R.randint(1, 99999)}"}, "effectiveDateTime": rdt(),
            "valueQuantity": {"value": round(R.uniform(0, 300), R.randint(0, 3)), "unit": unit, "system": "http://unitsofmeasure.org", "code": unit}}


def condition():
    code, disp = R.choice(SNOMED)
    return {"resourceType": "Condition", "id": f"cond-{R.randint(1, 10**5)}",
            "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]},
            "code": {"coding": [{"system": "http://snomed.info/sct", "code": code, "display": disp}], "text": disp},
            "onsetDateTime": rdt(), "note": [{"text": R.choice(["Pt reports SOB on exertion.", "Ü-wert erhöht → Kontrolle", "患者自述头痛 3 天", "f/u in 2–3 wks; BP 142/91 😟"])}]}


def bundle(n):
    return {"resourceType": "Bundle", "type": "searchset", "total": n,
            "entry": [{"fullUrl": f"urn:uuid:{R.getrandbits(128):032x}", "resource": R.choice([patient, observation, condition])()} for _ in range(n)]}


def dumps_var(o):
    k = R.randrange(4)
    if k == 0: return json.dumps(o)
    if k == 1: return json.dumps(o, indent=2)
    if k == 2: return json.dumps(o, indent="\t", ensure_ascii=False)
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False)


FIXED = [
    "", " ", "  ", "\t", "\n", "\n\n", "\r\n", "a\r\nb\r\n\r\nc", " \n ", "   leading", "trailing   ", "tabs\t\tand  spaces \t mixed",
    "Hello, world!", "hello world", "HELLO WORLD", "I'll", "you're", "DON'T", "it's", "they'VE", "'s", "rock 'n' roll", "O'Neil's chart",
    "12345678901234567890", "3.14159265358979", "-0.0001", "1,234,567.89", "1e-05", "2024-03-05T14:22:01Z", "03/05/2024", "BP 120/80 mmHg",
    "HbA1c 7.2%", "Temp 38.5°C", "SpO₂ 94%", "µg/mL", "≥ 140 ≤ 90", "± 0.5", "½ tab q.i.d.", "x² + y² = z²",
    "café naïve résumé", "Ελληνικά", "Русский текст", "العربية", "עברית", "हिन्दी", "ภาษาไทย", "한국어 텍스트", "日本語のテキスト", "中文文本测试",
    "混合 mixed 텍스트 テキスト", "👍", "👨‍👩‍👧‍👦 family", "🇺🇸🇫🇷", "👋🏽 hi", "🩺💊🏥", "e\u0301 combining", "zero\u200bwidth", "nb\u00a0sp", "ideographic\u3000space",
    "\u2028line sep", "tab\there", "😀😃😄😁😆😅🤣😂", "ℌ𝔢𝔩𝔩𝔬", "\U0001F9EC dna", "a\u0000b", "\x7f del", "\\n literal backslash n",
    "<|im_start|>user\nhi<|im_end|>\n", "<|startoftext|><|im_start|>system\nYou are helpful.<|im_end|>\n", "<think>x</think>", "<think>\n\n</think>\n\n",
    "<tool_call>\n<function=search>\n<parameter=q>\nfoo\n</parameter>\n</function>\n</tool_call>", "<|im_start", "im_start|>", "<think >", "<<think>>",
    "<tool_call><tool_call>", "</tool_call>x", "<tools>\n{}\n</tools>", "<tool_response>\nok\n</tool_response>", "<|im_end|><|im_end|>", "<|pad|>",
    "<|endoftext|>", "<|tool_call_start|>[f(x=1)]<|tool_call_end|>", "text<|im_end|>more", " <|im_start|> spaced ", "<function=a><parameter=b>",
    "def f(x):\n    return x ** 2  # square\n", "fn main() {\n\tprintln!(\"{}\", 1);\n}\n", "SELECT * FROM obs WHERE code = '8867-4' AND value > 100;",
    "<div class=\"a\">&amp; &lt;b&gt;</div>", "^\\d{3}-\\d{4}$", "if (a && b || !c) { x += 1; }", "    indented\n        more\n\tand tab",
    "    ", "\n\n\n\n\n\n\n\n\n\n", "x" * 300, "ab" * 200, " " * 50 + "x", "!!!???...", "---===***", "https://hl7.org/fhir/R4/observation.html#search",
    "GET /Observation?patient=123&code=http://loinc.org|8867-4&_count=50&_sort=-date", "mailto:jane.doe@example.org", "C:\\Users\\data\\file.json",
]


def rand_mix():
    pools = ["abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", " \t\n\r", ".,;:!?'\"()[]{}<>/\\|-_=+*&^%$#@~`",
             "éèêëàâäôöûüçñßøåæœ", "αβγδεζηθλμπσω", "абвгдежзийклмн", "的一是不了人我在有他这中大来上个", "あいうえおかきくけこアイウエオ", "가나다라마바사",
             "😀🎉🔥❤️👍🏽🩺💊", "\u0301\u200d\ufe0f", "<|>"]
    n = R.randint(1, 120)
    out = []
    for _ in range(n):
        p = R.choice(pools)
        out.append("".join(R.choice(p) for _ in range(R.randint(1, 6))))
        if R.random() < .3: out.append(" ")
    s = "".join(out)
    if R.random() < .15:
        k = R.randint(0, len(s))
        s = s[:k] + R.choice(["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<parameter=x>"]) + s[k:]
    return s


def tok_strings():
    out = list(FIXED)
    for _ in range(60): out.append(dumps_var(R.choice([patient, observation, condition])()))
    for n in [5, 10, 25, 40]: out.append(dumps_var(bundle(n)))  # long tool results
    out.append("<tool_response>\n" + json.dumps(bundle(30), ensure_ascii=False) + "\n</tool_response>")
    for _ in range(150): out.append(rand_mix())
    return out


# ---------------------------------------------------------------- chat cases
TOOLS = [
    {"type": "function", "function": {"name": "search_observations", "description": "Search a patient's Observations by LOINC code.",
                                      "parameters": {"type": "object", "properties": {
                                          "patient_id": {"type": "string", "description": "FHIR Patient id"},
                                          "code": {"type": "string"}, "limit": {"type": "integer"}, "since": {"type": ["string", "null"]},
                                          "include_notes": {"type": "boolean"}}, "required": ["patient_id", "code"]}}},
    {"type": "function", "function": {"name": "fhir_query", "description": "Run a FHIR search with structured filters <&> \"quoted\".",
                                      "parameters": {"type": "object", "properties": {
                                          "resource": {"type": "string", "enum": ["Patient", "Observation", "Condition"]},
                                          "filters": {"type": "object"}, "fields": {"type": "array", "items": {"type": "string"}},
                                          "threshold": {"type": "number"}}, "required": ["resource"]}}},
    {"type": "function", "function": {"name": "calc_bmi", "description": "BMI from weight (kg) and height (m) — ±0.1",
                                      "parameters": {"type": "object", "properties": {"weight_kg": {"type": "number"}, "height_m": {"type": "number"}}}}},
]
DEFERRED = {"type": "function", "function": {"name": "hidden_tool", "defer_loading": True, "description": "deferred",
                                             "parameters": {"type": "object", "properties": {}}}}


def tc(name, args, i=0):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}


SYS = {"role": "system", "content": "You are a clinical assistant. Answer from the patient's FHIR record."}
U1 = {"role": "user", "content": "What was the last heart rate for patient pat-42?"}
A_CALL = {"role": "assistant", "content": "", "tool_calls": [tc("search_observations", {"patient_id": "pat-42", "code": "8867-4", "limit": 1})]}
T1 = {"role": "tool", "tool_call_id": "call_0", "content": json.dumps(bundle(2))}
A_FINAL = {"role": "assistant", "content": "The last heart rate was 72 /min."}

CHATS = [
    ("user_only_think", [U1], None, True, True),
    ("user_only_nothink", [U1], None, True, False),
    ("user_only_default", [U1], None, True, None),
    ("system_user", [SYS, U1], None, True, True),
    ("system_tools", [SYS, U1], TOOLS, True, True),
    ("tools_no_system", [U1], TOOLS, True, False),
    ("tools_deferred", [U1], TOOLS + [DEFERRED], True, True),
    ("multi_turn_tool", [SYS, U1, A_CALL, T1, A_FINAL, {"role": "user", "content": "And the glucose?"}], TOOLS, True, True),
    ("multi_turn_tool_nothink", [SYS, U1, A_CALL, T1, A_FINAL, {"role": "user", "content": "And the glucose?"}], TOOLS, True, False),
    ("reasoning_earlier_and_last", [U1, {"role": "assistant", "content": "72 /min.", "reasoning_content": "earlier thought (dropped)"},
                                    {"role": "user", "content": "thanks; BP?"},
                                    {"role": "assistant", "content": "", "reasoning_content": "need BP, call tool",
                                     "tool_calls": [tc("search_observations", {"patient_id": "pat-42", "code": "8480-6"})]},
                                    {"role": "tool", "tool_call_id": "call_0", "content": "{\"value\": 142}"},
                                    {"role": "assistant", "content": "142 mmHg.", "reasoning_content": "final thought (kept)"}], TOOLS, False, True),
    ("think_in_earlier_content", [U1, {"role": "assistant", "content": "<think>old</think>\n\n72 /min."}, {"role": "user", "content": "ok"}], None, True, True),
    ("non_ascii", [{"role": "system", "content": "Réponds en français. 日本語も可。"}, {"role": "user", "content": "Ü? 患者の血圧は？ 🩺 — “quotes” ‘single’"},
                   {"role": "assistant", "content": "", "tool_calls": [tc("fhir_query", {"resource": "Observation", "filters": {"code": "8480-6", "note": "高い ↑ 😟"}})]},
                   {"role": "tool", "tool_call_id": "call_0", "content": "{\"valor\": \"142 mmHg — alto\", \"注\": \"再検\"}"}], TOOLS, True, True),
    ("nested_args", [U1, {"role": "assistant", "content": "Querying.", "tool_calls": [
        tc("fhir_query", {"resource": "Observation", "filters": {"code": {"system": "http://loinc.org", "in": ["8867-4", "8480-6"]}, "date": {"ge": "2024-01-01", "lt": None},
                                                                  "flags": [True, False], "n": 3, "x": 0.5, "tiny": 1e-05, "big": 1e16, "html": "<b>&amp;</b>"},
                          "fields": ["id", "valueQuantity"], "threshold": 98.6})]}], TOOLS, False, True),
    ("multi_calls", [U1, {"role": "assistant", "content": "", "tool_calls": [
        tc("search_observations", {"patient_id": "pat-42", "code": "8867-4", "limit": 3, "since": None, "include_notes": False}, 0),
        tc("calc_bmi", {"weight_kg": 81.2, "height_m": 1.8}, 1),
        tc("search_observations", {"patient_id": "pat-42", "code": "line one\nline two\n", "limit": 10}, 2)]},
        {"role": "tool", "tool_call_id": "call_0", "content": "a"}, {"role": "tool", "tool_call_id": "call_1", "content": "b"},
        {"role": "tool", "tool_call_id": "call_2", "content": "c"}], TOOLS, True, True),
    ("merged_tool_results", [U1, A_CALL, {"role": "tool", "tool_call_id": "call_0", "content": "part 1"},
                             {"role": "tool", "tool_call_id": "call_0", "content": "part 2"}], TOOLS, True, True),
    ("tool_content_list", [U1, A_CALL, {"role": "tool", "tool_call_id": "call_0", "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]}], TOOLS, True, True),
    ("user_content_list", [{"role": "user", "content": [{"type": "text", "text": "Look at "}, {"type": "text", "text": "this record."}]}], None, True, True),
    ("prefill_last_assistant", [U1, {"role": "assistant", "content": "The last heart rate"}], None, False, True),
    ("string_values", [U1, {"role": "assistant", "content": "", "tool_calls": [tc("search_observations", {"patient_id": "123", "code": "\n\nleading newlines", "since": "2024-01-01"})]}], TOOLS, False, True),
    ("empty_string_args", [U1, {"role": "assistant", "content": "", "tool_calls": [tc("calc_bmi", "{}")]}], TOOLS, False, True),
    ("json_string_args_error", [U1, {"role": "assistant", "content": "", "tool_calls": [tc("calc_bmi", "{\"weight_kg\": 80}")]}], TOOLS, False, True),
    ("integer_float_values", [U1, {"role": "assistant", "content": "", "tool_calls": [tc("calc_bmi", {"weight_kg": 80.0, "height_m": 1.75})]}], TOOLS, False, False),
    ("tiny_float_top_level", [U1, {"role": "assistant", "content": "", "tool_calls": [tc("fhir_query", {"resource": "Patient", "threshold": 1e-05})]}], TOOLS, False, True),
    ("system_empty_tools", [{"role": "system", "content": ""}, U1], TOOLS, True, True),
    ("long_tool_result", [SYS, U1, A_CALL, {"role": "tool", "tool_call_id": "call_0", "content": json.dumps(bundle(20), indent=2, ensure_ascii=False)}], TOOLS, True, True),
]


def main():
    tpl_path, out_path = sys.argv[1], sys.argv[2]
    env = make_env()
    tpl = env.from_string(open(tpl_path).read())
    n_tok = n_chat = 0
    with open(out_path, "w") as f:
        for s in tok_strings():
            f.write(json.dumps({"kind": "tok", "text": s}, ensure_ascii=False) + "\n"); n_tok += 1
        for name, msgs, tools, agp, think in CHATS:
            case = {"kind": "chat", "name": name, "messages": msgs, "tools": tools, "add_generation_prompt": agp, "enable_thinking": think}
            kw = dict(messages=msgs, tools=tools, documents=None, add_generation_prompt=agp,
                      bos_token="<|startoftext|>", eos_token="<|im_end|>", pad_token="<|pad|>")
            if think is not None: kw["enable_thinking"] = think
            try:
                case["expected"] = tpl.render(**kw)
            except jinja2.exceptions.TemplateError as e:
                case["expected_error"] = str(e)
            f.write(json.dumps(case, ensure_ascii=False) + "\n"); n_chat += 1
    print(f"wrote {n_tok} tokenizer cases and {n_chat} chat cases to {out_path}")


if __name__ == "__main__":
    main()
