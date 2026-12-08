#!/usr/bin/env python3
"""Audit generated clinical notes for style and accuracy.

Style: phrases that mark machine-written prose, typography a clinician would
not type (em dashes, curly quotes, markdown), sentence length, and sentences
repeated across patients (boilerplate). Accuracy: every lab value a note cites
("Na 126", "Cr 0.3") is checked against the admission's real MIMIC-IV results,
both the summary the notes were written from and the full record. Standard
library only.

    python3 scripts/audit_notes.py --notes data/mimic-notes --mimic <dir of Mimic*.ndjson[.gz]> --out audit.md
"""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

TELLS = [
    "notably", "importantly", "it is important", "comprehensive", "holistic", "robust", "delve",
    "multifaceted", "nuanced", "in summary", "in conclusion", "overall,", "additionally,",
    "furthermore,", "moreover,", "underscor", "highlight", "shared decision", "patient-centered",
    "journey", "navigat", "landscape", "meticulous", "crucial", "pivotal", "seamless", "leverag",
    "utiliz", "a testament", "it should be noted", "ensur", "at this juncture", "in the context of",
    "significant concern", "extensive discussion", "lengthy discussion", "all questions were answered",
]
TYPOGRAPHY = {"em dash": "—", "en dash": "–", "curly quote": "[‘’“”]",
              "markdown": r"\*\*|__|^#{2,} ", "unicode bullet": "[•●]", "unicode arrow": "[→←]"}
LABS = {  # note abbreviation -> substrings of MIMIC lab display names
    "Na": ["sodium"], "K": ["potassium"], "Cl": ["chloride"], "HCO3": ["bicarbonate"],
    "BUN": ["urea nitrogen"], "Cr": ["creatinine"], "Hgb": ["hemoglobin"], "Hb": ["hemoglobin"],
    "Hct": ["hematocrit"], "WBC": ["white blood cells"], "Plt": ["platelet count"], "INR": ["inr"],
    "PTT": ["ptt"], "Alb": ["albumin"], "AST": ["aminotransferase (ast)"], "ALT": ["aminotransferase (alt)"],
    "ALP": ["alkaline phosphatase"], "AlkP": ["alkaline phosphatase"], "Tbili": ["bilirubin, total"],
    "Lactate": ["lactate"], "Lipase": ["lipase"], "Mg": ["magnesium"], "Phos": ["phosphate"],
}
MENTION = re.compile(r"\b(" + "|".join(sorted(LABS, key=len, reverse=True)) + r")\b[ :=]*(?:of |was )?(\d+(?:\.\d+)?)")


def stream(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def real_labs(mimic, encounters, periods):
    """test display -> values, per encounter, from every lab result of the admission."""
    out = defaultdict(lambda: defaultdict(list))
    for path in sorted(mimic.glob("MimicObservationLabevents.ndjson*")):
        for r in stream(path):
            value = (r.get("valueQuantity") or {}).get("value")
            if value is None:
                continue
            name = next((c.get("display") for c in r.get("code", {}).get("coding", []) if c.get("display")), "").lower()
            encounter = (r.get("encounter") or {}).get("reference", "").split("/")[-1]
            if encounter not in encounters:
                when = r.get("effectiveDateTime", "")
                subject = (r.get("subject") or {}).get("reference", "").split("/")[-1]
                encounter = next((e for e, (pid, s, end) in periods.items() if pid == subject and s <= when <= end), None)
            if encounter:
                out[encounter][name].append(float(value))
    return out


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.split()) >= 3]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notes", type=Path, default=Path("data/mimic-notes"))
    p.add_argument("--mimic", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("notes-audit.md"))
    p.add_argument("--summaries", default="summaries", help="Summary folder under --notes (summaries-all once older notes exist)")
    args = p.parse_args()
    notes, summaries = [], {}
    for raw_path in sorted((args.notes / "raw").glob("*.jsonl")):
        pid = raw_path.stem
        summaries[pid] = json.loads((args.notes / args.summaries / f"{pid}.json").read_text())
        for n in json.loads(raw_path.read_text().splitlines()[0])["notes"]:
            notes.append({**n, "patient": pid})
    periods = {a["encounter_id"]: (pid, a["start"] or "", a["end"] or "~") for pid, s in summaries.items() for a in s["admissions"]}
    labs = real_labs(args.mimic, set(periods), periods)

    tells, tell_examples, typo = Counter(), defaultdict(list), Counter()
    words = sum_sentences = long_sentences = 0
    repeated = defaultdict(set)
    lab_status, lab_examples = Counter(), []
    quoted_notes = quoted_total = 0
    for n in notes:
        text, low = n["text"], n["text"].lower()
        for t in TELLS:
            for m in re.finditer(re.escape(t), low):
                tells[t] += 1
                if len(tell_examples[t]) < 3:
                    tell_examples[t].append(text[max(0, m.start() - 70): m.end() + 70].replace("\n", " "))
        quotes = re.findall(r"'[^'\n]{12,}'|\"[^\"\n]{12,}\"", text)
        quoted_notes += bool(quotes)
        quoted_total += len(quotes)
        for name, pattern in TYPOGRAPHY.items():
            typo[name] += len(re.findall(pattern, text, flags=re.M))
        for s in sentences(text):
            k = len(s.split())
            words += k
            sum_sentences += 1
            long_sentences += k > 25
            if k >= 8:
                repeated[re.sub(r"\d+(\.\d+)?", "#", s.lower())].add(n["patient"])
        summary_values = defaultdict(set)
        for a in summaries[n["patient"]]["admissions"]:
            if a["encounter_id"] != n["encounter_id"]:
                continue
            for lab in a["abnormal_labs"]:
                for _, q in (lab["first"], lab["extreme"], lab["last"]):
                    m = re.match(r"-?\d+(\.\d+)?", str(q or ""))
                    if m:
                        summary_values[lab["test"].lower()].add(float(m.group()))
        real = labs.get(n["encounter_id"], {})
        for abbr, value in MENTION.findall(text):
            v = float(value)
            keys = LABS[abbr]
            in_summary = any(any(k in t for k in keys) and any(abs(v - x) < 0.051 for x in vals) for t, vals in summary_values.items())
            in_record = any(any(k in t for k in keys) and any(abs(v - x) < 0.051 for x in vals) for t, vals in real.items())
            status = "in summary" if in_summary else "elsewhere in the admission's record" if in_record else "not in the record"
            lab_status[status] += 1
            if status == "not in the record":
                at = text.find(f"{abbr}")
                for m in MENTION.finditer(text):
                    if m.group(1) == abbr and m.group(2) == value:
                        at = m.start()
                        break
                lab_examples.append(f"{n['note_type']} {n['date']}: ...{text[max(0, at - 50): at + 40]}...".replace("\n", " "))
    boiler = sorted(((len(p), s) for s, p in repeated.items() if len(p) >= 5), reverse=True)

    total_labs = sum(lab_status.values())
    lines = [
        "# Generated notes audit", "",
        f"{len(notes)} notes from {len(summaries)} patients, {words:,} words in {sum_sentences:,} sentences "
        f"(mean {words / sum_sentences:.1f} words; {long_sentences / sum_sentences:.1%} over 25 words).", "",
        "## Phrases that mark machine-written prose", "",
        "| Phrase | Count | Example |", "|---|---|---|",
        *[f"| {t} | {c} | {tell_examples[t][0][:150]} |" for t, c in tells.most_common() if c],
        "", "## Typography", "", *[f"- {k}: {v}" for k, v in typo.items()],
        f"- quoted speech: {quoted_total} quotes in {quoted_notes} notes",
        "", "## Sentences repeated across five or more patients", "",
        *[f"- {k} patients: {s[:160]}" for k, s in boiler[:15]],
        "", "## Lab values cited in notes", "",
        *[f"- {k}: {v} ({v / total_labs:.1%})" for k, v in lab_status.most_common()],
        "", "Examples not found in the admission's record:", "", *[f"- {e}" for e in lab_examples],
    ]
    args.out.write_text("\n".join(lines) + "\n")
    print(json.dumps({"notes": len(notes), "tells": sum(tells.values()), "notes_with_tells": sum(any(t in n["text"].lower() for t in TELLS) for n in notes),
                      "typography": dict(typo), "boilerplate_sentences": len(boiler), "labs": dict(lab_status)}))


if __name__ == "__main__":
    main()
