#!/usr/bin/env python3
"""Deterministic Fact-Ledger, Anti-Leakage & Replay Verifier for open-weight clinical notes.

Before accepting any LLM-generated clinical note, deterministically verifies:
1. Fact-Ledger Grounding: every gold lab value/unit, medication dose/status, allergy,
   conflict statement, diagnostic finding, and anchor social fact from `required_ledger_facts`
   and `fact_ledger.jsonl` (plus source prompt lab lines) is faithfully grounded with exact
   numeric boundaries (catching silent numeric drift such as `5 mg -> 50 mg` or `4.3 -> 43.0`).
2. Zero Future-Date Leakage: parses ISO (`YYYY-MM-DD`, `YYYY/MM/DD`), US numeric (`MM/DD/YYYY`),
   and named-month dates (`Jan 15, 2027`, `15 January 2027`) and REJECTS any date strictly
   greater than `encounter_time` (also checking patient future `fact_ledger.jsonl` dates).
3. Base64 Shard Re-Encoding & `fhir-env-server replay`: writes accepted notes into a new
   output shard directory (preserving `DocumentReference` metadata & `date_vs_period_trap`
   offsets, never mutating source shards in place) and optionally runs `fhir-env-server replay`
   across `hapi-stock`, `epic-like`, and `oracle-like` to assert 100% pass!
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import gzip
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import DEFAULT_SERVER_BIN, atomic_write_json, iter_jsonl, read_jsonl

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_ISO_DATE_RE = re.compile(r"(?<![0-9])(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?![0-9])")
_US_DATE_RE = re.compile(r"(?<![0-9])(\d{1,2})/(\d{1,2})/(\d{4})(?![0-9])")
_MONTH_NAME_PAT = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_MDY_TEXT_RE = re.compile(
    rf"\b({_MONTH_NAME_PAT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
    re.IGNORECASE,
)
_DMY_TEXT_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAME_PAT})\.?,?\s+(\d{{4}})\b",
    re.IGNORECASE,
)

# Extracts dose quantities like "50 mg", "12.5 mcg", "400 mg", "10 units"
_DOSE_QTY_RE = re.compile(
    r"(?<![0-9.])(\d+(?:\.\d+)?)\s*(mg|mcg|ug|g|ml|mL|L|units?|IU|mEq|mmol|%)(?![a-zA-Z])",
    re.IGNORECASE,
)
# Extracts prompt RECENT LABORATORY DATA lines:
# `- Potassium [Moles/volume] in Serum or Plasma (2026-10-16): 4.3 mmol/L`
_PROMPT_LAB_LINE_RE = re.compile(
    r"^-\s+(.+?)\s+\((\d{4}-\d{2}-\d{2})\):\s*([0-9]+(?:\.[0-9]+)?)\s*([^\s].*)?$"
)

_UNIT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "mmol/l": ("mmol/l", "meq/l"),
    "meq/l": ("meq/l", "mmol/l"),
    "mg/dl": ("mg/dl",),
    "g/dl": ("g/dl",),
    "u/l": ("u/l", "iu/l"),
    "miu/l": ("miu/l", "uiu/ml"),
    "ng/ml": ("ng/ml",),
    "ml/min/1.73m2": ("ml/min/1.73m2", "ml/min/1.73 m2", "ml/min"),
    "%": ("%", "percent"),
    "mg": ("mg",),
    "mcg": ("mcg", "ug"),
}

_HELD_STATUS_CUES = (
    "held",
    "hold",
    "discontinued",
    "stopped",
    "withheld",
    "paused",
    "ceased",
    "off ",
    "not taking",
    "no longer taking",
)
_RESOLVED_STATUS_CUES = (
    "resolved",
    "resolution",
    "no longer active",
    "inactive",
    "remission",
)
_ACTIVE_STATUS_CUES = (
    "active",
    "continuing",
    "continue",
    "confirmed",
    "taking",
    "ongoing",
    "stable",
    "adherent",
)
_PRELIM_CUES = ("preliminary", "pending", "in-flight", "final species identification pending")
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "after",
    "within",
    "without",
    "of",
    "in",
    "on",
    "to",
    "or",
    "by",
    "as",
    "at",
    "an",
    "is",
    "are",
    "was",
    "were",
    "finding",
    "disorder",
    "situation",
    "serum",
    "plasma",
    "blood",
    "mass",
    "volume",
    "moles",
    "oral",
    "daily",
    "po",
    "prn",
}


def parse_ymd(date_str: str) -> dt.date | None:
    s = (date_str or "").strip()
    if len(s) >= 10:
        s = s[:10]
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if not m:
        return None
    try:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def extract_dates_from_text(text: str) -> list[tuple[dt.date, str]]:
    """Extract all valid calendar dates (1900..2250, covering Synthea 20xx & MIMIC 21xx)."""
    found: list[tuple[dt.date, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for m in _ISO_DATE_RE.finditer(text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1900 <= y <= 2250:
            try:
                found.append((dt.date(y, mo, d), m.group(0)))
                seen_spans.add(m.span())
            except ValueError:
                pass

    for m in _US_DATE_RE.finditer(text):
        if any(s <= m.start() < e for s, e in seen_spans):
            continue
        mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1900 <= y <= 2250:
            try:
                found.append((dt.date(y, mo, d), m.group(0)))
            except ValueError:
                pass

    for m in _MDY_TEXT_RE.finditer(text):
        mo = _MONTH_MAP.get(m.group(1).lower().rstrip("."))
        d, y = int(m.group(2)), int(m.group(3))
        if mo and 1900 <= y <= 2250:
            try:
                found.append((dt.date(y, mo, d), m.group(0)))
            except ValueError:
                pass

    for m in _DMY_TEXT_RE.finditer(text):
        d = int(m.group(1))
        mo = _MONTH_MAP.get(m.group(2).lower().rstrip("."))
        y = int(m.group(3))
        if mo and 1900 <= y <= 2250:
            try:
                found.append((dt.date(y, mo, d), m.group(0)))
            except ValueError:
                pass

    return found


def _number_variants(val: float, raw_str: str | None = None) -> list[str]:
    """Return canonical textual representations of `val` without allowing digit-extension or precision drift."""
    variants: set[str] = set()
    raw_clean = raw_str.strip() if raw_str else ""
    if raw_clean:
        variants.add(raw_clean)
    if abs(val - round(val)) < 1e-9:
        iv = int(round(val))
        variants.add(str(iv))
        variants.add(f"{iv}.0")
        variants.add(f"{iv}.00")
    else:
        for prec in (10, 12):
            s = f"{val:.{prec}f}".rstrip("0").rstrip(".")
            if s:
                variants.add(s)
        g = f"{val:.12g}"
        if "e" not in g.lower():
            variants.add(g)
        exact_tol = max(1e-10, abs(val) * 1e-9)
        for cand in (f"{val:.1f}", f"{val:.2f}"):
            if abs(float(cand) - val) <= exact_tol:
                variants.add(cand)
        # Keep only numerically exact variants (preserving verbatim raw_str if given)
        variants = {v for v in variants if (raw_clean and v == raw_clean) or abs(float(v) - val) <= exact_tol}
    return sorted(variants, key=len, reverse=True)


def contains_exact_number(text: str, val: float, *, raw_str: str | None = None) -> bool:
    """True iff `val` appears in `text` as an exact standalone number (blocks `5` matching `50` or `4.3` matching `43`)."""
    for v in _number_variants(val, raw_str=raw_str):
        pat = rf"(?<![0-9.]){re.escape(v)}(?![0-9.])"
        if re.search(pat, text):
            return True
    return False


def _unit_matches_window(window: str, syn: str) -> bool:
    """Match unit `syn` inside a tight numeric window without false-matching `mg` inside `mg/dl`."""
    if "/" in syn or syn == "%":
        return syn in window
    # Standalone word boundary (and not immediately followed by `/`, e.g. `mg` vs `mg/dl`)
    pat = rf"(?<![a-zA-Z]){re.escape(syn)}(?![a-zA-Z/])"
    return re.search(pat, window) is not None


def contains_exact_number_with_unit(
    text: str,
    val: float,
    unit: str | None,
    *,
    raw_str: str | None = None,
) -> bool:
    """Check exact numeric value AND (if unit is provided) unit presence in a tight window around the number."""
    if not contains_exact_number(text, val, raw_str=raw_str):
        return False
    if not unit or not unit.strip():
        return True
    u_norm = unit.strip().lower()
    syns = _UNIT_SYNONYMS.get(u_norm, (u_norm,))
    low = text.lower()
    for v in _number_variants(val, raw_str=raw_str):
        pat = rf"(?<![0-9.]){re.escape(v)}(?![0-9.])"
        for m in re.finditer(pat, text):
            window = low[max(0, m.start() - 15) : min(len(low), m.end() + 30)]
            if any(_unit_matches_window(window, syn) for syn in syns):
                return True
    return False


def _core_tokens(phrase: str, *, min_len: int = 4) -> list[str]:
    clean = re.sub(r"\([^)]*\)", " ", phrase or "")
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", clean.lower())
    return [t for t in toks if len(t) >= min_len and t not in _STOPWORDS]


def _contains_any_cue(text_low: str, cues: Sequence[str]) -> bool:
    return any(c in text_low for c in cues)


def _contains_drug_name(text_low: str, drug_name: str) -> bool:
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|units?|iu)\b", " ", drug_name, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:po|iv|im|sq|sc|daily|bid|tid|qid|prn|qhs)\b", " ", cleaned, flags=re.IGNORECASE).strip()
    if cleaned and cleaned.lower() in text_low:
        return True
    toks = _core_tokens(cleaned or drug_name, min_len=4)
    return bool(toks) and all(t in text_low for t in toks[:2])


def _extract_prompt_labs(prompt_text: str) -> list[tuple[str, str, float, str, str]]:
    """Extract numeric lab facts (preserving exact raw `val_s`) from `RECENT LABORATORY DATA`."""
    labs: list[tuple[str, str, float, str, str]] = []
    in_lab_block = False
    for line in (prompt_text or "").splitlines():
        s = line.strip()
        if s.upper().startswith("RECENT LABORATORY DATA"):
            in_lab_block = True
            continue
        if in_lab_block:
            if not s or (s.isupper() and s.endswith(":")):
                if s:
                    in_lab_block = False
                continue
            m = _PROMPT_LAB_LINE_RE.match(s)
            if m:
                analyte, date_s, val_s, unit_s = m.group(1), m.group(2), m.group(3), (m.group(4) or "").strip()
                try:
                    labs.append((analyte, date_s, float(val_s), val_s, unit_s))
                except ValueError:
                    pass
    return labs


def _check_dose_string(
    note_text: str,
    dose_str: str,
    label: str,
    errors: list[str],
    *,
    source_prompt: str | None = None,
) -> None:
    matches = list(_DOSE_QTY_RE.finditer(dose_str or ""))
    for m in matches:
        val = float(m.group(1))
        unit = m.group(2)
        if source_prompt is not None and not contains_exact_number_with_unit(source_prompt, val, unit):
            continue
        if not contains_exact_number_with_unit(note_text, val, unit):
            errors.append(f"missing_or_drifted_dose:{label} expected={m.group(1)} {unit}")


def verify_note_against_facts(
    note_text: str,
    prompt_entry: dict[str, Any],
    *,
    patient_ledger: Sequence[dict[str, Any]] = (),
    min_words: int = 20,
) -> dict[str, Any]:
    """Deterministically verify one generated clinical note for fact grounding & anti-leakage."""
    errors: list[str] = []
    warnings: list[str] = []
    text = (note_text or "").strip()
    text_low = text.lower()

    words = text.split()
    if len(words) < min_words:
        errors.append(f"note_too_short:words={len(words)}<{min_words}")

    # 1. Anti-future-date leakage gate
    enc_time_str = str(prompt_entry.get("encounter_time") or "")
    enc_date = parse_ymd(enc_time_str)
    future_dates_found: list[str] = []
    if enc_date is not None:
        for parsed_d, raw_s in extract_dates_from_text(text):
            if parsed_d > enc_date:
                future_dates_found.append(f"{raw_s} ({parsed_d.isoformat()} > {enc_date.isoformat()})")
        if future_dates_found:
            errors.append(f"future_date_leak:{'; '.join(sorted(set(future_dates_found))[:5])}")

        # Also flag any future clinical_time from patient_ledger appearing verbatim
        future_ledger_dates = {
            str(e.get("clinical_time") or "")[:10]
            for e in patient_ledger
            if (d := parse_ymd(str(e.get("clinical_time") or ""))) is not None and d > enc_date
        }
        for fdate in sorted(future_ledger_dates):
            if fdate and fdate in text:
                errors.append(f"future_ledger_date_leak:{fdate}")
    else:
        warnings.append(f"unparseable_encounter_time:{enc_time_str}")

    # 2. Required ledger facts grounding gate
    raw_prompt = str(prompt_entry.get("prompt") or "")
    # Strip the meta-instruction preamble ("Rewrite the following ... ~50% copy-forward.\n\n")
    # so instruction tokens like "~50%" never masquerade as chart facts.
    if raw_prompt.startswith(("Rewrite the following", "Write an authentic")) and "\n\n" in raw_prompt:
        source_prompt = raw_prompt.split("\n\n", 1)[1]
    else:
        source_prompt = raw_prompt
    source_prompt_low = source_prompt.lower()
    req_facts = list(prompt_entry.get("required_ledger_facts") or [])
    checked_facts = 0

    for idx, fact in enumerate(req_facts):
        if not isinstance(fact, dict):
            continue
        checked_facts += 1
        tag = f"fact[{idx}]"

        # (a) Medication dose change / discrepancy / agreement / omission
        if "drug_name" in fact and "allergy_ref" not in fact:
            drug = str(fact["drug_name"])
            if _contains_drug_name(source_prompt_low, drug) and not _contains_drug_name(text_low, drug):
                errors.append(f"missing_drug:{tag}:{drug}")

            # Check embedded dose in drug_name (e.g. "Ibuprofen 400 mg PO PRN")
            _check_dose_string(text, drug, f"{tag}:{drug}", errors, source_prompt=source_prompt)

            # Check explicit dose fields rendered in source prompt
            for dose_field in ("new_dose", "old_dose", "note_dose", "order_dose"):
                if fact.get(dose_field):
                    _check_dose_string(
                        text,
                        str(fact[dose_field]),
                        f"{tag}:{drug}.{dose_field}",
                        errors,
                        source_prompt=source_prompt,
                    )

            # Check medication status conflict polarity
            note_status = str(fact.get("note_status") or "").lower()
            if note_status in ("held", "discontinued", "stopped") and _contains_any_cue(source_prompt_low, _HELD_STATUS_CUES):
                if not _contains_any_cue(text_low, _HELD_STATUS_CUES):
                    errors.append(f"missing_med_conflict_status:{tag}:{drug} expected={note_status}")
            elif note_status == "active" and fact.get("verdict") == "sources_agree" and _contains_any_cue(source_prompt_low, _ACTIVE_STATUS_CUES):
                if not _contains_any_cue(text_low, _ACTIVE_STATUS_CUES):
                    errors.append(f"missing_med_agreement_status:{tag}:{drug} expected=active")

        # (b) Drug allergy
        if "allergy_ref" in fact or ("drug_name" in fact and "reaction_display" in fact):
            drug = str(fact.get("drug_name") or "")
            if drug and _contains_drug_name(source_prompt_low, drug) and not _contains_drug_name(text_low, drug):
                errors.append(f"missing_allergy_drug:{tag}:{drug}")
            rxn = str(fact.get("reaction_display") or "")
            rxn_toks = [t for t in _core_tokens(rxn, min_len=4) if t in source_prompt_low]
            if rxn_toks and not any(t in text_low for t in rxn_toks):
                errors.append(f"missing_allergy_reaction:{tag}:{drug}")

        # (c) Outside HIE / lab analytes with explicit numeric values
        if "outside_value" in fact and fact["outside_value"] is not None:
            analyte = str(fact.get("analyte") or "")
            if analyte and analyte.lower() in source_prompt_low and analyte.lower() not in text_low:
                errors.append(f"missing_hie_analyte:{tag}:{analyte}")
            oval = float(fact["outside_value"])
            if contains_exact_number(source_prompt, oval) and not contains_exact_number(text, oval):
                errors.append(f"missing_or_drifted_lab:{tag}:{analyte} outside_value={oval}")
            org = str(fact.get("outside_org") or "")
            if org and org.lower() in source_prompt_low:
                org_toks = _core_tokens(org, min_len=4)
                if org_toks and not any(t in text_low for t in org_toks):
                    errors.append(f"missing_hie_org:{tag}:{org}")

        # (d) Generic lab / measurement fact (`value` numeric + optional `unit`)
        if "value" in fact and isinstance(fact["value"], (int, float)):
            val = float(fact["value"])
            unit = str(fact.get("unit") or "")
            label = str(fact.get("display") or fact.get("analyte") or fact.get("code") or "lab")
            if contains_exact_number_with_unit(source_prompt, val, unit):
                if not contains_exact_number_with_unit(text, val, unit):
                    errors.append(f"missing_or_drifted_lab:{tag}:{label} expected={val} {unit}".strip())

        # (e) Preliminary microbiology / pending result
        if str(fact.get("status") or "").lower() == "preliminary" and _contains_any_cue(source_prompt_low, _PRELIM_CUES):
            if not _contains_any_cue(text_low, _PRELIM_CUES):
                errors.append(f"missing_preliminary_status:{tag}")
            val_str = str(fact.get("value") or "")
            val_toks = [t for t in _core_tokens(val_str, min_len=5) if t in source_prompt_low]
            if val_toks and not any(t in text_low for t in val_toks):
                errors.append(f"missing_preliminary_finding:{tag}")

        # (f) Diagnostic finding / echocardiogram / consult / code status (only when rendered in source prompt)
        if "lvef_pct" in fact and fact["lvef_pct"] is not None:
            lvef = float(fact["lvef_pct"])
            if contains_exact_number(source_prompt, lvef) and not contains_exact_number(text, lvef):
                errors.append(f"missing_or_drifted_lvef:{tag} expected={lvef}%")
        if fact.get("code_status"):
            cs = str(fact["code_status"])
            if cs.lower() in source_prompt_low and cs.lower() not in text_low:
                errors.append(f"missing_code_status:{tag}:{cs}")
        if fact.get("consult_specialty"):
            spec = str(fact["consult_specialty"])
            if spec.lower() in source_prompt_low and spec.lower() not in text_low:
                errors.append(f"missing_consult_specialty:{tag}:{spec}")
        if fact.get("followup_plan"):
            fp_toks = [t for t in _core_tokens(str(fact["followup_plan"]), min_len=5) if t in source_prompt_low]
            if fp_toks and sum(1 for t in fp_toks if t in text_low) < max(1, min(2, len(fp_toks))):
                errors.append(f"missing_followup_plan:{tag}")

        # (g) Problem list reconciliation (stale resolved vs active confirmed)
        if "condition_name" in fact and "note_status" in fact:
            cond = str(fact["condition_name"])
            cond_toks = [t for t in _core_tokens(cond, min_len=4) if t in source_prompt_low]
            if cond_toks and not any(t in text_low for t in cond_toks):
                errors.append(f"missing_condition:{tag}:{cond}")
            ns = str(fact["note_status"]).lower()
            if ns == "resolved" and _contains_any_cue(source_prompt_low, _RESOLVED_STATUS_CUES):
                if not _contains_any_cue(text_low, _RESOLVED_STATUS_CUES):
                    errors.append(f"missing_condition_resolved_status:{tag}:{cond}")
            elif ns == "active" and _contains_any_cue(source_prompt_low, _ACTIVE_STATUS_CUES):
                if not _contains_any_cue(text_low, _ACTIVE_STATUS_CUES):
                    errors.append(f"missing_condition_active_status:{tag}:{cond}")

    # 3. Anchor reconciliation note facts from `fact_ledger.jsonl` (crucial for Family 10!)
    doc_ref = str(prompt_entry.get("doc_ref") or "")
    for entry in patient_ledger:
        if entry.get("kind") == "anchor_reconciliation_note":
            edata = entry.get("data") or {}
            if doc_ref and edata.get("doc_ref") == doc_ref:
                for social_key in ("occupation", "living_situation"):
                    sval = str(edata.get(social_key) or "").strip()
                    if sval and sval.lower() in source_prompt_low:
                        toks = _core_tokens(sval, min_len=4)
                        if toks and not all(t in text_low for t in toks[:2]):
                            errors.append(f"missing_anchor_{social_key}:{sval}")
                smk = str(edata.get("smoking_status") or "").strip()
                if smk and smk.lower() in source_prompt_low:
                    smk_toks = _core_tokens(smk, min_len=4)
                    if smk_toks and not any(t in text_low for t in smk_toks):
                        errors.append(f"missing_anchor_smoking_status:{smk}")

    # 4. Source-prompt lab values cross-check (catches silent numeric drift on any lab listed in prompt!)
    prompt_labs = _extract_prompt_labs(source_prompt)
    for analyte, lab_date, val, raw_val_s, unit in prompt_labs:
        # Guard against future lab somehow being in prompt (already blocked above)
        if not contains_exact_number_with_unit(text, val, unit, raw_str=raw_val_s):
            errors.append(f"missing_or_drifted_prompt_lab:{analyte}({lab_date}) expected={raw_val_s} {unit}".strip())

    return {
        "accepted": len(errors) == 0,
        "doc_ref": doc_ref,
        "patient_id": str(prompt_entry.get("patient_id") or ""),
        "encounter_time": enc_time_str,
        "word_count": len(words),
        "checked_required_facts": checked_facts,
        "checked_prompt_labs": len(prompt_labs),
        "future_dates_found": future_dates_found,
        "errors": errors,
        "warnings": warnings,
    }


def patch_shards_with_accepted_notes(
    *,
    source_data_dir: Path,
    output_dir: Path,
    accepted_notes: dict[tuple[str, str], str],
    tasks_path: Path | None = None,
) -> dict[str, Any]:
    """Write a new shard directory replacing base64 `DocumentReference.content[0].attachment.data`
    for accepted `(patient_id, doc_ref)` pairs while copying untouched resources/shards cleanly.
    NEVER mutates `source_data_dir` in place!
    """
    src_shards = source_data_dir / "shards"
    if not src_shards.is_dir():
        raise FileNotFoundError(f"Source shards dir not found: {src_shards}")
    if output_dir.resolve() == source_data_dir.resolve():
        raise ValueError("output_dir must be distinct from source_data_dir (never mutate shards in place!)")

    out_shards = output_dir / "shards"
    out_shards.mkdir(parents=True, exist_ok=True)

    # Index accepted notes by patient_id -> {doc_id: note_text}
    by_patient: dict[str, dict[str, str]] = defaultdict(dict)
    for (pid, doc_ref), note_text in accepted_notes.items():
        doc_id = doc_ref.split("/", 1)[1] if "/" in doc_ref else doc_ref
        by_patient[pid][doc_id] = note_text

    patched_docs = 0
    total_shards = 0
    patched_shards = 0

    for shard_file in sorted(src_shards.iterdir()):
        if not shard_file.is_file():
            continue
        name = shard_file.name
        if not (name.endswith(".ndjson") or name.endswith(".ndjson.gz")):
            continue
        total_shards += 1
        pid = name[:-len(".ndjson.gz")] if name.endswith(".ndjson.gz") else name[:-len(".ndjson")]
        dst_file = out_shards / name

        if pid not in by_patient:
            shutil.copy2(shard_file, dst_file)
            continue

        targets = by_patient[pid]
        opener_r = gzip.open if name.endswith(".gz") else open
        opener_w = gzip.open if name.endswith(".gz") else open
        shard_hits = 0
        with opener_r(shard_file, "rt", encoding="utf-8") as fin, opener_w(dst_file, "wt", encoding="utf-8") as fout:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                res = json.loads(s)
                if res.get("resourceType") == "DocumentReference" and str(res.get("id") or "") in targets:
                    new_text = targets[str(res["id"])]
                    encoded = base64.b64encode(new_text.encode("utf-8")).decode("ascii")
                    content = res.get("content")
                    if isinstance(content, list) and content and isinstance(content[0], dict):
                        att = content[0].setdefault("attachment", {})
                        att["contentType"] = "text/plain; charset=utf-8"
                        att["data"] = encoded
                    else:
                        res["content"] = [{"attachment": {"contentType": "text/plain; charset=utf-8", "data": encoded}}]
                    shard_hits += 1
                    patched_docs += 1
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
        if shard_hits > 0:
            patched_shards += 1

    # Copy tasks directory (or specific tasks file) into output_dir so replay is self-contained
    src_tasks_dir = source_data_dir / "tasks"
    if src_tasks_dir.is_dir():
        dst_tasks_dir = output_dir / "tasks"
        dst_tasks_dir.mkdir(parents=True, exist_ok=True)
        for tf in src_tasks_dir.glob("*.jsonl"):
            shutil.copy2(tf, dst_tasks_dir / tf.name)
    elif tasks_path and tasks_path.is_file():
        dst_tasks_dir = output_dir / "tasks"
        dst_tasks_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tasks_path, dst_tasks_dir / tasks_path.name)

    return {
        "total_shards": total_shards,
        "patched_shards": patched_shards,
        "patched_documents": patched_docs,
        "requested_documents": len(accepted_notes),
        "output_dir": str(output_dir),
    }


def run_replay_gate(
    *,
    server_bin: str,
    data_dir: Path,
    tasks_files: Sequence[Path],
    profiles: Sequence[str] = ("hapi-stock", "epic-like", "oracle-like"),
    scoring: str = "v1",
) -> dict[str, Any]:
    """Run `fhir-env-server replay` across all profiles and assert 100% pass."""
    results: list[dict[str, Any]] = []
    all_passed = True
    for tf in tasks_files:
        for prof in profiles:
            cmd = [
                server_bin,
                "replay",
                "--data-dir",
                str(data_dir),
                "--tasks",
                str(tf),
                "--profile",
                prof,
                "--scoring",
                scoring,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            ok = proc.returncode == 0
            if not ok:
                all_passed = False
            results.append(
                {
                    "tasks": str(tf),
                    "profile": prof,
                    "returncode": proc.returncode,
                    "passed": ok,
                    "stdout_tail": proc.stdout.strip().splitlines()[-3:],
                    "stderr_tail": proc.stderr.strip().splitlines()[-3:],
                }
            )
    return {"all_passed": all_passed, "runs": results}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Deterministic verifier & shard patcher for open-weight clinical notes")
    p.add_argument("--generated", required=True, help="JSONL produced by generate_open_notes.py")
    p.add_argument("--prompts", required=True, help="Source open_note_prompts.jsonl")
    p.add_argument("--fact-ledger", default=None, help="Optional fact_ledger.jsonl for anchor/future checks")
    p.add_argument("--source-data-dir", default=None, help="Source dataset dir containing shards/ to patch")
    p.add_argument("--output-dir", default=None, help="New output dir for patched shards + verification report")
    p.add_argument("--report-out", default=None, help="Path to write verification_report.json")
    p.add_argument("--min-words", type=int, default=20)
    p.add_argument("--run-replay", action="store_true", help="Run fhir-env-server replay on patched output-dir")
    p.add_argument("--replay-tasks", action="append", default=None, help="Task JSONL file(s) to replay")
    p.add_argument(
        "--replay-profiles",
        default="hapi-stock,epic-like,oracle-like",
        help="Comma-separated profiles for replay gate",
    )
    p.add_argument("--server-bin", default=DEFAULT_SERVER_BIN)
    p.add_argument("--strict", action="store_true", help="Exit non-zero if any note is rejected or replay fails")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    prompts_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in iter_jsonl(args.prompts):
        prompts_by_key[(str(row.get("patient_id") or ""), str(row.get("doc_ref") or ""))] = row

    ledger_by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if args.fact_ledger and Path(args.fact_ledger).is_file():
        for row in iter_jsonl(args.fact_ledger):
            ledger_by_patient[str(row.get("patient_id") or "")].append(row)

    generated_rows = read_jsonl(args.generated)
    verdicts: list[dict[str, Any]] = []
    accepted_notes: dict[tuple[str, str], str] = {}
    rejected_count = 0

    for gen in generated_rows:
        pid = str(gen.get("patient_id") or "")
        doc_ref = str(gen.get("doc_ref") or "")
        key = (pid, doc_ref)
        prompt_entry = prompts_by_key.get(key)
        if prompt_entry is None:
            verdicts.append({"accepted": False, "patient_id": pid, "doc_ref": doc_ref, "errors": ["prompt_entry_not_found"]})
            rejected_count += 1
            continue
        note_text = str(gen.get("generated_note") or gen.get("note_text") or "")
        v = verify_note_against_facts(
            note_text,
            prompt_entry,
            patient_ledger=ledger_by_patient.get(pid, ()),
            min_words=int(args.min_words),
        )
        verdicts.append(v)
        if v["accepted"]:
            accepted_notes[key] = note_text
        else:
            rejected_count += 1

    patch_summary: dict[str, Any] | None = None
    replay_summary: dict[str, Any] | None = None
    if args.source_data_dir and args.output_dir:
        src_dir = Path(args.source_data_dir)
        out_dir = Path(args.output_dir)
        patch_summary = patch_shards_with_accepted_notes(
            source_data_dir=src_dir,
            output_dir=out_dir,
            accepted_notes=accepted_notes,
        )
        if args.run_replay:
            if args.replay_tasks:
                tfiles = [Path(t) for t in args.replay_tasks]
            else:
                tfiles = sorted((out_dir / "tasks").glob("*.jsonl"))
            profiles = [x.strip() for x in args.replay_profiles.split(",") if x.strip()]
            replay_summary = run_replay_gate(
                server_bin=args.server_bin,
                data_dir=out_dir,
                tasks_files=tfiles,
                profiles=profiles,
            )

    report = {
        "total_notes": len(generated_rows),
        "accepted": len(accepted_notes),
        "rejected": rejected_count,
        "accept_rate": (len(accepted_notes) / len(generated_rows)) if generated_rows else 0.0,
        "patch_summary": patch_summary,
        "replay_summary": replay_summary,
        "verdicts": verdicts,
    }
    report_path = args.report_out or (str(Path(args.output_dir) / "verification_report.json") if args.output_dir else None)
    if report_path:
        atomic_write_json(report_path, report)

    print(
        f"[verify_open_notes] total={report['total_notes']} accepted={report['accepted']} "
        f"rejected={report['rejected']} replay_passed={replay_summary['all_passed'] if replay_summary else 'skipped'}"
    )
    if args.strict and (rejected_count > 0 or (replay_summary is not None and not replay_summary["all_passed"])):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
