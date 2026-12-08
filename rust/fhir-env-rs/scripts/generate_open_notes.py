#!/usr/bin/env python3
"""Open-weight strictly time-sliced clinical note generator & MIMIC structured prompt extractor.

Supports two workflows:
1. Generating authentic clinical prose notes from `open_note_prompts.jsonl` (from
   `synthea-v1-2k` / `synthea-pilot-100` or extracted MIMIC prompts) by calling a local
   open-weight vLLM endpoint (`GPT-OSS-120B` / `Inkling-2-Mini` / `Muse-Glimmer-30B`).
   HARD POLICY GATE: explicitly refuses Chinese-origin model names and commercial API URLs!
2. `--extract-mimic-prompts`: parallel strictly time-sliced (`<= encounter_time`) prompt
   extractor over the 100 MIMIC-IV demo patients' structured FHIR records (NEVER reading
   existing Claude-generated `DocumentReference.content`) for the open-note MIMIC sim-to-real arm!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    assert_open_training_endpoint,
    atomic_write_json,
    iter_jsonl,
    read_jsonl,
    write_jsonl,
)
from verify_open_notes import parse_ymd, verify_note_against_facts

_NOTE_SYSTEM_PROMPT = (
    "You are an attending clinician authoring an authentic, de-identified EHR clinical note.\n"
    "STRICT RULES:\n"
    "1. Preserve EVERY exact numeric lab value, unit, medication dose, drug name, allergy, "
    "clinical date, status conflict, and social/plan fact from the source chart summary verbatim.\n"
    "2. STRICT TEMPORAL BOUNDARY: NEVER mention any event, lab, medication change, or date "
    "after the specified ENCOUNTER DATE.\n"
    "3. Output ONLY the plain-text clinical note (no markdown code fences, no meta-commentary)."
)


def _resource_date_ymd(res: dict[str, Any]) -> str | None:
    """Extract the clinical event date (`YYYY-MM-DD`) of a structured FHIR R4 resource."""
    for key in (
        "effectiveDateTime",
        "authoredOn",
        "recordedDate",
        "onsetDateTime",
        "performedDateTime",
        "issued",
        "date",
    ):
        val = res.get(key)
        if isinstance(val, str) and len(val) >= 10:
            if parse_ymd(val[:10]) is not None:
                return val[:10]
    for period_parent in ("period", "effectivePeriod", "performedPeriod"):
        per = res.get(period_parent)
        if isinstance(per, dict):
            for pk in ("start", "end"):
                val = per.get(pk)
                if isinstance(val, str) and len(val) >= 10 and parse_ymd(val[:10]) is not None:
                    return val[:10]
    ctx = res.get("context")
    if isinstance(ctx, dict):
        per = ctx.get("period")
        if isinstance(per, dict):
            for pk in ("start", "end"):
                val = per.get(pk)
                if isinstance(val, str) and len(val) >= 10 and parse_ymd(val[:10]) is not None:
                    return val[:10]
    return None


def _coding_display(obj: Any) -> str:
    if not isinstance(obj, dict):
        return ""
    if obj.get("text"):
        return str(obj["text"])
    codings = obj.get("coding")
    if isinstance(codings, list):
        for c in codings:
            if isinstance(c, dict):
                if c.get("display"):
                    return str(c["display"])
                if c.get("code"):
                    return str(c["code"])
    return ""


def extract_mimic_open_note_prompts(
    *,
    mimic_data_dir: Path,
    output_prompts: Path,
    output_ledger: Path | None = None,
    max_patients: int | None = None,
    max_notes_per_patient: int = 8,
) -> dict[str, Any]:
    """Extract strictly time-sliced (`<= encounter_time`) open-note prompts from MIMIC-IV demo
    structured FHIR shards without EVER decoding or copying existing Claude `DocumentReference` texts!
    """
    shard_files: list[Path] = []
    for sub in ("dev/shards", "heldout/shards", "shards"):
        d = mimic_data_dir / sub
        if d.is_dir():
            shard_files.extend(sorted(p for p in d.iterdir() if p.name.endswith((".ndjson", ".ndjson.gz"))))
    if max_patients is not None:
        shard_files = shard_files[: int(max_patients)]
    if not shard_files:
        raise FileNotFoundError(f"No MIMIC shard files found under {mimic_data_dir}")

    prompts: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    patients_processed = 0

    for sf in shard_files:
        resources = list(iter_jsonl(sf))
        patient_res = next((r for r in resources if r.get("resourceType") == "Patient"), None)
        if patient_res is None:
            continue
        pid = str(patient_res.get("id") or sf.stem)
        patients_processed += 1
        gender = str(patient_res.get("gender") or "unknown")
        dob = str(patient_res.get("birthDate") or "")

        # Collect target encounters (or existing DocumentReference shells, IGNORING attachment.data!)
        doc_shells: list[dict[str, Any]] = []
        enc_map: dict[str, dict[str, Any]] = {}
        conditions: list[tuple[str, dict[str, Any]]] = []
        observations: list[tuple[str, dict[str, Any]]] = []
        meds: list[tuple[str, dict[str, Any]]] = []
        procedures: list[tuple[str, dict[str, Any]]] = []

        for r in resources:
            rt = r.get("resourceType")
            if rt == "Encounter":
                enc_map[f"Encounter/{r.get('id', '')}"] = r
            elif rt == "DocumentReference":
                # Metadata ONLY (id, type, date, context.period/encounter) — NEVER touch attachment.data!
                doc_shells.append(r)
            elif rt == "Condition":
                d = _resource_date_ymd(r)
                if d:
                    conditions.append((d, r))
            elif rt == "Observation":
                d = _resource_date_ymd(r)
                if d and isinstance(r.get("valueQuantity"), dict) and r["valueQuantity"].get("value") is not None:
                    observations.append((d, r))
            elif rt in ("MedicationRequest", "MedicationAdministration"):
                d = _resource_date_ymd(r)
                if d:
                    meds.append((d, r))
            elif rt == "Procedure":
                d = _resource_date_ymd(r)
                if d:
                    procedures.append((d, r))

        # Build prompt entries anchored to existing DocumentReference shells (or recent Encounters if none)
        anchors: list[tuple[str, str, str, str, str]] = []
        if doc_shells:
            for dr in doc_shells[:max_notes_per_patient]:
                doc_ref = f"DocumentReference/{dr.get('id', '')}"
                enc_ref = ""
                ctx = dr.get("context") or {}
                if isinstance(ctx.get("encounter"), list) and ctx["encounter"]:
                    enc_ref = str(ctx["encounter"][0].get("reference") or "")
                enc_time = _resource_date_ymd(dr)
                if not enc_time and enc_ref in enc_map:
                    enc_time = _resource_date_ymd(enc_map[enc_ref])
                if not enc_time:
                    continue
                doc_date = (str(dr.get("date") or "")[:10]) or enc_time
                loinc = "11506-3"
                display = "Clinical note"
                t = dr.get("type") or {}
                if isinstance(t.get("coding"), list) and t["coding"]:
                    loinc = str(t["coding"][0].get("code") or loinc)
                    display = str(t["coding"][0].get("display") or t.get("text") or display)
                anchors.append((doc_ref, enc_ref, enc_time, doc_date, f"{loinc}|{display}"))
        else:
            sorted_encs = sorted(
                ((d, eref, e) for eref, e in enc_map.items() if (d := _resource_date_ymd(e)) is not None),
                key=lambda x: x[0],
            )
            for idx, (enc_time, eref, _e) in enumerate(sorted_encs[-max_notes_per_patient:]):
                anchors.append((f"DocumentReference/mimic-open-{pid[:8]}-{idx}", eref, enc_time, enc_time, "11506-3|Progress note"))

        for doc_ref, enc_ref, enc_time, doc_date, type_pair in anchors:
            enc_d = parse_ymd(enc_time)
            if enc_d is None:
                continue
            loinc, note_display = type_pair.split("|", 1)

            # Strictly time-slice all structured resources <= enc_d
            past_conds = [r for d, r in conditions if (pd := parse_ymd(d)) is not None and pd <= enc_d]
            past_obs = sorted(
                [(d, r) for d, r in observations if (pd := parse_ymd(d)) is not None and pd <= enc_d],
                key=lambda x: x[0],
                reverse=True,
            )[:8]
            past_meds = sorted(
                [(d, r) for d, r in meds if (pd := parse_ymd(d)) is not None and pd <= enc_d],
                key=lambda x: x[0],
                reverse=True,
            )[:6]
            past_procs = sorted(
                [(d, r) for d, r in procedures if (pd := parse_ymd(d)) is not None and pd <= enc_d],
                key=lambda x: x[0],
                reverse=True,
            )[:4]

            required_facts: list[dict[str, Any]] = []
            lab_lines: list[str] = []
            for d, obs in past_obs:
                vq = obs["valueQuantity"]
                val = float(vq["value"])
                unit = str(vq.get("unit") or vq.get("code") or "").strip()
                disp = _coding_display(obs.get("code")) or "Laboratory result"
                lab_lines.append(f"- {disp} ({d}): {val:g} {unit}".strip())
                fact = {
                    "display": disp,
                    "date": d,
                    "value": val,
                    "unit": unit,
                    "obs_ref": f"Observation/{obs.get('id', '')}",
                }
                required_facts.append(fact)
                ledger_rows.append(
                    {
                        "patient_id": pid,
                        "pass": 0,
                        "kind": "mimic_structured_lab",
                        "refs": [fact["obs_ref"]],
                        "clinical_time": d,
                        "data": fact,
                    }
                )

            cond_lines = [f"- {_coding_display(c.get('code'))}" for c in past_conds[:8] if _coding_display(c.get("code"))]
            med_lines: list[str] = []
            for d, mr in past_meds:
                mname = _coding_display(mr.get("medicationCodeableConcept")) or str(
                    (mr.get("medicationReference") or {}).get("display") or ""
                )
                if mname:
                    med_lines.append(f"- {mname} ({d})")
            proc_lines = [f"- {_coding_display(p.get('code'))} ({d})" for d, p in past_procs if _coding_display(p.get("code"))]

            prompt_lines = [
                f"Write an authentic clinical {note_display} for de-identified MIMIC patient {pid} as of encounter date {enc_time} "
                f"(strictly DO NOT mention any events, labs, or dates after {enc_time}). "
                f"Preserve ALL exact laboratory values, units, and clinical facts verbatim.",
                "",
                f"DOCUMENT TYPE: {note_display} (LOINC {loinc})",
                f"PATIENT: Patient/{pid} (Sex: {gender}" + (f", DOB: {dob}" if dob and parse_ymd(dob) and parse_ymd(dob) <= enc_d else "") + ")",
                f"ENCOUNTER DATE: {enc_time}",
                "",
                "ACTIVE & DOCUMENTED CONDITIONS (<= " + enc_time + "):",
                *(cond_lines or ["- None coded prior to encounter date"]),
                "",
                "MEDICATIONS (<= " + enc_time + "):",
                *(med_lines or ["- None coded prior to encounter date"]),
                "",
                "PROCEDURES (<= " + enc_time + "):",
                *(proc_lines or ["- None coded prior to encounter date"]),
                "",
                f"RECENT LABORATORY DATA (<= {enc_time}):",
                *(lab_lines or ["- No numeric lab observations prior to encounter date"]),
            ]

            prompts.append(
                {
                    "patient_id": pid,
                    "doc_ref": doc_ref,
                    "encounter_ref": enc_ref,
                    "note_type_loinc": loinc,
                    "note_type_display": note_display,
                    "encounter_time": enc_time,
                    "document_date": doc_date,
                    "copy_forward_ratio": 0.0,
                    "source": "mimic_structured_time_sliced",
                    "required_ledger_facts": required_facts,
                    "prompt": "\n".join(prompt_lines),
                }
            )

    write_jsonl(output_prompts, prompts)
    if output_ledger is not None:
        write_jsonl(output_ledger, ledger_rows)
    return {
        "patients_processed": patients_processed,
        "prompts_emitted": len(prompts),
        "ledger_entries": len(ledger_rows),
        "output_prompts": str(output_prompts),
    }


async def _post_note_chat_with_retries(
    http_client: httpx.AsyncClient,
    chat_url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    max_retries: int = 5,
    base_delay: float = 0.5,
) -> dict[str, Any]:
    """POST chat completions with exponential backoff on transient 5xx/429/timeout/network errors."""
    attempts = max(1, int(max_retries))
    delay = max(0.01, float(base_delay))
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            resp = await http_client.post(chat_url, headers=headers, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                await asyncio.sleep(delay)
                delay = min(delay * 2.0, 8.0)
                continue
            resp.raise_for_status()
            return resp.json()
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(delay)
                delay = min(delay * 2.0, 8.0)
                continue
            raise
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            status = exc.response.status_code if exc.response is not None else 0
            if status in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                await asyncio.sleep(delay)
                delay = min(delay * 2.0, 8.0)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _note_resume_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("patient_id") or ""), str(row.get("doc_ref") or ""))


async def _generate_one_note(
    *,
    http_client: httpx.AsyncClient,
    chat_url: str,
    headers: dict[str, str],
    entry: dict[str, Any],
    patient_ledger: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _NOTE_SYSTEM_PROMPT},
        {"role": "user", "content": str(entry["prompt"])},
    ]
    last_text = ""
    last_verdict: dict[str, Any] | None = None
    attempts = 0
    max_attempts = 1 + max(0, int(args.max_retries))
    http_retries = max(1, int(getattr(args, "http_retries", 5)))
    retry_base_delay = float(getattr(args, "retry_base_delay", 0.5))

    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        payload: dict[str, Any] = {
            "model": args.model,
            "messages": messages,
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "max_tokens": int(args.max_tokens),
        }
        if args.engine == "vllm":
            payload["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
            payload["skip_special_tokens"] = False
        elif args.engine == "sglang":
            payload["reasoning_effort"] = args.reasoning_effort

        data = await _post_note_chat_with_retries(
            http_client,
            chat_url,
            headers,
            payload,
            max_retries=http_retries,
            base_delay=retry_base_delay,
        )
        choices = data.get("choices") or []
        content = str((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
        # Strip accidental markdown code fences if emitted
        if content.startswith("```") and content.endswith("```"):
            inner_lines = content.splitlines()
            if len(inner_lines) >= 2:
                content = "\n".join(inner_lines[1:-1]).strip()
        last_text = content

        if not args.verify_inline:
            break
        last_verdict = verify_note_against_facts(
            content,
            entry,
            patient_ledger=patient_ledger,
            min_words=int(args.min_words),
        )
        if last_verdict["accepted"] or attempt >= max_attempts:
            break
        # Retry with targeted deterministic correction prompt
        err_summary = "; ".join(last_verdict["errors"][:6])
        messages.append({"role": "assistant", "content": content})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Your draft failed deterministic clinical verification: {err_summary}. "
                    f"Rewrite the clinical note fixing EVERY listed error. "
                    f"Remember: NO dates after {entry.get('encounter_time')} and preserve ALL numbers/units verbatim."
                ),
            }
        )

    return {
        "patient_id": str(entry.get("patient_id") or ""),
        "doc_ref": str(entry.get("doc_ref") or ""),
        "encounter_ref": str(entry.get("encounter_ref") or ""),
        "encounter_time": str(entry.get("encounter_time") or ""),
        "document_date": str(entry.get("document_date") or ""),
        "note_type_loinc": str(entry.get("note_type_loinc") or ""),
        "model": args.model,
        "attempts": attempts,
        "generated_note": last_text,
        "inline_verdict": last_verdict,
    }


async def _run_generation_async(args: argparse.Namespace) -> dict[str, Any]:
    # HARD provenance & locality policy gate BEFORE any network call!
    assert_open_training_endpoint(
        args.model,
        args.base_url,
        training_mode=True,
        allow_remote_open_endpoint=bool(args.allow_remote_open_endpoint),
    )

    entries = read_jsonl(args.prompts, limit=args.max_notes)
    if not entries:
        raise ValueError(f"No prompts loaded from {args.prompts}")

    ledger_by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if args.fact_ledger and Path(args.fact_ledger).is_file():
        for row in iter_jsonl(args.fact_ledger):
            ledger_by_patient[str(row.get("patient_id") or "")].append(row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already-completed `(patient_id, doc_ref)` rows unless `--overwrite`.
    existing_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if out_path.is_file():
        if getattr(args, "overwrite", False):
            out_path.unlink()
        else:
            with out_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if not row.get("error"):
                        existing_by_key[_note_resume_key(row)] = row

    pending: list[tuple[int, dict[str, Any]]] = []
    skipped_existing = 0
    for idx, entry in enumerate(entries):
        key = _note_resume_key(entry)
        if key in existing_by_key:
            skipped_existing += 1
        else:
            pending.append((idx, entry))

    chat_url = f"{args.base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"}
    sem = asyncio.Semaphore(max(1, int(args.concurrency)))
    write_lock = asyncio.Lock()
    new_results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    timeout = httpx.Timeout(args.http_timeout, connect=30.0)
    limits = httpx.Limits(max_connections=max(8, int(args.concurrency) * 2))
    if pending:
        async with httpx.AsyncClient(timeout=timeout, limits=limits) as http_client:
            with out_path.open("a", encoding="utf-8") as out_fh:

                async def _worker(idx: int, entry: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                    async with sem:
                        rec = await _generate_one_note(
                            http_client=http_client,
                            chat_url=chat_url,
                            headers=headers,
                            entry=entry,
                            patient_ledger=ledger_by_patient.get(str(entry.get("patient_id") or ""), ()),
                            args=args,
                        )
                        # Incremental durable JSONL append so zero completed notes are ever lost!
                        async with write_lock:
                            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            out_fh.flush()
                        return idx, rec

                outcomes = await asyncio.gather(
                    *(_worker(i, e) for i, e in pending),
                    return_exceptions=True,
                )

        for (idx, entry), outcome in zip(pending, outcomes):
            if isinstance(outcome, BaseException):
                err_info = {
                    "index": idx,
                    "patient_id": str(entry.get("patient_id") or ""),
                    "doc_ref": str(entry.get("doc_ref") or ""),
                    "error": f"{type(outcome).__name__}: {outcome}",
                }
                errors.append(err_info)
                print(
                    f"[generate_open_notes] ERROR idx={idx} doc_ref={err_info['doc_ref']}: {err_info['error']}",
                    file=sys.stderr,
                )
            else:
                _, rec = outcome
                new_results.append(rec)

    all_results = list(existing_by_key.values()) + new_results
    accepted_inline = sum(1 for r in all_results if (r.get("inline_verdict") or {}).get("accepted", True))
    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "prompts_path": str(args.prompts),
        "output_path": str(out_path),
        "total_prompts": len(entries),
        "resumed_existing": skipped_existing,
        "newly_generated": len(new_results),
        "total_generated": len(all_results),
        "failed_count": len(errors),
        "errors": errors,
        "inline_verified": bool(args.verify_inline),
        "inline_accepted": accepted_inline,
    }
    if args.summary_out:
        atomic_write_json(args.summary_out, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Open-weight clinical note generator & MIMIC prompt extractor")
    p.add_argument("--extract-mimic-prompts", action="store_true", help="Extract time-sliced prompts from MIMIC FHIR shards")
    p.add_argument("--mimic-data-dir", type=str, default=None, help="MIMIC-IV demo data dir (read-only)")
    p.add_argument("--output-prompts", type=str, default=None, help="Destination for extracted MIMIC open_note_prompts.jsonl")
    p.add_argument("--output-ledger", type=str, default=None, help="Optional destination for MIMIC fact_ledger.jsonl")
    p.add_argument("--max-patients", type=int, default=None)
    p.add_argument("--max-notes-per-patient", type=int, default=8)

    p.add_argument("--prompts", type=str, default=None, help="Input open_note_prompts.jsonl")
    p.add_argument("--fact-ledger", type=str, default=None, help="Optional fact_ledger.jsonl for inline verification")
    p.add_argument("--output", type=str, default=None, help="Output generated_notes.jsonl")
    p.add_argument("--summary-out", type=str, default=None)
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default="inkling", help="Open-weight local model (Inkling-2-Mini / GPT-OSS-120B)")
    p.add_argument("--api-key", type=str, default="EMPTY")
    p.add_argument("--engine", choices=("vllm", "sglang", "openai"), default="vllm")
    p.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high"), default="low")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-notes", type=int, default=None)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--http-retries", type=int, default=5, help="Per-request HTTP/network retry attempts with backoff")
    p.add_argument("--retry-base-delay", type=float, default=0.5, help="Initial exponential backoff delay (seconds)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output JSONL instead of resuming")
    p.add_argument("--min-words", type=int, default=20)
    p.add_argument("--verify-inline", action="store_true", help="Verify each draft inline and retry on fact/date errors")
    p.add_argument("--http-timeout", type=float, default=180.0)
    p.add_argument(
        "--allow-remote-open-endpoint",
        action="store_true",
        help="Allow non-localhost self-hosted open-weight vLLM URL (still blocks ALL commercial API hosts!)",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.extract_mimic_prompts:
        if not args.mimic_data_dir or not args.output_prompts:
            raise SystemExit("--mimic-data-dir and --output-prompts are required with --extract-mimic-prompts")
        res = extract_mimic_open_note_prompts(
            mimic_data_dir=Path(args.mimic_data_dir),
            output_prompts=Path(args.output_prompts),
            output_ledger=Path(args.output_ledger) if args.output_ledger else None,
            max_patients=args.max_patients,
            max_notes_per_patient=int(args.max_notes_per_patient),
        )
        print(
            f"[generate_open_notes] extracted MIMIC prompts: patients={res['patients_processed']} "
            f"prompts={res['prompts_emitted']} ledger={res['ledger_entries']} -> {res['output_prompts']}"
        )
        return 0

    if not args.prompts or not args.output:
        raise SystemExit("--prompts and --output are required for note generation")
    summary = asyncio.run(_run_generation_async(args))
    print(
        f"[generate_open_notes] model={summary['model']} generated={summary['total_generated']} "
        f"inline_accepted={summary['inline_accepted']} -> {summary['output_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
