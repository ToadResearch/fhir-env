# FHIR agent demo

This is a small local web app for the FHIR query agent, laid out as a chart-search assistant for
a physician, nurse or front-desk clerk. Pick a synthetic patient, then:

- **Read the patient header.** Name, age, sex, date of birth, MRN and the as-of date, with
  allergies, code status, alerts, problems and active medications.
- **Scan the summary.** Labs with trend arrows and abnormal flags, the latest vital signs, recent
  visits, notes and reports by date, upcoming appointments, open orders, medications and problems.
- **Ask a question** in your own words, or pick an example written as a physician, a nurse or the
  front desk would ask it. A model answers by making its own FHIR requests. The answer card shows:
  - the answer in plain words, each part linked to the record it comes from;
  - whether it checks out: **Verified from N records**, **Could not find this in the chart**, or
    why it could not be checked;
  - anything the run changed in the chart, field by field, and any write the chart refused.

  **Show steps** lists each request in plain words with what it found, and the model's reasoning.
- **Open any record** from the header, the summary, an answer or the **Full chart** view. The
  **Record** view shows what it says (fields, decoded notes, report results) and what it links to
  both ways.

**Advanced** (top right) adds the technical views: the **FHIR console** for REST requests such as
`GET Observation?patient=…&_sort=-date`, each record's JSON, FHIR field names and its link graph,
each tool call's request and response, token counts, the model and limit settings, the system
prompt and tool schema, the clinical suites' benchmark questions, and a **Sources** table per run
that, for a clinical-suite question, marks the compiled task's gold evidence. The choice is
remembered in the browser.

The app works with any OpenAI-compatible chat-completions endpoint, such as vLLM, llama.cpp's
`llama-server`, LM Studio or Ollama. The server is the standard library's `http.server` and
`urllib` on top of the environment package (and FastMCP, which the environment already uses);
the page is one static HTML file. There are no new dependencies, no build step and no CDN.

## Run

From the repository root:

```bash
# Console only; no model needed
uv run python demo/app.py

# With a model server
uv run python demo/app.py --base-url http://127.0.0.1:8000/v1 --model LiquidAI/LFM3-1.7B --preset lfm3-1.7b
```

Open <http://127.0.0.1:8765/>.

Charts come from `data/synthetic-hospital-v0.4.0` (dev split). Without that local build, the
demo falls back to the packaged `training_data/` copy. If that is missing too, it uses the
committed pilot fixture, which has 4 dev patients.

| Option | Default | Notes |
|---|---|---|
| `--base-url` (env `FHIR_DEMO_BASE_URL`) | none: console only | OpenAI-compatible URL ending in `/v1` |
| `--model` (env `FHIR_DEMO_MODEL`) | first model in `GET /v1/models` | The page can switch between the server's models, for example a base model and its LoRA adapter |
| `--api-key` (env `FHIR_DEMO_API_KEY`) | none | Sent as `Authorization: Bearer …`; use the environment variable rather than the flag |
| `--preset NAME` | none | Sampling from `configs/eval/models.json`. `lfm3-1.7b` is temperature 0.1, top_k 50 and repetition_penalty 1.1 |
| `--sampling JSON` | none | Extra request fields, merged over the preset |
| `--max-tokens` | 8192 | Completion tokens per model call. Evaluations use 16384; `0` leaves it to the server |
| `--max-turns` / `--max-tool-calls` | 20 / 40 | The environment's limits: model calls per question, and chart requests per question (later requests get FhirStore's 429) |
| `--data-dir` / `--split` | auto / `dev` | Any compiled data root with `<split>/tasks.jsonl`, such as `data/clinical-v0.5.0` |
| `--host` / `--port` | `127.0.0.1` / 8765 | `--open` also opens a browser |

## What the model sees

The demo rebuilds an evaluation episode as closely as it can without the Verifiers runtime.

**The system prompt and tool schema come from the package**, built at startup and never
copied:
- The system prompt is the v0.5 taskset prompt (`SYSTEM_PROMPT` plus `ANSWER_FORMAT`).
- The `fhir_request` schema is the environment toolset's FastMCP listing, which is exactly what
  the harness advertises.

**The user message keeps the task framing.** It is your question followed by the clinical
suites' context line:

```text
Context: patient MRN SYN-… (identifier system https://fhir-workflows.example/mrn); as-of date …, treated as today.
```

- The as-of date is the patient's latest task `snapshot_date`, as in the clinical suites.
- The benchmark questions (under **Advanced**) are the suites' own requests.
- With **Append the benchmark answer contract** ticked, the prompt has the compiled clinical
  task's exact form: request, context line, then that family's answer contract. It is
  byte-identical when the request uses the same paraphrase the task drew; each task uses one of
  three. Without the contract, the prompt is the free-text request used in the rubric set.
- The example questions by role are plain prompts with the same context line and no contract.

**The loop follows Verifiers' null harness:**
- It sends no `tool_choice`, and appends each assistant message as returned, minus null fields.
- Every tool call gets a `tool` message.
- Tool calls run through the toolset's own FastMCP registration, so the model sees the same
  output and validation errors as in evaluation. Malformed calls get the harness's own error
  text.
- A run ends at the first reply without tool calls, or after 20 model calls.

**Each question is a fresh episode:** the system prompt plus one user message, with no memory
of earlier questions.

**The final answer is parsed as the benchmark parses it:** one JSON object, or one fenced JSON
block. The answer card reads `answer` in plain words (see [Answers](#answers)). Under
**Advanced**, the run also warns when a reply:
- would fail strict scoring;
- hit `max_tokens`;
- contains tool-call text that the server never parsed (usually a missing `--tool-call-parser`
  or `--jinja`).

## Chart sandbox

Each browser session gets a private in-memory copy of the patient's shard. As in a task
episode, the copy holds about eight patients plus shared records. The console and the agent
share this copy.

- GET is the default method.
- POST, PUT and DELETE work only against the copy:
  - any resource type may be written for the selected patient;
  - the patient's own records may be deleted;
  - shared scheduling `Slot`s may change status.

  Real tasks are stricter: a read-only task rejects every write.
- The source NDJSON files and the cached shard are never modified. **Discard changes** (in the
  patient header, once there are changes) or **Reset chart** (Advanced) discards the session's
  changes.
- Sandboxes live in server memory (the 24 most recent), so restarting the app clears them.

## Patient header and summary

The header and the **Summary** view are read from the session's sandbox copy, so they follow
agent and console writes. They never count as agent requests. What the chart does not record is
shown as not recorded, never inferred:

- **Allergies:** active AllergyIntolerance records, without refuted or entered-in-error ones.
  A "no known allergies" record (NKDA and similar) is shown as written. With no allergy record at
  all, the header says **None recorded**, which is not the same as no known allergies.
- **Code status:** the latest Observation, Flag, Consent or Condition that states one (code
  status, resuscitation, DNR, DNI, POLST and so on, or the SNOMED codes for "for" and "not for
  resuscitation"). Otherwise **Not documented**. The shipped synthetic charts record none.
- **Alerts:** active Flags, such as an interpreter requirement.
- **Problems:** Conditions that are not resolved, inactive, refuted or entered in error, one per
  name. **Medications:** active (or on-hold) prescriptions, then medications the patient reports,
  one per name, with the dose text.

The summary has these sections, each collapsible:
- **Labs:** the latest result per test, the date, and the result before it, with an arrow for the
  change. A test with more than one result opens its full series. The flag (H, L, HH, LL or A)
  comes from the result's own interpretation, else its own reference range. If it has neither, the
  flag comes from a typical adult range for a few common LOINC codes (hemoglobin, creatinine,
  electrolytes, HbA1c, TSH, lipids), but only in that code's usual units. Such a flag is drawn
  dashed, and its tooltip and the legend say so. The shipped synthetic results carry no ranges.
- **Vital signs:** the latest blood pressure, pulse, temperature, respiratory rate, oxygen
  saturation, weight, height and BMI, with the previous reading. LOINC codes and this corpus's local
  codes are both recognised.
- **Recent visits**, **Notes and reports**, **Upcoming appointments** (booked on or after the
  as-of date), **Open orders** with their report status, **Medications** and **Problems**.

**Example questions** come in three voices: **Physician** (clinical shorthand, such as "Trend of
Cr since admission?"), **Nurse** ("When was his last hemoglobin, and what was it?") and **Front
desk** ("Does this patient have a follow-up appointment booked?"). Each one is offered only when
the selected chart holds what it asks about; the potassium question, for example, needs a
potassium result, so it does not appear for the synthetic charts. Pronouns follow the patient's
recorded sex. Clicking an example fills the box; Enter asks, Shift+Enter starts a new line.

## Answers

The answer card reads the model's `answer` in plain words: dates as dates, `{value, unit, date}`
as "13.2 g/dL on Nov 6, 2023", codes by name, `Type/id` references as links named after the
record. Each part of the answer (each field, and each item of a list) links to the records that
state it:
- Its references, dates, numbers and names are matched against the records the reply cited, then
  against the other records the run read.
- It links to its best matches; a source read but not cited is drawn dashed.
- Values the answer derives, such as a difference or a direction, match no record and get no
  link.

The card's badge says how far the chart backs the answer:

| Badge | Meaning |
|---|---|
| Verified from N records | Every cited record is in the chart and was read during the run. N counts the records behind the answer; the Patient counts only when part of the answer came from it (not when it only resolved the MRN) |
| Verified from N of M cited records | Some citations are not in the chart, or were never read in the run; the card lists them |
| No supporting records cited | The answer cites no record that backs it |
| Could not find this in the chart | The answer is empty (null, empty lists, "none", "not found"); the card lists what was searched |
| Not checked | The reply is not the JSON answer, so it is shown as written |
| No answer | The run failed or stopped; the card says why |

Changes the run made to the sandbox copy are listed under the answer, field by field (for
example "Status: active → revoked"). Writes the chart refused are listed as **Tried but not
saved**, with the reason.

**Answers stay with their patient:** switching patients shows only that patient's answers.

## Browsing the chart

The right-hand panel has four views of the session's sandbox copy: **Summary**, **Full chart**,
**Record** and, under Advanced, **FHIR console**. Summary, Full chart and Record only read the
copy, never count as agent requests, and refresh after a console or agent write or a reset.

**Full chart** covers the selected patient's whole chart:
- **Visits** (Encounters) as a timeline, newest first, with year markers and the as-of date.
  Each visit lists the patient's records that point to it, by type.
- **Notes and reports**: every DiagnosticReport, DocumentReference and Composition, with its date,
  status, author, visit and first lines (a report's conclusion or results, a note's text).
- **All records by type**, with counts: the patient's own records, then the shared records the
  chart references (such as Practitioner, Organization or Medication), then the shared records
  that reference it (Provenance).

The filter box searches all three sections.

**Record** shows one record. Click any record link, summary row, chart entry or answer source to
open one; ◀ and ▶ walk through the records visited. It shows:
- the record's fields under plain labels (Ordered, Visit, Performed by…), with references as
  links; Advanced shows the FHIR field names instead;
- for a DocumentReference, each attachment. Text and JSON content is decoded from base64 and shown
  in full. Other content types are described but not shown, and URL attachments are not fetched.
- for a DiagnosticReport, the conclusion, the results (value, flag and reference range, with a
  panel's members under it) and any `presentedForm`;
- for a Composition, its sections and entries;
- **linked records**: what links here and what this links to, each with the field it sits in.
  Large neighbourhoods are grouped by type and field. Advanced adds a graph of the same links
  (record nodes open the record, grouped nodes open their list) and the record's JSON.

Links inside a console response still browse the console; elsewhere they open the Record view.
**Wide** gives the panel more of the page. **Patients** (top left) hides the patient list.

Keyboard: Tab moves between regions; in the patient list, the view tabs and the example roles,
the arrow keys (and Home and End) move between items. Enter opens or asks.

Nothing here is specific to this corpus. US Core clinical-note DocumentReferences, as in the
MIMIC tier (LOINC `type`, `clinical-note` category, display-only `author`, `context.encounter`,
base64 `text/plain`), display the same way once that data is loaded.

**Sources (Advanced).** After each run, a table lists:
- every record the run retrieved, with the numbers of the tool calls whose responses held it
  (click a number to open that call);
- the records the final answer cited, marked **cited**, with a flag on any citation the run never
  retrieved or that is not in the shard.

If the question is one of the clinical suites' requests, in any of its three wordings and with or
without the answer contract, the demo also rebuilds the patient's compiled task:
- It uses the suite's own compiler on the source chart, so the result matches the compiled suites.
- Its gold evidence is marked **gold**, and gold that the reply did not cite is marked **not
  cited**.
- The task id and gold answer are shown. A patient without that task says why.

The model never sees the gold.

## HTTP API

The page uses a small JSON API, which scripts can also call:

| Request | Body → result |
|---|---|
| `GET /api/patients` | Patients with MRN, as-of date and resource counts by type |
| `GET /api/config` | Model settings, limits, system prompt, tool schema, the suites' benchmark questions and plain names for resource types |
| `POST /api/fhir` | `{session, patient, method, path, body?, if_match?, if_none_exist?}` → FhirStore's `{status, headers, body}` |
| `POST /api/summary` | `{session, patient}` → the patient header and summary: `allergies` (`items`, `none_known`), `problems`, `medications`, `code_status` (or null), `alerts`, `labs` and `vitals` (latest, previous, trend, change, flag with its source and range, recent points), recent `encounters` and `documents` with totals, `appointments` (`upcoming`, `past`), open `orders`, and the example questions that fit the chart (`suggestions`, by voice) |
| `POST /api/chart` | `{session, patient}` → the chart: records by type and scope (`own`, `referenced`, `referencing`), encounters with the records that point to each, reports and notes with authors and first lines |
| `POST /api/resource` | `{session, patient, ref}` → one record: the resource, its readable form (fields with plain labels, decoded attachments, results, sections) and its `outgoing` and `incoming` links, each with the field path and a plain relation |
| `POST /api/ask` | `{session, patient, question, family?, model?, max_turns?, max_tool_calls?, stream?}` → the trace; with `stream: true`, NDJSON events (`start`, `model_call`, `step`, then `done` with the trace) |
| `POST /api/reset` | `{session, patient}` → discards that sandbox |

```bash
curl -s localhost:8765/api/ask -H 'Content-Type: application/json' \
  -d '{"session": "cli", "patient": "<Patient.id>", "question": "Which orders are still open?"}'
```

A trace records:
- each assistant message: content, reasoning, tool calls, finish reason, token usage and
  seconds;
- each tool call: its number in the run, arguments, status, summary, returned references and
  milliseconds, and in plain words what it asked (`plain`) and what came back (`outcome`). The
  response is cut to `--preview-chars` (6,000 by default); the model always gets the whole
  response.
- the parsed final answer, with `shown` (what the card reads), `claims` (the records behind each
  part of the answer) and `names` (codes in the answer, by name); the stop reason and totals.
- `verification`: the badge's `state`, the `supporting` records and the `unchecked` citations
  with the reason.
- `changes`: each sandbox write in plain words, field by field, before and after;
  `refused_changes`: the writes the chart refused, with the reason.
- `sources`: each record retrieved, cited or in the gold evidence, with the calls that returned
  it. `task`: for a suite question, the compiled task's id, gold evidence and gold answer, or
  why the patient has no such task.

**Download trace** on the page saves the same JSON.

## Remote vLLM through an ssh tunnel

The demo needs only a URL. Evaluation campaigns typically run vLLM inside batch jobs, bound to
`127.0.0.1` on the compute node, and stop it when the job ends. For a demo, start a vLLM server on
your compute node and stop the job when finished.

Serving LFM3 needs what the `lfm3-1.7b` preset in `configs/eval/models.json` sets up:
- a compatible vLLM environment or container image;
- `PYTHONPATH` set to a package overlay holding `transformers==5.22.1`, followed by
  `scripts/vllm_plugins/lfm3`, the vendored model class;
- `--trust-remote-code --reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-auto-tool-choice`.

Then forward a local port from your workstation:

```bash
# vLLM started with --host 0.0.0.0 --port 8000 --api-key "$KEY" on <compute-node>:
ssh -N -L 8000:<compute-node>:8000 <cluster-host>
FHIR_DEMO_API_KEY="$KEY" uv run python demo/app.py --base-url http://127.0.0.1:8000/v1 --preset lfm3-1.7b

# vLLM bound to 127.0.0.1: hop through the login node to the compute node.
# This only works while you have a job running on that node.
ssh -N -J <cluster-host> -L 8000:127.0.0.1:8000 <compute-node>
```

- With `--host 0.0.0.0`, other cluster users can reach the port, so set `--api-key`.
- The model name is whatever `--served-model-name` says: the Hugging Face id, or a fine-tuned
  copy's local name. The demo reads it from `/v1/models`.
- These commands were not run for this demo.

## Running LFM3-1.7B on a laptop

LFM3 is a new architecture:
- In transformers it needs `trust_remote_code=True` and transformers 5.19 or newer.
- No vLLM release supports it yet. The repository's vLLM path uses the vendored model class in
  `scripts/vllm_plugins/lfm3` with transformers 5.22.1.

Status of local runtimes, checked 2026-11-03. "Published" means an official source says so (a
model card, release notes or a merged pull request). **Nothing below was run for this demo. The
demo was tested only against a scripted fake OpenAI-compatible server.**

| Runtime | Runs LFM3-1.7B | OpenAI tool calls |
|---|---|---|
| llama.cpp (`llama-server --jinja`) | **Published.** Support merged on 2026-10-27 ([#31252](https://github.com/ggml-org/llama.cpp/pull/31252)). Liquid's [GGUF card](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) requires b11960 (v0.8.0) or newer. | **Published.** That pull request lists tool calls among its checks against the Hugging Face reference. |
| Ollama | **Published.** Run it with `ollama run lfm3` ([library page](https://ollama.com/library/lfm3)). The GGUF card requires v0.40.12 or newer. | **Published.** The library page shows the "tools" and "thinking" badges. |
| LM Studio | **Published.** The GGUF card requires llama.cpp engine 2.65.1 or newer. | Unknown |
| MLX: mlx-lm | **Not supported yet.** LFM3 support is an open pull request ([#2016](https://github.com/ml-explore/mlx-lm/pull/2016)). | — |
| MLX: mlx-vlm 0.7.11 or newer | **Published.** [v0.7.11](https://github.com/Blaizzy/mlx-vlm/releases/tag/v0.7.11) (2026-10-28) adds native LFM3 support. | Unknown |
| vLLM | **Not in a release.** [#64959](https://github.com/vllm-project/vllm/pull/64959) is open. It works with the vendored class. SGLang support is also in review. | Uses the preset's `qwen3_coder` tool parser and `qwen3` reasoning parser, which the pull request also reports working. |

Untested starting points:

```bash
# llama.cpp b11960 (v0.8.0) or newer; --jinja turns on template-based tool calls
llama-server -hf LiquidAI/LFM3-1.7B-GGUF:Q4_K_M --jinja -c 32768 --port 8080
uv run python demo/app.py --base-url http://127.0.0.1:8080/v1 \
  --sampling '{"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1}'

# Ollama v0.40.12 or newer, with a context window large enough for FHIR bundles
OLLAMA_CONTEXT_LENGTH=32768 ollama serve    # in another terminal: ollama pull lfm3
uv run python demo/app.py --base-url http://127.0.0.1:11434/v1 --model lfm3 --sampling '{"temperature": 0.1}'

# LM Studio: load LiquidAI/LFM3-1.7B-GGUF and start its server (port 1234 by default)
uv run python demo/app.py --base-url http://127.0.0.1:1234/v1
```

- The llama.cpp sampling copies the GGUF card's `llama-cli` flags (`--temp 0.1 --top-k 50
  --repeat-penalty 1.1`).
- Context length matters more than speed here. FHIR search results run to thousands of tokens,
  and evaluations use a 64K window. A small default window truncates the conversation without
  any error.
- A fine-tuned checkpoint would need its LoRA merged, then a GGUF conversion with an
  LFM3-aware `convert_hf_to_gguf.py`. That path is untested.

## Tests

`uv run pytest -q tests/test_demo.py` starts the demo and a fake OpenAI-compatible server over
the packaged pilot charts. It checks:
- the patient listing;
- the chart overview: every record by type, Provenance and the shared records it cites,
  encounters with the records that point to them, and decoded notes;
- the resource view and its links both ways (DiagnosticReport → result Observation → Specimen,
  Provenance → target, MedicationAdministration → MedicationRequest, note → encounter);
- a US Core clinical note written to the sandbox, which shows up in the chart and links;
- the patient header and summary read from the chart: nothing inferred when allergies or code
  status are missing, active medications without drafts, the hemoglobin trend and its
  typical-range flag, vitals, visits, notes, upcoming appointments, open orders, and example
  questions that fit the chart and the patient's sex;
- records written to the sandbox: a refuted allergy dropped, NKDA kept apart, a resolved problem
  dropped, a stated code status, and flags from a result's own interpretation or reference range;
- answers: each part linked to the record that states it (derived values to none), prose matched
  on its dates and numbers, and every badge state (verified, partial, unsupported, could not find,
  not checked);
- plain descriptions of requests, outcomes, chart changes field by field, and refused writes;
- the page is self-contained (no CDN) and keeps the technical views behind Advanced;
- run sources: retrieved, cited and gold evidence, matched against the compiled task;
- console reads, sandboxed writes and reset, with the source files left untouched;
- the agent loop: the system prompt, tool schema and tool output must equal the environment's;
- streaming events;
- the turn and request budgets;
- malformed tool calls;
- agent writes;
- prompt framing byte-identical to compiled clinical tasks;
- endpoint errors and cross-origin refusal.
