# Calder Chart Console

A local, EHR-style console for fhir-env: browse a patient chart, run an agent
against it, replay recorded benchmark traces, and see exactly which chart
records each tool call touched.

"Calder" is a neutral working name. The layout follows general EHR conventions
(patient banner, chart navigator, activity tabs); it uses no vendor name, logo
or branding.

![Trace step lighting up the chart](docs/screenshots/2-trace-step-lights-chart.jpg)

## Run it

Needs Rust (stable) and Node 18+.

```bash
npm install
npm run dev          # Rust API on 127.0.0.1:8787 + Vite on http://localhost:5183
```

The first start compiles the server in release mode (a minute or two). From the
repo root the same thing is the `ehr-console` entry in `.claude/launch.json`.

Single-binary mode, no Node at run time:

```bash
npm run build        # cargo build --release + vite build
./target/release/ehrc-server      # serves web/dist and the API on :8787
```

Environment: `EHRC_PORT` (8787), `EHRC_DATA_DIR` (`./data`), `EHRC_APP_DIR`.
The server binds to 127.0.0.1 only.

## What it does

**Chart.** Summary, Problems, Medications, Labs & Results, Vitals (flowsheet),
Notes (reader), Encounters, Orders, Procedures, Immunizations, Allergies, Care
Plans, Social and All Records. Tables are virtualised, sortable and filterable.
The "Chart variant" picker switches between a patient's base chart and its
Flexpa stress variants.

**Traces.** The Traces tab lists every recorded episode, filtered by suite,
model, task family, harness, pass/fail and free text. Opening one shows the
question, gold answer against model answer field by field, the grade breakdown,
gold/optional/cited evidence, and each turn's reasoning, tool call and result.
Warnings mark truncated results and "next page not opened".

**Linking.** Opening a trace loads that patient's chart and overlays it:

| Mark | Meaning |
| --- | --- |
| blue | the agent saw this record |
| violet | cited in the final answer |
| amber star | gold evidence, seen |
| red dashed | gold evidence the agent never opened |
| red | cited a trap / excluded record |
| dotted | only mentioned by ID in text |

Hover a step to light up its records; click it to jump to the right activity,
scroll to the row and flash it. Click any chart row to open a drawer listing
every step that requested, returned or cited it, plus which fields were
exposed. "Only touched" filters a table down to what the agent saw. Navigator
badges count seen and missed-gold records per activity.

Exposure is exact, not guessed: the server re-executes the trace's tool calls
through the fhir-env runtime (about 10 ms) to recover the per-step
`exposed_delta`, and re-grades. A trace is tagged if its replay differs from
the recording. Bash-harness traces cannot be replayed on macOS (Linux sandbox),
so they fall back to scanning tool output for record IDs and are labelled
"approximate".

**Live query.** Pick a patient, an endpoint and either a benchmark task
(graded against gold) or a free-form question (ungraded). The agent gets the
benchmark's own system prompt and tool schema, and tool calls run in the real
runtime; steps stream in over SSE and the chart lights up as it goes. Finished
runs are saved to `data/<dataset>/runs/live-YYYYMMDD/` in the normal trajectory
format and appear under Traces.

## Pointing it at a model

Any OpenAI-compatible `/v1` endpoint with tool calling works.

```bash
llama-server -m model.gguf --jinja --port 8080        # found automatically
vllm serve <model> --port 8000 --enable-auto-tool-choice --tool-call-parser <parser>
```

Local vLLM (:8000) and llama.cpp (:8080) are probed by default. For anything
else, either set

```bash
EHRC_LLM_BASE_URL=https://host/v1 EHRC_LLM_API_KEY=... EHRC_LLM_MODEL=... npm run dev
```

or copy `config.example.toml` to `config.local.toml` (git-ignored) and add
`[[endpoints]]` entries; `api_key_env` names an environment variable so the key
never sits in a file. The "Custom endpoint" option in the UI takes a URL and
key for one session. Keys are sent only as the request header to that
endpoint; they are never returned to the browser, written to disk or logged.
No model is configured by default.

With no endpoint reachable, **Scripted reference plan (no model)** replays the
task's reference steps and gold answer through the same environment. It is a
stub for demos and for checking the pipeline, not a model result.

Live mode uses the tool-call harness (`budget_fold_v3`). The bash harness is
replay-only here.

## Data

Nothing is bundled. `./data` is git-ignored and laid out as

```
data/<dataset>/suites/<suite>/tasks.jsonl      benchmark tasks (with gold)
data/<dataset>/suites/<suite>/shards/*.ndjson(.gz)   one FHIR chart per patient
data/<dataset>/runs/<run>/trajectories.jsonl(.gz)    eval traces
```

A task's `shard` path is resolved relative to its suite folder. Tasks without a
local chart and traces without a local task are skipped, so a partial sample
works. Copy any Synthea suite (`tasks.jsonl` + `shards/`) into `data/synthea/suites/`
and drop evaluation run directories (`trajectories.jsonl` or `.jsonl.gz`) into
`data/synthea/runs/` to inspect them.

### MIMIC (restricted)

MIMIC-IV-derived data is under a PhysioNet DUA. It may be viewed locally and
must never be committed, published, deployed or uploaded. The app defaults to
Synthea. MIMIC lives only in `data/local-only/mimic/` and is served only when
you opt in:

```bash
EHRC_ENABLE_MIMIC=1 npm run dev
```

The UI then shows a "restricted data, local only" banner instead of the
synthetic one. Do not screenshot or share that view.

## Layout

```
crates/core     ehrc-core: chart normalisation and trace-to-chart linking. Pure
                Rust, no I/O, so it can be compiled to wasm later.
crates/server   ehrc-server: axum API, trace index, replay, live runs. Links the
                repo's fhir-env-runtime crate directly (no subprocess, no Python).
web/            Vite + React + TypeScript UI.
scripts/        dev runner and sample fetch.
```

API: `/api/meta`, `/api/patients`, `/api/chart`, `/api/resource`, `/api/tasks`,
`/api/traces`, `/api/trace`, `/api/trace/replay`, `/api/live/endpoints`,
`/api/live/run` (SSE).
