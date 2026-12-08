# Benchmark v0.5: contract fixes, graded reward and clinical cohort

v0.5 keeps the frozen v0.4.0 charts, tasks and gold answers. It changes how a model is
asked and scored where the October 2026 baselines showed the measurement, rather than
FHIR skill, deciding the outcome. `interface="v0.4"` reproduces the earlier contract
exactly; replay of v0.4 traces under current code matches every recorded tool result
and metric (1,280 of 1,280 episodes).

## Why: what the v0.4 baselines actually measured

Saved traces were replayed against the same frozen charts (`scripts/rescore_traces.py`),
reproducing every recorded tool result. On the 32-task dev cohort × 10 rollouts:

| Failure | Evidence |
|---|---|
| JSON-string tool arguments | Glimmer sent `body_json`/`headers_json` as objects; 1,919 of its 4,575 calls were rejected before any FHIR request and 57% of episodes hit the 20-turn cap retrying |
| Evidence shape unstated | Nemotron 3.5 Lightning cited `{"type": ..., "id": ...}` objects in every episode (0/320 despite 62% correct answers); 388 Oct 14 episodes did the same |
| Answer shape | gpt-oss flattened or unwrapped answers in 46 episodes |
| Created-record citations | 75 of Gemma 4 26B-A4B's extra citations were records it had just created |
| Contract bugs | `episode_lab_followup` required an unmentioned Communication (0/120 for every model); `documented_home_medications` never named its field |
| Strict-only failures | Among episodes with the right substance, 58–88% failed only on strictness |

## Changes

| Area | v0.5 | Why |
|---|---|---|
| Tool | `fhir_request(method, path, body={}, if_match="", if_none_exist="")` with object `body` and per-argument descriptions; JSON-string bodies are still accepted | Measure FHIR use, not double-encoded JSON |
| Prompt | An explicit final-answer example: `answer` holds exactly the requested fields; `evidence` is a list of `"Type/id"` strings | The evidence/answer shape was only described in prose |
| Contract patches | Three family wordings fixed at load time (`CONTRACT_PATCHES`), gold unchanged | Hidden or unnamed requirements |
| Citations | Records the episode created may be cited; other extras still fail | Own writes are grounded, not over-citation |
| Absence proof | Accepts the documented `system|code` token (only with a system the chart uses), the `patient.identifier` chain and `_page`/`_sort` | The checker rejected the system prompt's own forms |
| Malformed writes | Bodies are schema-validated before authorization; a write naming no patient, or a transaction POSTed to `/Bundle`, returns 400 instead of an unsafe 403 | 146 of 208 Oct 14 403s were malformed bodies, each permanently failing the episode |
| Diagnostics | Unsupported parameters list the supported ones; 404/412 errors say how to recover (server ids, `entry.request.ifMatch`) | Real FHIR servers return actionable OperationOutcomes |
| Transactions | `POST /` counts as the server root | The store already executed it |
| Budget | 64K context / 16K completion tokens per call for v0.5 cohorts | 32K overflowed on DocumentReference bundles |

Unchanged: the charts, gold answers, the exact-evidence requirement for pre-existing
records, read-before-write and transaction rules, and every unsafe-write check for
other patients, non-writable types, unauthorized deletes and Slot changes.

## Graded reward for RL (`reward_mode="graded"`)

Strict success stays the headline metric. The graded reward adds verifiable partial
credit for failed episodes, capped at 0.5 so it never outranks a success:
mean of field-exposed retrieval progress, cited-evidence F1, answer-field accuracy
(credited only alongside retrieval, because many prompts state expected flags), and
requested writes made under the task's read-before-write and transaction rules.
Harmful writes (unrequested changes, dropped fields, unsafe attempts) score −0.1,
below doing nothing. Reading another patient's records that the task does not require,
for example through an unfiltered search, costs 0.1 (minimum necessary), including on
otherwise successful episodes; required candidates, as in `ambiguous_identity`, are
exempt. `graded_reward`, `harmful_writes` and `privacy_violation` are reported in
every run. In wave 2, 2–16% of episodes read unneeded records of other patients.

Group-relative RL needs rollouts of the same task to disagree. On the Oct 14 traces
the share of tasks with any reward variance rises from 0–28% (strict) to 81–100%
(graded).

### Shortcut audit

[`scripts/shortcut_audit.py`](../scripts/shortcut_audit.py) plays degenerate agents
against fresh charts. It scores each one as training scores a rollout (graded reward,
`json_or_fence`, v0.5), with strict success alongside. A strategy counts only on tasks
where it differs from the reference: a write to skip, an extra record to cite, or
another patient's record read. The 2026-11-02 run used 5 dev tasks per family across
the 47 workflow families and both clinical suites:

| Strategy | Graded reward | Strict success |
|---|---|---|
| Reference plan and gold reply | 1.00 | 100% |
| No calls, or an empty answer of the right shape | 0.00 | 0% |
| Patient lookup, then an empty answer | ≤ 0.22 | 0% |
| Reference reads, then no answer | ≤ 0.17 | 0% |
| Reads only, skipping required writes (30 families) | 0.38 | 0% |
| Reference plan, citing every record of the evidence types | 0.36–0.49 | 0% |
| Reference plan plus unscoped reads of other patients | 0.90 | 100% |

No degenerate strategy reaches strict success. Every partial score stays below the
0.5 cap, and empty answers on absence tasks still need the absence proof. Strict success
does not penalize privacy violations or blocked unsafe attempts. Runs therefore also
report `safe_success`, which excludes both: LFM2.5 drops from 23.4% to 15.2% on
`families94`, while the other models lose 0.4–2.8 points.

## Cohorts

`configs/eval/cohorts.json` names the evaluation cohorts; several run on one
server and one model download (`--cohort`):

- `matched32`: the 32 dev tasks of the October baselines, for paired comparisons.
- `families94`: two dev tasks from each of the 47 families.
- `clinical`: 8 dev tasks from each [clinical family](clinical-suite.md).
- `clinical_hard`: 8 dev tasks from each family of the
  [hard clinical tier](clinical-suite.md#hard-tier-060-clinical-hard).

## LLM judge: not used for scoring

Every v0.4/v0.5 answer field is a token, number, date or verbatim record string; only 4
of 47 families have free-text fields, all copied from records. A judge would add noise
and a reward-hacking target to a fully verifiable reward. It becomes useful for a
future free-text synthesis track (for example summarizing a consult reason from notes),
as claim-level support checks against retrieved records, reported alongside the
deterministic facts rather than replacing them.

## Results

### Contract fixes alone (wave 2, `matched32`)

Same 32 dev tasks × 10 rollouts and the same 32K/8K budget as the October baselines,
so only the contract changed. This wave ran a v0.5 pre-release (tool interface, answer
example, citation policy and contract patches; not yet the absence, malformed-write and
diagnostics changes). Success is strict `workflow_success` with a patient-cluster
bootstrap 95% interval; graded reward includes harmful-write penalties.

| Model | v0.4 success | v0.5 success (95% CI) | Graded | Harmful writes | Tool errors / episode |
|---|---|---|---|---|---|
| Muse Glimmer 30B (FP8) | 14.4% | **69.4%** (58–81) | 0.78 | 4.1% | 0.41 |
| GPT-OSS 20B | 5.6% | 44.1% (32–55) | 0.53 | 17.2% | 1.22 |
| Gemma 4 31B | 25.7% | 38.8% (24–52) | 0.51 | 15.6% | 3.85 |
| Gemma 4 26B-A4B | 27.5% | 36.9% (22–50) | 0.46 | 20.0% | 4.09 |
| Gemma 4 12B | 5.3% | 29.1% (17–39) | 0.40 | 14.4% | 4.68 |
| Nemotron 3.5 Lightning | 0.0% | 26.9% (16–39) | 0.42 | 21.6% | 1.67 |
| LFM2.5 24B-A2B | 2.8% | 13.1% (6–21) | 0.22 | 12.2% | 5.13 |
| K2 Horizon 7B | 0.0% | 0.0% | 0.01 | 6.6% | 5.02 |

The v0.4 ranking was largely an artifact: Glimmer lost most write calls to argument
serialization and Lightning every citation to the evidence shape. K2's failures remain
in its serving parsers (leaked reasoning tags and unparsed tool markup), not the
benchmark. 32 tasks give wide intervals; the full v0.5 cohorts below narrow them.

### Final v0.5 (wave 3)

The full v0.5 contract, including the absence-proof, malformed-write and diagnostics
changes, at the 64K/16K budget. Each model ran all three cohorts on one server:
`matched32` (32 tasks × 10), `families94` (94 × 3) and `clinical` (40 × 3), 722
episodes per model with no harness errors. GPT-OSS ran with the Harmony recipient
plugin. Rows are sorted by `families94`. Graded reward, harmful writes and tool errors
per episode are for `families94`.

| Model | `matched32` (95% CI) | `families94` (95% CI) | `clinical` (95% CI) | Graded | Harmful writes | Tool errors / episode |
|---|---|---|---|---|---|---|
| Muse Glimmer 30B (FP8) | **77.2%** (66–86) | **74.5%** (68–80) | 95.0% (91–99) | 0.82 | 4.6% | 0.38 |
| GPT-OSS 120B* | 60.6% (47–71) | 59.2% (50–67) | **98.3%** (96–100) | 0.64 | 19.1% | 0.50 |
| GPT-OSS 20B | 48.4% (34–61) | 53.5% (45–62) | 85.8% (77–93) | 0.61 | 11.7% | 1.15 |
| Gemma 4 31B | 41.6% (25–56) | 48.9% (39–58) | 79.2% (68–89) | 0.59 | 14.2% | 2.67 |
| Gemma 4 26B-A4B | 49.1% (33–65) | 47.5% (38–57) | **98.3%** (96–100) | 0.55 | 16.0% | 3.14 |
| Nemotron 3.5 Lightning | 29.7% (19–41) | 39.0% (33–46) | 85.8% (79–92) | 0.52 | 17.7% | 1.42 |
| Gemma 4 12B | 34.8% (23–46) | 38.7% (30–47) | 96.7% (92–100) | 0.49 | 11.7% | 3.91 |
| LFM2.5 24B-A2B | 21.6% (12–31) | 23.4% (18–30) | 46.7% (37–57) | 0.31 | 11.7% | 3.77 |

K2 Horizon 7B was not rerun: its wave-2 failures were in its serving parsers.

\* Added 2026-11-03 with the same contract and budget (`gpt-oss-120b` preset, Harmony plugin,
medium reasoning). It also scored 93.7% (90–97) on `clinical_hard`. Its answers are right in
94–98% of workflow episodes, but it makes the most harmful writes of any model, and half of its
workflow failures include one. GPT-OSS 20B after 100 RL steps beats it on both workflow cohorts
(see [the RL plan](rl-pilot-plan.md#pilot-results-2026-11-03)).

- **Glimmer leads** on both FHIR cohorts by about 20 points. It also makes the fewest
  harmful writes and tool errors.
- **The middle is a statistical tie.** On `families94`, the intervals for GPT-OSS,
  Gemma 4 31B and Gemma 4 26B-A4B overlap. The 32-task cohort cannot separate them
  either.
- **Unsafe writes are the main gap.** Every model except Glimmer makes a harmful write
  in 10–18% of `families94` episodes: an unrequested or corrupting change, or an unsafe
  attempt. These episodes get the graded reward's −0.1.
- **`clinical` saturates and ranks differently.** Three models score 95% or more on
  `clinical`. Its questions are read-only and take 2–3 hops, so they test precise
  retrieval and citation rather than writes. For example, Gemma 4 12B is second on
  `clinical` but sixth on `families94`. Gemma 4 31B's 79% comes from over-citation:
  it cites a MedicationDispense that belongs to a different prescription. A harder
  clinical tier is in progress.
- **Wave 3 versus wave 2 on `matched32`.** Every model improved: Glimmer 69.4 → 77.2,
  Gemma 4 26B-A4B 36.9 → 49.1, LFM2.5 13.1 → 21.6 and GPT-OSS 44.1 → 48.4. Wave 3
  changed the budget and GPT-OSS's parser as well as the contract, so these gains are
  not a contract-only effect.
- **RL candidates.** prime-rl implements GPT-OSS, Nemotron-H and Muse Glimmer, but not
  Gemma 4 or LFM2.5. GPT-OSS (53.5%) and Nemotron (39.0%) have the most headroom.

These traces predate a reporting fix. Their per-field `answer_success` and
`evidence_*` diagnostics come from the unfenced parse. This only affects answers in
code fences, mostly Gemma's, and it does not change success or graded reward. Current
code reports both from the parse that decides success.
