# Clinical suites

Two read-only sidecars ask clinician-style questions of the same frozen charts:
`0.5.0-clinical` (five families, described first) and the harder
`0.6.0-clinical-hard` (six families, see [Hard tier](#hard-tier-060-clinical-hard)).
Both are compiled, replayed and published by the same pipeline.

`0.5.0-clinical` is a small, deterministic, read-only sidecar to the frozen
`synthetic-hospital-v0.4.0` corpus. It asks five patient-level questions a
clinician might ask before a visit. Each family has exactly one instance per
eligible patient. No resources or clinical facts are generated. The gold answer
is compiled from the patient's existing chart, and the suite reuses the source
shards through symlinks.

The prompts follow the three layers in
[the clinician prompt analysis](research/abridge-prompts/README.md#integrating-realistic-questions):

1. A short clinical request with no FHIR terms, codes or IDs. Each family has
   three original paraphrases, and one is chosen from a stable hash of the task
   ID (`wording_variant` 1–3). All three are used in every family and split.
2. Context: the patient's MRN with its identifier system, and an as-of date
   that is treated as today.
3. An evaluation contract giving the exact answer keys, value types, status
   rules, sort order, date format (`YYYY-MM-DD`) and citations. Citations are
   the resolved Patient plus every record used for the answer, as retrieved
   `Type/id` references.

The contract layer names FHIR types and fields on purpose, so that the answer
is unambiguous under the strict scorer. This is not a natural-interaction
benchmark.

## Build, load and verify

```bash
uv run python scripts/build_clinical_suite.py \
  --source data/synthetic-hospital-v0.4.0 --output data/clinical-v0.5.0   # [--splits train dev] [--workers N]
uv run python scripts/build_clinical_suite.py --suite hard \
  --source data/synthetic-hospital-v0.4.0 --output data/clinical-hard-v0.6.0
uv run pytest tests/test_clinical_suite.py -q
uv run fhir-query-rl validate data/clinical-v0.5.0 --split dev
```

```python
load_environment(data_dir="data/clinical-v0.5.0", split="dev")
```

`fhir_query_rl.clinical.build_suite` takes a `Suite` (version, families,
compilers, paraphrases, contracts and evidence fields). `clinical.CLINICAL` is
0.5.0 and `clinical_hard.HARD` is 0.6.0; `--suite` picks one. For either suite,
the builder runs these steps in order:

1. It refuses an output path that already exists, or that is inside or contains
   the source corpus.
2. It checks the source checksums against the source manifest.
3. It compiles the tasks with `fhir_query_rl.clinical.build_clinical_tasks`.
4. It replays every reference plan. Each replay uses a fresh `FhirStore` over
   the full shard and scores the gold reply with
   `evaluate_training(answer_mode="strict")`. Every task must reach
   `strict_success == 1`.
5. It recompiles each answer and citation set from only the records that the
   plan retrieved, and requires them to match the gold.
6. It publishes the output by renaming a sibling temporary directory into
   place.

Any failure aborts the build and writes nothing. The output contains:

- `{split}/tasks.jsonl`.
- A relative `{split}/shards` symlink into the source corpus.
- `manifest.json`, with the source manifest SHA-256, task counts and skip
  reasons per split and family, a SHA-256 for every file, the generator and
  replay-code digests, and the replay results.

Two builds from the same code produce byte-identical files. The manifest
records digests of `clinical.py` (and, for 0.6.0, `clinical_hard.py`),
`scoring.py` and `store.py` as they were imported, so it changes whenever that
code changes. Task lines do not: the published 0.5.0 `tasks.jsonl` files still
compile byte-for-byte after the pipeline gained the `Suite` parameter, and a
test checks this whenever `data/clinical-v0.5.0` is present.

## Families

All tasks have `domain="clinical"` and `role="clinician"`. They are read-only
(`writable_types=[]`) and request no chart changes. Depth means the longest
information-dependency chain (`dependency_depth`); "calls" is the reference
plan length.

| Family | Clinical question (first paraphrase) | Records and hops (depth / calls) | Answer contract | Train | Dev |
| --- | --- | --- | --- | ---: | ---: |
| `outstanding_orders` | Before I see this patient, which orders are still open, and did any of their reports get cancelled? | MRN → Patient → active ServiceRequests → DiagnosticReports with matching `basedOn` (3 / 3) | `{"open_orders": [{"code", "ordered", "report_status"}]}`, with `report_status` set to the report status or `"none"`; sorted by `(ordered, code)` | 720 | 80 |
| `results_since_emergency_visit` | What hemoglobin results have come back since this patient's last ED visit? | MRN → Patient → most recent Encounter with `class` EMER → 718-7 Observations dated from that visit's start onward (3 / 3) | `{"visit_date", "results": [{"date", "value", "unit"}]}`; final or corrected results, oldest first | 528 | 58 |
| `prescription_fill_status` | Which of this patient's current prescriptions have actually been dispensed? | MRN → Patient → active MedicationRequests (+ Medication via `_include`) → MedicationDispense with matching `authorizingPrescription` (3 / 3) | `{"prescriptions": [{"medication", "dispense_status"}]}`, with `dispense_status` set to the dispense status or `"none"`; sorted by `(medication, dispense_status)` | 720 | 80 |
| `corrected_results_review` | Were any of this patient's lab results corrected after they were first reported? | MRN → Patient → Observations with status corrected (2 / 2) | `{"corrected_results": [{"code", "date", "value", "unit"}]}`; sorted by `(date, code)` | 333 | 32 |
| `hemoglobin_change` | Is this patient's hemoglobin going up or down? Give me the last two values. | MRN → Patient → latest two final/corrected 718-7 Observations (2 / 2) | `{"latest", "previous", "change", "direction"}`, where `change` is `round(latest - previous, 1)` and `direction` is increased, decreased or unchanged | 703 | 79 |

The suite has 3,004 train tasks and 329 dev tasks. The reference plans use
these queries:

- **Patient lookup:** `Patient?identifier=<system>|<MRN>`.
- **Targeted searches:** patient-scoped searches using `status`, `code` and
  `date` (comma means OR; a repeated `date` parameter means AND), plus
  `_sort=date` or `-date` and `_count=50` (or `_count=2`).
- **Reports for open orders:** a comma-OR `based-on` list of the order
  references.
- **Medications:** `_include=MedicationRequest:medication`.
- **Encounters:** the server has no class parameter, so plans fetch the
  patient's encounters as of the date and filter for EMER on the client.

Values are copied exactly as stored. Every hemoglobin and corrected value in
these charts is a float. Hemoglobin values have one decimal place, so `change`
never needs a .x5 tie-break. Each citation's `evidence_fields` lists the fields
the answer was read from, limited to fields present on that record. For
example, an Observation needs `code`, `effectiveDateTime`, `status`, `subject`
and `valueQuantity`, and the Patient needs `identifier`.

## Determinism and edge-case rules

**IDs.** `id = sha256("0.5.0-clinical|split|family|patient_id")[:24]`. The
paraphrase is `sha256(id) mod 3`.

**As-of date.** Each patient's as-of date is the `snapshot_date` they already
have in the frozen tasks. In this corpus, every patient has exactly one real
snapshot date (some tasks say "unspecified"), and it equals their latest chart
activity. If a patient has no snapshot date, the latest record date is used
instead. If any order, report, visit, result or medication record postdates
the as-of date, the patient is skipped rather than given an inconsistent
cutoff. This never happens in v0.4.0. Prompts and gold answers apply the same
cutoff.

A patient is skipped for a family whenever the contract cannot make the answer
unambiguous. The reason is counted in `manifest.json` and the answer is never
guessed.

| Rule | Train / dev skips |
| --- | --- |
| Open order with more than one linked report | 0 / 0 (never occurs; each active order has 0 or 1 report) |
| Prescription with more than one linked dispense | 0 / 0 |
| No emergency visit | 168 / 20 |
| Several EMER encounters on the latest visit date | 5 / 0 |
| Two hemoglobin results on one date inside the window | 5 / 0 |
| Hemoglobin that appears only as a `blood-count-subset` panel component inside the window (an ambiguous "hemoglobin result") | 14 / 2 |
| Latest two hemoglobin dates tied, or second and third tied | 4 / 0 |
| Component-panel hemoglobin dated on or after the previous result | 13 / 1 |
| No corrected results | 267 / 34 |
| Corrected panel with no value of its own (`hasMember` or `component`), where citing the grouping record would be an unstated convention | 120 / 14 |
| Ties on sort keys, a missing MRN or a non-unique MRN, a corrected non-lab result, a missing name, value or unit | 0 / 0 |

Panel members that are themselves 718-7 Observations count as hemoglobin
results; the panel parent is neither listed nor cited.

## Tests

`tests/test_clinical_suite.py` builds the suite into `tmp_path`, and skips the
corpus-dependent tests if `data/synthetic-hospital-v0.4.0` is absent. It checks:

- Per-family counts are greater than zero in both splits.
- 100% strict replay, including through the repository's `cli.replay_task`.
- Byte-identical rebuilds.
- The relative symlinks.
- `load_environment(data_dir=..., split="dev", max_examples=5)`.
- The three prompt layers, with no record IDs in prompts.
- Refusal to write inside the source corpus, from both the API and the CLI.
- Plausible mistakes fail strict scoring, for example:
  - reports never checked, or a cancelled report not cited;
  - completed orders listed;
  - the first ED visit used instead of the latest;
  - the draft prescription included;
  - a final-only status filter;
  - swapped or unrounded hemoglobin values.
- Broader expert plans, for example patient-wide searches or `Medication?_id=`
  instead of `_include`, still succeed.
- Synthetic charts exercise the skip rules.
- The published 0.5.0 task files still compile byte-for-byte.

The same file builds the hard tier into `tmp_path` and checks its counts (at
least 40 dev and 400 train tasks per family), strict replay under interfaces
v0.4 and v0.5, byte-identical rebuilds, the three prompt layers, `per_family`
sampling and the absence scopes. Each family has distractor and shortcut
mistakes that must fail strict scoring, for example citing the earlier lipid
order, a grouping panel or the lab's recollection message; reading a cancelled
panel as "no results"; a final-only filter; ignoring panel components; the first
page of an unpaged search; no window; looking the follow-up Task up on the study;
or an empty answer backed by a status-filtered search. Broader plans (paging,
patient-wide searches, `patient.identifier` chains under v0.5) still succeed.

## Known limitations and data quirks

- **Replay only proves the reference.** Replay submits the gold answer. It
  proves the plan is executable, that the plan retrieves every cited record,
  and that the strict scorer accepts the result. It does not measure model
  ability, clinical realism or whether the paraphrases are equivalent. No
  clinician has reviewed the wording.
- **Some contract branches never occur.** In this corpus:
  - Every active prescription has exactly one dispense (completed or
    preparation), so `dispense_status: "none"` never appears.
  - A patient's latest two hemoglobin values are never equal, so
    `direction: "unchanged"` never appears.
  - Open orders' reports are only registered or cancelled. No patient has
    both.
- **Low diversity.** The prescription names are three acetaminophen
  preparations. Every patient has an open `specialty-review` referral with no
  report, so 40 of 80 dev `outstanding_orders` answers contain only `"none"`
  statuses, and 18 dev patients' only open order is that referral.
- **Distractors are systematic.** Each patient has one draft "Fictional test
  medication" request and usually a dispense supply record that is not linked
  to any prescription.
- **Selection bias in `corrected_results_review`.** It covers only patients
  whose corrected results each carry their own quantity. Patients with
  corrected lipid or blood-count panels are excluded. The hard tier's
  `corrected_report_values` covers exactly those 120 train and 14 dev patients.
- **`_include=MedicationRequest:medication` is not advertised.** The simulator
  supports it, but the system prompt does not list it. An agent that uses
  `Medication?_id=` needs one call more than `reference_calls`, which matters
  only when `efficiency_weight > 0`.
- **Hybrid SQL mode.** The SQL projections have no tables for Encounter,
  MedicationRequest, MedicationDispense or Medication, and the ServiceRequest
  `date` column does not count as exposing `authoredOn`. SQL agents must read
  `Resource.resource_json`.
- **Mixed date formats.** Dates mix date-only and datetime values (for
  example, `authoredOn` and `effectiveDateTime`). All comparisons use the day,
  and ties at day level are skipped. Encounters have no discharge dates, so
  there are no hospitalization families.
- **Moving the suite.** The suite is a sidecar. Its symlinks are relative, so
  moving `data/clinical-v0.5.0` without moving the source corpus breaks them.
  Only train and dev are compiled; public and heldout are deliberately left
  alone.

## Hard tier: 0.6.0-clinical-hard

On the 0.5.0 dev cohort (8 tasks per family, 3 rollouts, strict success) Gemma 4
12B reaches 96.7% and Muse Glimmer 30B 95.0%, while the same models score 23–75%
on the 47-family benchmark. Their 0.5.0 failures were mostly over-citation, such
as a MedicationDispense that belongs to another request. `0.6.0-clinical-hard`
keeps the clinician framing, the three prompt layers and every builder guarantee,
but each family needs FHIR reference or status semantics that 0.5.0 does not
test. It is a separate sidecar that holds only the six new families:

```bash
uv run python scripts/build_clinical_suite.py --suite hard \
  --source data/synthetic-hospital-v0.4.0 --output data/clinical-hard-v0.6.0
uv run fhir-query-rl validate data/clinical-hard-v0.6.0 --split dev
```

```python
load_environment(data_dir="data/clinical-hard-v0.6.0", split="dev", per_family=8)
```

A separate sidecar leaves the published 0.5.0 files untouched and lets a cohort
sample the hard tier alone: `clinical_hard` in
[cohorts.json](../configs/eval/cohorts.json) takes 8 dev tasks from each
family (48 tasks, 3 rollouts). The code is `fhir_query_rl/clinical_hard.py`. IDs
are `sha256("0.6.0-clinical-hard|split|family|patient_id")[:24]`, and the
manifest's `generator_sha256` lists `clinical.py` and `clinical_hard.py`.

### Families

Depth and calls follow the same conventions as above. Ranges mean the depth
depends on the chart: for example a panel with `hasMember` members adds a hop.

| Family | Clinical question (first paraphrase) | Records and hops (depth / calls) | Answer contract | Train | Dev |
| --- | --- | --- | --- | ---: | ---: |
| `lipid_panel_followup` | What did this patient's most recent lipid panel show? If the newest lipid order hasn't resulted, tell me where it stands and give me the last results we have. | MRN → Patient → lipid ServiceRequests (`selected-lipids`) → DiagnosticReports by `based-on`, with `_include=DiagnosticReport:result` → result Observations → `hasMember` members (4–5 / 3–4) | `{"latest_order": {"ordered", "order_status", "report_status"}, "results_date", "results": [{"code", "value", "unit"}]}`. Results come from the latest final or corrected report linked to any lipid order. Values come from direct results, panel components or `hasMember` members, sorted by code | 601 | 66 |
| `recent_lab_summary` | What are this patient's latest lab values from the past six weeks? I want the most recent result for each test. | MRN → Patient → final or corrected Observations dated from the as-of date minus 42 days to the as-of date (2 / 2) | `{"labs": [{"code", "date", "value", "unit"}]}`: for each listed LOINC analyte, the latest value. A component value takes its panel's date and status. Sorted by code | 720 | 80 |
| `imaging_followup` | Has this patient had any imaging? For each study, what did the report say, and is the follow-up still open? | MRN → Patient → ImagingStudy → its `basedOn` order → DiagnosticReport by `based-on` and Task by `focus` (3 / 4); with no imaging, MRN → Patient → ImagingStudy search (2 / 2) | `{"studies": [{"date", "description", "report_status", "conclusion", "followup"}]}`, oldest first. The list is empty when the patient has no study | 720 (390 empty) | 80 (47 empty) |
| `labs_awaiting_redraw` | Are any of this patient's open lab orders held up because the sample was rejected or never reached the lab? | MRN → Patient → active ServiceRequests, Specimens joined on `Specimen.request`, and DiagnosticReports by `based-on` (3 / 4) | `{"blocked_orders": [{"code", "ordered", "specimen_status", "specimen_note", "report_status"}]}` for active orders with an `unsatisfactory` or `unavailable` specimen, sorted by `(ordered, code)` | 529 | 62 |
| `corrected_report_values` | Which of this patient's lab reports were reissued with corrections, and what do the corrected results say? | MRN → Patient → corrected DiagnosticReports, with `_include` of results → `hasMember` members (3–4 / 2–3) | `{"corrected_reports": [{"code", "date", "issued", "results": [{"code", "value", "unit"}]}]}`, sorted by `(date, code)`. Values are read as in `lipid_panel_followup` | 453 | 46 |
| `doses_not_given` | Has this patient refused or missed any doses of their current prescriptions? Tell me which medication, when, and why. | MRN → Patient → MedicationAdministration → its `request` (an active MedicationRequest) and its `medicationReference` Medication (3 / 4); with none on file (2 / 2) | `{"doses_not_given": [{"medication", "date", "reason"}]}` for not-done administrations on active prescriptions, sorted by `(date, medication)`. The list is empty when the patient has no administration | 720 (380 empty) | 80 (37 empty) |

The suite has 3,743 train and 414 dev tasks, and every reference plan replays to
`strict_success == 1`. Why each family is harder than 0.5.0:

- **`lipid_panel_followup`: a five-hop chain with a status fallback.** In half
  the tasks the newest order's report is `registered` (the specimen never
  arrived) or `cancelled` (the specimen was rejected). The values then come from
  the earlier order's report, but the earlier order must not be cited. Panels
  appear three ways: values on the panel's components, on `hasMember` members one
  hop below (the panel is cited too), or on the report's direct results. The earlier
  report repeats the same cholesterol value on another date.
- **`recent_lab_summary`: aggregation over many look-alike records.** The window
  search returns 15–21 records for every patient, more than the default page of
  10, so a search without `_count` or paging misses values. Even sorted newest
  first, the first page misses a cited record in 35 of 80 dev tasks. The answer
  needs the latest value per test across a hemoglobin series, corrected and final
  statuses, components (which a search on the analyte codes cannot find, because
  the panel carries another code) and `hasMember` members (whose grouping panel
  must not be cited). Blood pressure is LOINC-coded but not on the list. The
  window removes a test in 21 of 80 dev tasks (208 of 720 train). No result
  lies within 3 days of its start, so the answer does not hinge on off-by-one
  date arithmetic.
- **`imaging_followup`: absence proofs and an indirect link.** 54% of train and
  59% of dev answers are empty, and these score only after a patient-only
  ImagingStudy search that returns nothing (the task's `absence_scope`). In the
  other tasks the follow-up Task points at the study's order, not the study, and
  four other open Tasks sit in the chart.
- **`labs_awaiting_redraw`: a join with no search parameter.** The server cannot
  search Specimen by `request`, so the agent must match specimens to orders
  itself. It must also tell `unsatisfactory` (rejected) from `unavailable` (never
  received) and `available`. Natural distractors include the open referral, the
  completed earlier order for the same test with its usable specimen, and, in 36
  of 62 dev tasks, the lab's Communication asking for a recollection.
- **`corrected_report_values`: corrected panels, one hop deeper.** This is the
  report-level version of `corrected_results_review`. It covers the corrected
  panels that family skips, so it needs `hasMember` members, components, and the
  difference between the effective and issued dates. The duplicate order's
  final report repeats the same values.
- **`doses_not_given`: an absence proof and adherence look-alikes.** 53% of
  train and 46% of dev answers are empty. A status-filtered search does not prove
  absence. The patient-reported MedicationStatement ("could not confirm whether
  any dose was taken"), an "unable to confirm" Observation and the dispense of
  the same prescription look relevant, but citing them fails. The medication name
  comes from a referenced Medication.

Reference plans use only advertised search features. These are patient-scoped
searches with `code`, `status`, a `date` range (a repeated `date` parameter),
`based-on`, `focus` and `_id` lists, plus `_include=DiagnosticReport:result` and
`_count=50`. An empty answer cites only the Patient. Its contract says that it
must rest on a search filtered by patient alone (`_count` allowed), because that
is the search the strict scorer accepts. Interface v0.5 also accepts
`patient.identifier`, `_sort` and `_page` there.

### Skip rules

| Rule | Train / dev skips |
| --- | --- |
| No lipid order: the patient's panel orders are blood-count panels | 119 / 14 |
| No open order held up by its specimen | 191 / 18 |
| No corrected report | 267 / 34 |
| Ties on the dates the contract orders by; several reports or specimens for one order; several reports or Tasks for one study; nested panels; a code repeated within a report; a value without a number and unit; administrations on file but none not given on an active prescription (no search could prove the empty answer) | 0 / 0 |

### Baselines (2026-11-02)

The `clinical_hard` cohort is 8 dev tasks per family (48 tasks) × 3 rollouts under the v0.5
contract, evaluated with the same presets as the main benchmark. Strict success is
shown with a patient-cluster bootstrap 95% interval. Strict success on 0.5.0 `clinical` is
given for comparison. No model made a harmful write.

| Model | `clinical_hard` | `recent_lab_summary` | `lipid_panel_followup` | `labs_awaiting_redraw` | Other three families | 0.5.0 `clinical` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Glimmer 30B | **92.4%** (87–96) | 75.0% | 83.3% | 100% | 95.8–100% | 95.0% |
| Gemma 4 26B-A4B | 88.2% (80–95) | 58.3% | 70.8% | 100% | 100% | 98.3% |
| Gemma 4 12B | 85.4% (78–92) | 37.5% | 79.2% | 95.8% | 100% | 96.7% |
| Nemotron 3.5 Lightning | 79.2% (70–88) | 54.2% | 75.0% | 79.2% | 79.2–100% | 85.8% |
| GPT-OSS 20B | 71.5% (63–80) | 41.7% | 66.7% | 79.2% | 75.0–87.5% | 85.8% |
| Gemma 4 31B | 61.1% (49–73) | 29.2% | 29.2% | 12.5% | 95.8–100% | 79.2% |
| LFM2.5 24B-A2B | 50.7% (39–62) | 8.3% | 25.0% | 37.5% | 70.8–91.7% | 46.7% |

The tier lowers the top scores by 3–11 points, and three families do the separating:
`recent_lab_summary` (paging past the default page, latest value per test),
`lipid_panel_followup` (4–5 hops), and `labs_awaiting_redraw` (matching specimens to
orders without a search parameter). The other three, `corrected_report_values`,
`doses_not_given` and `imaging_followup`, are 95–100% for the strongest models, because
their contracts spell out the FHIR route. A revision should state less of that route.

### Known limitations

- **The difficulty is structural, not clinical.** Content diversity is low. All
  imaging reports share one conclusion and all follow-up Tasks one description,
  and the studies are wrist or ankle radiographs. Every dose not given is the same
  acetaminophen preparation, declined by the patient. Lipid values are
  cholesterol and triglyceride only. Shape and status vary; wording does not.
- **Some contract branches never occur.** Every unusable specimen belongs to an
  active order, so the order-status rule never excludes one. Every
  MedicationAdministration is not-done on an active request. Imaging follow-up is
  always `in-progress`. Every lipid order has a report, and no result is
  `preliminary` or `amended`.
- **The absence rule is stated in the contract.** That is a hint by design. An
  empty answer is unverifiable without it, and the scorer's absence check
  accepts only patient-scoped searches.
- **Depth is uneven by design.** `lipid_panel_followup` (4–5) and
  `corrected_report_values` with members (4) carry the long chains.
  `recent_lab_summary` is depth 2, and its difficulty is aggregation.
- **Hybrid SQL mode.** There are no SQL projections for ImagingStudy, Specimen,
  MedicationAdministration, MedicationRequest or Medication, so SQL agents must
  read `Resource.resource_json`. The scorer does not accept SQL as an absence
  proof, so an empty answer still needs the REST search.
- **Replay proves only the reference**, as for 0.5.0. No clinician has reviewed
  the tier's wording. Model baselines are [above](#baselines-2026-11-02).
