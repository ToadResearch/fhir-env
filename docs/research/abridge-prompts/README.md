# Clinician prompt analysis for the FHIR benchmark

Start with chart retrieval phrased as a clinician's information need, and keep the benchmark's machine-readable output contract separate. The best immediate experiment is a paired wording comparison on the existing frozen charts. Broader summaries should follow only after their evidence and answer contracts exist.

This analysis covers all 311 unique entries embedded in the [Abridge prompt library](https://www.abridge.com/platform/assistant-for-clinicians/prompt-library), retrieved October 26, 2026 in America/New_York. Three GPT-6.1 Sol reviewers using extra-high reasoning classified disjoint ranges; the orchestrator inspected the source chart-query/preparation entries, repository compilers and scorer, and selected the integration designs below. These are engineering judgments, not clinician validation.

The review identified **35 direct chart-retrieval intents**, **101 candidates requiring a changed or narrowed retrieval objective**, **47 requiring new evidence or modalities**, and **128 outside this benchmark's scope**. The inventory contains **136 original candidate questions** and the shortlist develops **13 task designs**. Only the lab-history wording pilot is implemented here. All 311 IDs are covered exactly once; two entries share identical source text, so this is 310 distinct source texts.

## Local files

- [Catalog](catalog.md): one row for every source entry, with our topic label and classification.
- [Full inventory](inventory.json): original analytical annotations, source categories, provenance and proposed chart questions. It deliberately excludes the complete source wording and titles.
- [Thirteen candidate designs](shortlist.json): original questions, proposed answer contracts, FHIR resources, difficult cases and implementation gaps.
- [Coverage and counts](coverage.json): acquisition checks, source hash, classification totals and duplicate-text detection.
- [Six dev pilot tasks](pilot/tasks.jsonl) and [replay results](pilot/manifest.json): executable task objects referencing the existing local corpus.
- Three `review-*.json` files retain the individual reviewers' annotations. The merged inventory is the canonical classification after orchestrator corrections.

The inventory is an analysis of the library, not a verbatim archive or a full set of paraphrased replacements. Source IDs identify entries in the site's data; they are not verified URL fragments. The source page remains the place to read the complete original prompts. Abridge labels 132 entries Trending, 91 Clinician submitted and 88 Abridge clinician. These labels establish provenance categories, not frequency of real-world use or validation of each instruction.

## Which questions to prioritize

| Priority | Proposed task | Practical next step |
| --- | --- | --- |
| First | Dated laboratory series | Use the six-task wording pilot; then extend to additional analytes with explicit units and statuses. |
| First | Latest completed diagnostic study | Extend existing report linkage to date-based discovery with competing reports. |
| First | Evidence of a prior test | Distinguish ordered, performed, reported and unavailable; add bounded absence verification. |
| First | Reason for consultation | Add referral reasons and referring-team questions; resolve the intended referral rather than supply its internal ID. |
| First | Psychiatric medication trials | Add drug timelines and documented response/stop-reason facts; names-only medication lists are insufficient. |
| First | Diabetes visit evidence | Join laboratory measurements with documented medication use; do not infer treatment adequacy. |
| First | Hospital follow-up | Add discharge-linked changes, pending work and completion evidence. |
| First | Changes since a prior visit | Resolve the relevant service's encounter and collect facts within a defined interval. |
| First | Risk worksheet inputs | Retrieve input values and provenance; score missingness without computing clinical risk. |
| Next | Cardiac investigation history | Require report coverage and factual findings, not new clinical interpretation. |
| Next | Endoscopy and pathology follow-up | Link procedures to specimens/reports and retrieve the clinician's recorded interval. |
| Next | Screening documentation | Collect dates, vaccination evidence and family history; keep policy eligibility separate. |
| Next | Discharge education checklist | Supply a versioned checklist and retrieve completion evidence. |

Two brief source examples can be retained exactly as clinical-intent text:

> Summarize the reason why I was consulted for this patient.

> Summarize all prior cardiac workup and results.

Both come from the [Abridge library](https://www.abridge.com/platform/assistant-for-clinicians/prompt-library), source IDs `summarize-the-reason-for-this-patient-consultation` and `summarize-all-prior-cardiac-workup-and-results`. They are excellent *intent* examples, but neither is already a runnable benchmark family. Attach patient, encounter/specialty, cutoff and scope outside the clinical sentence; add an explicit evidence-based output contract. Retaining their intent does not justify retaining ambiguity about which encounter or what counts as complete.

## Classification rules

`direct_retrieval` means the clinical objective already asks for recorded chart information. It does **not** mean the current dataset or scorer supports it. `retrieval_adaptation` means extracting a chart-grounded subtask changes or narrows the original objective. `needs_new_data` identifies missing modalities or evidence such as a live encounter transcript. `out_of_scope` covers objectives such as stylistic editing, unsupported attestations, or external medical advice that should not enter this retrieval benchmark unchanged.

The separate `current_support` field describes implementation readiness: `existing_family`, `partial`, `new_family`, or `outside_benchmark`. Related resources or nearby workflows do not establish a complete answer oracle. P1/P2/P3 are reviewer prioritization, not measured clinical importance. `task_kind` records the dominant objective; some prompts combine several objectives. Source use-case labels are preserved as a list, so their totals can exceed 311.

## Integrating realistic questions

Represent each task in three layers:

1. **Clinical request:** a short, original sentence a clinician could plausibly say. Avoid prescribing a REST route, FHIR type, terminology code or intermediate resource ID unless the real user would have that information.
2. **Available context:** patient identity, current encounter/service, reference date and relevant interval. Resolve phrases such as “last visit” explicitly or make encounter discovery part of the task.
3. **Evaluation contract:** structured answer fields, evidence requirements, missingness rules and allowed writes. Keep this visible for the present JSON-scored environment; do not pretend it is natural clinical language.

Generate an episode and its facts before writing questions. Build a neutral event ledger linking orders, results, treatments, reported use, encounters and narrative claims. Compile gold answers from that ledger, then independently check the emitted chart. An LLM-generated question and answer derived from the same prose can share mistakes; agreement between them is not validation.

For each new family, include branches with complete evidence, partial documentation, an explicit negative statement, conflicting records, irrelevant older records and genuinely unavailable material. Missing documentation must not become a negative clinical finding. Distinguish event date, issue date and record-update date; distinguish a prescription from reported use, administration and dispensing. Include specialty-specific examples only where the chart actually contains the required evidence.

Use source language as a workflow discovery aid, not as authority for clinical rules. Note templates can embed defaults, targets, coding assumptions or instructions to add attestations. Those instructions cannot become gold patient facts. External guideline retrieval, risk computation, dosing and treatment selection require separately versioned knowledge and validation; converting them to chart-input retrieval changes the objective and must remain labeled as an adaptation.

## Changes required in this repository

The present [task compiler](../../../environments/fhir_query_rl/fhir_query_rl/dataset.py) joins a request to `gold.answer`, resource evidence, field requirements and reference actions. [Generation](../../../environments/fhir_query_rl/fhir_query_rl/generation.py) refreshes exhaustive evidence sets after adding resources. Reuse those mechanisms for bounded extraction tasks; add independent families for richer specialty histories.

The [scorer](../../../environments/fhir_query_rl/fhir_query_rl/scoring.py) requires exact answer keys and list order and an exact required citation set. A clinically sound free-form summary can therefore fail. For the first release, use canonical fact arrays with defined sorting and explicit unknown states. For a later synthesis track, add claim-level support, coverage and contradiction checks; allow alternative sufficient evidence sets where appropriate. A separate prose-quality review should supplement deterministic factual checks rather than replace them with a single model judge.

Absence verification currently recognizes a narrow empty, patient-scoped REST search. It does not establish exhaustive absence across notes, procedures and reports, and SQL abstention is not scored. New history/checklist families need an explicit search-coverage contract before rewarding “not documented.” The scorer also needs a deliberate policy for contradictory evidence and equivalent supported answers; do not relax it globally merely to accommodate these examples.

Keep the existing 47-family corpus and patient splits frozen. Add a versioned optional suite with provenance (`source_id`, source category, wording author, family and adaptation type). Keep all instances of one semantic workflow together when measuring unseen-workflow generalization. A patient holdout with the same question template in training is not a workflow holdout. Public prompts may also have appeared in model training, so memorized phrasing should not be the claimed novelty.

Compare technical and clinician-style requests on identical patient/task snapshots and budgets. Report strict success, evidence coverage, unsupported claims, missingness handling, query cost and family-level results. Count the six pilot variants as three paired patients in one family, not six independent workflows. Have clinicians assess whether the information need, context and desired answer are plausible before scaling generation.

## Pilot and reproduction

The pilot preserves the `longitudinal_lab_trend` gold answers, reference plans, date bounds, status restriction and read-only permissions. It changes only the task ID and request wording, adding provenance. Two original phrasings are instantiated for each of three dev patients. Selection is deterministic by base-task ID. The technical status and output contract remain explicit, so this is a wording experiment, not yet a fully natural interaction benchmark.

Run from the repository root, choosing a new output directory:

```bash
.venv/bin/python scripts/build_clinician_prompt_pilot.py \
  --source data/synthetic-hospital-v0.4.0 \
  --output /tmp/clinician-wording-pilot \
  --patients 3
```

The builder rejects output within the source corpus and checks that all original task fields except ID/prompt remain equal. It replays the three base tasks and six variants through the existing store and scorer. All six variants passed. Replay uses the supplied gold answer: it verifies executability and unchanged contracts, not model capability or the quality of the natural-language request.

The pilot is a sidecar, not automatically loaded by `load_environment`. Its shard paths resolve against the original corpus, whose manifest and dev task hashes are recorded. No training, inference campaign, benchmark replacement or publication was performed. The thirteen candidate designs are specifications; only the six lab-history instances are executable in this deliverable.
