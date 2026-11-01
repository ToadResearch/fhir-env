# Classified clinician prompt inventory

All 311 source entries are represented. Topics and candidate questions are our original analysis, not the source wording. See [the integration report](README.md) for definitions and [inventory.json](inventory.json) for complete annotations. Source indices refer to the embedded data order, not the page’s featured rank. One pair shares identical source text but retains separate IDs.

## Classification totals

| Fit | Entries |
| --- | ---: |
| direct_retrieval | 35 |
| out_of_scope | 128 |
| retrieval_adaptation | 101 |
| needs_new_data | 47 |

## All entries

The source category, specialty and timing are retained in the full inventory. A star marks a shortlisted design. Source IDs locate the underlying entry; the site does not expose a verified per-prompt URL.

| Index | Topic | Source category | Fit | Readiness | Priority | Source ID |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | Acute encounter context | Trending | direct_retrieval | partial | P1 | `ed-history-summary` |
| 2 | Discharge transition inventory ★ | Trending | direct_retrieval | new_family | P1 | `hospital-follow-up` |
| 3 | Specialty guidance search | Trending | out_of_scope | outside_benchmark | P3 | `guideline-lookup` |
| 4 | Chest pain inputs | Trending | retrieval_adaptation | new_family | P2 | `heart-score` |
| 5 | Symptom hypothesis generation | Trending | out_of_scope | outside_benchmark | P3 | `differential-diagnosis` |
| 6 | Lipid treatment eligibility | Trending | out_of_scope | outside_benchmark | P3 | `statin-decision` |
| 7 | Therapy literature update | Trending | out_of_scope | outside_benchmark | P3 | `latest-evidence` |
| 8 | Investigation planning guidance | Trending | out_of_scope | outside_benchmark | P3 | `follow-up-testing` |
| 9 | Prevention model inputs | Trending | retrieval_adaptation | new_family | P2 | `prevent-ascvd-risk` |
| 10 | Drug option comparison | Trending | out_of_scope | outside_benchmark | P3 | `compare-treatments` |
| 11 | Diagnostic alternative generation | Trending | out_of_scope | outside_benchmark | P3 | `differential-diagnosis-bd5682` |
| 12 | Recorded plan extraction | Trending | retrieval_adaptation | partial | P2 | `patient-instructions` |
| 13 | Preventive schedule selection | Trending | out_of_scope | outside_benchmark | P3 | `screenings-due` |
| 14 | Interval chart changes | Trending | direct_retrieval | partial | P1 | `pre-visit-summary` |
| 15 | Emergency diagnostic breadth | Trending | out_of_scope | outside_benchmark | P3 | `differential-diagnosis-ec3527` |
| 16 | New symptom evaluation | Trending | out_of_scope | outside_benchmark | P3 | `workup-for-new-symptom` |
| 17 | Renal prescribing reference | Trending | out_of_scope | outside_benchmark | P3 | `renal-dose-check` |
| 18 | Initial test selection | Trending | out_of_scope | outside_benchmark | P3 | `recommended-workup` |
| 19 | Renal calculation evidence | Trending | retrieval_adaptation | partial | P1 | `kidney-function-calculator` |
| 20 | Employment restriction record | Trending | retrieval_adaptation | new_family | P3 | `create-a-work-note` |
| 21 | Rehabilitation guideline lookup | Trending | out_of_scope | outside_benchmark | P3 | `clinical-practice-guideline` |
| 22 | Medication education authoring | Trending | out_of_scope | outside_benchmark | P3 | `patient-handout` |
| 23 | Rehabilitation symptom etiology | Trending | out_of_scope | outside_benchmark | P3 | `possible-causes` |
| 24 | School support evidence | Trending | retrieval_adaptation | new_family | P3 | `school-note` |
| 25 | Child development record | Trending | direct_retrieval | partial | P2 | `growth-and-immunizations` |
| 26 | Acute testing strategy | Trending | out_of_scope | outside_benchmark | P3 | `ed-workup` |
| 27 | Session criterion evidence | Trending | needs_new_data | new_family | P3 | `diagnostic-criteria` |
| 28 | Child behavior intervention | Trending | out_of_scope | outside_benchmark | P3 | `behavioral-interventions` |
| 29 | Imaging rule application | Trending | out_of_scope | outside_benchmark | P3 | `imaging-decision` |
| 30 | Psychiatric next treatment | Trending | out_of_scope | outside_benchmark | P3 | `evidence-based-options` |
| 31 | Rehabilitation study review | Trending | out_of_scope | outside_benchmark | P3 | `evidence-check` |
| 32 | Drug interaction reference | Trending | out_of_scope | outside_benchmark | P3 | `interaction-check` |
| 33 | Psychiatric hypothesis generation | Trending | out_of_scope | outside_benchmark | P3 | `differential-diagnosis-626b63` |
| 34 | Caregiver discussion capture | Trending | needs_new_data | new_family | P3 | `parent-handout` |
| 35 | Intervention precaution guidance | Trending | out_of_scope | outside_benchmark | P3 | `contraindications` |
| 36 | Mood assessment chronology | Trending | direct_retrieval | new_family | P1 | `phq-9-trend` |
| 37 | Embolism assessment inputs | Trending | retrieval_adaptation | new_family | P2 | `wells-and-perc` |
| 38 | Discharge discussion capture | Trending | needs_new_data | new_family | P3 | `discharge-instructions` |
| 39 | Age specific therapy | Trending | out_of_scope | outside_benchmark | P3 | `pediatric-treatment` |
| 40 | Psychotropic exposure history | Trending | direct_retrieval | partial | P1 | `medication-history` |
| 41 | Psychotherapy evidence selection | Trending | out_of_scope | outside_benchmark | P3 | `treatment-approaches` |
| 42 | Rehabilitation course review | Trending | direct_retrieval | partial | P2 | `prior-visit-review` |
| 43 | Medication harm reference | Trending | out_of_scope | outside_benchmark | P3 | `side-effect-profile` |
| 44 | Exercise session capture | Trending | needs_new_data | new_family | P3 | `home-exercise-program` |
| 45 | Psychotropic initiation schedule | Trending | out_of_scope | outside_benchmark | P3 | `dosing-and-titration` |
| 46 | Mental health response ledger | Trending | retrieval_adaptation | new_family | P2 | `screening-tool` |
| 47 | Behavioral diagnostic alternatives | Trending | out_of_scope | outside_benchmark | P3 | `differential-diagnosis-53d6e2` |
| 48 | Diagnostic manual reference | Trending | out_of_scope | outside_benchmark | P3 | `diagnostic-criteria-25173f` |
| 49 | Operative precautions inventory | Trending | direct_retrieval | partial | P1 | `surgical-history` |
| 50 | Pediatric dose arithmetic | Trending | out_of_scope | outside_benchmark | P3 | `weight-based-dosing` |
| 51 | Pediatric reference interval | Trending | out_of_scope | outside_benchmark | P3 | `normal-for-age` |
| 52 | Preprocedure history evidence | Trending | direct_retrieval | partial | P1 | `allergy-and-history-check` |
| 53 | Pediatric drug authorization | Trending | out_of_scope | outside_benchmark | P3 | `safety-in-children` |
| 54 | Exercise evidence selection | Trending | out_of_scope | outside_benchmark | P3 | `exercise-options` |
| 55 | Pediatric diagnostic strategy | Trending | out_of_scope | outside_benchmark | P3 | `pediatric-differential` |
| 56 | Pediatric guidance source | Trending | out_of_scope | outside_benchmark | P3 | `aap-guidance` |
| 57 | Acute dose reference | Trending | out_of_scope | outside_benchmark | P3 | `medication-dosing` |
| 58 | Function instrument selection | Trending | out_of_scope | outside_benchmark | P3 | `outcome-measures` |
| 59 | Gynecologic treatment guidance | Trending | out_of_scope | outside_benchmark | P3 | `management-options` |
| 60 | Obstetric monitoring guidance | Trending | out_of_scope | outside_benchmark | P3 | `follow-up-labs` |
| 61 | Cancer therapy selection | Trending | out_of_scope | outside_benchmark | P3 | `treatment-options` |
| 62 | Reproductive drug safety | Trending | out_of_scope | outside_benchmark | P3 | `pregnancy-and-lactation-safety` |
| 63 | Neurologic definition lookup | Trending | out_of_scope | outside_benchmark | P3 | `diagnostic-criteria-5cf854` |
| 64 | Ordered investigation gaps | Trending | retrieval_adaptation | partial | P1 | `workup-completeness` |
| 65 | Neurologic therapy evidence | Trending | out_of_scope | outside_benchmark | P3 | `treatment-options-957544` |
| 66 | Cancer course reconstruction | Trending | direct_retrieval | partial | P2 | `oncology-history` |
| 67 | Laboratory series retrieval ★ | Trending | direct_retrieval | existing_family | P1 | `lab-trend` |
| 68 | Echo timing guidance | Trending | out_of_scope | outside_benchmark | P3 | `surveillance-interval` |
| 69 | Drug event frequency | Trending | out_of_scope | outside_benchmark | P3 | `medication-side-effects` |
| 70 | Regimen toxicity guidance | Trending | out_of_scope | outside_benchmark | P3 | `regimen-side-effects` |
| 71 | Cardiology plan evidence | Trending | retrieval_adaptation | partial | P2 | `visit-summary-for-patient` |
| 72 | Pregnancy dating evidence | Trending | retrieval_adaptation | new_family | P2 | `due-date-calculator` |
| 73 | Neurologic report retrieval ★ | Trending | direct_retrieval | partial | P1 | `imaging-results` |
| 74 | Comparative medication outcomes | Trending | out_of_scope | outside_benchmark | P3 | `compare-medications` |
| 75 | Abnormal finding context | Trending | retrieval_adaptation | partial | P2 | `possible-causes-f0fe4c` |
| 76 | Session safety commitments | Trending | needs_new_data | new_family | P3 | `safety-plan` |
| 77 | Neurologic investigation guidance | Trending | out_of_scope | outside_benchmark | P3 | `diagnostic-workup` |
| 78 | Cardiac intervention thresholds | Trending | out_of_scope | outside_benchmark | P3 | `guideline-threshold` |
| 79 | Disease aggravating medicines | Trending | out_of_scope | outside_benchmark | P3 | `medications-to-avoid` |
| 80 | Anticoagulation evidence inventory | Trending | retrieval_adaptation | new_family | P2 | `anticoagulation-decision` |
| 81 | Psychotherapy course evidence | Trending | direct_retrieval | partial | P2 | `prior-sessions` |
| 82 | Toxicity dose modification | Trending | out_of_scope | outside_benchmark | P3 | `dose-adjustment` |
| 83 | Session coping statements | Trending | needs_new_data | new_family | P2 | `coping-skills` |
| 84 | Cardiac record assembly | Trending | direct_retrieval | partial | P1 | `cardiac-history` |
| 85 | Encounter symptom attribution | Trending | needs_new_data | new_family | P2 | `symptom-check` |
| 86 | Neurology followup record | Trending | retrieval_adaptation | partial | P2 | `patient-instructions-b9784e` |
| 87 | Medication trial evidence | Trending | out_of_scope | outside_benchmark | P3 | `drug-evidence` |
| 88 | Behavioral education artifact | Trending | out_of_scope | outside_benchmark | P3 | `psychoeducation-handout` |
| 89 | Gynecologic initial therapy | Trending | out_of_scope | outside_benchmark | P3 | `first-line-treatment` |
| 90 | Recorded intervention prerequisites | Trending | retrieval_adaptation | partial | P2 | `criteria-check` |
| 91 | Cancer susceptibility guidance | Trending | out_of_scope | outside_benchmark | P3 | `cancer-risk` |
| 92 | Cancer literature update | Trending | out_of_scope | outside_benchmark | P3 | `latest-evidence-097ef9` |
| 93 | Verbatim session evidence | Trending | needs_new_data | new_family | P2 | `patient-quote` |
| 94 | Arrhythmia etiology reference | Trending | out_of_scope | outside_benchmark | P3 | `causes-of-a-finding` |
| 95 | Seizure course evidence | Trending | direct_retrieval | partial | P2 | `seizure-history` |
| 96 | Recorded prescribing rationale | Trending | retrieval_adaptation | partial | P2 | `candidate-for-therapy` |
| 97 | Geriatric plan evidence | Trending | retrieval_adaptation | partial | P2 | `patient-message` |
| 98 | Sleep reporter comparison | Trending | direct_retrieval | partial | P2 | `sleep-history` |
| 99 | Documented followup gaps | Trending | retrieval_adaptation | partial | P1 | `pre-visit-summary-537c88` |
| 100 | Child psychiatry dose reference | Trending | out_of_scope | outside_benchmark | P3 | `pediatric-dosing` |
| 101 | Bone risk input audit ★ | Trending | direct_retrieval | new_family | P1 | `fracture-risk` |
| 102 | Youth therapy evidence | Trending | out_of_scope | outside_benchmark | P3 | `treatment-options-a48860` |
| 103 | Child rating response audit | Trending | retrieval_adaptation | new_family | P2 | `rating-scales` |
| 104 | Endocrine management guidance | Trending | out_of_scope | outside_benchmark | P3 | `condition-management` |
| 105 | Youth treatment trajectory | Trending | direct_retrieval | partial | P1 | `prior-visits` |
| 106 | Geriatric symptom reasoning | Trending | out_of_scope | outside_benchmark | P3 | `differential-and-workup` |
| 107 | Age specific testing advice | Trending | out_of_scope | outside_benchmark | P3 | `lab-orders` |
| 108 | Session safety planning | Trending | needs_new_data | outside_benchmark | P3 | `safety-plan-44fd05` |
| 109 | Formulation equivalence arithmetic | Trending | out_of_scope | outside_benchmark | P3 | `dose-conversion` |
| 110 | Laboratory investigation advice | Trending | out_of_scope | outside_benchmark | P3 | `abnormal-lab-workup` |
| 111 | Previously considered explanations | Trending | retrieval_adaptation | new_family | P2 | `other-causes` |
| 112 | Hepatic score inputs | Trending | retrieval_adaptation | partial | P2 | `liver-disease-scores` |
| 113 | Caregiver education drafting | Trending | out_of_scope | outside_benchmark | P3 | `caregiver-handout` |
| 114 | Medication symptom chronology | Trending | retrieval_adaptation | partial | P2 | `medication-side-effects-5adb96` |
| 115 | Specialty surveillance standards | Trending | out_of_scope | outside_benchmark | P3 | `surveillance` |
| 116 | Attributed youth symptoms | Trending | retrieval_adaptation | new_family | P2 | `symptom-review` |
| 117 | Age related prescribing rules | Trending | out_of_scope | outside_benchmark | P3 | `beers-criteria-check` |
| 118 | Drug gastrointestinal effects | Trending | out_of_scope | outside_benchmark | P3 | `medication-gi-effects` |
| 119 | Unbounded management choice | Trending | out_of_scope | outside_benchmark | P3 | `next-best-step` |
| 120 | Hormonal education material | Trending | out_of_scope | outside_benchmark | P3 | `patient-handout-7b2028` |
| 121 | Endocrine investigation advice | Trending | out_of_scope | outside_benchmark | P3 | `differential-for-abnormal-lab` |
| 122 | Indication linked medication inventory | Trending | direct_retrieval | partial | P1 | `medications-by-condition` |
| 123 | Recorded visit instructions | Trending | retrieval_adaptation | new_family | P2 | `patient-recommendations` |
| 124 | Comorbidity treatment selection | Trending | out_of_scope | outside_benchmark | P3 | `treatment-in-older-adults` |
| 125 | Glycemic monitoring overview ★ | Trending | direct_retrieval | partial | P1 | `diabetes-summary` |
| 126 | Historical investigation lookup ★ | Trending | direct_retrieval | new_family | P1 | `testing-history` |
| 127 | Endoscopic followup evidence ★ | Trending | direct_retrieval | new_family | P2 | `endoscopy-history` |
| 128 | Endocrine monitoring standards | Trending | out_of_scope | outside_benchmark | P3 | `monitoring-guidance` |
| 129 | Drug adverse effect knowledge | Trending | out_of_scope | outside_benchmark | P3 | `medication-side-effects-e00c5c` |
| 130 | Biochemical management reasoning | Trending | out_of_scope | outside_benchmark | P3 | `next-steps-for-a-lab-pattern` |
| 131 | Antenatal evidence digest | Trending | direct_retrieval | new_family | P2 | `prenatal-summary` |
| 132 | Interview criterion mapping | Trending | out_of_scope | outside_benchmark | P3 | `diagnostic-criteria-540d7c` |
| 133 | Wound course evidence | Clinician submitted | retrieval_adaptation | new_family | P2 | `wound-care-assessment-and-plan-template` |
| 134 | Clinician attestation composition | Clinician submitted | out_of_scope | outside_benchmark | P3 | `convert-the-a-and-p-into-an-oncology-attending-ass` |
| 135 | Visit specific lifestyle teaching | Clinician submitted | needs_new_data | outside_benchmark | P3 | `glp-1-diet-and-lifestyle-handout` |
| 136 | Cancer therapy chronology | Clinician submitted | direct_retrieval | new_family | P1 | `summarize-oncology-treatment-history-in-chart-narr` |
| 137 | Psychotropic exposure outcomes ★ | Clinician submitted | direct_retrieval | new_family | P1 | `summarize-psychiatric-medication-trials-and-respon` |
| 138 | Patient social circumstances | Clinician submitted | needs_new_data | new_family | P3 | `primary-care-hpi-and-problem-based-a-and-p-documen` |
| 139 | Therapy visit narrative | Clinician submitted | needs_new_data | new_family | P3 | `pt-evaluation-and-progress-note-format` |
| 140 | Rehabilitation goal authoring | Clinician submitted | needs_new_data | outside_benchmark | P3 | `pt-evaluation-template-and-measurable-goals` |
| 141 | Accessible result communication | Clinician submitted | needs_new_data | new_family | P3 | `plain-language-narrative-results-and-plan-note` |
| 142 | Surgical background reconstruction | Clinician submitted | retrieval_adaptation | new_family | P1 | `head-and-neck-surgery-clinic-note` |
| 143 | Documented escalation instructions | Clinician submitted | retrieval_adaptation | new_family | P2 | `patient-friendly-after-visit-care-and-when-to-seek` |
| 144 | Interval testing recommendations | Clinician submitted | out_of_scope | outside_benchmark | P3 | `identify-laboratory-tests-for-six-month-follow-up` |
| 145 | Care transition reconstruction | Clinician submitted | retrieval_adaptation | partial | P1 | `summarize-the-transitional-care-management-visit` |
| 146 | Pregnancy antecedent inventory | Clinician submitted | retrieval_adaptation | new_family | P2 | `categorize-preeclampsia-risk-factors-for-aspirin-a` |
| 147 | Behavioral encounter composition | Clinician submitted | needs_new_data | new_family | P3 | `behavioral-health-hpi-and-a-and-p-template` |
| 148 | Reproductive screening inventory ★ | Clinician submitted | direct_retrieval | new_family | P2 | `list-gynecologic-screening-and-relevant-family-his` |
| 149 | Therapeutic intervention attribution | Clinician submitted | needs_new_data | new_family | P3 | `behavioral-health-insights-interventions-and-patie` |
| 150 | Anticoagulant dosing evidence | Clinician submitted | retrieval_adaptation | partial | P2 | `check-eligibility-for-reduced-dose-apixaban` |
| 151 | Neurology opening prose | Clinician submitted | out_of_scope | outside_benchmark | P3 | `add-a-neurology-visit-summary-at-the-start-of-a-an` |
| 152 | Gestational event ledger | Clinician submitted | direct_retrieval | new_family | P2 | `pregnancy-summary-in-reverse-chronological-bullet` |
| 153 | Neurological exam restructuring | Clinician submitted | needs_new_data | new_family | P3 | `neurology-examination-in-a-single-narrative-paragr` |
| 154 | Therapy assessment generation | Clinician submitted | needs_new_data | outside_benchmark | P3 | `update-pt-assessment-plan-and-functional-goals` |
| 155 | Cancer visit context | Clinician submitted | retrieval_adaptation | new_family | P2 | `open-the-a-and-p-with-an-oncology-visit-summary` |
| 156 | Rehabilitation episode anchors | Clinician submitted | retrieval_adaptation | new_family | P2 | `sports-pt-follow-up-note-template` |
| 157 | Procedure crossreference wording | Clinician submitted | out_of_scope | outside_benchmark | P3 | `reference-the-flexible-scope-procedure-note-in-the` |
| 158 | Unspecified palliative configuration | Clinician submitted | out_of_scope | outside_benchmark | P3 | `goals-of-care-assessment-and-plan-template` |
| 159 | Psychiatric documentation configuration | Clinician submitted | needs_new_data | outside_benchmark | P3 | `psychiatry-history-medication-reasoning-and-psycho` |
| 160 | Rehabilitation necessity judgment | Clinician submitted | out_of_scope | outside_benchmark | P3 | `pt-evaluation-assessment-of-function-prognosis-and` |
| 161 | Previsit chart overview | Clinician submitted | direct_retrieval | partial | P2 | `summarize-recorded-information-in-detail-during-pr` |
| 162 | Occupational session authorship | Clinician submitted | needs_new_data | new_family | P3 | `ot-treatment-and-progress-soap-note` |
| 163 | Dental prevention history | Clinician submitted | retrieval_adaptation | new_family | P2 | `document-dental-visits-and-fluoride-use-in-hpi` |
| 164 | Assistant response incorporation | Clinician submitted | out_of_scope | outside_benchmark | P3 | `integrate-discussed-assistant-recommendations-into` |
| 165 | HIV note style rules | Clinician submitted | out_of_scope | outside_benchmark | P3 | `concise-primary-care-a-and-p-with-hiv-documentatio` |
| 166 | Guideline care appraisal | Clinician submitted | out_of_scope | outside_benchmark | P3 | `review-whether-patient-care-is-evidence-based` |
| 167 | Recorded safety assessments | Clinician submitted | retrieval_adaptation | new_family | P2 | `document-clinically-relevant-encounter-risk-assess` |
| 168 | Neurologic regimen schedule | Clinician submitted | retrieval_adaptation | partial | P1 | `document-exact-neurologic-medication-times-and-dos` |
| 169 | Caregiver terminology substitution | Clinician submitted | out_of_scope | outside_benchmark | P3 | `use-the-documented-caregiver-relationship-in-notes` |
| 170 | Procedure documentation assembly | Clinician submitted | needs_new_data | new_family | P3 | `procedure-note-format-with-outcomes-and-complicati` |
| 171 | Youth session documentation | Clinician submitted | needs_new_data | new_family | P3 | `behavioral-health-summary-mental-status-and-interv` |
| 172 | Occupational evaluation rewrite | Clinician submitted | needs_new_data | new_family | P3 | `reorganize-ot-evaluation-findings-education-assess` |
| 173 | Documented chronic care actions | Clinician submitted | retrieval_adaptation | partial | P2 | `document-chronic-condition-management-in-the-a-and` |
| 174 | Surgical discussion evidence | Clinician submitted | retrieval_adaptation | new_family | P1 | `surgical-risk-discussions-and-postoperative-date-d` |
| 175 | Multimorbidity visit evidence | Clinician submitted | retrieval_adaptation | partial | P2 | `chronic-condition-preventive-care-and-functional-s` |
| 176 | Oncologic intervention ledger | Clinician submitted | retrieval_adaptation | new_family | P1 | `oncology-treatment-history-timeline-in-hpi` |
| 177 | Family conference reconstruction | Clinician submitted | needs_new_data | new_family | P3 | `family-meeting-note-with-decisions-and-next-steps` |
| 178 | Attributed ruleout assessment | Clinician submitted | retrieval_adaptation | new_family | P2 | `document-stated-perc-negative-assessment-and-avail` |
| 179 | Glucose report attribution | Clinician submitted | retrieval_adaptation | new_family | P1 | `cgm-interpretation-in-diabetes-notes` |
| 180 | Chronic illness course | Clinician submitted | retrieval_adaptation | partial | P1 | `summarize-chronic-disease-control-and-treatment-re` |
| 181 | Prescribed dose phase inventory | Clinician submitted | retrieval_adaptation | partial | P1 | `document-the-medication-titration-plan-week-by-wee` |
| 182 | Critical care attestation | Clinician submitted | out_of_scope | outside_benchmark | P3 | `neurocritical-care-attending-attestation-of-app-no` |
| 183 | Inpatient note configuration | Clinician submitted | out_of_scope | outside_benchmark | P3 | `hospital-medicine-problem-oriented-note-rules` |
| 184 | Previsit unresolved issues | Clinician submitted | retrieval_adaptation | partial | P1 | `upcoming-appointment-chart-summary-and-plan` |
| 185 | Developmental evidence provenance | Clinician submitted | retrieval_adaptation | new_family | P2 | `pediatric-developmental-history-and-visit-document` |
| 186 | Recorded treatment preferences | Clinician submitted | retrieval_adaptation | new_family | P1 | `integrate-shared-decision-making-into-the-relevant` |
| 187 | Psychotherapy session composition | Clinician submitted | needs_new_data | new_family | P3 | `therapy-note-formulation-interventions-and-follow` |
| 188 | Orthopedic prose arrangement | Clinician submitted | out_of_scope | outside_benchmark | P3 | `separate-concise-assessment-and-bulleted-plan` |
| 189 | Live encounter recap | Clinician submitted | needs_new_data | outside_benchmark | P3 | `summarize-all-encounter-content-recorded-so-far` |
| 190 | Patient caregiving burden | Clinician submitted | retrieval_adaptation | new_family | P2 | `document-patient-caregiving-in-hpi-and-a-and-p` |
| 191 | Organ system ordering | Clinician submitted | out_of_scope | outside_benchmark | P3 | `organize-attending-a-and-p-by-system-with-neurolog` |
| 192 | Preference wording substitution | Clinician submitted | out_of_scope | outside_benchmark | P3 | `document-declined-treatment-as-patient-preference` |
| 193 | Rehabilitation target generation | Clinician submitted | needs_new_data | outside_benchmark | P3 | `pt-assessment-functional-goals-and-next-visit-plan` |
| 194 | Social function evidence | Abridge clinician | retrieval_adaptation | new_family | P2 | `add-lifestyle-social-and-functional-context-to-hpi` |
| 195 | Followup responsibility lookup | Abridge clinician | retrieval_adaptation | partial | P1 | `clarify-follow-up-timing-and-patient-responsibilit` |
| 196 | Specialist record synthesis | Abridge clinician | retrieval_adaptation | partial | P1 | `expand-hpi-with-prior-specialist-evaluations-proce` |
| 197 | Encounter topic emphasis | Abridge clinician | out_of_scope | outside_benchmark | P3 | `prioritize-anxiety-care-end-with-brief-h-pylori-tr` |
| 198 | Exposure history inventory | Abridge clinician | retrieval_adaptation | new_family | P2 | `include-all-discussed-travel-exposure-and-environm` |
| 199 | Recorded recovery precautions | Abridge clinician | retrieval_adaptation | new_family | P1 | `clarify-discussed-post-procedure-expectations-and` |
| 200 | Compassionate counseling rewrite | Abridge clinician | needs_new_data | outside_benchmark | P3 | `add-psychosocial-history-compassionate-language-co` |
| 201 | Private exam macro insertion | Abridge clinician | out_of_scope | outside_benchmark | P3 | `pull-in-the-right-knee-examination` |
| 202 | Private exam vocabulary alignment | Abridge clinician | out_of_scope | outside_benchmark | P3 | `align-right-knee-exam-terminology-with-the-physica` |
| 203 | Trainee oriented prose editing | Abridge clinician | out_of_scope | outside_benchmark | P3 | `clarify-note-explanations-for-trainee-readers` |
| 204 | Comprehensive ambulatory authorship | Abridge clinician | needs_new_data | outside_benchmark | P3 | `expand-primary-care-history-counseling-and-shared` |
| 205 | Dietary report retrieval | Abridge clinician | retrieval_adaptation | new_family | P2 | `include-all-diet-history-in-the-hpi` |
| 206 | Functional target authorship | Abridge clinician | needs_new_data | outside_benchmark | P3 | `add-smart-pt-goals-and-barriers-to-progress` |
| 207 | Documented care priorities | Abridge clinician | retrieval_adaptation | new_family | P1 | `add-goals-of-care-narrative-to-a-and-p-when-discus` |
| 208 | History section insertion | Abridge clinician | out_of_scope | outside_benchmark | P3 | `add-a-social-history-section-to-the-hpi` |
| 209 | Rehabilitation session capture | Abridge clinician | needs_new_data | new_family | P3 | `rewrite-transcript-as-a-structured-pt-follow-up-no` |
| 210 | Emergency event reconstruction | Abridge clinician | needs_new_data | new_family | P3 | `generate-timestamped-ed-resuscitation-note-with-in` |
| 211 | Counseling prose expansion | Abridge clinician | out_of_scope | outside_benchmark | P3 | `expand-discussed-risks-benefits-and-counseling-for` |
| 212 | Therapy intake reconstruction | Abridge clinician | needs_new_data | new_family | P3 | `rewrite-transcript-as-a-structured-pt-initial-eval` |
| 213 | Surgical symptom chronology | Abridge clinician | retrieval_adaptation | partial | P2 | `rewrite-surgical-hpi-as-focused-clinical-chronolog` |
| 214 | Consultation evidence packet | Abridge clinician | retrieval_adaptation | partial | P2 | `convert-note-into-concise-referral-letter-for-clin` |
| 215 | Prompt writing assistance | Abridge clinician | out_of_scope | outside_benchmark | P3 | `suggest-three-prompts-for-clearer-structured-a-and` |
| 216 | Cardiac problem evidence | Abridge clinician | retrieval_adaptation | partial | P2 | `condense-cardiology-a-and-p-with-supporting-data-a` |
| 217 | Wellness note reframing | Abridge clinician | out_of_scope | outside_benchmark | P3 | `rewrite-note-as-preventive-health-or-medicare-well` |
| 218 | Surgical introductory sentence | Abridge clinician | out_of_scope | outside_benchmark | P3 | `add-brief-surgery-focused-clinical-summary-atop-th` |
| 219 | Heart failure management evidence | Abridge clinician | retrieval_adaptation | partial | P2 | `structure-heart-failure-a-and-p-by-status-volume-m` |
| 220 | Cardiac symptom abstraction | Abridge clinician | retrieval_adaptation | new_family | P2 | `organize-cardiology-symptom-history-into-hpi-subse` |
| 221 | Audience specific correspondence | Abridge clinician | out_of_scope | outside_benchmark | P3 | `draft-plain-text-clinical-letter-with-placeholders` |
| 222 | Care transition reconciliation | Abridge clinician | retrieval_adaptation | partial | P1 | `summarize-post-discharge-transitional-care-managem` |
| 223 | Recorded performance measure | Abridge clinician | retrieval_adaptation | new_family | P2 | `document-explicitly-stated-ecog-or-lansky-performa` |
| 224 | Cancer interval evidence | Abridge clinician | retrieval_adaptation | new_family | P2 | `organize-oncology-interval-history-by-symptoms-tre` |
| 225 | Recorded surgical preparation | Abridge clinician | retrieval_adaptation | new_family | P2 | `convert-surgical-problem-plan-into-a-preoperative` |
| 226 | Office procedure reconstruction | Abridge clinician | needs_new_data | new_family | P3 | `format-clinic-procedure-note-with-placeholders-for` |
| 227 | Recorded surgical consent | Abridge clinician | retrieval_adaptation | new_family | P2 | `refine-surgical-risk-benefit-and-alternative-docum` |
| 228 | Postoperative date evidence | Abridge clinician | retrieval_adaptation | partial | P2 | `add-documented-pod-procedure-and-date-to-postopera` |
| 229 | Surgical choice provenance | Abridge clinician | retrieval_adaptation | new_family | P2 | `document-surgical-versus-nonoperative-decision-mak` |
| 230 | Objective diagnostic evidence | Abridge clinician | retrieval_adaptation | partial | P2 | `emphasize-objective-results-performed-procedures-a` |
| 231 | Cancer treatment chronology | Abridge clinician | retrieval_adaptation | new_family | P2 | `structure-oncologic-history-by-diagnosis-timeline` |
| 232 | Toxicity section placement | Abridge clinician | out_of_scope | outside_benchmark | P3 | `reorganize-oncology-treatment-toxicities-under-app` |
| 233 | Care preference provenance | Abridge clinician | retrieval_adaptation | new_family | P2 | `structure-a-family-meeting-and-goals-of-care-note` |
| 234 | Newborn template trigger | Abridge clinician | out_of_scope | outside_benchmark | P3 | `apply-newborn-exam-template-with-documented-abnorm` |
| 235 | Seizure history evidence | Abridge clinician | retrieval_adaptation | new_family | P2 | `structure-seizure-hpi-with-narrative-summary-and-c` |
| 236 | Inpatient section ordering | Abridge clinician | out_of_scope | outside_benchmark | P3 | `organize-inpatient-plan-by-organ-system` |
| 237 | Hospital discharge evidence | Abridge clinician | retrieval_adaptation | partial | P1 | `create-a-structured-discharge-summary-from-existin` |
| 238 | Disposition rationale evidence | Abridge clinician | retrieval_adaptation | new_family | P2 | `document-urgent-care-disposition-and-rationale-in` |
| 239 | Acute visit event sequence | Abridge clinician | retrieval_adaptation | partial | P2 | `reformat-ed-uc-course-into-a-concise-timestamped-t` |
| 240 | Pulmonary assessment evidence | Abridge clinician | retrieval_adaptation | new_family | P2 | `structure-pulmonary-and-sleep-a-and-p-with-synthes` |
| 241 | Respiratory use history | Abridge clinician | retrieval_adaptation | new_family | P2 | `include-discussed-inhaler-use-symptoms-and-osa-det` |
| 242 | Family relationship evidence | Abridge clinician | retrieval_adaptation | new_family | P2 | `correct-family-history-relationships-without-guess` |
| 243 | Sleep measurement retrieval | Abridge clinician | retrieval_adaptation | partial | P1 | `add-stated-sleep-study-date-ahi-and-oxygen-nadir-t` |
| 244 | Recorded discharge instructions | Abridge clinician | retrieval_adaptation | partial | P2 | `add-discussed-return-precautions-and-follow-up-to` |
| 245 | Pulmonary interval review | Abridge clinician | retrieval_adaptation | new_family | P2 | `write-two-paragraph-pulmonary-sleep-history-with-p` |
| 246 | Digital behavior reporting | Clinician submitted | needs_new_data | new_family | P3 | `document-screen-social-media-and-ai-use-in-hpi` |
| 247 | Therapy heading preference | Abridge clinician | out_of_scope | outside_benchmark | P3 | `format-hpi-by-subjective-history-falls-and-home-pr` |
| 248 | Attention care interval evidence | Abridge clinician | retrieval_adaptation | new_family | P2 | `organize-adhd-hpi-by-treatment-school-performance` |
| 249 | Pregnancy summary facts | Abridge clinician | retrieval_adaptation | new_family | P2 | `add-obstetric-a-and-p-summary-with-gravidity-parit` |
| 250 | Unbound triage template | Abridge clinician | out_of_scope | outside_benchmark | P3 | `write-specified-fast-triage-section-with-minimum-r` |
| 251 | Behavioral formulation layout | Abridge clinician | out_of_scope | outside_benchmark | P3 | `format-behavioral-health-a-and-p-as-a-case-formula` |
| 252 | Exam carryover reconciliation | Abridge clinician | needs_new_data | new_family | P3 | `carry-forward-last-visit-s-pe-with-only-transcript` |
| 253 | Explicit care wishes | Abridge clinician | retrieval_adaptation | new_family | P2 | `add-a-final-goals-of-care-section-only-when-explic` |
| 254 | Arbitrary speech automation | Abridge clinician | out_of_scope | outside_benchmark | P3 | `apply-a-specified-prompt-when-its-trigger-phrase-a` |
| 255 | Consent discussion evidence | Abridge clinician | retrieval_adaptation | new_family | P2 | `review-chart-for-consent-language-and-risk-documen` |
| 256 | Operative note assembly | Abridge clinician | needs_new_data | new_family | P3 | `format-note-as-an-operative-report` |
| 257 | Preference text consolidation | Abridge clinician | out_of_scope | outside_benchmark | P3 | `consolidate-existing-preferences-without-losing-in` |
| 258 | Style instruction extraction | Abridge clinician | out_of_scope | outside_benchmark | P3 | `develop-prompts-or-preferences-to-match-a-sample-d` |
| 259 | Generic section inclusion | Abridge clinician | out_of_scope | outside_benchmark | P3 | `include-specified-data-in-the-requested-section-wh` |
| 260 | Case management prompting | Abridge clinician | out_of_scope | outside_benchmark | P3 | `draft-a-prompt-focused-on-case-management-prioriti` |
| 261 | Role based prompting | Abridge clinician | out_of_scope | outside_benchmark | P3 | `draft-a-role-specific-prompt-focused-on-stated-pri` |
| 262 | Medication instruction evidence | Abridge clinician | retrieval_adaptation | partial | P1 | `include-medication-doses-whenever-they-are-mention` |
| 263 | Section verbosity preference | Abridge clinician | out_of_scope | outside_benchmark | P3 | `adjust-section-detail-while-preserving-specified-c` |
| 264 | Requested recommendation insertion | Abridge clinician | out_of_scope | outside_benchmark | P3 | `add-a-named-recommendation-to-the-specified-note-s` |
| 265 | Reusable note scaffolding | Abridge clinician | out_of_scope | outside_benchmark | P3 | `create-or-follow-a-supplied-note-template` |
| 266 | Cardiac investigation inventory ★ | Abridge clinician | direct_retrieval | new_family | P2 | `summarize-all-prior-cardiac-workup-and-results` |
| 267 | Patient response drafting | Abridge clinician | out_of_scope | outside_benchmark | P3 | `draft-a-reply-to-a-supplied-patient-message` |
| 268 | External note standard formatting | Abridge clinician | out_of_scope | outside_benchmark | P3 | `format-specified-visit-note-with-placeholders-for` |
| 269 | Admission rationale evidence | Abridge clinician | retrieval_adaptation | new_family | P2 | `draft-a-consultant-message-explaining-condition-sp` |
| 270 | Bounded domain chart review | Abridge clinician | direct_retrieval | partial | P1 | `summarize-specified-clinical-history-and-chart-dat` |
| 271 | Specialty activity review | Abridge clinician | direct_retrieval | partial | P1 | `summarize-interventions-and-assessments-performed` |
| 272 | Report communication preparation | Abridge clinician | retrieval_adaptation | partial | P2 | `summarize-report-results-and-draft-a-patient-respo` |
| 273 | Interval measurement summary ★ | Abridge clinician | direct_retrieval | partial | P1 | `summarize-a-specified-clinical-scope-over-the-requ` |
| 274 | Consultation purpose discovery ★ | Abridge clinician | direct_retrieval | new_family | P1 | `summarize-the-reason-for-this-patient-consultation` |
| 275 | Hearing care interval review | Abridge clinician | direct_retrieval | new_family | P2 | `summarize-audiology-visits-since-the-clinician-las` |
| 276 | Cardiac longitudinal overview | Abridge clinician | direct_retrieval | partial | P1 | `summarize-cardiac-history-testing-procedures-and-m` |
| 277 | Conversation based teaching report | Abridge clinician | out_of_scope | outside_benchmark | P3 | `generate-an-audience-specific-morning-report-from` |
| 278 | Communication behavior evaluation | Abridge clinician | out_of_scope | outside_benchmark | P3 | `create-an-empathy-scorecard-for-patient-communicat` |
| 279 | Learner feedback extraction | Abridge clinician | out_of_scope | outside_benchmark | P3 | `summarize-attending-feedback-from-a-medical-studen` |
| 280 | General precaution explanation | Abridge clinician | out_of_scope | outside_benchmark | P3 | `explain-neutropenic-precautions-in-a-brief-summary` |
| 281 | Case based learning material | Abridge clinician | out_of_scope | outside_benchmark | P3 | `provide-case-based-teaching-points-and-a-board-sty` |
| 282 | Assigned education status ★ | Abridge clinician | retrieval_adaptation | new_family | P2 | `identify-heart-failure-education-required-before-d` |
| 283 | Diabetes documentation completeness | Clinician submitted | retrieval_adaptation | new_family | P1 | `document-diabetes-quality-metrics-in-the-a-and-p` |
| 284 | Nicotine problem organization | Clinician submitted | out_of_scope | outside_benchmark | P3 | `separate-tobacco-dependence-into-its-own-a-and-p-p` |
| 285 | Specialty procedure capture | Clinician submitted | needs_new_data | new_family | P3 | `document-ent-procedures-in-the-results-section` |
| 286 | Discharge barrier coordination | Clinician submitted | retrieval_adaptation | partial | P2 | `format-a-and-p-as-a-case-management-care-plan` |
| 287 | Documented discharge readiness | Clinician submitted | retrieval_adaptation | new_family | P1 | `document-discussed-discharge-milestones-and-contin` |
| 288 | Verbatim operative transcription | Clinician submitted | needs_new_data | new_family | P3 | `format-transcript-based-operative-documentation-wi` |
| 289 | Social barrier impact evidence | Clinician submitted | retrieval_adaptation | partial | P1 | `document-social-determinants-that-materially-affec` |
| 290 | Followup dependency retrieval | Clinician submitted | retrieval_adaptation | partial | P1 | `consolidate-follow-up-scheduling-details-in-a-and` |
| 291 | Team conference attribution | Clinician submitted | needs_new_data | new_family | P3 | `organize-rehabilitation-team-conference-findings-a` |
| 292 | Therapy formulation organization | Clinician submitted | out_of_scope | outside_benchmark | P3 | `format-a-and-p-as-a-case-formulation-with-interven` |
| 293 | Acute decision evidence audit | Clinician submitted | retrieval_adaptation | new_family | P2 | `organize-ed-assessment-diagnostic-review-and-dispo` |
| 294 | Spoken time alignment | Clinician submitted | needs_new_data | new_family | P3 | `ed-course-section-timestamp-and-mdm-documentation` |
| 295 | Patient action evidence | Clinician submitted | retrieval_adaptation | partial | P1 | `draft-concise-patient-instructions-covering-next-s` |
| 296 | Recorded therapy actions | Clinician submitted | retrieval_adaptation | new_family | P2 | `create-a-concise-patient-friendly-therapeutic-plan` |
| 297 | Encounter action inventory | Clinician submitted | retrieval_adaptation | partial | P1 | `add-patient-next-steps-and-follow-ups-below-the-a` |
| 298 | Critical care reconstruction | Clinician submitted | needs_new_data | new_family | P3 | `organize-icu-interval-history-and-assessment-by-or` |
| 299 | Detailed therapy examination capture | Clinician submitted | needs_new_data | new_family | P3 | `structure-pt-examination-findings-by-clinical-asse` |
| 300 | Shift handover evidence | Clinician submitted | retrieval_adaptation | partial | P2 | `create-a-concise-ed-shift-change-handoff-without-p` |
| 301 | Emergency reasoning reconstruction | Clinician submitted | needs_new_data | new_family | P3 | `structure-ed-medical-decision-making-with-a-timest` |
| 302 | Behavioral session reconstruction | Clinician submitted | needs_new_data | new_family | P3 | `structure-behavioral-health-progress-notes-around` |
| 303 | Clinical contribution attribution | Clinician submitted | retrieval_adaptation | new_family | P2 | `separate-client-reports-clinician-interventions-an` |
| 304 | Risk worksheet input provenance | Clinician submitted | retrieval_adaptation | new_family | P1 | `help-calculate-the-patient-s-prevent-cardiovascula` |
| 305 | Confidential screening evidence | Clinician submitted | retrieval_adaptation | new_family | P2 | `group-adolescent-confidential-screening-into-one-h` |
| 306 | Preventive problem sectioning | Clinician submitted | out_of_scope | outside_benchmark | P3 | `separate-preventive-and-problem-oriented-a-and-p-s` |
| 307 | Pediatric prose preferences | Clinician submitted | out_of_scope | outside_benchmark | P3 | `well-child-visit-assessment-and-plan-formatting-pr` |
| 308 | Narrative assessment compression | Clinician submitted | out_of_scope | outside_benchmark | P3 | `generate-the-a-and-p-as-a-short-narrative-summary` |
| 309 | Visit companion screening evidence | Clinician submitted | retrieval_adaptation | new_family | P2 | `document-accompanying-party-and-prior-screenings-i` |
| 310 | Behavioral examination detail | Clinician submitted | needs_new_data | new_family | P3 | `enhance-the-physical-exam-for-developmental-and-be` |
| 311 | Developmental strategy capture | Clinician submitted | needs_new_data | new_family | P3 | `enhance-the-plan-for-developmental-and-behavioral` |
