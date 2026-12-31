---
name: mi-review
description: Reconstruct or independently review motor-imagery EEG evidence, update the nine study questions, and prepare an auditable iteration.
---

# Review a motor imagery study

Run commands from the repository root. Read `scripts/audit/README.md` and `scripts/audit/studies.csv` first. Use one version of the private evidence at a time. Keep a copy of the original bundle.

## Plan before analysis

1. For each of the nine questions, link the strongest existing result to its inputs. Record the competing explanation, the practical decision, and what would justify stopping, continuing or declaring the evidence inconclusive. Keep a separate list of exploratory ideas.
2. Before reading other reviews, each requested independent reviewer identifies missing controls, calculations possible from the current files, and checks requiring trial records, original signals or new data. The editor reconciles overlapping proposals, specifies the comparison family and freezes the plan before execution.
3. Run independent work together. While models run, audit coverage, reproduce prior effects, assess individual trajectories in disjoint periods and design the competing tests. A classifier comparison and a test of physiological specificity can share test trials while answering distinct questions.
4. Record the result, uncertainty, source, limitations and decision for each question. Distinguish prediction of initial level from prediction of later change. Keep unclear profiles unclassified. Report new exploratory tests separately and carry forward only comparisons capable of changing a decision.

## MI-12 session replay

Apply [stage 32](../../../scripts/trajectory/Methods.md) and its [audit checklist](../../../scripts/audit/README.md#mi-12-session-audit). Reconstruct the calibration choice from raw counts and acquisition order before checking exclusions. Challenge the claim with a later incomplete attempt, a failed last complete recording and mismatched WAP positions. Verify how many participants and dates survive each screen. Audit full Trn calibration and retrospective within-block estimates separately. Distinguish initial level from subsequent change, and paired fixation from unprompted rest.

## Reporting new calibration evidence

Apply [the writing guide](../../../SCIENTIFIC_WRITING_STYLE.md) to summaries, figures and captions. For stage 31, use [the calibration protocol](../../../scripts/validation/Calibration.md) and its own analysis ID. Check the first-trial and later-trial denominators separately. Verify acquisition costs, matched trials, calibration label access and failures from the private ledger. Trace effects through the questions, performance, budgets, physiology and effects tables. Never substitute this archive for validation-v1.

## Consolidated packet

For an existing consolidated study, use `uv run --locked python scripts/audit --review results/review --check`. Check that the printed review ID matches the assigned version. The role-specific instructions are in [AGENTS.md](../../../AGENTS.md). Work from **results/review/measurements.json** in a fresh context. Read the two analysis IDs and distinguish the history, validation and waveform sections. Historical results use `history.tables[name].rows`. Validation results use `validation[name]`. The diagnostic uses `waveforms.conditions[task]`. Keep trial counts and unique participants separate.

Before opening the narrative, derive estimates from the measurements and compare them to the saved effects. Do not treat the suggested focus as the only comparison. Inspect the original waveform diagnostic and follow-up on the same trials. Retain historical data for auditing and identify superseded analyses. Test the strongest competing explanation. Report conclusions with their source selectors, participant count, unit, interval and multiplicity family. Independently recompute at least one key result and name any calculation that cannot be checked.

## Earlier snapshots and new analyses

1. Identify the analysis SHA-256, task, source and target session, feature space, calibration budget and comparison. Determine whether the requested measurement already exists. Distinguish recalculating exports, rendering a report and fitting EEG models.
2. For an existing bundle run `uv run --locked python scripts/audit --snapshot FILE --check`. To prepare independent review, use `--blind results/review.json` in place of `--check`. Give the reviewer only this JSON, the prompt below and relevant protocol or extraction code. Keep the prior narrative, answers and correspondence outside the initial review.
3. Before new computation record which question it answers, the comparator, participant unit, endpoint, expected direction, uncertainty method, multiplicity family and practical relevance. Record data reuse and any exploratory change. Check for leakage, missing visits, order, non-cortical signals and incompatible calibration costs.
4. Recover the old result before extending a method. Change the measured data or protocol in its owner module. Add its source and eligibility to the register and tests. Update the matching row selectors and limits in `questions.py`. Version changes to interpretation rules explicitly. Never insert observations in the renderer. Keep the original bundle and compare like-for-like estimates.
5. After independent reconstruction, compare each estimate, unit, sample and direction with **Evidence links**. Resolve numerical mismatches at the source. Retain legitimate disagreements about interpretation. Report which questions remain open and which measurement could change the decision. Distinguish prespecified from retrospective analyses.
6. Run the audit and window test suites. Check the English and Portuguese PDFs, including chart scales, individual trajectories, printed sample sizes and areas of missing data. Record the analysis ID in any new document. Keep private figures and JSON local.

## Reusable prompt for a reviewer

> Review the attached private measurement file for the stated analysis ID. Work independently of previous reports. Read the questions in order. For each, identify the population, task, independent unit, reference, test period and matched observations. Reconstruct the primary estimate from the most detailed available table, then compare it with the recorded estimate. Report n, effect size, units, uncertainty, adjusted significance, practical relevance, confounds and a defensible conclusion. Name the source table, fields and filters. Distinguish observation from prediction, calibration from test, and cross-person association from within-person change. Treat a missing test as unavailable. Never infer intrinsic dimension from PCA alone, voluntary control from instructed rest, or expertise from BACC alone. Explain what would overturn each conclusion. Return the numerical record before any narrative. Do not access earlier summaries or transmit participant-level material.

## Review boundaries

The outcome codes use the original adjusted p values. A code indicates statistical direction only. A small effect can be precise. The proposed 10 pp margin is descriptive for accuracy changes. It is not a threshold for correlations, electrophysiology or clinical effectiveness. Inspect both tails and sample availability. Do not count multiple analyses of the same recordings as replications.
