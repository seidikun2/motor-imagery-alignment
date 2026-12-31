# Motor imagery study record

This is the entry point for an independent review. The study asks whether a reproducible EEG difference between imagined movements relates to physiology, predicts performance and supports better control. The public code records the protocols, questions and checks. See also the [research workflow](../../AGENTS.md) and [independent-review prompt](../../.agents/skills/mi-review/SKILL.md). Keep the evidence files and all MI-12 results private.

## MI-12 session audit

[Stage 32](../trajectory/Methods.md) is the current operating protocol. Keep the earlier study and its participant roster intact. A historical comparison with eight labeled trials from the new block cannot represent calibration on the same day's Trn alone.

1. Check **questions**, the analysis ID and **coverage**. Interpret session results under **mi12_session**. Other datasets and historical MI-12 tasks have their own samples. Record missing cohorts, missing scores and optional model failures.
2. In **mi12_qc**, group by series and visit. Check original 20 + 20 cue counts, run, selected_run, recording status and the outcome of each comparison. The private ledger includes within-day offsets, accepted trial positions and predictions. Check losses before reading BACC. Inspect the final third in **qc_over_time**, including people with no eligible tests.
3. Recompute the two leg-specific correct classification rates from the private scores, splitting at zero. Average them within BarTrn, then average blocks per date, dates per participant and participant means. For each comparison restrict to blocks contributing both measurements before averaging. Verify phase, command and all-cue denominators separately. The command automatically checks the new archive, private ledger hash, calibration selection, main BACC and test count.
4. Read **same_day**, **profiles** and **profile_effects** separately. Forecasts use earlier labeled days. Report the number of people and dates supporting each profile, change, forecast and quality restriction. Keep diagnosis of sequence predictability in **controls**. Log any additional question as exploratory before reopening the study.

Run the synthetic suite from the repository root with `PYTHONPATH=scripts/validation uv run --locked python -m unittest discover -s scripts/trajectory`. It needs no private recording. Repeating `python3 scripts/study.py --trajectory` with the original inputs creates a new archive and reuses matching caches. Compare analysis IDs and numerical results. Runtime counters, timestamps and archive bytes can differ.

## Calibration across sessions

Stage 31 runs separately with `python3 scripts/study.py --calibration`. Its [protocol](../validation/Calibration.md) defines the trial costs, primary comparison and sensitivity tests. The new archive includes the nine questions with the applicable selectors and limitations. The historical consolidation below remains pinned to the original versions. Do not pass calibration output as validation-v1.

## Consolidated review

The private review combines MI9-2, validation-v1 and the waveform follow-up. It makes no new EEG predictions. These sources reuse recordings. Keep hand and leg tasks separate. **Validation-v2** is a prospective code revision. Never relabel old results as v2.

Place the private folder at **results/review/**. Its inputs are **history.zip** (MI9-2 with windows), **validation.zip** (the original validation-v1 export) and **followup.zip** (waveform check, original aggregate copies, diagnostic source and checksums). Store a second copy in protected storage. No downloaded code inside an archive is run.

```bash
uv run --locked python scripts/audit --review results/review --check
```

Omit `--check` to build **Review.xlsx** and **measurements.json** from the three archives in a fresh folder. A changed packet requires a separate directory. The review ID is the SHA-256 of the exact measurement packet. Retain the two component IDs and the three archive hashes as well. Hashes identify the files. They cannot establish a recording's biological origin.

| Need | Start here |
| --- | --- |
| First reading | The private summary for this review ID. Then open **Review.xlsx → Questions**. |
| Verify an estimate | **Evidence links**. Filter question by *contains* because a contrast can address several questions. Select **source** to jump to the stored row. The sheet and row preserve source order. |
| Check denominators | **V coverage**, **V status**, **V performance**. Use the matched means in **V effects**. Number of people, visits, pairs, trials and model seeds are different counts. |
| Check signals | **Waveforms**. The v1 comparisons with zero padding and the `concordant` sensitivity rows remain marked `superseded` for provenance. Exclude them from inference. Reprocessing this comparison does not refit classifiers. |
| Independent review | Give each reviewer the same **measurements.json**, protocols, frozen code and [prompt](../../.agents/skills/mi-review/SKILL.md). Withhold reports and other reviews. |
| Full detail | **Index** opens each original table. **Inputs** identifies source files. The original PDFs, editable graphics and methods remain in their respective archives. |

**Review boundaries.** The command checks archive membership, hashes, workbook values, measurement identities, trial counts, original waveform quartiles and central power means and the Holm calculations from exported probabilities. It also checks the source sheet, index and row links in the combined workbook. Review markers apply within their original families. Pointwise intervals need not agree with corrected tests. A null result in a small cohort leaves a range of possible effects. Report that range, the comparator, acquisition cost and both tails of individual change. Avoid retrospective power calculated from the observed effect. Design prospective sensitivity analyses around independent participants, an explicit minimum worthwhile effect and realistic variability.

**Reconstruction levels.** The history can be recalculated from the archived exports, including local calibration scores. Use the command below with the protected originals. This fits historical score-level forecasts. Validation-v1 individual prediction and recording checks require the separate local ledger and original drive. Aggregate arithmetic alone cannot verify the split or reproduce those intervals.

```bash
uv run --locked python scripts/audit --inputs results/source-exports --snapshot results/review/history.zip --windows results/source-exports/windows.xlsx --no-pdf
```

The [study register](studies.csv) lists successive analyses. Source availability is recorded by digest in **Inputs**. For new work, keep the frozen packet, add a versioned protocol and record deviations before reviewing outcomes. Use the [literature prompt](../../docs/literature.md) to investigate decisions that the data leave open.

## Inspect a released analysis

1. Read [studies.csv](studies.csv) for the chronological record. Git references locate the corresponding method. Only hashes present in the evidence files establish which export was used. Inventory entries document earlier work without adding its sample size again.
2. From the repository root with [uv](https://docs.astral.sh/uv/), use the private bundle. Its original name and storage location can change.

```bash
uv run --locked python scripts/audit --snapshot "$HOME/Downloads/MI-evidence.zip"
```

The command verifies the ZIP entries against the internal SHA-256 manifest and renders the saved tables. Output goes to a new UTC-stamped folder under **results/evidence/**. Use **--output DIR** to change the parent folder. Keep the original bundle with its checksum in trusted storage. A checksum detects changes relative to a known copy. It does not authenticate who created it.

3. Read **Study-PT.pdf** or **Study-EN.pdf**. Each footer names the worksheets for that page. The **figures/** directory holds editable SVG pages with live text. **Evidence.xlsx → Index** links to each table, source and interpretation. **Inputs** records expected, observed and missing files. **Previous reports** records the comparisons actually performed, when available.
4. For automated review, read **evidence.json**. Each entry in **tables** gives an evidence level, source, definition and records. JSON null denotes missing data. **run** describes the calculation. **manifest.json** describes the renderer, versions and hashes of the generated files. Rendering preserves the original run record. Different PDF timestamps or font versions can change file bytes.
5. Keep the package private even after removing codes. Small strata, ranks and sensitivity analyses can disclose individual outcomes. Do not commit the bundle, source exports, WAP code, raw EEG, identifiers or caches. The project ignores **results/**. Use a protected backup for recovery across machines.

## Nine-question evidence

Version 2 keeps the original 41 evidence tables and adds seven. The default PDF has 11 pages. A protocol overview precedes Q1–Q9. Q4 includes a separate page for individual leg trajectories. The optional local spectrum adds a page under Q1. Version 1 remains readable and renders its original design. Rebuilding from the original exports is necessary to recover observations missing from a version 1 snapshot.

| Worksheet | Purpose |
| --- | --- |
| Questions | Fixed question, one focus comparison, observed direction, interpretation limit and next test |
| Evidence links | Full set of named comparisons with source hyperlinks, exact filters, unit, effect, interval when available and original adjusted p |
| Visits detail | Session or block BACC, cursor and μ/β power by private series. Rows that lack a usable baseline have missing power |
| Transfer visits | Accuracy of fixed, centered and rotated personal models by later hand session |
| EEG time course | Participant means by electrode, hand, block and overlapping time window. These are derived powers, not raw EEG |
| Intervals | Windows in seconds, relative to the cue or marker 781 as indicated |
| PCA variance | Cumulative feature variance with the fit scope, session, band and denominator attached |

**Trace a claim.** Start with a question in Questions. Filter Evidence links on that question. Follow the source link to the exact worksheet row. In JSON select the named table and match every value in the filters object. The effect field is explicit. Excel row 2 is JSON row 0. Indices locate a specific export version. New versions may reorder rows. Always compare filters as well. Individual series codes are local to the table and dataset. Only the two MI-12 tasks in Visits detail use a shared code. Never link anonymous ranks across panels.

**Interpretation.** MI9-1 is a retrospective review plan. Positive and negative mean the reported Holm p is below 0.05 and the estimated sign has that direction. Uncertain includes null or imprecise results. Descriptive means a test or estimate is unavailable. The focus is a reproducible starting point, not a verdict on the entire question. These codes carry no clinical meaning. Intervals are pointwise. The direction of the contrast, exposure to training labels, uncertainty and possible confounds still require independent assessment.

**Same version.** The analysis ID covers the versioned review rules, calculation input hashes and all numerical and decision rows. English and Portuguese reports share this ID. Figure styling and PDF timestamps do not affect it. A recalculation can match within numerical tolerance without byte identity. Compare the exact ID before calling two artifacts the same version. The archive records software, renderer and file hashes separately.

```bash
uv run --locked python scripts/audit --snapshot "$HOME/Downloads/MI-evidence.zip" --check
uv run --locked python scripts/audit --snapshot "$HOME/Downloads/MI-evidence.zip" --blind results/review.json
```

Both commands check the manifest and version 2 evidence, regenerate the decision rows, and compare the workbook values with JSON via openpyxl. The second writes a new private reviewer file with measured data, source metadata, question wording and comparison filters. It omits the answers, directional labels and report narrative. For an evidence-only build, use **--no-pdf**. A reviewer should derive answers before opening the report and retain any disagreement about interpretation. Matching prose is unnecessary.

### Window workbook

Add the [window experiment](../windows/README.md) to a version 2 package without a previous window export. Replace the sample path with the private XLSX. The source package remains intact.

```bash
uv run --locked python scripts/audit --snapshot "$HOME/Downloads/MI9-evidence.zip" --windows results/windows-YYYYMMDD-HHMMSS.xlsx
```

The **MI9-2** review requires the complete six-task export, native MI-12 windows, the recorded muscle-use sensitivity subset and the fixation comparison. Retain partial runs separately. Use the same **--windows** file for a reconstruction with **--inputs**. Rendering or checking the new package needs only its ZIP. No trial data are fitted here.

- Read **Windows-PT.pdf** or **Windows-EN.pdf** for the four new pages, also included at the end of each study report. The original nine focus comparisons remain unchanged. Filter **Evidence links** on sources starting with **W** to locate all window tests. Unavailable tests have no estimate. Block counts appear in the visits column when reported.
- **Q3** covers central task power relative to fixation. **Q4** distinguishes between-person correlations from changes within a person. **Q5** covers transfer from the previous eligible block. **Q8** covers timing, calibration, controls and phase discrimination. **Q9** covers training views, features, classifiers and selection. There is no new estimate of intrinsic dimension, independent leg replication, transfer across people or selection of skilled donors.
- **W Comparisons** gives within-person differences. Match counts and both methods before interpreting a change. **W Performance** gives model-specific means. **W Associations** and **W Longitudinal** use two outcomes. The field `bacc` denotes middle-window accuracy. The field `increment` denotes the difference between training and testing on three views and using only the late view. **W Fixation vs imagery** compares two phases on eligible pairs. That test cannot establish voluntary activation.
- Checks cover schema, planned contrasts, row uniqueness, counts, BACC identities, equal-coverage means, phase contrasts and the original family-wise Holm adjustments. **p_workbook** is a separate, retrospective sensitivity calculation. It applies Holm once to all planned slots in the four test tables, preserving unavailable tests and excluding repeated overview rows. The direction field and figures use the original **p_holm**. No adjustment covers the history of the entire project.
- **W Audit** reports original counts. For native MI-12, subtract blocks with a native source, invalid records, explicit native read errors and blocks without unrepaired trials from the roster. A residual indicates an unspecified reason. Duplicates are removed later. Never impute an exclusion reason from this residual.
- **Inputs** records the source digest as `windows.xlsx` irrespective of file name. **parent_analysis_id** identifies the preceding snapshot. **windows_audit** describes the import code. **run** retains the original study build. A workbook digest cannot identify the code, source files or roster of the EEG run. The workbook omits individual differences and predictions. Original intervals, raw p values, matching and signal quality require those private sources.

### Chart definitions

- **PCA.** For each hand visit in extensive, divide cumulative eigenvalues by total training variance in numerical component order. Check the participation ratio. Average across visits within a person before averaging across people. The shaded region is the interquartile range of personal curves. The crossing of the group curve differs from the median individual number of components. Source-session PCA and standardized full-montage tangents have different scaling, sessions and dimension. The latter has only recorded checkpoints. The three axes possible for four class means are a separate cross-validation analysis.
- **Hand transfer.** Templates uses all available target sessions in Q2. Historical centering in Q5 restricts Stieger to S7, S9 and S11. Paired changes use equal participant weights. The external model in Q6 changes both the estimator and the training population. The 75/25 mixture instead uses normalized logistic coefficients. Combining people changes training volume.
- **Power.** Stieger time courses use direct C3 and C4 measurements, the first half of each session, a one-second Hann window and 200 ms stride. Average both hands equally within each person. Pointwise percentile intervals use 10,000 participant resamples with seed 412. The Q3 table uses beta after subtracting four neighboring electrodes at +2 to +3 s, with S5 as the Stieger reference and S1 elsewhere. Q4 correlations use the mean of both halves of S1, while Visits detail gives the first-half hand responses. The source for the Q4 correlations is extensive / Visits in forecast.py.
- **Leg trajectories.** The earlier within-block evaluation screened whole recordings and trained on three examples per leg. The chart orders eligible blocks separately per task and person. The x axis is ordered visits, not elapsed time. It includes all scores without smoothing. Missing power remains missing. Power reflects late trials, except the explicitly marked early fields. The separate learning sample and forecasts use different inclusion rules.

### Optional common PCA from local training data

The historical exports do not contain full MI-12 eigenvalue spectra. To calculate a separate diagnostic use a machine with the local comparison data and its companion checkout. Match paths to **--study**. Keep the received archive unchanged.

```bash
uv run --locked python scripts/audit/variance.py --results results && uv run --locked python scripts/audit --snapshot "$HOME/Downloads/MI-evidence.zip" --spectrum results/variance.csv
```

The diagnostic applies early-only quality screening to available segments and requires three retained examples per class. It estimates the centered spectrum of trace-normalized 8–30 Hz OAS covariance at the identity. Block eligibility also depends on the upstream readers and data availability. No classifier or final-half sample is fitted. Different channel counts and small early sample sizes can produce different ranks even for the same underlying signal. A block with m observations has at most m − 1 nonzero centered components. The new file has its own SHA-256 and the resulting package receives a new analysis ID. Use **--spectrum** with the same CSV when independently recalculating the augmented package. Only included datasets appear. Never fill gaps with synthetic values.

## Recalculate and compare

Point **--inputs** at a private folder containing the files below, including nested directories. Use the original names. The calibration score ledger must remain local to the authorized reviewer. The analysis reads these exports without loading raw recordings.

| Exports | Analysis |
| --- | --- |
| report.zip, overnight.zip, study-audit.zip | Cross-session decoding, instructed rest, cue controls and window timing |
| practice-robustness.zip, templates-farabbi.zip | Personal, donor, centering and rotation comparisons |
| extensive.zip, quality.zip | Physiology, stability, profiles and representation geometry |
| mi12-relative.zip, mi12-within.zip | Transfer and chronological decoding of leg imagery |
| mi12-calibration.xlsx, mi12-calibration.private.zip | Reconstruct performance from model scores and check trial counts |
| study.zip, learning.zip | Decoder comparisons, screening, calibration budgets and longitudinal estimates |

```bash
uv run --locked python scripts/audit --inputs "$HOME/EEG/exports" --snapshot "$HOME/Downloads/MI-evidence.zip"
```

With both options the program selects the required exports by digest, recalculates the tables and compares all rows and columns with absolute tolerance 1e-8 and zero relative tolerance. It stops on missing or changed required inputs. Inventory-only files do not determine numerical equivalence. This mode takes longer than rendering. **--inputs** alone creates a fresh bundle and rejects conflicting copies with different digests. Use this mode only for the historical design. The report text and table definitions are specific to that study.

Add **--legacy DIR** to compare the old **BCI-Review.xlsx** and **BCI-Synthesis.xlsx** in DIR. The numerical sheets overlap. The editorial Decisions sheet is excluded. Absence of **Previous reports** means the comparison was not run. The historical **transfer.zip** can be missing while the temporal estimates remain recoverable from **study-audit.zip**. This leaves a gap in source verification. The old paper command and the newer comparison both used **study.zip**. Keep their output directories separate. The required file here is the chronological comparison containing **coverage**, **accuracy** and **effects**.

### Replaying calibration from the earlier cache

[calibration.py](calibration.py) is the separate historical replay that created the calibration exports. With **results/mi12-relative.zip** and its matching private **mi12-relative.parts** cache, run `uv run --locked python scripts/audit/calibration.py` in a separate checkout or choose a new output via **--output**. Keep both original exports unchanged. Recreating a spreadsheet can change its file digest.

A uses L2 logistic regression (C = 1) on ten examples per leg from the latest eligible earlier training day. B shifts the intercept using the mean of eight unlabelled current trials. C refits only the intercept with the class of each of those eight trials known. D refits all coefficients with the same 28 examples as C. C and D require both legs in the current prefix. Score the remaining trials only. A threshold shift cannot improve within-block ranking. This historical replay uses cached whole-recording screening, so the data selection was retrospective.

## Evidence and methods

| Level in Index | What was checked | Limit |
| --- | --- | --- |
| predictions | Class recalls or scores against decisions on saved trials | No new EEG processing |
| scores | Statistics reconstructed from participant, block or session scores | Uncertainty is conditional on the fitted models |
| export | Tables extracted, matched or reshaped from reports | Original fits and tests were not independently replayed |
| check | A broader multiple-testing correction on recorded p values | Sensitivity analysis only |

The table registry is in [tables.py](tables.py). [decoding.py](decoding.py) checks balanced accuracy, filters, rest, windows and budgets. [stability.py](stability.py) reconstructs time, strategy and physiology results. [reference_audit.py](reference_audit.py) compares initial profiles. [forecast.py](forecast.py) fits the prediction models. [calibration_audit.py](calibration_audit.py) checks the block and participant summaries from private trial scores. They run in temporary storage. [measurements.py](measurements.py) collects private longitudinal and spectral data. [questions.py](questions.py) links evidence and decisions. [report.py](report.py) renders version 2 and [figures.py](figures.py) preserves version 1. [The entry point](__main__.py) records the environment, checks old workbooks and builds the bundle. Use Python without optimization to preserve validation assertions.

**Data and tasks.** The hand cohorts are Stieger, OpenBMI, BCI Competition IV 2a, Zhou and Farabbi. Availability varies by analysis. MI-12 training and bar feedback involve the same leg-imagery participants. Analyze tasks separately. Stieger instructed rest, the period before a cue and ongoing absence of commands are different conditions. Do not equate cursor hits, offline left/right classification and future score prediction. Zuo and IMU-MI_A require eligible recordings before making a separate-leg replication claim.

**Representation.** The difference between class means defines a contrast in EEG feature space. Its cosine across independent samples tests directional consistency. A group reference excludes the person being evaluated. Binary means supply at most one contrast. This does not establish the intrinsic dimensionality of cortical activity. A group mean can gain precision by averaging noise. Check balanced trial counts, reliability and signal quality. An early profile combines performance and lateralized beta activity. Repeatability enters a separate recipient analysis. Neither criterion verifies motor behavior or rules out electromyographic activity.

**Transfer.** Stieger visits through session 5 supported discovery. Later visits were subsequently analyzed. They are no longer an untouched test set. A session-5 model and adapted alternatives were evaluated on later eligible sessions. Assess each method against its own matched reference. Current-session examples, class labels, duration and target centering have different costs. A fixed trained direction, a shifted decision threshold and a rotated representation test distinct hypotheses. Never treat two analyses of the same participants as independent replication.

**Physiology and prediction.** The hand analysis uses the difference in task-related power between sides. For legs the forecast uses central mu and beta suppression and repeatability. The forecasting models use standardized ridge regression with penalty 10. Each hand cohort is predicted from the other available cohorts. For legs each participant's next eligible block is forecast chronologically after eight earlier transitions. Compare mean absolute error against performance history. Correlation across participants does not establish within-person learning.

**Statistical unit.** A paired difference compares methods on the same eligible observations. Average repeated observations within person before comparing people. Balanced accuracy (BACC) is the mean of the two class recalls. A change from 50% to 55% is 5 percentage points (pp). Ten pp is a practical reference for discussion, without a validated clinical threshold. Check the direction of every contrast. For example, the budget table stores previous minus current, while the report describes the benefit of current calibration. Ranks in Individual changes are specific to each measure. They cannot be linked across panels.

**Uncertainty.** In decoding.py, 100,000 participant bootstrap samples give pointwise 95% intervals. Two-sided sign flips assume symmetric differences and enumerate all signs for up to 18 participants. Larger comparisons use 99,999 random draws and a plus-one correction. Holm adjustments apply separately to filter bank, time, rest, geometry and calibration families. The other scripts preserve their own recorded seeds, family definitions and tests. A pointwise interval can exclude zero while the adjusted test is inconclusive. The corrections do not cover the entire history of exploratory choices. Shared donors and repeated model selection limit generalization.

## Reproducing EEG processing

Use a clean checkout, preserve the original caches privately and check **uv.lock**. The study and learning exports can be reviewed against [alignment bf7aede](https://github.com/seidikun2/motor-imagery-alignment/tree/bf7aede) and [companion 42675ee](https://github.com/seidikun2/motor-imagery-foundation-models/tree/42675ee). These are reference revisions for the combined comparison. Earlier exports may require their own revisions. The original GDF files, channel map, physical calibration, feedback timestamps, model weights and private review flags cannot be recovered from this bundle.

- [Task timing](../../docs/stieger.md), [comparison methods](../../src/mi_alignment/comparison/Methods.md), [learning protocol](../../src/mi_alignment/comparison/learning/Methods.md), [MI-12 readers and checks](../../src/mi_alignment/mi12/).
- [Stieger et al.](https://doi.org/10.1038/s41597-021-00883-1), [Zhou protocol](https://doi.org/10.3389/fnhum.2021.701091), [BCI Competition IV 2a](https://www.bbci.de/competition/iv/desc_2a.pdf), [MOABB evaluation](https://moabb.neurotechx.com/docs/paper_results.html). Check task, split, metric and training size before comparing scores with a competition or benchmark.

## Next review

For the [window experiment](../windows/README.md), timing and calibration contrasts are separate. A test of their interaction would be a new analysis. Confirm event timing, physical scale and muscle or eye artifacts before interpreting effects. Read the eligibility audit, match decision times and test trials, and retain all comparisons including null effects. Keep all crops from one trial in the same split. Record the participant count, uncertainty, both class recalls and calibration cost before choosing a protocol. Verify any chosen pipeline on unseen sessions. An asynchronous switch requires comparable visual conditions, continuous idle data, false activations per minute and detection delay.

When new evidence arrives, append a register entry, preserve the old snapshot and extend the registry and tests. Distinguish new questions from prespecified comparisons. For an independent review, trace each claim back to its table, eligibility rules and source digest. Record missing checks before recommending another analysis.

```bash
uv run --locked python -m unittest discover -s scripts/audit -v
uv run --locked python -m unittest discover -s scripts/windows -v
```
