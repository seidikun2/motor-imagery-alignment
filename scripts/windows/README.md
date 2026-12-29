# Motor imagery windows and calibration

This exploratory experiment compares EEG window timing, calibration budgets and classifiers on the same late trials of each block. It measures offline balanced accuracy (BACC), the mean of the two class recalls. The synthetic checks below exercise the software. Results on human recordings require a separate local run.

## Run

Run from the repository root with [uv](https://docs.astral.sh/uv/) and the project's [lockfile](../../uv.lock). The default command checks all six tasks.

```bash
uv run --locked python scripts/windows
```

Use `--help` for path options or select tasks by name. For example, to run only the two MI-12 tasks with the default sibling checkout, use

```bash
uv run --locked python scripts/windows --datasets mi12_Trn1 mi12_BarTrn1
```

The program reads local recordings and caches. Each run refits the conventional classifiers from EEG segments. It neither downloads nor uploads EEG. Use `--results DIR` to change the default `results/` directory, including the location used to look up the optional MI-12 muscle-use review. Use `--output FILE.xlsx` to change only the output path. By default the program creates `results/windows-YYYYMMDD-HHMMSS.xlsx` and refuses to overwrite an existing workbook. Keep the workbook private because small groups and sensitivity analyses can reveal individual outcomes.

Read **Audit** first. Missing cohorts do not prevent analysis of available cohorts. If neither a decoding block nor a fixation comparison qualifies, the program writes the audit workbook and exits with an error. Zero tested blocks means there is no decoding estimate for that task.

## Verify the implementation

Run the synthetic suite from the repository root. It uses temporary files and generated signals, with no recordings or model checkpoints required.

```bash
uv run --locked python -m unittest discover -s scripts/windows -v
```

Revision `1e05e2a` archived the six Python files from the original `MI-windows.zip` (SHA-256 `13f6b794c982be3efc70e7c68bf33a27b68b95a274131c8b837ada2cc7bcf45d`). This README adapts the archive's protocol for use in the repository. The original package passed synthetic tests against project revision `bf7aede`. The current reader also counts blocks with no unrepaired trials as `no_unrepaired_trials_blocks`. Earlier exports cannot identify this reason from the unaccounted total alone.

- [window_data.py](window_data.py) reads the original trial order and screens the available signal sources. [test_window_data.py](test_window_data.py) checks the splits, event timing, overlap and exclusions.
- [windows.py](windows.py) uses the [shared comparison plan](../../src/mi_alignment/comparison/window_plan.py) for preprocessing, scoring and workbook output. It imports [feature extraction](../../src/mi_alignment/comparison/features.py) and [participant-level inference](../../src/mi_alignment/replay_stats.py) from this project.
- [test_windows.py](test_windows.py) checks calibration, isolation of test labels, transfer, inference and workbook output. [synthetic_round4.py](synthetic_round4.py) creates artificial Round 4 files for these tests.

## Data

| Task for `--datasets` | Class 0 | Class 1 | Origin of the 1.5 s segment |
|---|---|---|---|
| `mi12_Trn1` and `mi12_BarTrn1`, separately | Left leg | Right leg | Event 781 |
| `stieger_LR` and `bnci2a`, separately | Left hand | Right hand | 0.5 s after cue |
| `stieger_UD` | Instructed rest | Both hands | 0.5 s after cue |
| `stieger_2D` | Instructed rest | Left or right hand | 0.5 s after cue |

The 2D contrast excludes bilateral imagery. It pools observed unilateral trials. Its positive class can have unequal numbers of left and right trials. A consistent vertical target or visual cue could explain some separation. Never combine hand trials from one block with rest from another to estimate a switch.

Stieger uses available S1–11 and a chronological split after the first three runs of each task. Supply the directory of original MAT files with `--native` if needed. The reader checks the trial clock and result marker. It ignores performance and full-trial artifact ratings. BNCI 2a uses both dates when available. Specify the replication data root with `--root`. The split uses original trial positions before removing feet and tongue. The seven public channels are FC1, FC2, C3, Cz, C4, CP1 and CP2. This common-channel experiment has a different training budget and preprocessing from the 22-channel reference in the review.

MI-12 reads the sibling `motor-imagery-foundation-models` checkout or the checkout supplied with `--foundation PATH`. It needs the selected run and trial cache under `results/MI-12-round4/`. The common roster originally covered the first 80% of paired dates. The project selects the compatible run with the most available examples. It preserves the original half-block split and excludes repaired trials. It verifies the recording, cue order and samples across the four exports. For all sources, class and trial order come from the original ledger. Missing or excluded trials do not shift the split.

- **native** uses the original recording when the verified index (`results/wap-index/candidates.csv` in the companion checkout) and reader are available. It checks marker order, sampling rate, header conversion for GDF and interval boundaries. A failed verification excludes that block. It uses the 14 requested channels with a common average reference. This path does not reproduce all original WAP preprocessing, including full-session notch and interpolation. A header check cannot establish physical gain, montage correctness or absence of artifacts.
- **cache** uses three previously filtered, average-referenced one-second windows at 200 Hz only when all overlapping samples agree exactly. That condition permits a continuous 1.5 s segment.
- **views** keeps the three one-second epochs independent when overlaps differ and the original is inaccessible. It omits 0.5, 0.75 and 1.5 s fits. No missing signal is interpolated. The previously processed epochs may already contain information from outside their nominal boundaries.

The workbook reports these sources separately. The program screens for duplicate blocks and exact duplicate trial segments. The artifact screen uses log10 peak-to-peak amplitudes in the three one-second windows. Train the per-channel thresholds on the early half only, with five scaled median absolute deviations and a 0.1 floor. Nonfinite, flat and outlying trials are removed from every comparison in the block. The common mask sees the full available segment. All decisions are retrospective. End times refer to the EEG used to compute features. Live latency remains unmeasured.

## Comparisons

The main reference, middle, fits the first equally numerous usable examples of each class in the early half, up to the number available in the smaller class. Require at least three examples per class for calibration and two per class in the later test. The tests remain fixed across methods in each block. A crop never crosses a trial boundary. Features use a fourth-order Butterworth bandpass applied forward and backward separately inside each window. Default features are trace-normalized OAS covariance in 8–30 Hz mapped to tangent space at identity. Default classifier is L2 logistic regression with C = 1 and training-only z scores.

| Group | Planned comparisons and reason |
|---|---|
| Timing | Early 0–1, middle 0.25–1.25, late 0.5–1.5, half 1–1.5, short 0.75–1.5 and full 0–1.5 s. Compare full with late to hold the endpoint fixed. Compare full with early to hold the onset fixed. |
| Feeding | crop_train fits the three one-second views with weight 1/3 and tests the middle. crop_test trains on the middle and averages three test scores. crop_both combines them. concatenate fits one vector per trial with all three views in time order. Test each against a reference with a matched deadline. No view is a new independent observation. |
| Calibration | Fit 3, 4 and 6 per class when available. Compare `eight` and `twelve` separately with `six`. Compare the balanced maximum (`middle`) with `six` or `eight` only when it exceeds the corresponding budget. Class balancing can require extra attempts. |
| Representation | Compare diagonal-only log variances, mu and beta log power, beta covariance and a two-band tangent bank (8–13 and 13–30 Hz). Test RBF SVM with C = 1 and gamma = scale and shrinkage LDA on the same broad covariance features. High-band power at 35–45 Hz is an artifact sensitivity check. Its success or failure alone cannot identify EMG. |
| Transfer | Fit previous on the last eligible early-half examples. For centered, shift target features by the difference in means using only current early data. Pooled combines previous and current calibration with equal trial weights. The combined budget is larger. All use middle. |
| Personal selection | Before each new eligible visit, select the candidate with highest mean BACC over prior visits of the same person, task, source and rate. Resolve ties by fixed order among middle, late, crop_both, power, bank, rbf and lda. Fit the selected method on current early examples. Compare with middle and late. There is no selection result for a first visit. |

## Interpretation

**Audit** lists availability and failures. **Overview** shows seven designated comparisons, including weak results and unavailable contrasts. **Comparisons** contains every planned difference. The estimate is the first method minus the reference in percentage points. Count each person once after averaging their matched blocks. **Performance** reports the two recalls and constant predictions. Identical tests are required for an effect. Performance rows alone can have different eligibility. The `no_reported_muscle_use` subset requires `mi12-relative.zip` and its verified local roster in `mi12-relative.parts/` under the selected results directory. Absence of a report is insufficient to rule out EMG.

Physiology summarizes early features. Mu and beta are log power differences by class. For left versus right they use a class-signed hemispheric difference at C3 and C4 or FC1/2, C1/2 and CP1/2 for legs. In the rest tasks they use imagery minus rest at C3, Cz and C4. These metrics have no pre-cue reference. Beta geometry includes centroid distance, within-class dispersion, and the cosine and inner product of independently estimated differences from the earliest and latest equal-sized parts of calibration.

**Associations** reports Spearman correlations across people using each person's first eligible block. It relates early markers to BACC or the gain from `crop_both` over `late` in the test half of that same block. **Longitudinal** estimates separate within-person partial rank correlations with those outcomes, accounting for visit and calibration count. Require eight usable visits and nonconstant residuals. Average correlations equally over people. Associations can reflect shared signal quality. These exploratory analyses cannot establish a learning mechanism.

Fixation vs imagery appears only when original MI-12 recordings include verified attention marker 786 and task marker 781. The comparison uses fixation −1.1 to −0.1 s relative to the cue and imagery +0.25 to +1.25 s relative to 781. Both periods stay together on either side of the chronological split. Require six early and four late intact pairs. Report BACC against 50% and central mu and beta power changes in dB at FCz, Cz and CPz on test pairs. The classifier distinguishes trial phases. A real switch requires continuous no-command observations with equivalent stimulation and false activations per minute.

All tests are exploratory. Use two-sided participant sign flips, exact when feasible or 49,999 draws, and 10,000 percentile bootstrap draws. Rank tests permute participant ranks. Seed 731125. Holm controls the comparisons in each defined family, dataset, sample and source. Missing comparisons retain their slots. No inference below three participants. Confidence intervals are pointwise. Check each estimate, interval, corrected p, coverage, both recalls and counts gaining or losing at least ten points. The existing dates informed the design, so confirmation requires new observations.


## Reporting limits

The timing comparisons use the largest balanced set in each block. The six, eight and twelve training trials are compared only for the middle window. This design does not estimate a duration by calibration interaction. Thresholds for quality screening use the early half. The shared eligibility mask also checks later samples within each test trial, even for an early prediction. Calibration trial counts exclude discarded attempts. Live timing and total training effort require separate measurements.

For the private six-task review, follow the [window audit](../audit/README.md#window-workbook). Keep the original workbook and the code revision used to generate it. This export cannot recover trial identities, subject-level differences or the version of the recording roster.
