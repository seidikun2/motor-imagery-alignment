# Task timing, practice and donor selection

[Command and files](../README.md) · [Study implementation](../src/mi_alignment/replication/practice.py) · [Tests](../tests/test_practice.py)

This exploratory analysis uses the instructed right or left hand. It distinguishes decoder accuracy, original cursor performance and EEG geometry. Prediction occurs offline in trial order. The original controller supplied feedback. No participant received feedback from these models.

## 1. When can we decode the hand?

Time zero is the hand cue. Compare **+0.75 to +1.75 s** with **+2 to +3 s** on identical attempts. The intervals are left-closed and right-open. At 250 Hz, round starts down to the sample grid.

| Dataset | Early second | Late second | Source |
|---|---|---|---|
| Stieger LR | Target presentation before control | First second of closed-loop cursor control | [Authors’ MATLAB](https://github.com/bfinl/BCI_Data_Paper/blob/933f8562ce37351b7b929ae2f9e9651dc3555631/make_ERD_figures.m#L102-L116) · [MOABB](https://github.com/NeuroTechX/moabb/blob/5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/moabb/datasets/stieger2021.py#L78-L124) |
| OpenBMI | Instructed grasp imagery | Instructed imagery continues | [MOABB](https://github.com/NeuroTechX/moabb/blob/5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/moabb/datasets/Lee2019.py#L287-L296) |
| BCI IV 2a | Arrow disappears at +1.25 s during instructed imagery | Imagery after the arrow, without feedback | [MOABB](https://github.com/NeuroTechX/moabb/blob/5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/moabb/datasets/bnci/bnci_2014.py#L263-L273) |

**Timing evidence.** The [Stieger study](https://doi.org/10.1038/s41597-021-00883-1) uses a variable control period. [MOABB places the event](https://github.com/NeuroTechX/moabb/blob/5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/moabb/datasets/stieger2021.py#L491-L506) at zero-based sample 2000. Its default [0, 3] epoch mixes two periods and its duration check requires at least three seconds of control. The [authors isolate feedback](https://github.com/bfinl/BCI_Data_Paper/blob/933f8562ce37351b7b929ae2f9e9651dc3555631/detect_bci_artifacts.m#L43-L44) from MATLAB sample 4001. These sources identify the task events. They do not establish the participant’s imagery onset or whether the target disappeared at control onset.

**Selection.** The matched sample requires a complete second of control. Check the clock, result index and supplied duration against the [Stieger conventions](stieger.md). Require the first result sample at or after +3 s. A fast outcome can remove both windows. Ignore trial success and full-session artifact flags for selection. Reject nonfinite or flat input channels. Coverage includes retained hands, short attempts and hit rates. Compare all and retained valid outcomes. These estimates apply to continuing attempts. They cannot describe all original trials or separate feedback from visual motion. Check for artifacts before physiological interpretation.

**Features.** Keep FC1, FC2, C3, Cz, C4, CP1 and CP2 in a fixed order. Demean each one-second window, restart a fourth-order 13–30 Hz Butterworth filter, apply an eighth-order 55 Hz low-pass and subsample to 250 Hz. Use OAS covariance and the symmetric matrix logarithm at the identity, with weighted off-diagonals. No filtering crosses a phase boundary. A completed window is needed before scoring.

**First visit.** Fit a class-balanced logistic direction (C = 1) to centered hand trials in the first three of six Stieger horizontal runs or the first half of the labeled external stream. Test the latter half. The split uses original trial positions before exclusion. Fit each phase separately. OpenBMI uses the labeled training phase. The 2a stream retains four targets in calibration. Only hand labels enter supervised fits and balanced accuracy (BACC). Compare late minus early BACC within each person, separately by dataset.

## 2. Which changes track performance?

- Use one-second Hann spectra for mu (8–13 Hz) and beta (13–30 Hz) with upper limits excluded. Compute 10 log₁₀(active power / power from −1.5 to −0.5 s). Average ipsilateral minus contralateral changes equally over hands. A positive change can reflect either contralateral suppression or ipsilateral enhancement. O1/O2 give a posterior comparison when available.
- Use the first three runs for central markers and the final three for the original valid-outcome hit rate, with equal run weights before EEG selection. The original controller used lateralized alpha. Any association may partly reflect this choice. Keep coverage and hits per attempted trial alongside valid hit rate.
- Compute the right-minus-left vector in each half. The cosine measures orientation. Class distance, total within-class variance and displacement of the class midpoint describe different properties. These descriptors use labels after scoring. No model fits a transform to the target hand contrast.
- Preserve individual visits and gaps. Visits records the preceding available source in development. Changes summarizes S1 → S3 separately because [S1 preceded eight weeks of intervention or waiting](https://github.com/NeuroTechX/moabb/blob/5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/moabb/datasets/stieger2021.py#L42-L52). The main S3 → S5 tests relate changes in the two early markers and block cosine during control to the change in late cursor accuracy. A change score has measurement error. A sign reversal alone cannot define a learning profile.
- For identity, form the matrix of late-period hand contrast cosines across two visits in the same complete participants. Compare mean diagonal with mean off-diagonal by permuting participant identities. Use S3 → S5 for Stieger and visits 1 → 2 elsewhere. The descriptive peer column in Visits includes the available peers at the prior visit, which may have different coverage. Sensor-level similarity can reflect anatomy, reference or equipment.

## 3. Does selecting donors help?

Use OpenBMI donors for Stieger and 2a, and Stieger donors for OpenBMI. Every donor contributes one normalized direction from the first session. Compare all donors with the upper quartile of the sum of ranks for personal BACC and signed C3/C4 beta lateralization. Require BACC above 50%, positive lateralization, at least three selected people and a larger full pool. Include ties. This defines a performance-based candidate pool. It does not identify a physiological ideal. Selection also changes pool size.

Keep the personal direction at 75% and the normalized donor direction at 25%. Change only the decision rule. No rotation, scaling or normalization of individual trajectories toward a template is applied. Use the first 16 unlabeled eligible trials to set the score offset. Compare both mixtures and personal-only scores on the same second half in S1. Standalone external models require no target labels and score trials 17 onward. In later visits all frozen-source comparisons use that suffix. Compare only matched trial sets. Weight and rank cutoff are exploratory choices.

## Inference and follow-up

Use one observation per participant and condition. Report pointwise 95% percentile intervals over 10,000 participant draws. Inference conditions on fitted reference pools. Tests are two-sided paired sign flips, Spearman rank permutations or identity permutations, exact up to 49,999 assignments and otherwise 49,999 Monte Carlo draws with a plus-one correction. Holm adjustment applies within each family, keeping unavailable tests in its size. The Tests sheet records families, seeds, sample sizes and unadjusted values. Each first-visit comparison and the identity test form separate families across three datasets. The three marker comparisons form a family per period.

With `--validate-stieger`, freeze S5 for all available S7–S11 visits, recalibrate the intercept separately per visit and average follow-ups within each person. Average the individual unit contrasts before the identity test without renormalizing. All visits of a person move together. The frozen-model family includes identity, candidate versus neutral and candidate versus personal. No supervised fit uses follow-up labels. Follow-up selection, session spacing and uncertainty in individual changes limit interpretation.

## Exploratory controls

`--robustness` includes temporal validation. It preserves the original **Tests** families. S7–S11 have already been examined. New results describe the same sample and require independent replication.

**EEG and cursor.** Sensitivity varies the start and end visits, including the mean of S7, S9 and S11 for participants with all three. Context reports paired changes and alternative markers. A shared reference visit can contribute correlated measurement error. Common-visit, adjacent-visit and mean follow-up contrasts differ in time span and measurement precision.

**Prediction.** Train on S3 to S5 changes among other participants with complete measurements. For each S7–S11 visit predict the last three runs’ mean valid-outcome hit rate. The two benchmarks are the last three runs at S5 and the current first three runs. Fit ordinary least squares with an intercept to predict change in the final three runs from change in the first three runs, alone or with concurrent first-three-run central beta change. Add the prediction to the S5 endpoint and clip to 0–100%. No current late-run score enters a predictor. Prediction reports mean absolute error in percentage points, averaging visits within each person. Positive gains favor the augmented model. Resample whole participants 10,000 times and refit both models, excluding all copies of the recipient. Skip draws with no evaluable recipient or no training peer. Forecasts contains individual predictions.

**Matched decoding.** Use late windows only. Keep the same first-half S1 or full S5 training data, 16-trial offset, eligible test set and participant weighting. Controls contains three separate families, each Holm-adjusted across the three first visits and Stieger follow-up. Scores includes the underlying matched BACC values.

| Difference in BACC | Interpretation |
|---|---|
| Full personal minus variance only | Recover each regularized covariance by inverting the tangent map. Take logs of its seven diagonal entries and refit the personal decoder. The comparison also changes dimensionality and regularization geometry. It cannot isolate neural connectivity. |
| All-donor mixture minus personal | Estimate the contribution of the external reference without donor selection. |
| Selected mixture minus mean random mixture | Match the number of donors. Sample 10,000 groups uniformly without replacement within each draw. Normalize the mean direction, then score each mixture. Each draw uses one group for every recipient and visit in a comparison. |

The **Pools** percentiles describe variation among group means over random subsets. Participant intervals in Controls condition on those references. Draws are never additional participants. Fewer than three eligible donors or no larger comparison pool makes the selection comparison unavailable.

## Replication beyond these recordings

| Candidate | What it could test | Constraint |
|---|---|---|
| [Kumar2024](https://zenodo.org/records/10694880) · [MOABB](https://github.com/NeuroTechX/moabb/blob/5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/moabb/datasets/kumar2024.py#L69-L91) | 18 participants, six separate days, five online visits after calibration | Match bar tasks. Game runs and offline calibration differ. |
| [Zhou2020](https://zenodo.org/records/18988317) · [MOABB](https://github.com/NeuroTechX/moabb/blob/5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/moabb/datasets/zhou2020.py#L320-L348) | 20 people, seven visits over about two weeks without feedback | Different montages. Check shared sensors and event codes. |
| MI-12 | Longer practice trajectories and reproducibility of individual patterns | Map actual dates, instructions, task events, feedback and outcomes before fitting. |

These candidate datasets are outside this command. Differences between studies cannot identify the effect of feedback by themselves.
