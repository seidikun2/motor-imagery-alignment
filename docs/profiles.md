# Stieger 2021 · individual trajectories

This page describes the original `--profiles` analysis through S4. The separate [longitudinal follow-up](longitudinal.md) opens S5 only when explicitly selected.

Does better cursor control accompany more reproducible left–right EEG differences? Can EEG change while performance stays near its previous level? A person can also become easier for a decoder trained in session 1 to recognize without a corresponding improvement in control. Measure these outcomes separately.

## Run and inspect

```sh
uv run --locked python -m mi_alignment --simulate --profiles --stieger "/path/to/dados_stieger"
```

Open `results/stieger/profiles.zip`. The control `profiles-simulation.zip` uses artificial signals without behavior. For a technical check add `--limit 1 --output results/stieger/profile-check.zip`. The limit selects the first study IDs. Existing archives are protected by default. Keep the original MAT directory separate from the outputs. The analyses require no other reports.

Each participant contributes up to four development sessions. S1 and S3 give the main paired comparison. S2 and S4 give a secondary comparison when present. The two comparisons may contain different people. Missing visits remain missing, even if S1 is absent. The program never requests S5 or later. Session numbers measure position in the protocol, which can include a long break. They do not measure elapsed time or the actual amount of practice.

1. Check `sessions.csv` and `manifest.json` for availability, reasons, channel lists, interpolated C3/C4, class counts, trial exclusions, timing, ordered runs and cursor coding. Keep the pseudonymous reports private.
2. Use `overview.png` and `trajectories.csv` to follow each participant. Lines break at missing visits. A pair gives a change and a range. With at least three visits the table also gives a least-squares slope against original session number and a flag for both positive and negative successive differences. A return to the start can hide a large intermediate excursion. Compare first and last session IDs before comparing changes.
3. Use `changes.csv` for fixed session pairs. Check the denominator for every metric. Inspect the median and the number of positive changes alongside the mean. Positive includes arbitrarily small increases. For comparisons across measures or dimensions, use the same participants from `sessions.csv` and check sensor consistency.
4. Use `associations.csv` for concordance of changes across people. Read the early versus late block checks alongside the whole-session estimates. Separate between-person differences in average performance from associations of paired changes.

## What each measure captures

| Question | Session measure | Interpretation |
|---|---|---|
| Did the recorded cursor result change? | `cursor_pct`, `late_cursor_pct` | Run-weighted percentage over all six horizontal runs or the last three |
| Was the instructed hand easier to decode later that day? | `bacc_pct` | Balanced accuracy on the last three runs with a fresh PCA8 logistic decoder trained on the first three |
| Does the trajectory depend on dimensionality? | `bacc_pca4_pct`, `bacc_pca16_pct`, `bacc_full_pct` | Same split and classifier with alternative dimensions. Check early training rank and retained variance fractions |
| Did the class difference repeat across blocks? | `separation` | Signed cross-product of two class contrasts in full log-covariance space |
| Did the direction or size change? | `block_cosine`, `early_norm`, `late_norm` | Angle similarity within a session and the two contrast magnitudes |
| Did lateralization change? | `mu_lateral`, `beta_lateral` and their `early_` versions | Right minus left difference of C4 minus C3 natural log power |
| Did transfer improve? | Separate [transfer study](stieger.md) | A fixed S1 decoder evaluated in another session addresses a different question |

**Task and behavior.** Use task 1 only, with native target 1 right and 2 left. Follow the [authors' run averaging](https://github.com/bfinl/BCI_Data_Paper/blob/933f8562ce37351b7b929ae2f9e9651dc3555631/run_behavior_analysis.m#L70-L86) before EEG quality exclusions. Average valid binary `TrialData.result` in each run, multiply by 100 and weight runs equally. Verify what 1, 0 and missing values mean in the local release before interpreting performance. Check `cursor_valid`, `cursor_missing` and `cursor_invalid`. Empty or NaN outcomes stay missing. Do not infer a failure or timeout. We require six ordered runs with at least one valid result each, a stricter condition than averaging available runs. Unknown result codes invalidate the behavioral summary only. Cursor outcome never selects EEG trials.

**Decoding.** Use the [audited preprocessing](stieger.md) on the assumed pre-feedback window [0.5, 2) s after the cue, filtered at 5–35 Hz and resampled to 200 Hz. Require six distinct ordered eligible runs and at least two trials per class per half. Estimate OAS covariance per trial. Fit the Riemannian tangent reference, coordinate standardization, unwhitened PCA and L2 logistic regression (C = 1) using the early half of each day. Score the mean of the two recalls in percent on the late half without alignment. Omit PCA dimensions above training rank. For longitudinal multichannel measures, a sensor mismatch across a person's available observations excludes that series. BACC and cursor changes are in percentage points.

**Geometry.** For each block compute D = mean(log C | right) − mean(log C | left), using the symmetric matrix logarithm of each OAS covariance C. The Frobenius inner product of the early and late D matrices measures reproducible contrast. A reversal can produce a negative estimate. Dividing by the product of their norms gives a cosine when both norms are nonzero. A high cosine can accompany a weak contrast. This log-Euclidean measure uses all channels without PCA or noise whitening. Its magnitude depends on sensor count, noise, interpolation and drift. It differs from both crossnobis distance and the cosine against S1 in the transfer study.

**Physiology.** Integrate Hann periodogram power over mu [8, 13) and beta [13, 30) Hz, then take natural logs per trial and channel. Compute contrasts over eligible trials and separately over early runs. Positive values indicate a larger C4 relative to C3 contrast for right cues. There is no baseline for ERD. Central interpolation, visual responses, preparation and residual artifacts can affect these measures.

## Strength of evidence

Estimate S3 − S1 and S4 − S2 per person. Spearman correlations use only participants with both changes observed, at least three people and variation in both changes. Percentile intervals use 2,000 participant bootstrap draws with seed 2022. Means require at least two people for an interval. Correlations require at least 1,800 finite draws for an interval. Small samples and tied scores can make intervals unreliable. Analyses are exploratory and unadjusted for multiplicity.

Same-trial EEG and decoding measures share signals and labels. The original controller itself used lateralized alpha. Early physiology versus late cursor results separates the blocks, although the late BACC decoder still learns from early EEG. A change correlation alone cannot identify a learning mechanism or a shared neural code. Inspect consistency across dimensions and central sensor quality. Check whether follow-up availability depends on initial performance. Avoid selecting improving participants and testing an association on the same improvement scores.

Keep the profiles continuous. Two observations cannot distinguish a persistent trend from a fluctuation. Define a useful change margin for each endpoint before validation. Evidence of practical stability requires enough precision to rule out meaningful changes in both directions. An inconclusive interval leaves the trajectory unresolved. With sufficient repeated visits, model participant intercepts and slopes, baseline and ceiling effects, intervention timing, actual training exposure and missingness. Evaluate proposed subgroups or an expert template on independent people and reserved sessions.

## Proposed MI-12 extension

First verify the task definitions, chronology, feedback and outcome fields. Reserve the final fifth of each participant's ordered data before fitting or selecting any pipeline. Separate change within Trn from transfer from Trn to BarTrn. Track behavior, within-session separability and physiology on matched task segments. Set a practical margin and estimate measurement error before arguing for a plateau. Compare against a suitable control before attributing change to training. This is a study plan. The current CLI reads Stieger and synthetic profiles only.
