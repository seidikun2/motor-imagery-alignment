# Stieger 2021 · longitudinal follow-up through S5

Do participants who improve horizontal cursor control from S3 to S5 also show improved decoding of the instructed hand? The primary statistic is the Spearman correlation across people between the two changes, using PCA16 for within-session decoding. Positive values indicate that larger cursor gains tend to accompany larger BACC gains. This statistic addresses a different question from the average change in either outcome.

PCA16 was selected after examining S1 and S3. This follow-up reuses S3 and the participant pool. Keep S7 and later sessions for independent temporal validation. No template, classifier or dimension is selected on S5.

## Run locally

Use the original MATLAB files in their external directory, with names such as `S1_Session_3.mat` and `S1_Session_5.mat`. The loader reads one file at a time. Only the horizontal task contributes to the profiles.

```sh
uv run --locked python -m mi_alignment --simulate --longitudinal --stieger "/path/to/dados_stieger"
```

- The real report is `results/stieger/longitudinal.zip`. The separate `longitudinal-simulation.zip` checks EEG processing on six synthetic people. It contains no artificial behavioral outcomes. The run table is empty apart from its header and cursor correlations are unavailable by design.
- IDs 1–62 are attempted. For an optional short check, append `--limit 1 --output results/stieger/longitudinal-check.zip` if participant 1 has S3 and S5. Existing paths are protected by default. Keep the output outside the input directory.
- The program checks for at least one same-person S3 and S5 file pair before starting. If all real pairs fail quality or outcome checks, it publishes a diagnostic ZIP and exits unsuccessfully. A single pair supports a change estimate only. A correlation requires at least three eligible people and variation in both changes.
- The program constructs paths only for S1 through S5. S6 is unused. S7–S11 remain reserved. A missing session stays missing, even if a later file exists. The original `--profiles`, `--investigate` and transfer protocols keep their own boundaries.

## Read the report

1. **README.md and overview.png** show the primary comparison and individual trajectories at S1, S3 and S5. Check the participant count on every row. Percentage changes are in percentage points.
2. **sessions.csv** includes expected visits, missingness and reasons. See **manifest.json** for the session audit, code revision, software versions, reserved visits and the primary association. Check run order, class counts, clock offsets, rejected trials, reported sensor problems and any central interpolation.
3. **runs.csv** contains aggregate outcomes by original horizontal run, before EEG exclusions. Inspect denominators and durations before interpreting gains. A recorded failure and a missing result have distinct columns.
4. **individual_changes.csv** gives one row per person and fixed interval. Each populated measure is later minus earlier. **changes.csv** reports matched-visit means, mean and median changes, participant intervals and counts of strictly positive changes. **associations.csv** correlates paired changes using the intersection of eligible participants for each combination. The first comparison is S5 − S3. S3 − S1, S5 − S1 and S4 − S2 are secondary and may have different coverage.
5. **matched_models.csv** compares PCA16, PCA8, full tangent and PCA4 on the same people with cursor and all four BACC changes available at S3 and S5. Compare this denominator to the primary association. The field `bacc_pct` retains its original meaning of PCA8. The primary metric is `bacc_pca16_pct`. Absolute BACC, change in BACC and correlation with cursor change can rank models differently.
6. **coverage.csv** compares S3 levels in people with and without a usable primary pair, separately for each available baseline measure. Missing follow-up may reflect local file coverage. It does not by itself indicate dropout.
7. **trajectories.csv** keeps the original odd visit numbers. A slope and reversal flag require S1, S3 and S5. For two observations, check the first and last visit IDs. **stages.csv** compares both intervals for the same people with all three visits for that measure. The interval in this table applies to `second_minus_first`, the mean of (S5 − S3) − (S3 − S1). The changes share S3. Measurement noise at S3 can create apparent reversals. The visits need not be equally spaced in calendar time.

## Behavioral denominators

Follow the [authors' horizontal run averaging](https://github.com/bfinl/BCI_Data_Paper/blob/933f8562ce37351b7b929ae2f9e9651dc3555631/run_behavior_analysis.m#L70-L86) and the [original profile protocol](profiles.md). Verify the local coding of `TrialData.result` and `triallength`. For six ordered horizontal runs, use the following measures.

| Field | Definition |
|---|---|
| `cursor_pct` | Average of the six run percentages, giving each run equal weight. Each run uses 100 × hits / valid binary results. All six must have at least one valid result. |
| `early_cursor_pct`, `late_cursor_pct` | Average of the first and last three horizontal run percentages respectively |
| `run_sd_pp` | Sample standard deviation of the six run percentages, including variability from unequal denominators |
| `coverage_pct` | 100 × valid binary results / all recorded horizontal attempts |
| `hits_all_pct` | 100 × recorded hits / all recorded horizontal attempts, including missing results in the denominator |
| `hits`, `errors`, `missing`, `invalid` | Counts of 1, 0, missing or unexpected outcomes per run. Empty or absent fields and NaNs are counted separately. |
| `*_timed`, `*_mean_s` | Number and mean of finite nonnegative trial lengths in seconds within each outcome type, using the original recorded duration |

Unknown result codes invalidate session behavior. EEG eligibility is independent of cursor success. Duration is descriptive. Empty and NaN results have no verified cause in these reports. A timeout cannot be inferred from a missing result alone.

## Interpretation and boundaries

The [input audit](stieger.md) and [within-day protocol](profiles.md) apply. The model learns the tangent reference, scaling, PCA and L2 logistic regression on the first three horizontal runs only, scoring on the final three. No between-session alignment enters this score. Geometry uses the full log covariance matrices. Mu and beta use C4 minus C3 log power, right minus left. Multichannel comparisons require matching sensor lists within the interval in question. A mismatched optional visit cannot remove a valid S3–S5 pair.

The original controller itself uses lateralized alpha. Cue-period responses, recording quality and shared trials can influence correlations. Early physiology versus late cursor uses separate runs. BACC still trains on early data. The analysis does not isolate a causal training effect.

Percentile intervals resample paired participants with replacement 2,000 times, seed 2022. Mean changes require two people for an interval. Correlations require at least 1,800 finite resamples for an interval. These are pointwise intervals without multiplicity adjustment. Secondary analyses are exploratory. Small observed changes, reversals or noisy slopes are insufficient to establish a plateau. Define an equivalence margin and characterize measurement error before assigning any stability label.

Reports contain pseudonymous aggregates. Keep them private. No individual trial signals, per-trial predictions or local data paths are exported.
