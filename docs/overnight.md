# Stieger 2021 · extended follow-up

## Running unattended

From the repository root on Linux, run the launcher with the external directory of original MATLAB files. The directory must contain at least one participant with S3 and S5. No extra download, old ZIP or GPU is needed.

```sh
bash scripts/overnight.sh "/path/to/dados_stieger"
```

The launcher uses Bash, uv and tee. If a probe succeeds it asks systemd to inhibit sleep temporarily for the duration of the command. If the probe fails it warns and continues. Keep the computer powered, the lid open, the terminal open and the drive mounted. Check the warning before leaving it unattended. Progress is appended to `results/stieger/overnight.log`.

The direct command without the launcher, logging or sleep request is

```sh
uv run --locked python -m mi_alignment --simulate --overnight --stieger "/path/to/dados_stieger"
```

The simulation runs first. The default local study attempts IDs 1–62. The optional `--limit N` applies only to local IDs. Only S1 through S5 are requested. The primary longitudinal analysis uses horizontal data from all available visits. Extra comparisons use S1, S3 and S5. S6 is unused and S7–S11 remain reserved.

## What to read first

- **overnight.zip** holds the real analysis, including every longitudinal table. Open **README.md** for the [longitudinal primary question](longitudinal.md). S5 minus S3 change in valid cursor accuracy is compared to the same person's change in within-session PCA16 logistic BACC. S1 provides context. Missing earlier visits never substitute for S3.
- **transfer.md** compares alignment and models. Check whether a model trained in S3 transfers better than one trained in S1 on the same S5 examples. Compare supervised rotation with unlabeled translation, accounting for the different label costs.
- **overnight-simulation.zip** checks the pipeline on six generated participants with eight sensors. No human performance or cursor outcomes are simulated. Some high dimensions are unavailable at this sensor count.
- **manifest.json** stores input quality summaries and protocol details. For odd visits, task-specific quality counts are nested under `tasks`. Inspect unavailable settings, rejected trials, interpolations, timing and predicted class counts. Earlier reports are separate and do not need to be rerun.

## Extended comparisons

| Component | Settings |
|---|---|
| Forward transfers | S1 → S3, S1 → S5 and S3 → S5, each within person |
| Tasks | Horizontal LR, vertical UD, four-way 2D and LR to the horizontal targets in 2D |
| Decoders | L2 logistic regression, linear SVM and RBF SVM |
| Standard representation | OAS covariance, training-only tangent reference and scaling, then PCA4, 8, 16, 32, 64 or full tangent at 5–35 Hz |
| Extra horizontal profiles | 2–45 Hz, a 5–8 / 8–13 / 13–30 / 30–35 Hz filter bank and separate additions of 2–5 or 35–45 Hz, each at PCA8 and PCA16 |
| Calibration | First 8, 16 or 32 eligible trials. All methods score the same trials starting at trial 33 |
| Alignment | Identity, unlabeled translation, half-angle and full-angle supervised rotations. Both rotations require a binary task |
| Tuning | For each native task at 5–35 Hz and PCA8 or PCA16, compare fixed C = 1 against source-only tuning |

The [Stieger audit](stieger.md) details the marker conventions, label mapping, filters, cross-context subset, alignment and tuning grid. The context probe uses only 5–35 Hz with PCA8 and PCA16. Source tuning uses the first three runs of the source visit to train and the final three to validate, then refits on the entire source. Test labels enter scores and descriptive diagnostics only. A 16-trial calibration here uses the common suffix after 32. The original `--investigate` experiment starts scoring after 16, so compare scores within the same protocol.

### Reading the additional tables

1. **within.csv** scores fixed decoders on chronological horizontal blocks within each odd visit. **within_changes.csv** gives paired S5 minus S3 change in BACC (pp) by representation and decoder. Cursor correlations require valid behavioral and EEG observations. Check `cursor_participants` separately. The primary comparison remains in the main longitudinal tables.
2. **transfer.csv** records each person's scores, class recalls, retained variance, classifier settings and failure reasons. Identity always uses zero calibration information. It is repeated at each budget for pairing. A failure at an earlier stage covers the unavailable downstream comparisons. The same observations are reused across many rows.
3. **transfer_contrasts.csv** includes absolute BACC and paired differences on common participants. `minus_source1` compares the S3-trained model with the S1-trained model on S5. `minus_budget16` compares each other budget with 16. The other contrasts hold all but the named component fixed, except where the conditions inherently require different label access. Intervals use 2,000 participant bootstrap draws, seed 2022, without multiplicity adjustment. Avoid treating the strongest exploratory result as validated on the same visits.

### Recovery and privacy

Each participant is saved atomically after completion as compressed JSON in a sibling `.parts` directory. Only summary data are retained. The next invocation reuses matching checkpoints, recomputes an interrupted participant and checks a completed archive before skipping it. Matching uses the code digest, numerical package versions, Python version, participant ID, root path digest and the five files' sizes and modification times. It does not hash the contents of multi-GB recordings. Keep the files unchanged until completion. If a completed report belongs to a different configuration, use a new `--output` destination. With the direct CLI, `--overwrite` forces fresh processing and replaces the final ZIP. Avoid concurrent runs targeting the same output.

All archives, checkpoints and logs should remain private. The MAT files are read locally and never copied. No models, trial-level predictions, raw EEG or local input paths are stored in the checkpoints or reports.
