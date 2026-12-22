# Hand imagery EEG · replication and study package

For the [matched-window study](practice.md) use the raw files. The archive workflow below reconstructs the earlier analyses.

## Build from completed results

From the repository root, run `uv run --locked python -m mi_alignment.paper`. This reads the development archives without rerunning the signal processing. Override the input file with `--report PATH`, the historical directory with `--reports DIR` and the destination with `--output FILE.zip`. The default destination is `results/study.zip`.

The study package requires a verified `results/replication/report.zip` with OpenBMI, BCI IV 2a and the native Stieger transfer study. It preserves the original statistical families. The extra paired differences and spatial comparisons are exploratory. Each participant contributes once per condition. Several studies reuse the same people.

| File in `results/stieger/` | Evidence retained |
|---|---|
| `full.zip`, `profiles.zip` | Standalone historical model screening and early trajectories through S4. These predate the replication manifest. |
| `overnight.zip` | S1–S5 visits, runs, participant changes, model grids and transfer contrasts. |
| `s3-s5.zip` | Pre-feedback replay, ERD/ERS profiles, geometry, projection and time course. |
| `mechanisms.zip` | Forecasts, band ablations, classifier and calibration controls. |
| `transfer.zip` | Full-montage Stieger transfer, including donor folds and temporal generalization. Four core tables are already in the replication archive. |

All available CSV tables are indexed in `Results.xlsx`. Identical CSVs share a sheet and retain a separate index link for each source. `E sources` records SHA-256 digests, commit IDs where available, missing archives and embedded subsets. Historical inputs linked in the replication manifest must match its hashes. The earlier standalone reports have weaker provenance. The source ZIPs remain the precision and version record. Separate the simulated controls permanently. The package deliberately omits trial waveforms, fitted weights and local paths.

Open `Study.html` in a browser. Use the links or press Tab to navigate. Each SVG keeps editable text. Use **Print** at 100% on A4 without browser headers for the one-page summary. The slides contain grouped drawing objects and labels. Editing them does not recalculate statistics. To change the data, regenerate from a verified report. The generated workbook includes pseudonymous participant records.

### Reading the three questions

1. **Generalization.** Can a beta direction fit in one dataset discriminate instructed hands in another? The two primary directions share seven sensors. Each histogram shows the fraction of target participants per five-point accuracy bin. The 50% line denotes chance.
2. **Physiology.** Does removing beta reduce individual accuracy, and does central beta lateralization track later decoding? Both tests use individual models. The separate post hoc spatial check relates day 1 physiology to the external decoder. Its C3/C4 and O1/O2 correlations use identical resampled people, with ranks recomputed in each draw. BCI IV 2a lacks O1/O2.
3. **Trajectories.** When the report includes Stieger visits, compare S1 → S3 and S3 → S5 separately. E stages reports sign flips and paired participant bootstrap intervals for recorded cursor accuracy, within-visit PCA16 BACC, cross-block separation and cosine. Holm correction covers all eight exploratory comparisons. The same people can contribute to both intervals. Visit 1 precedes the intervention or waiting period. The EEG measures use target presentation only.

The [native timing control](transfer.md) uses other participants’ available S1–S4 visits. It appears in the appendix or as the third panel when longitudinal visits are absent. Its prediction window ends before cursor control.

For the additional personal and hybrid comparisons use `E estimates`. BACC is balanced accuracy in percent, the mean of left and right recall. Differences use percentage points (pp). Positive hybrid contrasts favor the equal mixture. A positive contrast against one baseline does not imply a benefit over the other.

## Cue timing audit

```sh
uv run --locked python -m mi_alignment.paper --audit "/path/to/mi-replicacao" "/path/to/dados_stieger"
```

The result is `results/study-audit.zip`. This is a focused sensitivity analysis motivated by the original Stieger control. No session or model is selected by its performance.

- **Cohort.** Reuse the participant roster in the report. Use native leave-one-person-out Stieger and the two directions between OpenBMI and BCI IV 2a. Hold out the entire target dataset in the latter two directions. Fit one normalized direction per donor after averaging available training days. A new run must reproduce the archived post-cue BACC for each participant, and the original pre-cue BACC in Stieger, within 10⁻⁷ pp. A mismatch stops publication.
- **Timing.** Independently fit beta classifiers in [−1.5, 0) and [0.5, 2) s. Forward filtering starts at −2 s. The pre-cue input ends strictly before the cue. Qualify external pre-cue segments independently of later samples. Native Stieger requires all LR trials to be complete, as in the original sample. Check its time grid and run order. File order and event timing remain assumptions about acquisition.
- **Matching.** Calibrate each model separately with its first 16 eligible test trials. Predict all suffix trials before restricting scoring to hand targets. Match original trial indices across windows for paired differences. In 2a feet and tongue retain their places in the stream. Never bridge run boundaries. OpenBMI has one labeled phase per day, so within-phase run effects cannot be separated.
- **Sequence.** A switch rule predicts the opposite of the previous hand. A second diagnostic scores pre-cue predictions against the previous hand. Both require two adjacent hand targets. Neither supplies previous labels to the EEG model. Average BACC equally over run × previous-target strata containing both current hands. Compare this with marginal BACC on the identical eligible rows. Record trial counts, retained strata and missing results per participant. Conditioning can reduce precision and cannot exclude longer-range sequencing, cue timing errors or nonmotor signals.
- **Inference.** The three pre-cue BACC minus 50% tests form a separate Holm family. The Stieger estimate reuses the discovery observation. This is a diagnostic analysis. Other audit contrasts use descriptive paired intervals. The template is fixed, as in the original negative control. `A statistics` and `A participants` contain all audit results. No result authorizes automatic access to S6–11 or MI-12.

Repeat after interruption to reuse `results/study-audit.parts`. It contains private projections and labels. Inputs are tracked by path, size, modification time and software version. Replacing a file while preserving these attributes can defeat cache invalidation. In that case select a new output name. Keep the drive mounted and the computer awake.

## Generate a replication archive

```bash
bash scripts/replicate.sh "/path/to/mi-replicacao" --download --stieger "/path/to/dados_stieger" --bridge-stieger
```

The Linux launcher can inhibit sleep and writes `results/replication/run.log`. Omit `--download` to use only local files. Automatic downloads request missing MAT files sequentially. Check storage before downloading [all 144 files](downloads.md). Keep the original filenames. Existing files are preserved. An interrupted download restarts that file after verifying its size when available, MATLAB header and expected variable. After two failed requests the study continues with local pairs and other sites.

| External directory | Recordings | Use |
|---|---|---|
| [OpenBMI/](https://gigadb.org/dataset/100542) | `sess01_subj01_EEG_MI.mat` through `sess02_subj54_EEG_MI.mat`, 108 files. Original `session1/s1/` layout also accepted. | Labeled offline training blocks on day 1 → day 2. |
| [001-2014/](https://lampx.tugraz.at/~bci/database/001-2014/) | `A01T.mat` and `A01E.mat` through 09, 18 files | BCI IV 2a, T → E. Calibrate and predict all four targets. Score only hands. |
| [004-2014/](https://lampx.tugraz.at/~bci/database/004-2014/) | `B01T.mat` and `B01E.mat` through 09, 18 files | BCI IV 2b. S1 → S2 without feedback, S3 → S4 and S3 → S5 with feedback. Feedback is confounded by order. |

Use `--datasets openbmi bnci2a` to restrict the public datasets to the primary pair. `--ma2022 DIR` accepts accessible EDF files after the [authors’ access process](history.md#ma2022--left-and-right-hand-imagery). Ma2022 uses the first 2 s of processed imagery, day 1 → available days 2–4 in file order. ERD/ERS baseline and online timing are unavailable.

Existing mechanisms, replay, overnight and transfer ZIPs are verified. The overnight audit allows 10⁻¹² numerical differences in trajectory slopes. `--stieger` runs native transfer if missing. `--bridge-stieger` computes the seven-channel representation for S3 and S5. Omit both to reuse only Stieger ZIPs. `bash scripts/replicate.sh --history-only` creates `results/replication/stieger-summary.zip`.

Repeat the command to reuse `participants.parts`. A verified identical run exits before opening EEG. Processing errors produce `partial-*.zip` with a nonzero exit if usable data remain. Missing manually selected files flag a partial run. Check `coverage.csv`, `visits.csv` and `manifest.json`, fix the inputs and repeat. Earlier successful reports are archived by signature. Keep checkpoints and logs private.

**Separate temporal validation.** Only after freezing the protocol, `--validate-stieger` with `--stieger` opens available S7–S11 visits. Use a separate `--output` directory. S6 and MI-12 stay excluded. Fit on S5, recalibrate separately per visit, and average follow-ups within participant. Changes in early lateralization (first three runs) and late cursor accuracy (last three) are descriptive. Selective follow-up limits interpretation.

## Signal processing and statistics

- Right = 1, left = 2. OpenBMI uses `EEG_MI_train`, `y_dec` and `t` directly at 1,000 Hz following MOABB. BNCI uses one-based `trial` indices and cues at +2 s (2a) or +3 s (2b) at 250 Hz, reversing hand codes. Remove three EOG channels. The 2b montage is bipolar.
- Preserve trial order and native reference. Reject incomplete, constant or nonfinite [−2, 2) s inputs. Retain retrospective artifact flags without selecting trials by them. Each trial starts a fourth-order causal Butterworth filter and eighth-order 55 Hz low-pass. Estimate OAS covariance over [0.5, 2) s. Use 250 Hz for external recordings and the seven-channel bridge, 200 Hz for native Stieger.
- Individual models fit a Riemannian reference, tangent features, standardization, unwhitened PCA (up to 16 nonzero components) and L2 logistic regression (C = 1) on the source. Compare 5–8, 8–13, 13–30 and 30–35 Hz together against a refit excluding beta. Removal also changes the PCA inputs. Compare 5–35 Hz translation with original predictions on trials 17 onward. For logistic regression translation is a threshold shift. Inspect AUC and each hand’s recall. Contrast cosine is measured after scoring.
- Relate source-day central beta lateralization to calibrated broadband test BACC. Compute 10 log₁₀(active / baseline) in dB using one-second Hann windows starting at +0.75 and −1.5 s, rounding down to the sampling grid. Average ipsilateral minus contralateral changes equally across hands. Positive values are compatible with stronger contralateral suppression. Inspect mu and O1/O2 controls where available.
- Shared directions use FC1, FC2, C3, Cz, C4, CP1 and CP2. Symmetrically whiten OAS covariances relative to their mean, take the matrix log and center tangent vectors. Only 16 unlabeled trials set target references. Average unit directions from balanced, zero-intercept logistic regressions and renormalize. Combine personal and shared margins equally. Shared sensor names do not guarantee equivalent references or common cortical sources.
- The exploratory Stieger S1–S5 random-intercept analysis uses REML, original visit numbers and at least two observations per outcome. Late cursor models include person-mean lateralization and within-person deviations. Overnight power uses natural logs without a baseline. Wald intervals are approximate. These slopes cannot establish a practice effect.
- Average within participant and condition before inference. Use 10,000 bootstrap samples of people for pointwise percentile intervals, reranking for correlations. Native primary intervals jointly resample donor and recipient roles. Other transfer intervals condition on fitted directions. Two-sided sign flips assume symmetric participant differences. Spearman tests permute participants. Enumerate up to 49,999 assignments, otherwise use Monte Carlo with a plus-one correction. Fewer than three observations or constant ranks preclude testing.
- Separate Holm families cover six individual-model tests (three per primary site), two cross-dataset directions, three optional temporal tests, and the timing controls above. Stieger S3 → S5, 2b and Ma2022 are descriptive in the replication. Intervals are pointwise. Lack of significance cannot establish equivalence.

## Sources

[MOABB Lee2019_MI](https://github.com/NeuroTechX/moabb/blob/11005f45a08af233bd97ac5379a432f967f2a8c7/moabb/datasets/Lee2019.py) · [2a and 2b readers](https://github.com/NeuroTechX/moabb/blob/11005f45a08af233bd97ac5379a432f967f2a8c7/moabb/datasets/bnci/bnci_2014.py) · [BNCI events](https://github.com/NeuroTechX/moabb/blob/11005f45a08af233bd97ac5379a432f967f2a8c7/moabb/datasets/bnci/base.py) · [Stieger](stieger.md) · [Mechanisms](mechanisms.md) · [Native transfer](transfer.md) · [Ma2022](https://doi.org/10.1038/s41597-022-01647-1)
