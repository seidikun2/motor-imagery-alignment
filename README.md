# Hand motor imagery across sessions and datasets

Does a shared beta decoder transfer to another dataset? Does motor lateralization track later performance? Is the instructed hand already predictable before its cue?

## Start with the study package

Use [uv](https://docs.astral.sh/uv/) with Python 3.11–3.13 from this repository. For a completed development run, rebuild the figures and all available result tables without opening EEG files.

```sh
uv run --locked python -m mi_alignment.paper
```

Extract **`results/study.zip`** into a new folder. Keep the workbook private.

| Open | Purpose |
|---|---|
| **Study.html** | Three questions, figures and interpretations. Works offline. Print the main page to PDF or save editable SVGs. |
| **Figures.pptx** | One figure per slide. Ungroup the plot to edit labels, colors, points and lines in PowerPoint or Impress. |
| **Results.xlsx** | Index, reading guide, source hashes and numerical tables. The summary tables appear first. Participant-level data follow. |

The default input is `results/replication/report.zip` with both primary datasets and native Stieger transfer. Put earlier archives in `results/stieger/`. The package lists missing sources. It rejects partial runs, simulated historical reports, inconsistent archives and temporal validation. See [protocol, file names and data sources](docs/replication.md).

## Next analysis · cue timing and trial order

Run this once with the two external data directories. It checks the original accuracy, tests pre-cue decoding and compares trials within runs and previous targets. It uses only OpenBMI, BCI IV 2a and the Stieger development visits recorded in the report. No new downloads or parameter sweeps are needed.

```sh
uv run --locked python -m mi_alignment.paper --audit "/path/to/mi-replicacao" "/path/to/dados_stieger"
```

Read **`results/study-audit.zip`**. The first page retains the original results. The timing supplement reports the new controls. Repeating the command resumes local participant checkpoints. The output ZIP is regenerated, so edit an extracted copy. Keep raw recordings, local checkpoints, and individual results outside version control.

## Reproduce from source

New to the study? Start with the [replication protocol](docs/replication.md) and [dataset links](docs/downloads.md). The historical Stieger studies are listed below. Run the offline software tests with `uv run --locked python -m unittest discover -s tests -v`.

| Code | Responsibility |
|---|---|
| [paper](src/mi_alignment/paper) | `evidence.py` checks archives and computes additional estimates. `audit.py` tests timing. `figures.py`, `page.py` and `workbook.py` publish the results. |
| [replication](src/mi_alignment/replication) | Readers, participant models, cross-dataset inference and source reports. |
| [Stieger](docs/stieger.md) | [Trajectories](docs/profiles.md), [longitudinal models](docs/longitudinal.md), [model screening](docs/overnight.md), [replay](docs/s3-s5.md), [mechanisms](docs/mechanisms.md) and [transfer](docs/transfer.md). |

<details>
<summary>Earlier experiments, original commands and dataset conventions</summary>

### Stieger 2021 · shared beta representation across people and tasks

From this repository on Linux, run the software control and the complete transfer experiment with one command.

```sh
bash scripts/overnight.sh --transfer "/path/to/dados_stieger"
```

The study uses all available horizontal sessions from S1 through S4. It tests S5 on horizontal trials and on the corresponding targets in the 2D task. Each person's external model excludes that person's entire history. The primary comparisons measure transfer above chance in both contexts and whether combining the external and personal models improves horizontal performance. S6 and later sessions are never requested. No even session or previous report is required.

Read `README.md` and `figures/primary.pdf` in `results/stieger/transfer.zip`. Separate files contain the temporal generalization maps, physiological controls and the simulated results in `transfer-simulation.zip`. Keep the terminal open and the disk mounted. Repeat the command to resume. The [transfer protocol](docs/transfer.md) defines the stopping point for exploration before future validation.

### Stieger 2021 · forecast, physiology and calibration mechanisms

To run all three follow-up questions on Linux, use the following command from the project root. It runs the six-person synthetic control first, then every available S3/S5 pair. The study does not read any other sessions. S7 onward remains reserved for validation.

```sh
bash scripts/overnight.sh --mechanisms "/path/to/dados_stieger"
```

Start with `README.md` and `figures/primary.pdf` in `results/stieger/mechanisms.zip`. The simulation goes to `mechanisms-simulation.zip`. The earlier reports stay in place. Leave the drive mounted and repeat the command to resume after interruption. The [mechanisms protocol](docs/mechanisms.md) defines the S3-only forecast, twenty feature sets, matched calibration comparisons and statistical families.

### Stieger 2021 · initial S3/S5 replay

For the full pre-feedback replay, ERD/ERS and latent trajectories, run the following command on Linux. It processes all available S3/S5 pairs, even without S1, and never requests other sessions. S7 onward remains reserved.

```sh
bash scripts/overnight.sh --s3-s5 "/path/to/dados_stieger"
```

Open `results/stieger/s3-s5.zip` for the group figures (PDF, editable SVG and 600 dpi PNG), separate captions and participant-level tests in `statistics.csv`. The main figure compares central and posterior estimates and shows each participant’s BACC gain or loss. The supplementary `geometry` figure shows the cosine between right-minus-left contrasts across visits, computed only after scoring. The control is `s3-s5-simulation.zip`. Individual trajectory PDFs and trial tables stay in the local `s3-s5.parts` directory. Rerun the same command after interruption. See the [S3/S5 protocol](docs/s3-s5.md) for the direct CLI, eligibility, three main tests, four secondary tests and validation boundary.

### Stieger 2021 · overnight run through S5

On Linux, use one command from the project root for the synthetic control, the full longitudinal follow-up and the extended transfer study.

```sh
bash scripts/overnight.sh "/path/to/dados_stieger"
```

The launcher requests temporary sleep inhibition if supported, stays in the foreground and appends progress to `results/stieger/overnight.log`. Keep the terminal open and the dataset mounted. If interrupted, repeat the same command to reuse completed participants. Read `README.md` and `transfer.md` inside `results/stieger/overnight.zip`. The control is `results/stieger/overnight-simulation.zip`. No separate longitudinal or investigation run is required. S6 is unused and S7 onward remains reserved.

See the [overnight study guide](docs/overnight.md) for the direct Python command, comparisons, file descriptions, checkpoint limitations and differences from the earlier transfer study.

### Stieger 2021 · longitudinal follow-up through S5

Does a change in valid cursor accuracy from S3 to S5 accompany a change in within-session PCA16 balanced accuracy? Run the synthetic control and the local follow-up in one command.

```sh
uv run --locked python -m mi_alignment --simulate --longitudinal --stieger "/path/to/dados_stieger"
```

Open `results/stieger/longitudinal.zip` for the real study and `results/stieger/longitudinal-simulation.zip` for the software control. Start with the README inside the real ZIP. The [follow-up guide](docs/longitudinal.md) covers run-level cursor counts, timing, matched decoders and the S1–S3–S5 trajectories.

This mode extends the Stieger reader to S5. At least one selected participant needs both S3 and S5 files. S1 provides baseline context. S2 and S4 are optional. S6 is unused and S7 onward remains reserved for validation. No previous ZIP or additional download is needed. The default destinations preserve the earlier reports.

### Stieger 2021 · original individual trajectories through S4

Do changes in recorded cursor performance accompany changes in within-session decoding, class separation or mu and beta lateralization? Run the synthetic software control and the local analysis together.

```sh
uv run --locked python -m mi_alignment --simulate --profiles --stieger "/path/to/dados_stieger"
```

Read `results/stieger/profiles.zip` for the real observations. The separate `profiles-simulation.zip` has no cursor outcomes. This mode reads available horizontal sessions 1–4, keeps gaps and leaves session 5 onward reserved. The main change is S3 minus S1. Missing even sessions only affect analyses using them. Check cursor coding, missingness and the number of people in each comparison before interpreting the results.

See the [longitudinal design and interpretation guide](docs/profiles.md). Profiles describe continuous changes without assigning people to groups. This mode is independent of `--investigate` and the original transfer report.

### Stieger 2021 · decoder and representation study

Does an RBF SVM improve horizontal S1 to S3 transfer over logistic regression and linear SVM on the same features? Does performance change with frequency, dimension, partial rotation or task context? See the [Stieger source audit and experimental design](docs/stieger.md) for the time checks, four targets and differences from the MOABB loader.

Run the matched software control and local study together. Replace the path with the folder containing the original MAT files.

```sh
uv run --locked python -m mi_alignment --simulate --investigate --stieger "/path/to/dados_stieger"
```

Open `results/stieger/investigation.zip` for the local data and `results/stieger/investigation-simulation.zip` for the synthetic control. Read the README in each ZIP. Only sessions 1 and 3 are requested. The primary condition uses a 16-trial unlabeled translation and PCA8. The analysis separates horizontal, vertical and four-class 2D tasks. It also checks whether a horizontal model transfers to the same targets in 2D. No cursor outcome is used to select examples. All results are offline development estimates.

For a short technical check, add `--limit 1 --output results/stieger/check.zip`. For a standalone control, use `uv run --locked python -m mi_alignment --simulate --investigate`. An existing report is protected unless you explicitly add `--overwrite`. Keep reports outside the data root.

### Stieger 2021 · original horizontal transfer study

Point `--stieger` at the external directory containing `S1_Session_1.mat`, `S1_Session_2.mat` and so on. The reader needs the original SciPy-readable MATLAB files with a BCI structure. It does not support MATLAB v7.3/HDF5. It reads one session at a time without moving files, downloading recordings or loading a foundation model.

First run the simulation and a one-person technical check. The reports are `results/stieger/pilot-simulation.zip` and `results/stieger/pilot.zip`. Only the latter describes the local data.

```sh
uv run --locked python -m mi_alignment --simulate --stieger "/path/to/dados_stieger" --limit 1 --output results/stieger/pilot.zip
```

Check the pilot's printed hand counts and timing, then `session_audit` in the manifest. Look for exclusion reasons, control offsets near 2 s, run reversals and interpolated central sensors. Missing session 1 prevents transfer for that participant. Missing targets stay missing. A single participant cannot quantify population uncertainty. If the file layout and timing agree, the full command below attempts IDs 1–62 and writes `results/stieger/report.zip`. Only sessions 1–4 are requested. All sessions from 5 onward remain untouched.

```sh
uv run --locked python -m mi_alignment --stieger "/path/to/dados_stieger"
```

Use `--limit N` for IDs 1 through N. `--data` selects Ma2022 and cannot be combined with `--stieger`. Both accept `--simulate` for a separate synthetic control. The simulation keeps its original parameters and is not a physiological model of Stieger.

### Ma2022 · left and right hand imagery

For **Figshare 19228725**, extract the outer download into a separate data directory. Point the command at the directory containing `task-motorimagery_channels.tsv`, the individual session events TSVs and `edf_files.zip`. Leave the MATLAB, events and code archives closed. The reader expects matching stems such as `sub-001_ses-01_task-motorimagery_events.tsv` and `sub-001_ses-01_task-motorimagery_eeg.edf`. It reads unencrypted EDF members one at a time or uses extracted EDF files anywhere below that directory. If encrypted, follow the authors' README.txt for access and extract the authorized EDFs locally. Never include a password in the command. This layout has been tested with synthetic fixtures only. Verify the internal filenames, calibration and event columns locally.

```sh
uv run --locked python -m mi_alignment --simulate --data "/path/to/figshare"
```

For **NEMAR**, run both analyses in one command using your local Ma2022 EDF/BIDS root.

```sh
uv run --locked python -m mi_alignment --simulate --data "/path/to/nm000288"
```

The six-person simulation writes `results/alignment/report-simulation.zip` first. The real study writes `results/alignment/report.zip` separately. Both destinations are checked before either run. A custom `--output study.zip` gives `study-simulation.zip` and `study.zip`. If the real analysis fails, the simulation archive remains available.

By default, all 25 study IDs are attempted. For a technical pilot, append `--limit 3 --output results/pilot/report.zip` to process only IDs 001–003 in the real study. Missing participants count toward the limit and remain in the coverage denominator. The simulation size stays fixed. Use the full cohort for scientific comparisons. Neither mode reads day 5.

Run the six-person synthetic demonstration separately.

```sh
uv run --locked python -m mi_alignment --simulate --output results/simulation/report.zip
```

For the real analysis, replace the path with the root of your existing local **Ma2022 nm000288 EDF/BIDS** copy.

```sh
uv run --locked python -m mi_alignment --data "/path/to/nm000288"
```

The default output is `results/alignment/report.zip`. Use a new destination or explicitly pass `--overwrite` to replace an archive. Use a local filesystem supporting hard links for atomic publication without replacement. A run with zero primary pairs writes a diagnostic report and exits unsuccessfully. Keep results outside the input tree. No dataset download, cloud upload or duplicate EEG cache occurs. Only one person is processed at a time. uv and Matplotlib may keep external package and font caches. The temporary ZIP is removed automatically after publication.

## Original Stieger protocol and audit

Sources include [Stieger et al., Scientific Data (2021)](https://doi.org/10.1038/s41597-021-00883-1), [Figshare 13123148](https://doi.org/10.6084/m9.figshare.13123148), the [authors’ analysis](https://github.com/bfinl/BCI_Data_Paper/tree/933f8562ce37351b7b929ae2f9e9651dc3555631) and the [MOABB description](https://github.com/NeuroTechX/moabb/blob/1e23b5f60eb44f769da14a2b0a1822623ab962b8/moabb/datasets/stieger2021.py). MOABB reports CC BY 4.0. Local file versions and Figshare checksums are unverified. Only synthetic MATLAB fixtures have been validated here.

The input settings follow the documented [Stieger interpolation profile](https://github.com/seidikun2/motor-imagery-foundation-models/blob/a94631f6bab5711e5dab6406cea032b20b81ea7f/configs/stieger_interpolate.yaml) and [time checks](https://github.com/seidikun2/motor-imagery-foundation-models/blob/a94631f6bab5711e5dab6406cea032b20b81ea7f/docs/datasets.md). The original study evaluates **between-session transfer**. Its BA in percent and paired effects in percentage points should be interpreted separately from within-session validation.

1. Preserve MATLAB cell order. Select `tasknumber=1` before decoding the target. Exclude vertical and 2D tasks even when the target is horizontal. The original codes are 2 left and 1 right. We map them to this project's internal 1 left and 2 right, preserving right as the positive class. Never filter by cursor success. Exclude nonzero artifact flags, invalid targets, invalid timing and nonfinite EEG in the selected window. Each rejection has one primary reason. A complete session is expected to contain six LR runs and 150 LR trials before exclusions. No runs are reconstructed from trial numbers.
2. Assume target onset at time zero. Validate the original clock from −2 s at 1,000 Hz in seconds or milliseconds to 0.001 sample. Convert MATLAB's one-based `resultind` to a zero-based index. Require the complete window before the result. When duration is available, check that `(resultind − 1 − 2000) / 1000 − triallength` is within one sample of 2 s. The offset summary includes discrepancies. A consistent offset alone cannot prove stimulus timing.
3. Crop [0.5, 2) s from target onset before any filtering. Keep EEG labels matching MNE's estimated colin27_1005 montage in a stable order. Require C3 and C4 and the same sensor set across compared sessions. Use one-based noisechan indices before channel selection. Interpolate marked EEG by spherical splines on each epoch with MNE in volts, then return to µV. Use the stored reference without additional baseline, notch or amplitude threshold. Apply a fourth-order 5–35 Hz zero-phase Butterworth filter with odd extension by 27 samples within each crop, then polyphase resampling to 200 Hz. OAS and log-power diagnostics use the resulting 300 samples. Continue with the shared source-only geometry and decoding in steps 2–6 below, with the sample count and spectral input replaced as described here.
4. This pilot measures target decoding in the cue period. Visual evoked responses and task preparation may contribute. Interpolated C3/C4 powers are estimates. The authors’ artifact and sensor flags can reflect later activity. File order and supplied quality flags limit prospective interpretation. Sessions can span training and an intervention gap. The analysis cannot attribute effects to feedback, intervention or learning. No per-trial behavior, raw signals or personal paths enter the ZIP.

## Ma2022 input evidence and outstanding checks

- [Ma et al., Scientific Data (2022)](https://doi.org/10.1038/s41597-022-01647-1), [Figshare v1](https://doi.org/10.6084/m9.figshare.19228725.v1), [MOABB documentation](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Ma2022.html).
- Implementation evidence comes from the [MOABB EDF loader](https://github.com/NeuroTechX/moabb/blob/5e2a92197a18c6d97cee7c9e3595173b2bdb5c44/moabb/datasets/ma2022.py) and [fixture](https://github.com/NeuroTechX/moabb/blob/develop/moabb/tests/test_ma2022.py). MOABB reports CC BY 4.0, 25 people, five separate days, randomized design, 100 planned trials/day, 74–100 retained and 11,988 total. These are published metadata, not measurements from this run. MOABB reports manual confirmation of >100 µV rejection, baseline correction and 0.5–40 Hz FIR preprocessing before release. Acquisition used M1 reference and AFz ground. We preserve the stored reference.
- Direct access to the paper and Figshare metadata was blocked during implementation. Only synthetic EDF fixtures have been read. Verify the local deposit revision, license, reference, calibration, exclusion records and event provenance before interpretation. DatasetVersion is recorded if numeric and available. BIDSVersion describes a format, not a dataset revision. MATLAB archives are unsupported. No MOABB installation or automatic fetch is required.
- Expect `sub-001/ses-01/eeg/sub-001_ses-01_task-motorimagery_{eeg.edf,channels.tsv,events.tsv}` with zero-padded IDs. Sessions 01–04 only. EDF physical samples in V or µV are converted to µV. The 32 labels are listed in data.py. We use 29 channels in a fixed order, dropping F3, T6 and A2 globally because MOABB reports missing calibrations affecting these channels in some sessions. Other bad flags on retained channels, mismatched labels, unknown units, nonfinite data and unexpected window layouts make the session unavailable. No interpolation or additional trial rejection.
- Each retained imagery window contains 1,000 samples at 250 Hz. The EDF concatenates discontinuous 4 s windows. The loader reads labels from events.tsv (1 left, 2 right), checks onset, duration, optional sample indices and code consistency, and never reconstructs events or sorts by label. The MOABB EDF loader also reads sidecar events and marks epoch boundaries. The full trial lengths reported by the protocol and sidecar differ. Neither preparation nor a pre-cue baseline can be recovered here.
- File order is **unverified as acquisition order**. Counts of label switches and flags for a single contiguous block per class expose obvious class concatenation. Interleaving alone cannot prove chronology. Treat all splits as offline file-order simulations. Evidence linking retained trial indices to original acquisition is required for a sequential claim.

## Original transfer design and Ma2022 signal settings

Session 1 is the only source. Sessions 2, 3 and 4 are evaluated separately. A missing source prevents transfer for that person. There is no day substitution, random cross-validation or access to day 5.

1. For Ma2022 and the synthetic control, independently apply a fourth-order 8–30 Hz Butterworth bandpass (SOS, forward and backward, odd extension by 27 samples). Keep [0.5, 3.5) s of stored imagery, dropping 0.5 s at each edge. This is offline epoch inference. The filter uses the rest of the same epoch only.
2. Estimate OAS covariance over 750 centered observations per sensor for Ma2022 and the synthetic control or 300 for Stieger. Fit the affine-invariant Riemannian tangent reference on source covariances, vectorize symmetric matrices with weighted off-diagonals and standardize from source moments. The full Ma2022 representation has 435 coordinates. With p retained Stieger channels the full dimension is p(p+1)/2. Fit source PCA by full SVD without whitening. Compare full, PCA 8 (primary), 4 and 16 (sensitivity). Skip k above centered numerical rank (largest singular value × max matrix dimension × machine epsilon). Report retained variance fraction and participation ratio (sum of eigenvalues squared as a whole divided by the sum of squared eigenvalues).
3. Fit one unweighted L2 logistic regression (C=1, intercept, lbfgs) per source representation. Compare identity (zero target data), translation (unlabeled prefix), rotation after translation (labeled prefix) using this same decoder. Target LR instead learns a fresh decoder from the labeled prefix in frozen source coordinates. It requires both classes.
4. Use nested prefixes of 8, 16 (primary), 32 total trials in file order. Evaluate each method on all remaining trials (own) and separately after 32 (common32). The gap for shorter prefixes in common32 is unused. test_start is zero-based. Both test classes are required for balanced accuracy (BA), the mean of the two recalls. Missing estimates stay blank with reasons. The identity prediction never uses calibration even though coverage is logged.
5. For rows x, translation gives x − mean(prefix) + mean(source). Rotation gives R(x − mean(prefix)) + mean(source). Let u and v be unit right-minus-left directions of prefix and source. Put c = u·v, s = ‖v − cu‖ and w = (v − cu)/s. For row coordinates (a,b) on (u,w), R returns (ca − sb, sa + cb), preserving the orthogonal complement. Thus u maps to v without reflection or scaling. This minimum-plane choice regularizes the underdetermined two-centroid problem. Require two trials per class on both sides. Norm ≤ 1e−10 is unavailable. For s ≤ 1e−10 use identity if coincident and reject opposite directions.
6. The calibration angle is in degrees. Test contrast cosines against the source before and after alignment are descriptive. Translation cancels in a contrast. Separately compute right minus left mean natural log band power in C3/C4 from the stored window before our decoder filter for Ma2022 or the prepared window for Stieger (Hann periodogram with constant detrending, integrated µV², mu [8,13), beta [13,30) Hz). Positive means higher right-trial power. These log ratios have no baseline and are not ERD. Repeated descriptors across methods refer to the same trials. Test labels enter scoring and description only. Any association with BA on the same suffix is exploratory.

## Read the original report

The ZIP contains a short README, manifest, sessions.csv (one row per pseudonym, day, dimension, budget, suffix and method), contrasts.csv and overview.png. No predictions, models, personal paths or raw signals are exported. Participant codes are stable study indices and should be treated as pseudonymous. The program checks ZIP integrity and size, reads both CSVs and recomputes the primary paired estimate and denominators before publication.

The primary contrast is rotation minus translation in BA percentage points at PCA 8, budget 16, own suffix. Other contrasts measure total gain over identity, rotation versus target LR, identity versus full identity and rotation gain versus full rotation gain. Common-suffix budget contrasts subtract budget 16 from 8 or 32. Each difference uses the intersection of eligible person-days across all terms. Average days within each person, then weight people equally. Absolute BA uses each method's available observations. Divide worse_people and worse_days by participants and days for deterioration frequencies. Exploratory percentile intervals resample participant means with replacement 2,000 times (seed 2022). No retrospective dimension selection.

The demonstration generates 64 balanced trials per day with noisy 11 Hz spatial patterns and day drift. Separate tests check pure noise and a class-dependent brief transient without simulated motor activity. Strong decoding may reflect consistent artifacts. Nothing here establishes cortical origin, equivalent thoughts, learning, plasticity or causal feedback effects.

</details>
