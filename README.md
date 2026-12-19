# motor-imagery-alignment

Does compact EEG retain left versus right hand information across days, and does supervised rotation improve decoding beyond marginal translation? This is a within-person development study with a calibrated user. It does not reproduce an earlier experiment.

## Run v0.1.3

Install [uv](https://docs.astral.sh/uv/) and use Python 3.11–3.13 (tested on 3.12). From the repository root, install the locked environment and run the offline tests.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
```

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

## Input evidence and outstanding checks

- [Ma et al., Scientific Data (2022)](https://doi.org/10.1038/s41597-022-01647-1), [Figshare v1](https://doi.org/10.6084/m9.figshare.19228725.v1), [MOABB documentation](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Ma2022.html).
- Implementation evidence comes from the [MOABB EDF loader](https://github.com/NeuroTechX/moabb/blob/5e2a92197a18c6d97cee7c9e3595173b2bdb5c44/moabb/datasets/ma2022.py) and [fixture](https://github.com/NeuroTechX/moabb/blob/develop/moabb/tests/test_ma2022.py). MOABB reports CC BY 4.0, 25 people, five separate days, randomized design, 100 planned trials/day, 74–100 retained and 11,988 total. These are published metadata, not measurements from this run. MOABB reports manual confirmation of >100 µV rejection, baseline correction and 0.5–40 Hz FIR preprocessing before release. Acquisition used M1 reference and AFz ground. We preserve the stored reference.
- Direct access to the paper and Figshare metadata was blocked during implementation. Only synthetic EDF fixtures have been read. Verify the local deposit revision, license, reference, calibration, exclusion records and event provenance before interpretation. DatasetVersion is recorded if numeric and available. BIDSVersion describes a format, not a dataset revision. MATLAB archives are unsupported. No MOABB installation or automatic fetch is required.
- Expect `sub-001/ses-01/eeg/sub-001_ses-01_task-motorimagery_{eeg.edf,channels.tsv,events.tsv}` with zero-padded IDs. Sessions 01–04 only. EDF physical samples in V or µV are converted to µV. The 32 labels are listed in data.py. We use 29 channels in a fixed order, dropping F3, T6 and A2 globally because MOABB reports missing calibrations affecting these channels in some sessions. Other bad flags on retained channels, mismatched labels, unknown units, nonfinite data and unexpected window layouts make the session unavailable. No interpolation or additional trial rejection.
- Each retained imagery window contains 1,000 samples at 250 Hz. The EDF concatenates discontinuous 4 s windows. The loader reads labels from events.tsv (1 left, 2 right), checks onset, duration, optional sample indices and code consistency, and never reconstructs events or sorts by label. The MOABB EDF loader also reads sidecar events and marks epoch boundaries. The full trial lengths reported by the protocol and sidecar differ. Neither preparation nor a pre-cue baseline can be recovered here.
- File order is **unverified as acquisition order**. Counts of label switches and flags for a single contiguous block per class expose obvious class concatenation. Interleaving alone cannot prove chronology. Treat all splits as offline file-order simulations. Evidence linking retained trial indices to original acquisition is required for a sequential claim.

## Fixed analysis

Day 1 is the only source. Days 2, 3 and 4 are independent targets. A missing source prevents transfer for that person. There is no day substitution, random cross-validation or access to day 5.

1. For each epoch independently apply a fourth-order 8–30 Hz Butterworth bandpass (SOS, forward and backward, odd extension by 27 samples). Keep [0.5, 3.5) s of stored imagery, dropping 0.5 s at each edge. This is offline epoch inference. The filter uses the rest of the same epoch only.
2. Estimate OAS covariance over the 750 centered observations per sensor. Fit the affine-invariant Riemannian tangent reference on source covariances, vectorize symmetric matrices with weighted off-diagonals and standardize from source moments. The full real representation has 435 coordinates. Fit source PCA by full SVD without whitening. Compare full, PCA 8 (primary), 4 and 16 (sensitivity). Skip k above centered numerical rank (largest singular value × max matrix dimension × machine epsilon). Report retained variance fraction and participation ratio (sum of eigenvalues squared as a whole divided by the sum of squared eigenvalues).
3. Fit one unweighted L2 logistic regression (C=1, intercept, lbfgs) per source representation. Compare identity (zero target data), translation (unlabeled prefix), rotation after translation (labeled prefix) using this same decoder. Target LR instead learns a fresh decoder from the labeled prefix in frozen source coordinates. It requires both classes.
4. Use nested prefixes of 8, 16 (primary), 32 total trials in file order. Evaluate each method on all remaining trials (own) and separately after 32 (common32). The gap for shorter prefixes in common32 is unused. test_start is zero-based. Both test classes are required for balanced accuracy (BA), the mean of the two recalls. Missing estimates stay blank with reasons. The identity prediction never uses calibration even though coverage is logged.
5. For rows x, translation gives x − mean(prefix) + mean(source). Rotation gives R(x − mean(prefix)) + mean(source). Let u and v be unit right-minus-left directions of prefix and source. Put c = u·v, s = ‖v − cu‖ and w = (v − cu)/s. For row coordinates (a,b) on (u,w), R returns (ca − sb, sa + cb), preserving the orthogonal complement. Thus u maps to v without reflection or scaling. This minimum-plane choice regularizes the underdetermined two-centroid problem. Require two trials per class on both sides. Norm ≤ 1e−10 is unavailable. For s ≤ 1e−10 use identity if coincident and reject opposite directions.
6. The calibration angle is in degrees. Test contrast cosines against the source before and after alignment are descriptive. Translation cancels in a contrast. Separately compute right minus left mean natural log band power in C3/C4 from the stored window before our decoder filter (Hann periodogram with constant detrending, integrated µV², mu [8,13), beta [13,30) Hz). Positive means higher right-trial power. These log ratios have no baseline and are not ERD. Repeated descriptors across methods refer to the same trials. Test labels enter scoring and description only. Any association with BA on the same suffix is exploratory.

## Read the report

The ZIP contains a short README, manifest, sessions.csv (one row per pseudonym, day, dimension, budget, suffix and method), contrasts.csv and overview.png. No predictions, models, personal paths or raw signals are exported. Participant codes are stable study indices and should be treated as pseudonymous. The program checks ZIP integrity and size, reads both CSVs and recomputes the primary paired estimate and denominators before publication.

The primary contrast is rotation minus translation in BA percentage points at PCA 8, budget 16, own suffix. Other contrasts measure total gain over identity, rotation versus target LR, identity versus full identity and rotation gain versus full rotation gain. Common-suffix budget contrasts subtract budget 16 from 8 or 32. Each difference uses the intersection of eligible person-days across all terms. Average days within each person, then weight people equally. Absolute BA uses each method's available observations. Divide worse_people and worse_days by participants and days for deterioration frequencies. Exploratory percentile intervals resample participant means with replacement 2,000 times (seed 2022). No retrospective dimension selection.

The demonstration generates 64 balanced trials per day with noisy 11 Hz spatial patterns and day drift. Separate tests check pure noise and a class-dependent brief transient without simulated motor activity. Strong decoding may reflect consistent artifacts. Nothing here establishes cortical origin, equivalent thoughts, learning, plasticity or causal feedback effects.
