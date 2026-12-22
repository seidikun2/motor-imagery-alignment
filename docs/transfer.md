# Stieger 2021 · a shared beta direction

## Scope and stopping point

The [S3/S5 analyses](mechanisms.md) motivated a focused question. Does a direction learned from other people's beta activity distinguish left and right imagery in a participant excluded from training? We evaluate one mean template, one individual model and their fixed equal mixture. Beta was chosen after observing S5 results. All estimates here are exploratory, including those from people held out of model fitting.

| Main contrast | What it measures | Interpretation boundary |
|---|---|---|
| A. External beta BACC in S5 LR minus 50% | Transfer to a different person after unlabeled calibration | Above-chance decoding can reflect a common visual cue or artifact |
| B. External beta BACC for horizontal targets in S5 2D minus 50% | Transfer of the same axis across people and task contexts | A binary probe conditional on the instructed axis. This cannot measure four-class control |
| C. Mixed minus personal beta BACC in S5 LR | Incremental utility of the shared direction when a personal history exists | Positive transfer alone need not improve the individual model |

**Next decision.** A and B address generalization and C addresses use in an individual decoder. A result restricted to A supports a context-specific hypothesis. If C shows no clear benefit, keep the individual decoder as the practical reference. Compare the mixture descriptively with the earlier beta PCA16 baseline on common participants before considering a replacement. Above-chance pre-cue decoding warrants a timing and sequence audit. Inspect the spatial control before attributing a shared prediction to motor physiology. The time maps describe when the signal transfers. Do not select a winning window from them for another S5 test. Freeze one protocol and its baseline before accessing S7 or later. A future-session test in returning participants addresses temporal transfer. A claim about new populations requires an independent cohort.

## Run and recovery

```sh
bash scripts/overnight.sh --transfer "/path/to/dados_stieger"
```

The script runs the following command and appends progress to `results/stieger/transfer.log`. It requests temporary sleep inhibition on Linux when available. Leave the machine awake, drive mounted and terminal open.

```sh
uv run --locked python -m mi_alignment --simulate --transfer --stieger "/path/to/dados_stieger"
```

The launcher runs six synthetic participants first. The real run scans IDs 1–62 and only `S{id}_Session_{1..5}.mat`. At least two people must have a usable training day and at least one must have S5. Presence of S5 never determines eligibility as a donor. S1, S2, S3 and S4 are each optional. There is no interpolation across visits or substitution of a future day. S6 is unused. S7 onward remains reserved.

Real and synthetic reports have separate names and local checkpoint directories. Repeat the command after interruption. Training sessions are saved individually, then each S5 evaluation is saved against the full list of fitted sources. Altering a donor invalidates dependent evaluations. A partial report lists failures in `manifest.json`, exits with an error and retries failed inputs next time. Unavailable sessions are documented separately. A verified, finished report is reused. For changed inputs or software, use the direct command with a fresh `--output results/stieger/transfer-v2.zip`. Signatures use paths, sizes, modification times, code and package versions. They cannot detect content changes that preserve sizes and timestamps.

## Protocol

See [Stieger timing and tasks](stieger.md) and [the pre-feedback protocol](s3-s5.md). For training, use only task 1, horizontal left/right imagery (LR). Read S5 only after fitting the historical directions. Keep task 1 and task 3 (2D) separate, in original MATLAB cell order. Each trial is truncated to [−2, 2) s from the cue at 1,000 Hz. Require the expected clock, finite samples and varying channels. Fixed montage names include C3/C4 and O1/O2. Outcomes, artifact flags derived later in the trial, cursor hits and session-wide bad-channel lists do not select trials. File order is assumed to match acquisition.

S5 has an independent calibration prefix of 16 eligible trials per task. The predictor receives all 2D target types in order, including both-hands and rest trials. Only **after** computing scores on the entire suffix are targets 1 (right) and 2 (left) selected for evaluation. Both must occur for a score. A missing 2D condition still permits LR. Predictions use only the trial prefix before feedback and frozen parameters. This is a pseudo-online replay. No hardware latency or response to changed feedback is measured.

### Representation and alignment

1. Filter each trial forward from −2 s, resetting between trials. Use the same fourth-order 13–30 Hz Butterworth bandpass, 55 Hz anti-alias low-pass, decimation to 200 Hz and OAS covariance in [0.5, 2) s as in the earlier beta model.
2. For each training session use the mean covariance M of that session. For an S5 task use only its 16 calibration covariances. For every covariance C take the symmetric matrix logarithm of M^(-1/2) C M^(-1/2). Vectorize the upper triangle with a factor of √2 on off-diagonal entries. Subtract the mean feature vector of the same training session or calibration prefix. These are sensor-indexed coordinates with a local reference. Different recordings can retain different rotations. The same channel names and order are required across days and donors.
3. Fit one class-balanced L2 logistic regression per historical day in all coordinates, C = 1, zero intercept. Normalize the coefficient vector to length one. Positive signed scores favor the left hand. Average directions within each participant and normalize again. No session is chosen by its BACC.
4. For each test participant exclude every one of their days from the external template. Average one direction per remaining donor and normalize the result. Score the same S5 features with this direction, the person's own historical direction when available and a fixed 50/50 mean of the two scores. Predict left above zero and right otherwise. No target labels enter these operations. The two personal comparisons require matching historical data. Every fold records donor IDs.
5. The separate S3 reference reproduces the earlier beta pipeline with the S3 Riemannian mean, standardized tangent coordinates, unwhitened PCA16, logistic regression and prefix translation. Its affine score is stored in the original tangent coordinates for reuse. Individual principal component indices are never averaged across people.

The primary model performs sensor-level covariance normalization before projection. The earlier CORAL experiment aligned second moments **across trials** in the PCA space of one person. They answer different questions.

### Four controls and one descriptive map

- Train and evaluate an external beta model on [−1.5, 0) s to check decodability before the cue.
- Compare the main external model with identical processing in mu (8–13 Hz).
- Compare it with log-covariances referenced to the identity and centered the same way, isolating the effect of symmetric whitening.
- Refit the beta model after removing C3, C4, O1 and O2 before covariance estimation. For each held-out S5 LR trial compute beta ERD/ERS as 10 log₁₀(active power / baseline power) from a Hann periodogram in [0.75, 1.75) s and [−1.5, −0.5) s. Subtract each hand-by-run mean from both the reduced-model score and the left-minus-right sensor contrast. Compare within-person Pearson r for C3 − C4 versus O1 − O2. This tests covariation within a hand and run, beyond mean class differences. A stronger central association does not establish a cortical source. Volume conduction, reference and attention remain plausible explanations. The visits table also gives balanced ipsilateral minus contralateral ERD/ERS by band.
- For temporal generalization, train seven one-second beta directions at starts −1.5, −1, 0, 0.25, 0.5, 0.75 and 1 s. Test every direction at all seven starts in each task, with window-specific normalization. No additional p-values, selection or trial-count inflation. These windows overlap.

## Inference and files

Each person contributes once per contrast. BACC is the average of both hand recalls in percent. Model differences are paired on the same suffix and expressed in percentage points. ROC AUC measures ranking. Two-sided sign flips of participant differences are conditional on fitted directions, assuming independent symmetric differences under the null. Enumerate up to 49,999 assignments, otherwise draw 49,999 with the plus-one correction. Holm correction uses the three primary contrasts together and the four LR controls separately. Fewer than three usable participants yields no test. Overlap of training cohorts limits unconditional interpretation of the p-values.

Primary pointwise 95% intervals use 10,000 participant bootstrap draws. A single ID count applies to all of that person's visits and both donor and recipient roles. Rebuild the external direction in each draw, excluding every copy of the evaluated participant, and recompute the decisions and mixture. Multiplicities weight the target average. Omit folds lacking a usable external direction and record the number of valid draws. Cached linear projections and the donor Gram matrix make this equivalent to refitting the mean directions. Additional conditional intervals and control intervals hold templates fixed. A null result does not establish equivalence.

Open `results/stieger/transfer.zip` and read `README.md`. Figures are available in PDF, editable SVG and 600 dpi PNG. The tables include `folds.csv` (donor audit), `visits.csv` (coverage and physiology), `scores.csv` (per-person decisions summarized by method), `cohort.csv` (absolute means), `paired.csv`, `statistics.csv` and `temporal.csv`. The control is `transfer-simulation.zip`. Synthetic signals exercise the software only. Keep pseudonymous data private. Local `.parts` directories contain fitted directions and trial-level scores and labels for resampling. These and raw EEG are excluded from the ZIPs.
