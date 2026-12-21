# Stieger · mechanisms of within-person S3 → S5 transfer

Run from the project root on Linux with the external drive mounted.

```sh
bash scripts/overnight.sh --mechanisms "/path/to/dados_stieger"
```

The launcher requests temporary sleep inhibition when supported and appends progress to `results/stieger/mechanisms.log`. Keep the terminal open. The equivalent direct invocation is

```sh
uv run --locked python -m mi_alignment --simulate --mechanisms --stieger "/path/to/dados_stieger"
```

A limited diagnostic run can add `--limit 3 --output results/stieger/check-mechanisms.zip` to the direct command. The limit refers to IDs. Neither previous reports nor additional sessions are needed.

## Scope

This is an exploratory follow-up. Earlier S3/S5 observations motivated these comparisons. S5 measures transfer to another session in the same person. Future validation requires freezing the analysis before accessing S7 or later.

- File discovery, fingerprints and loading request only sessions 3 and 5 for IDs 1–62. Examples are `S1_Session_3.mat` and `S1_Session_5.mat`. The [replay protocol](s3-s5.md) documents the reader, horizontal task, six ordered runs, time grid, electrodes, eligibility and feedback boundary. Both visits must use the same montage. Trials have instructed right (1) or left (2) targets. The cursor outcome never selects trials.
- For every trial the reader keeps only the interval from −2 s to just before +2 s relative to cue onset. The causal filter restarts for each trial. The broadband reference uses a fourth-order 5–35 Hz Butterworth filter, 55 Hz anti-alias filter, decimation to 200 Hz and samples from 0.5 to <2 s. The trial representation is an OAS covariance in the standardized Riemannian tangent space fitted on S3. The reference decoder uses the first 16 unwhitened principal components and logistic regression with C = 1.
- Each S5 feature vector depends only on its own observed prefix and frozen S3 parameters. The code batches these independent operations. It estimates calibration parameters from the first 16 eligible S5 trials without labels, freezes them and evaluates trials 17 onward. Under a complete schedule that gives 134 decisions per person. Scoring uses labels after the predictions are fixed. This is a pseudo-online analysis, with no intervention on the original feedback or measurement of hardware latency.

## Three primary questions

### A. Can S3 alone forecast S5 performance?

Before loading S5, fit a fresh reference and decoder on the first three horizontal runs of S3. Treat runs 4–6 as a new visit. Estimate the shift on their first 16 trials and measure balanced accuracy (BACC) on the remainder. Use this numerical percentage directly as the forecast of translated S5 BACC. The S5 decoder itself uses all of S3 for training.

The primary statistic is Spearman correlation across participants between this forecast and translated S5 BACC. Absolute error measures accuracy in percentage points. A descriptive comparison predicts the average of the other available participants' S3 forecasts. Neither forecast is trained on S5 outcomes. The ranking of final BACC and the ranking of benefit from translation are distinct endpoints.

The S3 cosine compares right-minus-left contrasts in the early-run coordinates, using the training trials and the late S3 evaluation suffix. A null contrast or fewer than two trials of either class makes the cosine unavailable. Other S3 indicators are unadapted BACC across all late trials and balanced lateralization (ipsilateral minus contralateral response) over the whole session. Missing S3 split estimates leave other usable comparisons intact.

### B. Which information contributes to discrimination?

Compare two four-feature logistic models using ERD/ERS at C3/C4 versus O1/O2. Each model uses the two electrodes and two bands. The primary effect is central minus posterior translated BACC. For each channel, use 10 log₁₀(active power / baseline power) in mu [8, 13) and beta [13, 30) Hz. The raw signal windows are [0.75, 1.75) s and [−1.5, −0.5) s. Use a Hann periodogram and integrate the frequency bins. No hand label is needed to compute these inputs. The instructed hand is used separately for the S3 lateralization diagnostics.

All twenty representations below receive separate S3 fits, both unchanged and translated predictions and the same S5 evaluation suffix. Standardization, tangent references and PCA are fitted solely on training data.

| Family | Inputs | Count |
|---|---|---:|
| Regional ERD/ERS | Central and posterior, each with mu + beta, mu only, beta only or both with alternate baseline [−1, 0) s | 8 |
| Sensor exclusion | Re-estimate broadband OAS and the tangent model after removing C3/C4 or O1/O2 | 2 |
| Channel relationships | Broadband log variances, instantaneous pairwise Pearson correlations, or both | 3 |
| Frequency bank | All four bands, without mu, without beta, mu + beta, outer bands, mu only or beta only | 7 |

The bank uses independent causal 5–8, 8–13, 13–30 and 30–35 Hz filters, each with its own OAS covariance and tangent reference. Concatenate retained bands before fitting PCA. ERD/ERS uses all two or four standardized features. The remaining models use up to 16 components, limited by source rank. The full broadband reference always requires 16. A positive `mu_removed` means that removing mu reduced BACC. Positive `central_omission` means removing C3/C4 cost more than removing O1/O2.

Ablations compare refitted pipelines. Correlated channels, overlapping filter responses, feature dimension, visual attention and artifacts limit physiological attribution. A posterior control can contain hand information. These comparisons cannot establish cortical origin, functional connectivity or causal effects of training.

### C. Is there a benefit beyond shifting the decision threshold?

Use the same S3 model and the same S5 trials in each comparison. Let m₃ denote the S3 feature mean and m₅ the unlabeled calibration mean. For decision score f, compare four operations.

| Method | Operation |
|---|---|
| Original | f(x) |
| Threshold | f(x) + mean of f on S3 − mean of f on the calibration prefix |
| Translation | f(x + m₃ − m₅) |
| CORAL | f((x − m₅) C₅^(−1/2) C₃^(1/2) + m₃), with row vectors in PCA16 |

For a linear decoder the threshold correction equals the weight vector dotted with the shift. The program compares margins to numerical tolerance and reports disagreements. This identity holds for both logistic models. The RBF SVM can respond differently to a feature translation and a constant score shift. The full-space logistic model and SVM use the standardized tangent coordinates with no PCA and C = 1. The SVM uses gamma scale fitted on S3.

The primary effect is CORAL minus translation in BACC for logistic PCA16. CORAL aligns regularized second moments in addition to the means. C₃ and C₅ are OAS covariances of feature vectors from S3 and the S5 prefix respectively. Symmetric square roots use an eigenvalue floor of 10⁻¹⁰ times the largest eigenvalue. A zero covariance suppresses that CORAL estimate. ROC AUC checks whether score ordering changes. The 32-trial sensitivity uses the same suffix from trial 33 for both calibration budgets. A missing class on this shorter suffix skips those comparisons only. No supervised target rotation or model selection uses S5 labels.

## Inference and reporting

The participant is the resampling unit. Use complete pairs per contrast. Each participant has the same weight. For rank tests, round accuracy percentages and gains to ten decimal places to avoid breaking ties through floating point noise. Intervals are pointwise 95% percentiles of 10,000 bootstrap draws. Tests are two-sided, using rank permutation for correlations and sign flips for mean differences. Enumerate up to 49,999 assignments exactly, otherwise use 49,999 random assignments with the plus-one correction. Sign flips assume independent participants and symmetric differences under the null. Fewer than three complete observations or constant ranks leave a test unavailable.

Holm adjustment applies separately to the three primary questions and eight secondary tests. The secondary family comprises S3 cosine versus aligned S5 BACC, loss after removing mu or beta, relative cost of central versus posterior omission, adding correlations to power, translation versus original BACC, CORAL versus translation AUC and RBF translation versus threshold BACC. Other estimates are descriptive. Inspect `family`, `n`, `seed`, `boot_valid`, `p` and `p_holm` in `statistics.csv`. An interval spanning zero does not prove equivalence.

| File in `results/stieger/mechanisms.zip` | Contents |
|---|---|
| `README.md`, `figures/primary.*` | Portuguese summary and three main results, in PDF, editable SVG and 600 dpi PNG |
| `figures/source.*`, `features.*`, `alignment.*` | Additional estimates with sample sizes, intervals and adjusted tests |
| `visits.csv`, `forecast.csv` | Visit counts, cursor metadata, S3-only indicators and split sizes |
| `alignment.csv`, `checks.csv` | BACC, AUC, recall by hand, one-class predictions, score checks and shrinkage |
| `ablations.csv`, `cohort.csv` | Feature-level outcomes and absolute group means |
| `paired.csv`, `statistics.csv` | Participant-level contrasts, forecast errors and statistical estimates |
| `manifest.json` | Study settings, software, input signature, missing pairs, failures and checksums |

The six synthetic participants in `mechanisms-simulation.zip` are a separate software control. Keep pseudonymous results private. There is no raw EEG, trial table or local data path in the ZIP. Progress is saved per participant in `mechanisms.parts` or `mechanisms-simulation.parts`. Repeat the command to resume. A changed code version, environment, dataset path, session size or modification time may require a fresh output name. See the [recovery notes](s3-s5.md#recovery). A partial report signals failure and is retried on the next run.
