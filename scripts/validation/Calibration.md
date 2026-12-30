# Individual calibration across days

**The primary comparison tests whether covariance alignment improves balanced accuracy over feature centering during MI-12 bar feedback.** Both methods use the same eight unlabelled observations from the new block. This exploratory study reuses participants and previously analysed recordings. All comparisons below precede the new fits. Training and bar feedback remain separate. No clinical threshold or online benefit is assumed.

## Recording validation

Run `python3 scripts/study.py --calibration` from the project root. Keep the companion checkout, matched Round 4 cache, WAP index and original recordings available. The [native protocol](README.md) defines the header, gain, marker, montage and ledger checks. We reuse its reader and endpoint extension for the waveform check. The original roster covered the common observations in the first 80% of paired dates. This limits generalization. Resuming uses a distinct calibration cache because older quality thresholds used more than eight trials.

MI-12 uses the 14 specified channels, one second from 0.25 to 1.25 s after marker 781. That marker does not verify physical feedback onset. We compare native and cached waveforms on common finite unrepaired trials. All MI-12 classifiers use native task windows. The upstream membership and repair checks include an epoch ending 1.50 s after marker 781. This prevents a real-time claim even for decisions using only earlier samples. We reject exact copies of fitted source epochs in a target recording. We require matching original samples, classes, order and timing across all four ledgers. Repaired trials, flat or nonfinite signals and later exact duplicates are excluded. Recording-level amplitude and timing checks cannot establish physical gain, motor intent or absence of muscle activity.

Public hand data use the existing seven-channel trial archives at 200 Hz. Public leg data use nine channels at 200 Hz. Both use the archived 2–3 s task interval. We retain upstream eligibility, use the stored sequence of retained trials and never pool cohorts. A public visit index need not represent a calendar day. Zuo codes remain A/B. IMU-MI_A cannot contribute a later visit if only one is available. Order controls use the original cue index in MI-12 and the available sequence index elsewhere.

## Calibration and test trials

We use the most recent eligible earlier training day for that person, montage and sampling rate. MI-12 feedback uses an earlier Trn1 source even if the current date also has training. Public sources always come from the same cohort. Each source supplies the first ten retained observations per class. We evaluate two distinct conditions.

1. **From the first trial.** A frozen decoder scores structurally valid trials without estimating any target statistic for prediction or applying the target range limits. Upstream eligibility still applies. This is retrospective replay.
2. **Matched later trials.** We estimate per-channel log peak-to-peak limits on valid entries among the first eight ledger rows, requiring six. Limits are the median ± five normal-scaled median absolute deviations with a 0.1 scale floor. We use the first eight retained observations, record the number of cues needed, then score all remaining observations. Each evaluation needs two observations of each class in its test set. No test label determines calibration length. The fixed decoder on this same subset isolates adaptation from the change in trial composition. In **budgets**, source and prefix spans run from position one through the last observation used. For native data, elapsed seconds run from the first selected cue to the end of the eighth accepted window. These are elapsed acquisition times, excluding computation.

We subtract the channel mean and apply a fourth-order 8–30 Hz Butterworth filter forward and backward inside each window. One decision requires the entire second. Estimates use trace-normalized OAS covariance and the tangent map at identity, giving 105 coordinates for 14 channels. We standardize features on training observations only and fit L2 logistic regression with C = 1.

| Method | Current labels | Operation |
|---|---:|---|
| fixed | 0 | Earlier model unchanged on the common test trials |
| center | 0 | Translate tangent features by the earlier mean minus the current calibration mean. With a fixed linear score this changes only its intercept. |
| align | 0 | Map current covariances to the earlier training mean before tangent projection. Use the same fitted decoder. |
| intercept | 8 | Keep earlier weights. Choose one score offset so the average predicted probability matches prevalence across 20 earlier and eight current labels. |
| refit | 8 | Refit the scaler and decoder on the same 28 examples. |
| order | 8 | Fit logistic regression on position and parity alone using the same observations. |
| fbcsp | 8 | Filter-bank CSP variant with four supervised log-variance filters per band (8–13, 13–20, 20–30 Hz), OAS covariance, Euclidean means and logistic regression. No feature selection. |
| eegnet | 8 | Braindecode EEGNet, 200 samples at 200 Hz. Standardize channels on training samples. Average logit differences from seeds 42–44 after 12 full-batch AdamW updates (learning rate 0.001, weight decay 0.01) with cross-entropy. |
| cb, cb_random | 8 | Frozen CBraMod versus an identical frozen random encoder. Same 200 Hz motor-band input and logistic probe. The companion extension supplies the checkpoint and random seeds. The comparison uses the first initialization. Two additional initializations are reported descriptively. No fine-tuning. |

> **Covariance alignment.** Let S be the arithmetic mean of source training covariances and T the mean of the eight target covariances. We form A = S¹ᐟ² T⁻¹ᐟ² using symmetric matrix roots. Each target covariance C becomes A C Aᵀ. The calibration mean then equals S by construction. The held-out contrast and classification scores test whether this is useful.

## Physiology and representation

For MI-12, fixation spans −1.10 to −0.10 s relative to cue 769/770. A missing or invalid baseline excludes that pair from power estimates. The reader also requires continuity of annotations through the task. Following the event-related power convention of Pfurtscheller and Lopes da Silva (1999), for each channel compute 10 log₁₀(task variance / fixation variance) in μ (8–13 Hz) and β (13–30 Hz). Negative values indicate lower task power. Summarize held-out trials by side, averaging within a block and then within a person. Midline markers use FCz, Cz and CPz. Require two baseline pairs per side for the early markers and two for each reported side in the held-out maps. No verified end of imagery is available to measure post-imagery rebound.

The pre-cue μ measure is a spectral contrast in dB. A one-second Hann periodogram compares mean 8–12 Hz density with the mean of the 5–7 and 13–15 Hz densities. Adjacent bands may also contain neural activity. The split cosine compares right-minus-left centroid contrasts in tangent space. Use the first and last m observations within each class from the eight calibration trials, where m is half the smaller class count rounded down. Require at least two observations per class. These disjoint sets can interleave in time. The between-day cosine compares the source contrast with the held-out contrast before and after alignment. Held-out labels serve only to describe geometry. Neither cosine estimates intrinsic dimensionality.

## Inference and interpretation

BACC is the mean of class recalls, reported as a percentage. Differences are percentage points (pp). Within-block ROC area (AUC) measures ranking. We average block differences within each person before giving each person equal weight. Pointwise 95% percentile intervals use 10,000 participant bootstrap samples. Two-sided sign flips assume symmetry of independent participant differences. Enumerate up to 49,999 patterns, otherwise sample 49,999. Use Holm within each stated family and dataset, retaining unavailable contrasts in family size. Fewer than three people yield descriptive estimates only. Individual changes of at least ±10 pp are descriptive. No power or equivalence claim follows from a null result.

The MI-12 bar comparison of align minus center is primary. Training and public counterparts are exploratory. We also compare alignment to fixed predictions, refit to intercept and alignment, and refit to order. AUC, model comparisons, geometry, forecasting and sensitivity analyses are separate families. The strict sensitivity requires every training and calibration observation and the selected test observations to satisfy the nominal 200 µV filtered limit and ≤5% samples at signal extrema, with no recording limit violations. The muscle sensitivity requires a verified negative local report. These subsets can differ from the main analysis.

To forecast later BACC, fit expanding, person-specific ridge models (standardized inputs, α = 1) to complete transitions between consecutive evaluated blocks of the same task. The baseline uses previous refit BACC. The extended predictor also uses the previous block’s μ spectral contrast, μ and β power changes and split cosine. Separately, compare history with and without μ spectral contrast, and the extended predictor against history plus split cosine. All three comparisons use the same complete observations and one Holm family. Require five earlier complete transitions and evaluate identical subsequent targets. Positive reduction in absolute error favors the extended model. The earliest predictions are exploratory in short histories.

## Audit

Open Results.xlsx and inspect coverage, status, quality and issues before interpreting effects. The archive includes machine-readable tables, the protocol, bilingual PDFs and editable SVGs. A missing method has no estimate. The full trial ledger and caches stay in calibration.parts. Keep all outputs private. The manifest identifies software, checkpoint and measurement versions. A run with missing required MI-12 comparisons writes diagnostics and returns status 2. Run `uv run --locked python -m unittest discover -s scripts/validation` for the synthetic checks.


## Reference

Pfurtscheller G, Lopes da Silva FH (1999). [Event-related EEG/MEG synchronization and desynchronization. Basic principles](https://pubmed.ncbi.nlm.nih.gov/10576479/). Clinical Neurophysiology. The operational bands, baseline, log ratio and eligibility rules above are study choices.
