# Signal validation, longitudinal change and decoding

Run `bash scripts/overnight.sh --learning` from motor-imagery-alignment. Start with **Study.pdf**, then **coverage**, **issues** and **checks** in **Results.xlsx**. The figures show fixed comparisons with sufficient support. The workbook includes sensitivity analyses and counts. This is exploratory offline replay on previously examined cohorts.

## Study population

Keep each task and dataset separate. MI-12 Trn1 and BarTrn1 can include the same people. The Round 4 selection covers the first 80% of paired dates per person, rounded down. Visit index measures order, not elapsed time. Analyses use consecutive eligible visits within the same task. They can skip dates.

| Cohort | Window | Interpretation |
|---|---|---|
| MI-12 training and bar feedback | 14 channels, 250–1,250 ms after 781 | Left versus right leg. The first visible feedback frame is unknown. |
| Stieger, OpenBMI, BNCI 2a, Zhou, Farabbi | Seven channels, 2–3 s after target | Left versus right hand. Farabbi run order and scale require independent checks. |
| Zuo, IMU-MI_A | Nine channels, 2–3 s | Zuo uses A/B because anatomical labels conflict. IMU-MI_A has fixed cue order and a single visit. Pre-event references are unverified. |

All epochs are one second at 200 Hz. Preserve the study split and original trial order. Exclude duplicates, nonfinite or flat traces. Fit per-channel log10 peak-to-peak limits on intact early trials only, median ±5 normal-scaled MADs with a scale floor of 0.1. Require three trials per side in each half. **coverage** counts trials before screening, retained trials, and late test trials in eligible blocks. Strict counts additionally exclude repairs and ranges above 200 nominal µV. The main analysis uses relative screening. Selection and bidirectional filtering prevent a claim of real-time performance.

## MI-12 signal validation

1. Require agreement on trial keys, labels, order and delay across the four Round 4 windows. Check the 250 ms cache against the retained study epochs and original positions. Rejected placeholders never enter a fit. Match the native samples to 769/770, 781, side and original position. The −1.1 to −0.1 s pre-cue interval requires a compatible 786 fixation and an unbroken event sequence. **baseline_trials** counts event eligibility, before signal screening.
2. For supported GDFs, compare header-scaled digital samples with MNE in µV and count samples at or outside digital limits over the recording. Record any assumed channel template. A file conversion check does not establish amplifier gain or electrode placement. No automatic rescaling. FIF lacks this independent digital check.
3. Compare the largest channel peak-to-peak range on the same finite trials before relative screening. Stages are native, cached common-average 0.1–75 Hz with 50/60 Hz notches and up to two repaired channels, and additional 8–30 Hz filtering. **validation** reports trial totals for counts and quartiles across blocks. Repeated extrema flag a channel with over 5% of samples at its minimum or maximum. Neither this flag nor a 200 µV excursion diagnoses clipping.
4. **checks** distinguishes mismatches from unavailable evidence. A confirmed mismatch of cache, timing or header excludes the block before constructing histories. Unverified blocks can contribute to exploratory estimates and are counted separately. Without synchronized display logs, the bar condition cannot establish pre-feedback retention.

**controls** compares balanced accuracy (BACC, mean class recall in percent) with 50%. Controls include cue-window power, position and parity, high-frequency power (35–44 Hz) and auxiliary channels when available. High-frequency power is nonspecific. **order_matched** and **order_balanced** use identical eligible observations, first with ordinary scores and then with equal weight per side × cue parity cell. **no_report** restricts to reviewed participants without reported muscle use when available. This cannot exclude muscle contamination. No expert label is assigned.

## Longitudinal electrophysiology

Use log power in fixed sensor coordinates, without fitted rotations, alignment or PCA. Hann spectra have 1 Hz bins, mu 8–12 Hz and beta 13–29 Hz. For each half, subtract the class 1 mean from class 0 in dB. Give each class equal weight. In the formulas below ⟨x,y⟩ is the dot product divided by channel count.

| **retention** row | Estimator and interpretation |
|---|---|
| h4 | A and B are early contrasts from the first two dates. T and R are early contrasts from consecutive later dates. Average [⟨T−A,R−B⟩ + ⟨T−B,R−A⟩] / 2 across pairs. Positive values indicate recurring change, including possible amplitude change. |
| h3 | A and B use the early and late halves of one first date. Shared day effects can inflate this sensitivity. |
| h4_axis | ⟨A,B⟩⟨T,R⟩ − [⟨A,T⟩⟨B,R⟩ + ⟨A,R⟩⟨B,T⟩] / 2. Its expectation is zero for a fixed direction with varying gain and independent centered errors across dates. A weak reference limits interpretation. |
| separation, dispersion | Early × late contrast product and mean within-class variance over channels, classes and halves. Negative cross-products are possible. Dispersion levels are descriptive. |
| change, drift | Early × late products of between-visit changes in class contrast and class midpoint, respectively. |
| slope, next_power | Theil–Sen slope over at least three visits. Partial Spearman correlation with next eligible power BACC, adjusting for current BACC and visit index, requires six visit pairs per participant. |

Parity sensitivity uses complete early cells on all four dates, preserving the original windows. **fixed_axis** compares observed means with 2,000 simulations. Each person's average late contrast supplies a fixed direction for each band. Project each early contrast onto that direction, retaining the signed amplitude. Center early residuals by visit and class, scale each by 1/√[n(n−1)] with the class sign, and flip a common random sign per adjacent trial pair across channels and bands. Reuse each simulated date in every overlapping comparison. The central 95% simulation range is conditional on this model. It is neither a confidence interval nor a test of learning. Serial drift, changes in strategy and feedback remain possible explanations. Late observations used here never inform decoder selection on that date.

## Decoder validation

Use training-only standardization and L2 logistic regression (C = 1, maximum 2,000 iterations). **power** concatenates log mu and beta power. **oas** uses fourth-order bidirectional Butterworth filtering at 8–30 Hz, oracle approximating shrinkage covariance divided by trace, and pyRiemann tangent coordinates at identity. **diagonal** retains log marginal variances of that same normalized covariance. All paired methods score the same held-out late trials.

| **label_budget** | Current labels | Previous labels | Reference |
|---|---:|---:|---|
| mixed, 6 | 4 | 2 | 6 current |
| mixed, 12 | 6 | 6 | 12 current |
| previous, 6 or 12 | 0 | 6 or 12 | Same total, all current |
| mixed versus current6 | 6 | 6 | 6 current, holding new calibration fixed |

Take the first available balanced labels in each source. Previous late trials are available only on later visits. The acquisition cost can exceed the nominal label count. At fixed total, require complete current, previous and mixed fits. The final row tests adding history and labels together.

**decoder_selection** compares within-person selection rules, starting after one complete prior visit per panel. Use the model with highest weighted mean earlier BACC, breaking ties by listed order. **history** weights all earlier visits equally. **quality** adds similarity of the median and IQR of 20 log10 peak-to-peak range across channels and the six early calibration trials. **physiology** additionally weights reference-relative lateral mu and beta changes and, where available, midline changes. MI-12 uses FC1/2, C1/2, CP1/2 and FCz/Cz/CPz. Hand lateralization uses C3/C4. The selector excludes full-half Laplacian markers and late geometry.

For each weighting step multiply by 1 / [1 + mean((difference / scale)²)] with fixed scales of 6 dB for quality and 1 dB for physiology. Preserve the total weight of comparable earlier visits. Each step needs a finite current profile and two comparable earlier profiles. Otherwise retain the preceding weights. Compare physiology against quality to assess incremental value. Check **profile_people**, **profile_visits**, **switch_people** and **switch_pct**. **choices** lists how often each rule selected each model. The parity sensitivity reweights the same decisions on visits with complete cells for every panel member. The archived CBraMod probe lacks parity scores, so this sensitivity is unavailable in its panel. The estimand includes fallback visits. A selector that never uses physiology provides no evidence of its utility.

- **six** uses power, OAS and diagonal. **six_net** adds a frozen CBraMod logistic probe.
- **pool** uses power and OAS on a larger common sample. Include up to 24 trials per class from the current early half and each of the last three eligible visits, at least 24 labels total. **pool_net** adds EEGNeX and EEGConformer trained for 12 epochs with AdamW, averaging scores over three seeds. Panels use complete visits. Compare models inside each panel.
- **benchmarks** keeps study comparisons separate. Euclidean alignment whitens full covariance with separate source and target means. Frozen CBraMod uses random controls. UBM uses archived predictions with their original training sets, which can include now-excluded blocks. Previous-to-training, same-date training-to-feedback and leave-one-person-out designs differ in training cost. Same-date chronology is unverified. No UBM model enters the selector.

## Statistical analysis and reproducibility

Average differences within person, then weight people equally. Report differences in percentage points (pp), medians and counts gaining or losing ≥10 pp. This magnitude is descriptive. Use two-sided participant sign flips, exact when feasible or 49,999 draws, and pointwise 95% percentile intervals from 10,000 participant bootstrap samples. Seed 731125. No inferential tests below three people or for overlapping leave-one-person-out training.

Holm correction applies within dataset, task, sample and family. The workbook records family sizes. Separate families cover controls, persistence, geometry, trends, next-visit associations, parity, 15 label comparisons, each selection panel and the original benchmark families. Missing tests keep their slots. The study is exploratory across families and cohorts.

The original study cache checks software, input content, splits, donor cohort and model signatures. **extracted** counts calls to the visit reader, including ineligible or failed reads. **refits** counts participant replays recomputed on a miss. New matched fits have a separate cohort checkpoint. Rerun the same command to resume. Preserve the input drives and both local caches. Keep individual CSVs, logs, model checkpoints and the small-cohort report private.
