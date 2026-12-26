# Motor imagery across visits

This exploratory analysis tests whether a measured change in EEG precedes better decoding, whether alignment improves transfer, and whether selecting a classifier from past visits improves performance on a later visit. Earlier results informed these choices. Independent replication is still required.

## Reading the results

Start with **coverage**, **issues** and **focus** in Results.xlsx. Read positive differences as gains in percentage points (pp) over the named reference. Check the participant count, mean, median, 95% interval and percentages gaining or losing at least 10 pp. This magnitude is a descriptive benchmark. It has no established clinical meaning.

| Focus | Contrast | Interpretation |
|---|---|---|
| Electrophysiology | Earlier beta change and next eligible visit BACC, adjusting for current BACC and visit index | Mean within-person partial Spearman correlation. Midline change for MI-12 and local Laplacian lateralization for hands. The two provisional leg datasets use split-half cosine because their references are unverified. |
| Alignment | Euclidean alignment minus unaligned previous-visit OAS | Effect of adapting the covariance reference to a new visit. |
| Classifier validation | A pipeline chosen on earlier visits minus fixed log power | Value of individual selection under chronological replay. |

A missing test means insufficient support. A model's mean in **accuracy** can cover different visits. Use **effects** for comparisons. Different calibration budgets, tasks and datasets stay separate. **profiles**, **physiology**, **associations**, **followup**, **choices** and **sensitivity** describe heterogeneity. **encoder_** tables refer to earlier evaluations with their original designs.

## Data and signal quality

| Source | Epoch and channels | Scope |
|---|---|---|
| Stieger, OpenBMI, BNCI 2014-001 and Zhou | 2–3 s after target, FC1, FC2, C3, Cz, C4, CP1, CP2 | Left and right hands only. Read the verified extensive manifest, preserving its split and visit roster. Fall back to the original public readers when unavailable. |
| Farabbi | Same seven channels. Four imagery runs per day, first two for calibration | Verify unnamed LiveAmp channels and run chronology. Filename ordering is provisional when acquisition time is unavailable. |
| MI-12 | 250–1,250 ms after 781, 14 channels. Trn1 and BarTrn1 analyzed separately | Round 4 used the first 80% of paired dates per person, rounded down. Date index differs from elapsed days. Exact trial keys, order, labels and delays must agree across all four windows. |
| Zuo | 2–3 s, nine central channels | Codes 2 and 5 are A/B. Source descriptions disagree about anatomical side. The pre-event reference remains exploratory. |
| IMU-MI_A | 2–3 s, same nine channels | Foot imagery, one session per person. Fixed cue order can confound decoding. No verified pre-cue reference. |

One-second common-average epochs at 200 Hz, in nominal µV. MI-12 retains Round 4 filtering within each epoch (0.1–75 Hz, 50 and 60 Hz notches, up to two interpolated channels). MI-12 uses all original cue positions in the selected recording to split halves before exclusions. Multiple selected runs without proven order are excluded. Cue and task windows may overlap. The replay is offline. Marker 781 is an operational time reference.

Exclude nonfinite or flat channels and exact duplicate EEG arrays. Fit per-window and per-channel log10 peak-to-peak limits on intact early trials only. Use median ±5 normal-scaled MADs with scale floor 0.1. The main MI-12 screen considers all four windows, up to 1.5 s after 781. Repeat selected fits without repairs and with processed peak-to-peak range ≤200 µV. Count native excursions and repeated extrema separately where available. Neither screen verifies physical calibration. The 35–44 Hz model is sensitive to muscle activity. OpenBMI EMG, BNCI/Zhou and Zuo EOG, cue and order classifiers are auxiliary controls when available.

**MI-12 sensitivities.** The primary metric is balanced accuracy (BACC), mean class recall in percent. Reweight equally by four leg × original cue parity cells when all are present. The no-report analysis excludes targets with a verified prior report of muscle use. Only reviewed, unflagged MI-12 participants may donate to a new peer model. Excluding targets cannot undo the composition of historical training pools. No participant is designated an expert.

## Classifier validation

Train on the first three retained trials per class in the early half. Require at least three per class in the late half. All compared methods share the same held-out indices. More than six observations may be required to collect six labeled examples. All standardization parameters use training observations. No search uses the test visit.

| Model | Specification |
|---|---|
| power | Natural log channel power from one Hann spectrum, 8–12 and 13–30 Hz inclusive. StandardScaler and L2 logistic regression, C = 1, 2,000 iterations maximum. |
| lda, svm | Identical power inputs, shrinkage LDA (lsqr, auto) or RBF SVM (C = 1, gamma = scale). |
| relative, robust, dynamics | Subtract mean channel log power per band, or normalize each trial and channel by median and IQR before spectral estimation, or use four consecutive 250 ms log variances after 8–30 Hz filtering. |
| oas, beta_oas, diagonal | Fourth-order bidirectional Butterworth at 8–30 or 13–30 Hz, OAS covariance divided by trace, pyRiemann tangent coordinates at identity. Diagonal control uses log marginal variances of the same trace-normalized OAS matrix. |
| selected | Choose the highest mean late BACC over earlier visits with all six candidates present. Tie order is power, OAS, relative, SVM, LDA, dynamics. Refit with current calibration before testing. |
| more, pool | More uses the full balanced early half. The optional pool uses the early half plus the preceding three eligible visits, up to 24 samples per class per visit. Require at least 12 per class overall. |

## Alignment and representation

Previous and fixed train OAS on six labeled examples from the previous eligible or first indexed visit. Missing initial calibration prevents the fixed estimate. History uses one per class from each of three previous visits. Peer training pools the first indexed calibrations of at least two other people in the same cohort and task.

Translation matches the target mean to the source mean in tangent space. Euclidean alignment (EA) whitens each covariance as R⁻¹ᐟ² C R⁻¹ᐟ² before the tangent map. R is the mean of each training source or the first six retained early target trials without using their labels. Alignment uses the full sensor covariance. There is no PCA or fitted class rotation. The representation has c(c+1)/2 coordinates for c channels.

The class contrast is the difference of tangent centroids. Report its norm, pooled within-class dispersion, and cosine with the earlier or independent late contrast. The participation ratio of the six centered calibration trials is bounded by five. It does not identify a latent manifold. Profiles cross mean prior power BACC above 50% and mean prior split-half cosine above zero. People may change profiles. Report strata with at least three people and no tests between overlapping groups.

## Electrophysiological analysis

Use the six calibration examples. The native Laplacian marker uses all original first-half hand trials and subtracts the mean of four neighbors at each central electrode. The six-example hand marker is ipsilateral minus contralateral C3/C4 change relative to −1.5 to −0.5 s, from the original 8–12 and 13–29 Hz bins. MI-12 uses 8–12 and 13–30 Hz, FC1/2, C1/2, CP1/2 and the FCz, Cz, CPz midline. Match local records by event identity. Require a verified attention marker 786 covering −1.1 to −0.1 s before the cue, a unique subsequent 781 and no recording boundary. At least two unrepaired pairs per class are needed. Weight classes equally.

Negative reference-relative power change indicates suppression. Positive lateralization can also reflect ipsilateral enhancement. Task asymmetry without baseline cannot establish ERD. MI-12 midline suppression may occur for both legs and does not establish discrimination. Flagged muscle activity, posture, stimulus responses and visual feedback remain plausible alternatives.

## Neural models

The optional paired_models module contains the model implementations. It receives no target labels. The alignment project owns time splits, controls, scoring and inference.

- **EEGNeX and EEGConformer** use Braindecode 2.1 defaults at 200 Hz and train from scratch with channel normalization on the training pool, 12 epochs, batches up to 32, AdamW (0.001, weight decay 0.01), cross-entropy and seeds 42–44. Compare mean BACC over seeds with power and OAS on the identical pool.
- **CBraMod** uses a frozen Braindecode release, µV/100, one 200-sample patch per channel and pre-head features. Compare against three random initializations and a power model with the same six labels. A single patch cannot test temporal attention across patches. Inspect above_100_abs, the number of retained trials exceeding 100 µV in absolute value. Checkpoints require compatible encoder tensors. Missing weights do not produce pretrained estimates.
- **UBM** reuses Round 4 predictions at start250. Verify the original full-trial BACC and trial count before subsetting. Compare pretrained XTiny, Tiny, Small and Base with random seeds of the same size, PSD-LR, OAS-TS-LR and Tiny when available. LOSO holds out one participant. Previous_to_Trn uses the previous paired visit. Trn_to_Bar transfers from training to feedback on the same date. These source budgets differ from within-block calibration. No neural weights are refit from the historical reports. Pretraining exposure to public datasets, including Stieger, needs independent verification.
- **Costs.** Median fit time includes model construction and alignment. Predict time per trial is a batch average without acquisition or feature extraction. Neural costs are per fit, averaged over seeds. Archived runtimes retain their original scope. No time represents closed-loop latency.

## Statistical analysis

Average paired visit differences within participant before computing a cohort mean. Use two-sided participant sign flips or permutations of participant ranks, exact when feasible and otherwise 49,999 draws. Percentile intervals use 10,000 participant bootstrap samples. Holm adjustment applies within each specified family, dataset and task. Missing comparisons retain their family slots. No inference below three participants. New LOSO and peer comparisons are descriptive because training sets overlap.

Between-person associations use Spearman correlations of individual means on matched visits. Within-person analyses average individual correlations from at least three visits. Trends use the median pairwise slope per visit index. The follow-up analysis uses partial rank correlation controlling current power BACC and visit index with at least six adjacent eligible visit pairs. Its Holm family contains seven markers, comprising mu and beta lateralization with and without a Laplacian, both midline changes and split-half cosine. It is an association analysis. The separate history-only selector evaluates prediction. Few repeated visits, overlapping dates and prior exploration limit interpretation.

## Reproduction

The command uses the CPU and reads the local data drives. Run it again to resume. Keep study.parts, logs and individual profiles private. Only aggregate outputs enter study.zip. The spreadsheets remain sensitive in small cohorts. Preserve previous exports separately before changing the set of models. See Software.txt and the models sheet for versions and provenance.

[CBraMod](https://github.com/wjq-learning/CBraMod) · [Braindecode](https://braindecode.org/) · [UBM](https://github.com/facebookresearch/universal-brain) · [Zuo](https://doi.org/10.6084/m9.figshare.28740260.v3) · [IMU-MI_A](https://github.com/nemarDatasets/nm000316)
