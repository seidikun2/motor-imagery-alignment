# Signal validation, cued activation and representation transfer

Run `python3 scripts/study.py --validation` at the alignment repository root. This is the exploratory follow-up to the window analysis. The questions, comparison directions and analysis families below are fixed before inspecting results from this run. Previously used people and sessions are not independent confirmation. Keep both projects side by side and the recording drive mounted.

## Protocol version

New runs use **validation-v2**. The waveform comparison extends endpoint values during downsampling. The candidate donor profile requires a baseline-relative β measurement. The private review preserves validation-v1 and the separate waveform check. Its original zero-padded waveform statistics and concordance subset are superseded. The decoding path uses the native epochs independently. The v1 profile could use task-only asymmetry when the baseline marker was absent. The original aggregate files cannot determine how often that occurred. No v2 classification results follow from these code changes.

## Questions and limits

1. **Signal quality (Q3, Q4).** Compare the native and processed task signals on the same trials. Test whether left versus right decoding survives artifact controls and a verified negative muscle-use report. Header consistency is necessary for GDF conversion. It cannot certify amplifier gain, cap placement, imagery performance or absence of EMG. Preserve both the relative screen and a stricter nominal amplitude sensitivity analysis.
2. **Cued activation (Q8).** Is the probability of an imagery prediction higher during the instructed interval than during fixation or the preceding cue? Compare the same decoder during these three phases of the same trials. Estimate transfer to the next eligible block. The cue can include preparation. Neither the cue nor fixation is a continuous voluntary no-command period. A voluntary switch requires independent, stimulus-matched continuous controls, false activations per minute and measured delay. Marker 781 is not a measured display timestamp.
3. **Representation (Q1–Q7, Q9).** Do class contrasts learned from other participants improve later decoding? Compare a projection learned from donors with candidate profiles against an equal-size unselected pool, a random projection and ordinary tangent-space decoding. Separately test a frozen pretrained EEG encoder against the same architecture at random initialization and the conventional decoder. The profile uses only early calibration data from the first eligible visit. It cannot establish expertise. No transfer from hand labels to leg labels is assumed.

## Input and restart

Keep the existing **results/extensive.parts** and **results/study.parts**. The sibling **motor-imagery-foundation-models** project provides the WAP reader, **results/MI-12-round4** and **results/wap-index/candidates.csv**. The original data drive is required. The index checksum must match the selected run. The program chooses the compatible run with the most available matched trials, resolving ties by the latest directory name. Its common trial selection originally covered the first 80% of paired dates. The target population is this previously selected roster. It excludes recordings and trials omitted upstream.

We read the local **mi12-relative.zip** and its matching private audit when available. Missing or unmatched muscle-use information remains unknown. The analysis processes both MI-12 conditions first, then all available public cohorts. No dataset is downloaded. The isolated CPU model environment can download dependencies and the Braindecode checkpoint. Use **--cb-weights DIR** for a trusted local model.safetensors, **--models** alone for conventional comparisons, or **--help** for locations and subsets.

The new **results/validation.parts** stores features by recording and encoder outputs by visit. A matching input, software and selection digest permits reuse. Native inputs are hashed again on restart. Interrupted writes cannot replace a complete recording. Rerunning recomputes classifiers, visit history and group estimates from these features. A missing original or an unverified recording never supplies a native result.

## MI-12 signal checks

Treat training (Trn1) and bar feedback (BarTrn1) separately. Require one matching original, agreement between all four trial ledgers and the same original sample, cue label, ordinal position, marker delay and count in the recording. Verify GDF conversion against MNE. Check the 14 requested channels, recording identity, increasing sessions, integer sample rate of at least 100 Hz, bad annotations and trial boundaries. Reject blocks with failed timing or a bad montage channel. Exclude repaired trials in any of the four exports. All amplitude values use nominal µV.

| Interval | Anchor and window | Role |
| --- | --- | --- |
| Fixation | −1.10 to −0.10 s relative to 769/770, covered by one local 786 | Attention before the cue |
| Cue | 0 to 1 s from 769/770, ending by 781 | Visual and preparation control |
| Task | +0.25 to +1.25 s from 781 | Instructed imagery interval |

The original cue count defines the chronological halves before exclusions. To accept fixation, require continuous recording from its start to the end of the task window. A bad interval or recording boundary during the cue can therefore exclude a pair. Within that roster, screen the samples of each period separately. Reject nonfinite or flat channels, loss of all variation after common average reference and exact repeated epochs. With at least six valid early examples, keep channel log10 peak-to-peak ranges within five normal-scaled median absolute deviations of the early median, with a scale floor of 0.1. The strict sensitivity additionally requires peak-to-peak at most 200 µV after referencing and 8–30 Hz filtering, at most 5% of samples at the two extrema per channel and no GDF samples at or outside the file limits. This last recording-wide check is retrospective. Raw excursions above 200 µV are counted separately.

For waveform comparison, resample the native task interval to 200 Hz by polyphase filtering with endpoint padding. Apply common average reference and 8–30 Hz filtering to both versions and remove 100 ms from each end. Report median within-channel correlation and centered native-to-processed RMS ratio on finite unrepaired pairs. Inspect the distribution and the sensitivity subset with early median correlation ≥ 0.80. This exploratory cutoff does not validate instrument gain. The processed comparison uses the common usable trials and the same classifier. Prior filtering of cached epochs may extend beyond the nominal interval.

## Decoding and physiology

Use a fourth-order Butterworth bandpass forward and backward inside each one-second window, common average reference before filtering, trace-normalized Oracle Approximating Shrinkage (OAS) covariance and the pyRiemann tangent map at identity. Standardize features on training data. Fit L2 logistic regression with C = 1. Treat 8–30 Hz as the main band, 1–4 Hz and 35–45 Hz as sensitivity controls. Omit the latter if the recorded low-pass is below 45 Hz. Slow or fast activity can reflect artifacts. These controls cannot establish a cortical origin.

- **Side** uses the first equally numerous usable examples of each leg in the early half, at least three per class. Test all usable later examples, at least two per class. A control uses only original cue position and parity. Early lateralization is half the between-class difference in right-minus-left power in dB over FC1/2, C1/2 and CP1/2. Class-contrast repeatability is the cosine between disjoint initial and final equal-sized parts of the calibration set.
- **Phase** trains on at least six early fixation and task pairs and tests at least four later pairs. Each pair belongs to one trial. Recall 0 is fixation and recall 1 is task. On at least four complete later triples, compare the fraction of imagery calls across fixation, cue and task with one unchanged classifier. After the continuity check, failing the cue amplitude screen does not exclude an otherwise eligible pair. A second classifier is frozen from the most recent eligible earlier calibration for that person, task and sample rate. Compare it with current calibration on identical later pairs.
- **Power** is task minus fixation in dB for μ (8–13 Hz) and β (13–30 Hz). Use FCz, Cz and CPz for the planned average. The 14 channel means describe the later test trials. Early changes and lateralization are compared with later balanced accuracy in the same block.

## Public representations

Run within each available cohort. Stieger, OpenBMI, BNCI 2a, Zhou and Farabbi use the seven common hand channels. The optional Zuo and IMU-MI_A cohorts use nine channels. Their lower-limb labels are provisional, so omit donor selection. Use the existing chronological splits and quality screen, with one-second epochs from +2 to +3 s at 200 Hz. Calibrate on the first three eligible examples per class from the early segment. Require at least three per class in the later segment. Report first eligible and subsequent visits separately.

**Donors.** At the first eligible visit, evaluate an OAS classifier on a second disjoint set of three examples per class after the calibration set and still within the early segment. The candidate profile requires balanced accuracy above 50%, positive cosine between the two right-minus-left class contrasts and positive signed β lateralization in the initial six trials. The hand marker uses C4 minus C3 task change relative to −1.5 to −0.5 s. When the reference marker is absent, retain task-only asymmetry for inspection and mark the profile unknown. An incomplete criterion gives an unknown profile. Six validation trials give a noisy classification. These are candidates, without independent behavioral or muscle validation.

Remove the recipient and use one unit-length OAS contrast per eligible donor from the 12 early trials. Fit at most three right singular vectors of the stacked contrasts. Match dimension to the minimum available rank. Freeze the basis across later recipient visits. Compare against three equally sized random draws from the full eligible pool (which can include selected donors), random orthonormal projections and unprojected OAS. Omit the selection comparison if every donor qualifies. Each recipient still provides six current calibration trials. The dimension is a design constraint and cannot identify intrinsic neural dimension.

**Pretraining.** Compare frozen CBraMod with three frozen random initializations of the same architecture and the OAS decoder. The companion extension scales µV by 1/100 and extracts one 200-value patch per channel before the head. All representations use the same calibration and test trials with a standardized logistic regression. No fine-tuning or model search. Seeds 42–44 supply the random controls. Average metrics over seeds. For each representation, compare the early class contrast with the contrast from the first three later examples per class by cosine. This descriptive measurement uses held-out labels after prediction. Missing model weights or failed extraction leave the comparison unavailable.

## Inference

The unit is the participant within each task. Use only common eligible blocks and identical test trials within each difference. Average blocks within a person before averaging people. BACC is the mean of the two class recalls. Contrasts in percentage points use the first quantity minus the named reference. Report both counts changing by at least 10 points as a descriptive practical benchmark. Use two-sided participant sign flips (all assignments when feasible, otherwise 49,999 draws), 10,000 participant bootstrap resamples for pointwise 95% intervals and Holm adjustment within task, sample, period and named family including unavailable tests. Seed 731125. Fewer than three people provide no inference. Shared donors limit independence. Profile differences are exploratory.

Donor comparisons report descriptive differences only because recipients share donors. For early EEG and later performance, use a two-sided Spearman permutation test across people at the first eligible block. Separately average within-person Spearman correlations over MI-12 participants with at least eight informative blocks. These associations do not adjust for visit order or calibration count. They do not measure future-session prediction or learning. Intervals are pointwise. Inspect sample sizes, both recalls and the magnitude and direction of changes before interpreting significance.

## Output and review

The timestamped **results/validation-*.zip** contains English and Portuguese PDFs, editable SVGs, **Results.xlsx**, **tables.json**, methods and checksums. The analysis identifier binds code, settings, input records and predictions. It excludes cache hits and runtime. Keep even aggregate results private because small groups can disclose individual outcomes.

| Table | Review |
| --- | --- |
| questions, run | Nine study questions, measurements, limits and analysis identifier |
| coverage, status, quality, issues | Available and eligible blocks, exclusions, signal agreement, model coverage and reused visits. Missing tables have no records |
| performance | Mean balanced accuracy and class recalls in percent. Train and test sizes count trials or pairs. For a previous model, train_n is its source calibration and current_n describes the target calibration |
| effects | Matched differences, participant count, blocks, 95% interval, Holm-adjusted p and practical change counts. Use these matched means for comparisons |
| associations, physiology, profiles | Early EEG associations, later power by channel and donor availability by prior recipient profile |

The private **validation.parts/private-<id>.json.gz** holds block eligibility, split indices, target labels, predictions by seed and donor selections. Phase predictions list all fixation windows followed by all task windows. The code checks trial order, recomputes recalls and verifies matched cue denominators before export. Keep the ledger, local inputs and caches out of Git. When either MI-12 analysis is missing or no requested public cohort can be evaluated, the program writes a diagnostic archive and exits with status 2. Individual unavailable cohorts and optional model failures remain visible in coverage and issues.

Run synthetic checks with `uv run --locked python -m unittest discover -s scripts/validation`.
