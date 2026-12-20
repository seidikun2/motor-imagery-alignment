# Stieger 2021 · protocol audit and representation study

## What the sources establish

The [dataset paper by Stieger, Engel and He (2021)](https://doi.org/10.1038/s41597-021-00883-1) describes continuous sensorimotor rhythm BCI control. The [Figshare deposit](https://doi.org/10.6084/m9.figshare.13123148) holds the original sessions. The implementation audit used the authors' public MATLAB analysis and the MOABB documentation and loader linked below. The full journal text, Figshare file dictionary and local file checksums could not be verified directly. Inspect the new manifest before interpreting an unfamiliar copy.

The [MOABB task description](https://github.com/NeuroTechX/moabb/blob/1e23b5f60eb44f769da14a2b0a1822623ab962b8/moabb/datasets/stieger2021.py#L39-L128) describes 62 people, up to 11 sessions, an intervention gap and three control tasks. A full session has two blocks of each task, three runs per block and 25 trials per run. Expect 18 runs and 450 trials before exclusions. File order is preserved. No run numbers are inferred from position. The [behavior analysis](https://github.com/bfinl/BCI_Data_Paper/blob/933f8562ce37351b7b929ae2f9e9651dc3555631/run_behavior_analysis.m#L70-L140) separates task numbers and uses the cursor result. Here the label is the instructed target. Cursor success does not select trials.

| Task code | Control context | Native target codes | Chance BACC |
|---|---|---|---:|
| 1 | LR, horizontal | 1 right hand, 2 left hand | 50% |
| 2 | UD, vertical | 3 up, imagine both hands. 4 down, voluntarily rest | 50% |
| 3 | 2D, four cardinal targets | 1 right, 2 left, 3 both, 4 rest | 25% |

The [MOABB event map](https://github.com/NeuroTechX/moabb/blob/1e23b5f60eb44f769da14a2b0a1822623ab962b8/moabb/datasets/stieger2021.py#L235-L252) agrees with the [authors' task filters](https://github.com/bfinl/BCI_Data_Paper/blob/933f8562ce37351b7b929ae2f9e9651dc3555631/make_ERD_figures.m#L82-L129). A plotting caveat matters here. The [MATLAB titles](https://github.com/bfinl/BCI_Data_Paper/blob/933f8562ce37351b7b929ae2f9e9651dc3555631/make_ERD_figures.m#L180-L219) use a 2-by-2 cell array indexed linearly. MATLAB reads that array in the order Right, Up, Left, Down. This appears to interchange the second and third captions relative to the trial filters. We use the explicit task and target identifiers. This observation concerns the code revision linked here. The published panels were not independently checked. The legacy binary decoder alone recodes left to 1 and right to 2 internally.

## Time, quality and MOABB differences

- **Timing.** The stored grid starts at −2 s at 1,000 Hz. MOABB inserts the target at sample 2000 (zero-based). The authors start feedback at MATLAB sample 4001. We check that (resultind − 1 − 2000) / 1000 − triallength is 2 s within one sample when duration is present. We use samples 2500 through 3999, or [0.5, 2) s from the cue. A small/absent offset or a new time grid calls for checking event definitions. Trials with inconsistent offsets are excluded. Visual and preparatory information can contribute.
- **Eligibility.** The [MOABB loader](https://github.com/NeuroTechX/moabb/blob/1e23b5f60eb44f769da14a2b0a1822623ab962b8/moabb/datasets/stieger2021.py#L470-L585) emits events by target number, concatenates trials and requires triallength ≥ the requested interval end. A horizontal selection by event alone can include 2D trials. Our MATLAB route separates task first and checks the actual sample and result boundaries. A short *feedback duration* still permits a complete *cue window*. The manifest counts retained trials below the 2 s duration threshold and those lacking duration. This count documents one eligibility difference, without claiming exact MOABB parity.
- **Signal.** Interpret stored values as µV. Map one-based noisechan before subsetting to the colin27_1005 montage. Interpolate marked sensors by MNE spherical splines. Preserve stored reference. Filter each 1.5 s crop independently using fourth-order zero-phase SOS Butterworth with 27-sample odd padding. Resample to 200 Hz by polyphase filtering. No signal crosses a trial boundary. Check retained channels, interpolation, raw task/target counts, valid class totals, run reversals and control offsets in the audit.
- **Offline only.** The [authors' artifact code](https://github.com/bfinl/BCI_Data_Paper/blob/933f8562ce37351b7b929ae2f9e9651dc3555631/detect_bci_artifacts.m#L20-L48) uses run-level sensor quality and a threshold in the subsequent feedback interval. We exclude nonzero flags for comparability. Future evaluation needs quality decisions available by the prediction instant and verified acquisition order. The original horizontal controller used lateralized alpha around 12 Hz at C4 and C3. Vertical control used summed alpha. These mechanics can influence physiological associations with behavior.
- **Physiology.** The authors' ERD analysis uses a pre-cue baseline, a Hilbert envelope and selected successful trials. Our log-power contrasts use all eligible examples and have no baseline. Rest is an instructed class. Treating rest trials as a universal pre-cue baseline would confound task and state.

## Development experiment

Run with `--investigate` from the [project instructions](../README.md). Only S1 and S3 of the same person are read, with no substitution. Both have already informed development. Do not select a winning pipeline on S3 and then describe its S3 score as confirmatory. Keep S5 and later sessions reserved until the next comparison is specified.

**Main question.** Can a nonlinear decoder access additional information in the same eight source coordinates? The main paired effect is RBF SVM minus L2 logistic regression in percentage points on horizontal S3, after unlabeled translation, with fixed C = 1 and the 5–35 Hz profile. Linear SVM is the control for changing the loss and classifier family. RBF uses exp(−γ‖x−z‖²), with γ = 1 / (feature count × variance over the training matrix). A very narrow kernel, high dimension or between-day shift can make most test samples distant from all support vectors. Check class recall and predicted class count before interpreting a gain. The two SVMs use scikit-learn SVC. For four classes SVC uses one-versus-one and logistic regression uses multinomial loss.

**Tuning sensitivity.** For PCA8 in the reference band on each native task, fit the representation and classifiers on the first three S1 runs and validate on the last three. Score by mean recall across the planned classes. Require six ordered runs and all classes on each side. Search C in order 1, 0.1, 10 and RBF scale multipliers in order 1, 0.25, 4. Keep the first maximum. Refit the entire representation and selected classifier on all S1 trials. Recompute the gamma scale on the refit matrix. A single validation split and unequal grid sizes limit interpretation. Tuned estimates are separate from fixed comparisons.

**Representations.** Estimate OAS covariances per trial. Fit a Riemannian tangent reference and coordinate-wise standardization on the training data for each band. Concatenate bands before PCA. Keep the same unwhitened source basis in S3. Numerical rank limits eligible dimensions.

| Profile | Tasks | Dimensions |
|---|---|---|
| 5–35 Hz | LR, UD, 2D | 4, 8, 16, 32, 64, full tangent |
| 5–35 Hz | S1 LR to S3 horizontal targets inside 2D | 8, 16 |
| 2–45 Hz | LR | 8, 16 |
| bank, 5–8, 8–13, 13–30, 30–35 Hz | LR | 8, 16 |
| bank_low, bank plus 2–5 Hz | LR | 8, 16 |
| bank_high, bank plus 35–45 Hz | LR | 8, 16 |

Compare bank_low and bank_high individually against bank. Two Hz gives just three cycles per crop. Edge effects, ocular activity and muscle artifacts can drive differences. Fixed output dimension does not equate all preprocessing choices.

**Separation of tasks.** Each native task has its own decoder and coordinate system. The context probe selects the two horizontal target codes within S3 2D before splitting. It reuses some of the 2D data and presumes that the target subset is known. Its score measures transfer across day and context together. It cannot establish independent replication, a four-way online decision or a shared motor code. Pooling LR and UD to make four classes would let block context predict the axis.

**Calibration.** Use the first 16 eligible S3 trials of the selected task in file order. All methods score the same remainder and require all planned classes there. Identity uses no target information for fitting. Translation shifts the unlabeled prefix mean to the source mean. For binary tasks, labeled half and full rotations use the same shift followed by the minimum-plane rotation of the prefix contrast toward the source contrast by half or all of their angle. Require two examples per class and identifiable directions. For 2D, four centered class means provide at most three directions. Report all six pairwise source-to-test contrast cosines when estimable. They share classes and are descriptive. A free rotation in eight dimensions is underdetermined.

## Reading the ZIP

- Start with **README.md** and **overview.png**. The first table uses people common to all three decoders per task. The figure uses the available participants per cell. Use the paired contrasts for comparisons.
- **sessions.csv** has BACC in percent, each class recall, number of predicted classes, selected C and gamma, rank, participation ratio, variance retained, centroid rank, angle applied and pre-alignment cosine diagnostics. A single failure row can cover a whole missing session, task, profile or dimension.
- **contrasts.csv** contains absolute BACC and within-person differences on intersections of eligible IDs. A contrast named minus_X subtracts X while keeping other fields fixed. Intervals are participant percentile bootstrap limits from 2,000 draws, seed 2022. One eligible person gets no interval. Secondary results are exploratory and unadjusted for multiplicity.
- **diagnostics.csv** records prefix and test counts and physiological contrasts. Use natural log integrated Hann-periodogram power in mu [8,13) and beta [13,30) Hz on the 5–35 Hz signal. Horizontal lateralization is right minus left for C4 − C3. Vertical modulation is rest minus both for (C4 + C3) / 2. Interpolated C3/C4 powers are estimates.
- **associations.csv** reports descriptive Spearman correlations of S1 physiology with translated S3 BACC across people. A correlation can reflect between-person differences. Testing whether physiology adds predictive value over prior BACC and recording quality requires held-out people.
- **manifest.json** documents settings, provenance and input audit. No raw samples, predictions or personal paths are exported. The software control generates six artificial participants with eight channels, six 16-trial runs per task per session and noisy 11 Hz patterns. The synthetic channel count limits a single-band tangent space to 36 coordinates.

The current experiment characterizes within-person transfer. A later population study must exclude each evaluation participant from fitting the group basis, selecting donors and learning any expert template. Replaying a recording cannot identify a causal training effect.
