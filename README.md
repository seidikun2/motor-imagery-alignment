# Motor imagery across sessions and datasets

Does a stable EEG contrast help us decode left and right imagery on a later day? The hand cohorts and the MI-12 leg protocol have distinct sensors, timing and controls. Analyze them separately.

## MI-12 and learning across sessions

Run [stage 32](scripts/trajectory/Methods.md) from this repository with the original drive mounted. Keep the trusted **WAP-China-Analysis** (or **WAP-Data-Analysis**) and **motor-imagery-foundation-models** projects beside this checkout. The first supplies the recording catalog and signal checks. The second supplies the native reader and optional historical Round 4 files. Preserve local results and caches.

```bash
python3 scripts/study.py --trajectory
```

**Primary MI-12 protocol.** For each BarTrn use the last complete Trn that ended before it on the same date, even after an incomplete repeat. Count exactly 40 original cues, 20 per leg, before artifact rejection. A selected Trn that fails signal checks excludes the comparison. Fit the primary models on retained Trn trials only. Use BarTrn only for testing. The separate historical comparison can use labeled trials from the current block. Both analyses are retrospective.

Open **results/trajectory-*.zip** locally. Read **Report-PT.pdf** or **Report-EN.pdf** and check **Results.xlsx → questions, coverage, mi12_qc, qc_over_time**. The archive includes editable SVGs, **Methods.md**, **tables.json** and hashes. The local **trajectory.parts** directory stores trial records. Keep both private. Exit code 2 indicates no eligible primary tests. Check the diagnostic tables before interpreting any other estimates.

The default includes all available local cohorts and EEGNet when its isolated environment loads. Use `--models` with no values to skip new network fits. **--wap** selects the trusted WAP checkout, **--wap-root** overrides its configured GDF path and **--foundation** selects the companion checkout. The full WAP trial audit requires original GDFs on the first run. Subsequent runs reuse compatible features and network scores. See the [audit guide](scripts/audit/README.md) for reproduction and review.

## Historical calibration across sessions

The [calibration protocol](scripts/validation/Calibration.md) tests whether mapping current covariances to an earlier training day improves left versus right leg decoding over feature centering. The primary condition is MI-12 with bar feedback. See the [scientific writing guide](SCIENTIFIC_WRITING_STYLE.md) for reporting and the [study register](scripts/audit/studies.csv) for analysis history.

Mount the original recording drive. Keep **motor-imagery-foundation-models** beside this checkout, including its **results/MI-12-round4**, **results/wap-index** and optional **paired_models.py**. Preserve local caches. Run from this repository.

```bash
python3 scripts/study.py --calibration
```

Open the new **results/calibration-*.zip**. Read **Report-PT.pdf** or **Report-EN.pdf**, then check **coverage**, **status**, **quality**, **budgets** and **effects** in **Results.xlsx**. The archive includes editable SVGs, methods, measurement tables and a manifest. Keep it private. Trial scores and source identities stay in **results/calibration.parts/**. Rerunning the command reuses compatible features and model scores. Historical results remain unchanged.

By default the command includes all available datasets, filter-bank CSP, EEGNet and frozen CBraMod with random-weight controls. The launcher can download optional dependencies and weights. Pass `--cb-weights DIR` for a local checkpoint or `--models` with no values for conventional models only. Missing inputs and optional model failures are reported separately. A study without the requested MI-12 comparisons returns a diagnostic archive and exit code 2.

## Read and verify the study

Start with the [nine-question review](scripts/audit/README.md#consolidated-review). With the private **results/review/** folder installed, open **Review.xlsx** and follow **Questions → Evidence links → source**. The public repository contains methods, code, tests and review instructions. The measurements, participant trajectories and reports stay local.

```bash
uv run --locked python scripts/audit --review results/review --check
```

Use the [study register](scripts/audit/studies.csv) for history, [review roles](AGENTS.md) for an independent audit and the [literature prompt](docs/literature.md) for study design. The checked record covers validation-v1 and its diagnostic follow-up. The command below starts a separate validation-v2 run.

## Native MI-12 validation and public transfer

Mount the recording drive and keep the companion **motor-imagery-foundation-models** checkout beside this repository. Leave the existing Round 4, WAP index and study caches in place.

```bash
python3 scripts/study.py --validation
```

Open the new **results/validation-*.zip**. Check **coverage**, **status**, **quality** and **issues** in **Results.xlsx** before interpreting the reports. The [validation protocol](scripts/validation/README.md) defines signal checks, fixation and cue controls, donor profiles, frozen CBraMod and private prediction records. Repeating the command resumes compatible recordings. Keep all results and **.parts** directories private.

## Study record and reproducibility

Start with the [study register](scripts/audit/studies.csv) and [audit guide](scripts/audit/README.md). The register links questions, protocols, evidence and limitations. Results stay in the private **results/** directory. From a private evidence bundle, verify file checksums and regenerate both reports and the indexed workbook.

```bash
uv run --locked python scripts/audit --snapshot "$HOME/Downloads/MI-evidence.zip"
```

The [nine-question review](scripts/audit/README.md#nine-question-evidence) connects each estimate to a source row. The [research workflow](AGENTS.md) links to one reusable independent-review prompt. To validate a version 2 workbook and prepare reviewer input without the report conclusions, add `--blind results/review.json` to the command above. Older bundles still reproduce their original report.

The guide explains how to recalculate from the original exports and compare results. The [window and calibration experiment](scripts/windows/README.md) has its own protocol and tests. An optional [window workbook](scripts/audit/README.md#window-workbook) adds the aggregate checks and four illustrated pages to the private review.

## MI-12 validation and longitudinal analysis

Mount the original data drive. Keep **results/study.parts** and **results/extensive.parts** here, and the sibling **motor-imagery-foundation-models** checkout with **results/MI-12-round4** and **results/wap-index**. Keep the local muscle-use review with its matching cache when available. Use the same data and model options as the comparison below.

```bash
bash scripts/overnight.sh --learning
```

Open **results/learning.zip**. Read **Study.pdf**, then **coverage**, **checks** and **validation** in **Results.xlsx** before interpreting the estimates. The [methods](src/mi_alignment/comparison/learning/Methods.md) specify the event checks, fixed-direction simulation, matched calibration budgets and decoder selection rules. Training, feedback and each available public cohort are separate. Native scaling and event checks cannot verify physical gain or the first visible feedback frame.

The command reuses compatible study visits and model scores. It leaves **study.zip** intact. Rerun to resume. With no usable visits, inspect **learning-diagnostic.zip**. Keep the report, **learning.log** and **learning.parts** private. Individual trajectories and audit rows stay outside the report.

## Cross-dataset analysis

Run the [chronological comparison](src/mi_alignment/comparison/Methods.md) from this repository.

```bash
bash scripts/overnight.sh --study
```

Open **results/study.zip**. Read **Study.pdf**, then **coverage**, **issues** and **focus** in **Results.xlsx**. Edit the vector figures in **Figures/**. Rerun to resume. Keep local outputs and the entire **study.parts** cache private.

Keep [motor-imagery-foundation-models](https://github.com/seidikun2/motor-imagery-foundation-models) beside this checkout or set `--foundation PATH`. Update both repositories before running. The study reads the verified **results/extensive.parts** cache here and **results/MI-12-round4** in the companion project. That project supplies the optional **src/motor_imagery/paired_models.py** extension and native MI-12 readers. Neural dependencies use an isolated Python 3.12 environment. The first run may download packages and a CBraMod checkpoint. No EEG datasets are downloaded. Supply a Braindecode release directory with `--cb-weights DIR` to use local weights.

Stieger discovery checks **~/Datasets/dados_stieger** and mounted Linux drives under **/media/$USER**. Use `--native PATH` if several drives contain the dataset.

Use `--datasets mi12_Trn1 mi12_BarTrn1 stieger` to restrict cohorts. Use `--models ubm` to reuse UBM only or `--models` alone for conventional methods. The default adds EEGNeX, EEGConformer and frozen CBraMod with matched controls when available. No architecture search or fine-tuning is conducted here.

Optional public data directories under **~/Datasets** include **Zhou2020**, **Farabbi2020**, **Zuo2025** (extracted [Figshare MAT](https://doi.org/10.6084/m9.figshare.28740260.v3) or **nm001372** BrainVision) and **nm000316** ([IMU-MI_A](https://github.com/nemarDatasets/nm000316), EDF with event sidecars). Use `--root` for the replication folder, `--native` for Stieger, or `--zhou`, `--farabbi`, `--zuo`, `--imu` for explicit directories. Absent cohorts stay visible in coverage.

## MI-12 · leg imagery and control with feedback

Keep the trusted WAP checkout alongside this repository. Mount its data drive and check the root in its local configuration. From this repository run

```bash
bash scripts/overnight.sh --mi12
```

Append `--reported-emg CODE` for each locally reported case of possible muscle use. These cases stay in the main analysis. They are ineligible as reference candidates and the workbook also shows the results without them. Supply the same flags on every run. Use `--wap PATH` for another checkout or `--root PATH` to override the GDF directory.

Open **`results/mi12.zip`** locally. Start with **Study.html**, edit **Figures.pptx** and inspect **Results.xlsx**. Rerunning the command reuses valid local features. Keep the report, log and **`results/mi12.parts/`** private. [Protocol, numerical definitions, review criteria and audit trail](docs/mi12.md).

If the 200 µV limit may be inappropriate for the recording scale, append `--relative-qc` to run a separate [sensitivity analysis](docs/mi12.md#amplitude-sensitivity). It checks a sample first, compares both rejection rules on the same trials and writes **`results/mi12-relative.zip`**. Inspect **Trial QC** before decoding results. Keep the separate `mi12-relative.parts/` cache private. Physical calibration and reference selection remain unresolved in this mode.

### Within-block leg decoding from the relative QC cache

With `results/mi12-relative.zip` and its matching `results/mi12-relative.parts/` together, run

```bash
bash scripts/overnight.sh --mi12-within
```

This [chronological offline test](docs/mi12.md#within-block-decoding) reuses the saved features and muscle-use flags. It needs no WAP checkout, mounted data drive or new extraction. Open **`results/mi12-within.zip`** locally. Review **People** for individual results, **Blocks** for exclusions and **Trials** to verify the split and predictions. Keep the report, log and cache private.

## Check signal quality after the public study

With `results/extensive.zip` and its matching `results/extensive.parts/` in place, run

```bash
bash scripts/overnight.sh --quality
```

Open **`results/quality.zip`**. Start with **Study.html**. The figures are editable as SVG or PowerPoint. **Results.xlsx** includes subject estimates, trial exclusions and statistical tests. The command reuses the saved public trial features, leaves the input study unchanged and needs neither raw recordings nor model weights.

| Question | Comparison | Workbook |
|---|---|---|
| Does the right-minus-left direction persist? | Future versus own source cosine. Reverse follow-up labels together within each person. | Geometry · self_cos |
| Is the direction shared? | Future versus the mean of other source directions. Reverse each person's labels across all visits together and rebuild peer references, preserving individual stability. | Geometry · shared_cos |
| Does an individual component remain? | Self minus peer cosine after removing a common axis estimated without either person. | Geometry · residual_advantage |
| Is source beta lateralization related to these outcomes? | Compare raw and partial Spearman correlations, adjusting for pre-cue beta SNR, artifact rate and hand counts at source and follow-up. | Associations · Quality |

**Trial selection.** Compare original and balanced contrasts on the same participants, visits and donors. The balanced analysis uses only second halves, separate from the first-half source marker. Exclude trials above 200 µV peak-to-peak and draw 16 per hand without replacement 128 times. The cache lacks per-trial flat-channel flags. Paired changes and their intervals capture the combined effects of block choice, amplitude screening and trial counts. See **Eligibility** for losses.

**Inference.** Average future visits within participants. Report each dataset separately. Mean cosine intervals delete one person at a time and rebuild references. Rank tests condition on the fitted references. Holm correction covers three outcomes across four datasets per design and model. Original split-half agreement is a separate sensitivity analysis because it may capture motor physiology as well as measurement noise. Follow-up controls make this an exploratory offline analysis.

Use `--report DIR/extensive.zip` for another results directory. With only the ZIP, `--summary-only` writes `quality-summary.zip` with archive associations and no trial-level tests.

## Run the public study

From the repository root with [uv](https://docs.astral.sh/uv/) installed, run one foreground command.

```bash
bash scripts/overnight.sh --extensive "/path/to/dados_stieger"
```

**Open `results/extensive.zip` after completion.** Extract the three files together. Start with **Study.html** to view the questions and download editable SVGs. **Figures.pptx** contains editable shapes. **Results.xlsx** links the estimates, individual observations, model provenance and exclusions. Keep the workbook, cache and logs private.

| Question | Analysis | Start in the workbook |
|---|---|---|
| A. Which hemisphere drives lateralization? | Separate mu and beta ERD/ERS by hand and hemisphere. Check split agreement, signal quality and controls. | A Power, A Repeatability |
| B. What structure replicates across trial blocks and visits? | Estimate signed variance on independent blocks. Compare personal, peer and external directions. | B Tests, B Geometry |
| C. Do motor rhythms track control within a person? Do they help predict future proficiency? | Model individual trajectories and forecast later BACC beyond initial BACC and signal quality. | C Associations, C Curves, C Prediction |
| D. Do pretrained EEG weights improve future hand decoding? | Compare UBM Tiny and XTiny with matched random encoders, covariance probes and source-only adaptation. | D Comparisons, D Geometry, D Settings |

### Data and resumption

Keep recordings outside the project. Only the four named public datasets are eligible. The public analyses are exploratory. Stieger follow-ups have already been examined in earlier work.

| Local data | Use |
|---|---|
| [Stieger](https://doi.org/10.6084/m9.figshare.13123148) `S1_Session_5.mat` and other available sessions through S11 | All available horizontal visits for trajectories. Train on S5 and test available S7–11. Analyse four-target 2D runs separately. |
| [OpenBMI and BCI IV 2a](docs/downloads.md) in `mi-replicacao/OpenBMI` and `mi-replicacao/001-2014` | Complete S1–S2 pairs. OpenBMI uses the labelled offline training phase of each visit. |
| [Zhou](https://zenodo.org/records/18988317) `S01.zip` through `S20.zip` in `~/Datasets/Zhou2020` or beside the Stieger directory in `Zhou2020` | Seven chronological session folders per available archive. Train on S1 and evaluate S2–7. |

The launcher looks for `mi-replicacao` beside the Stieger directory and in common dataset directories. Override discovery with `--root DIR` or `--zhou DIR`. Check **Cohorts** for actual coverage. An absent cohort contributes zero observations. Supply `--groups FILE.csv` only for verified Stieger assignments with columns `participant,group`, IDs such as `P001` and values `MBSR` or `Waitlist`. The report flags models without group adjustment.

The first run rereads the original recordings because previous summaries lack broadband epochs, hemisphere-specific power and auxiliary signals. It stores compact trial data in `results/extensive.parts/`. Repeat the command to reuse matching recordings and participant fits. Keep the drive mounted and the computer awake. Progress goes to `results/extensive.log`. Use `--results DIR` for a separate output and cache.

The command uses Python 3.12, CPU by default and an isolated [model environment](scripts/encoder.sh). It downloads software and the two public checkpoints from Hugging Face. EEG stays local. A failed download leaves **`results/extensive-partial.zip`** and a nonzero exit status. For local releases, use `--weights DIR` with `tiny/` and `xtiny/` subdirectories containing `config.json` and `model.safetensors`. Local weights are marked unverified. To run only A–C, add `--classical-only`. That option also writes the partial archive.

### Analysis protocol

- **Measurement.** [Native readers](src/mi_alignment/extensive/recordings.py) split by acquisition order before trial exclusions. [Power](src/mi_alignment/extensive/physiology.py) compares +2 to +3 s with −1.5 to −0.5 s relative to the target cue. Negative dB indicates suppression. Positive ipsilateral minus contralateral change can also reflect ipsilateral enhancement. Check separate C3/C4 values, SNR above a fitted spectral background and auxiliary EMG or EOG when available. Stieger includes cursor feedback. The [corrected Zhou montage](https://github.com/NeuroTechX/moabb/pull/1269) is shared across layouts. Physical scale is inferred per recording.
- **Representation.** [Geometry](src/mi_alignment/extensive/representation.py) uses FC1, FC2, C3, Cz, C4, CP1 and CP2. Each beta OAS covariance maps to 28 tangent coordinates at the identity. First-half condition axes are evaluated in the second half. Two centred means support at most one contrast, four support three. Participation ratio includes noise. Target-related structure may include visual responses. The task window is compared with pre-cue and +0.75 to +1.75 s windows.
- **Transfer.** Personal balanced logistic regression uses the source visit. Subtract the first 16 unlabelled target trials’ mean and score right vs left from trial 17. Other classes may enter the mean. Compare with retaining the source mean on the same suffix. Peer templates average unit hand contrasts excluding the recipient. External templates use OpenBMI for Stieger and Stieger elsewhere. This is offline chronological replay. Within-visit measures using later labels are descriptive.
- **Longitudinal inference.** [Practice models](src/mi_alignment/extensive/longitudinal.py) use random intercepts and session slopes when at least ten people have three visits. Within-person associations adjust for participant and session fixed effects and band SNR. Check the clean-trial sensitivity and the Stieger analyses excluding S5 or adjusting for earlier cursor performance. Held-out ridge models forecast the participant’s mean later BACC. A lower forecast error does not imply better trial decoding.
- **Foundation models.** [UBM Tiny](https://huggingface.co/facebook/universal-brain-tiny) and [XTiny](https://huggingface.co/facebook/universal-brain-xtiny) are two sizes of one family. [Block 3](src/mi_alignment/extensive/encoder.py) yields 2,688 or 1,792 features from one second at 200 Hz with seven-channel common average reference and per-channel median/IQR scaling. Tiny uses the companion project revision. XTiny pins its revision on first download. Check release licences before use. Prior exposure is possible for Stieger, OpenBMI and BCI IV 2a, and unknown for Zhou.
- **Matched probes.** [Five arms](src/mi_alignment/extensive/foundation.py) share a linear classifier and training-derived scale. Only frozen versus random holds preprocessing and architecture fixed when testing the weights. The adapted model starts afresh per person and trains block 3 for three epochs on source hands. Compare within-hand kernel alignment to motor markers and artifact measures after subtracting its within-hand permutation expectation.
- **Effects.** [Paired tests](src/mi_alignment/extensive/evidence.py) average matched visits per person, then use 10,000 participant bootstraps and exact or 49,999 sign flips or rank permutations. Intervals condition on fitted templates. Longitudinal models use participant-clustered or jackknife uncertainty. Holm families are identified in the workbook. Report absolute BACC, changes in percentage points, median, losses and both tails at 10 points. This margin is descriptive.

Run the offline regression suite with `uv run --locked python -m unittest discover -s tests`. The optional `bash scripts/encoder.sh --test-encoder` checks both architectures using synthetic weights.

<details>
<summary>Earlier analyses, commands and reproduction notes</summary>

## Rank strategies and test alignment templates

After the [profile analysis](#test-participant-profiles-and-donor-matching), run this command from the repository.

```bash
bash scripts/overnight.sh --templates
```

Open **`results/templates.zip`**. Start with **Study.html** for the three main questions, editable SVGs, supplementary figures and methods. **Figures.pptx** contains editable shapes. **Results.xlsx** contains the evidence tables and pseudonymous records. Keep it private.

The command finds the longitudinal ZIP whose SHA-256 matches `results/profiles-overnight.zip`. Keep both ZIPs, `practice.parts/` and any `zhou.parts/` in `results/`. Use `--profiles FILE` and `--report FILE` for custom paths. For completed predictions alone, append `--archive-only` to write `results/effects.zip`. To preserve an existing report, choose a new `--output FILE.zip`.

| Question | Comparison | Workbook |
|---|---|---|
| Which changes matter in practice? | Mean and median change in balanced accuracy (BACC), paired *d*<sub>z</sub>, rank uncertainty and individual gains and losses of at least 2, 5 and 10 percentage points | Rankings, By cohort, Contrasts |
| Is the hand representation shared or individual? | Decode along the peer direction and the remaining personal weights. Test self versus peer similarity after removing a common direction estimated without either identity | Components in Rankings, Geometry, Visits |
| Does the reference or dimension change transfer? | Compare three templates within four spaces. Test the change in rotation gain between spaces and match calibration budgets on the same trials | Projection and rotation blocks, Contrasts, Budgets |
| Do motor markers track accuracy or added benefit? | Rank associations by absolute Spearman correlation. Keep sign, interval, adjusted *p* and dataset. Separate differences between people from changes within a person | Markers, Template markers, Slopes, Changes |

### What gets aligned?

The [replay](src/mi_alignment/replication/templates.py) uses the same seven sensors and beta log-covariances as the longitudinal study. Each trial yields 28 coordinates in the tangent space at the identity. The reference decoder is a balanced personal logistic regression trained on Stieger S5 or the first session of the other datasets. Subtract the mean of the first 16 retained trials of a new visit and score left vs right from trial 17. Other classes can contribute to the unlabelled mean. The replay estimates offline performance under this calibration schedule.

- **Earlier analysis.** Rotation used the participant’s training right-minus-left direction in all 28 coordinates. CORAL mapped the calibration feature covariance to the training covariance. Donor mixtures combined classifier scores. The external mixture used 75% personal and 25% external scores.
- **Spaces.** Compare all 28 features, personal PCA retaining at least 90% of training variance (minimum two components), personal PCA with three components and a three-dimensional basis from peer training contrasts. The latter uses uncentred SVD on unit directions. Visits records the dimension and retained variance. No future samples fit these bases.
- **Templates.** Compare the personal direction, the mean peer direction and an expert proxy. Rank peers by the sum of their training split BACC rank and signed first-half beta lateralization rank. Keep the top quarter, rounding up. Exclude the recipient. Project and normalize each selected contrast before averaging. Expert status is an exploratory definition.
- **Labelled calibration.** Rotate the personal model weights and target features towards the same template, halfway or fully. The rotation leaves the orthogonal complement of each two-vector plane unchanged. When the personal classifier is parallel to the training contrast, all three full rotations yield the same scores. Check `*_decoder_cos` in Visits before interpreting a template effect. Require two trials per hand in each labelled prefix and test block. Compare with centring in the same space. For the 16 vs 32 trial comparison, both tests start at trial 33.
- **External models.** Frozen linear and RBF SVMs use only training visits of other original datasets, with equal weight per dataset, participant and hand. A personal RBF SVM is a separate control. None of these models uses pretrained neural network weights.

### Evidence and interpretation

[Effect estimates](src/mi_alignment/replication/effects.py) use identical eligible visits within each block, averaged per person before pooling. A gain of 0.05 on the 0–1 scale is 5 percentage points. The margins are sensitivity checks without a clinical interpretation. Compare the mean with its 95% interval, median, dispersion, both tails and direction across cohorts. A high rank alone cannot establish superiority. The workbook includes an equal-dataset sensitivity estimate.

Rankings use 10,000 paired participant bootstrap draws stratified by dataset. Direct contrasts use a participant bootstrap without stratification. Models and references stay fixed. Intervals omit uncertainty from selecting and refitting donors. Two-sided sign flips test paired changes. Participant permutations test Spearman correlations. Tests enumerate small samples or use 49,999 draws. Holm correction applies by named family, including all archived marker tests together. Results are exploratory, including comparisons chosen after viewing earlier reports.

Use C3/C4 ipsilateral minus contralateral power changes in dB, balanced over hands, for mu (8–13 Hz) and beta (13–30 Hz). The baseline is −1.5 to −0.5 s relative to the cue and the task window is +2 to +3 s. Beta also enters the decoder. A correlation with accuracy alone cannot establish a learning mechanism. Slopes require at least three common follow-up sessions, with first-half physiology and second-half scores. They use session number as the time axis.

### Add an independent dataset

For [Farabbi 2020](https://zenodo.org/records/5882500), use the following command instead of the default run. Omit `--download` for existing `01.zip` through `12.zip` files.

```bash
bash scripts/overnight.sh --templates --farabbi "$HOME/Datasets/Farabbi2020" --download
```

This writes **`results/templates-farabbi.zip`**. If the optional download or input checks fail, the original analysis still runs. Check Guide and `results/templates.log` for exclusions. The provisional reader follows [MOABB](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/farabbi2020.py) for GDF cues 769 (left) and 770 (right). It pools four imagery runs across perspectives and feedback conditions per day. S1 trains the model and S2–S3 test it. Verify the [LiveAmp order](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/batista2022.py) for unnamed channels and check acquisition times before interpreting these data. Filename order is an offline fallback. This three-day dataset cannot address long-term learning.

[Continuous access](src/mi_alignment/replication/cohorts.py) accepts native readers yielding `Run` objects before windowing. The optional `--cohort DIR` bridge reads a local `visits.tsv` with columns `dataset`, `participant`, `visit`, `role`, `run`, `file`. Use pseudonyms, chronological integer visit and run numbers, one `train` visit followed by one or more `test` visits per person, and at least four people. Each relative NPZ file contains one run.

| Array | Contract |
|---|---|
| `eeg`, `channels`, `fs` | Numeric samples × channels, unique text names including FC1 FC2 C3 Cz C4 CP1 CP2, scalar 250, 500 or 1000 Hz |
| `cues`, `labels` | Ordered zero-based cue samples and matching integers, 1 right, 2 left, optional 3 and 4 for other classes |
| `stops` | Optional first forbidden sample per trial. Include for variable-length trials that can end before +3 s |

Additional participants stay in separate cohort tables. They never enter another dataset’s training pool. The [leg study](docs/mi12.md) has its own entry point. A further candidate is [Forenzo and He](https://doi.org/10.1184/R1/23677098), restricted to the two 1D left/right imagery sessions. Its 2D and attention tasks need separate protocols.

## Test participant profiles and donor matching

After the [longitudinal replay](#frozen-cross-session-replay-and-zhou-replication), run from this repository.

```bash
bash scripts/overnight.sh --profiles
```

The command uses the first available report in `results/` in this order — `longitudinal.zip`, `longitudinal-partial.zip`, `longitudinal-local.zip`. To select one explicitly, append `--report results/longitudinal-partial.zip`. Keep `practice.parts/` and, for Zhou, `zhou.parts/` alongside the report. The analysis checks the cached features against the report and reproduces personal accuracy before comparing strategies. No raw EEG is needed.

Open **`results/profiles-overnight.zip`** for editable `Figures.pptx` and private `Results.xlsx`. An existing ZIP is preserved. Use `--output results/profiles-repeat.zip` for a new run.

| Question | Workbook sheets |
|---|---|
| Does consistency within the training visit predict later similarity or a benefit from centring? | Tests, People, Physiology |
| Do more consistent donors help more consistent recipients? | Estimates, Donors |
| Does a strategy selected from other datasets improve on centring or using all local peers? | Unseen dataset, Predictions |

The [analysis](src/mi_alignment/replication/matching.py) defines consistency by the cosine between hand contrasts in the two training halves. It averages follow-ups per person, excludes self-pairs and resamples each participant jointly as donor and recipient. Five tests per dataset use Holm correction. Pair interactions and calibration budgets are exploratory. Only the strategy selection rule is held out across datasets. Personal and peer decoders use the local training visit.

## Run the matched-window study

Run from this repository with [uv](https://docs.astral.sh/uv/) and Python 3.11–3.13. Put [OpenBMI and BCI IV 2a](docs/downloads.md) under the first directory and the original [Stieger](https://doi.org/10.6084/m9.figshare.13123148) MAT files under the second. Keep both outside the repository.

```sh
uv run --locked python -m mi_alignment.paper --phases "/path/to/mi-replicacao" "/path/to/dados_stieger" --validate-stieger
```

This command processes both external datasets and available Stieger S1–S5. The flag adds a **separate temporal validation** with S5 as the fixed source for available S7–S11 visits. It never uses S6 or MI-12. Omit the flag for development only. No downloads or earlier ZIPs are required.

Extract **`results/practice-validation.zip`** (`results/practice.zip` without validation). Keep the files together and private. Repeat the command to resume from `results/practice.parts/`. Results are rebuilt, so edit an extracted copy.

| File | Start here |
|---|---|
| **Study.html** | Three questions and figures, then numerical results and methods. Save editable SVGs or print the first page. |
| **Figures.pptx** | Ungroup any plot to edit labels, colors and geometry. |
| **Results.xlsx** | Open Index. Tests contains inference. Changes and Visits preserve individual trajectories. Check Coverage before interpreting the results. |

Read the [analysis protocol](docs/practice.md) before interpreting a change as learning. Earlier Stieger reports measured EEG **before** the cursor appeared. They cannot answer the active-control question.

## Run the follow-up controls

After temporal validation, run the three matched controls and the early-run forecast together.

```sh
uv run --locked python -m mi_alignment.paper --phases "/path/to/mi-replicacao" "/path/to/dados_stieger" --robustness
```

This includes the original comparisons and writes **`results/practice-robustness.zip`** separately. Leave `results/practice.parts/` in place. Unchanged recordings reuse trial features. No previous ZIP is needed. The controls compare full covariance with seven channel variances, pooled with personal decoding, and selected with equally sized random donor groups. The [forecast](docs/practice.md#exploratory-controls) asks whether beta adds useful information beyond early cursor performance. These checks reuse observed visits and are exploratory.

## Reproduce earlier work

- `uv run --locked python -m mi_alignment.paper` rebuilds the earlier study from a verified `results/replication/report.zip` and available Stieger archives. It uses no raw recordings.
- [Replication and timing control](docs/replication.md) describes the external data, cross-dataset tests and optional cue audit.
- [Earlier commands](docs/history.md) cover the model screen, individual profiles, alignment, calibration, transfer and Ma2022.
- Run the offline tests with `uv run --locked python -m unittest discover -s tests -v`.

## Code map

| Step | Module |
|---|---|
| Verify events, match windows and cache each visit | [periods.py](src/mi_alignment/replication/periods.py) and [readers.py](src/mi_alignment/replication/readers.py) |
| Measure geometry, train decoders and compare participants | [practice.py](src/mi_alignment/replication/practice.py) |
| Draw and publish the three questions | [training.py](src/mi_alignment/paper/training.py) and [paper](src/mi_alignment/paper) |
| Check forecasts, matched features and donor pools | [forecast.py](src/mi_alignment/replication/forecast.py) and [controls.py](src/mi_alignment/replication/controls.py) |

## Frozen cross-session replay and Zhou replication

```bash
bash scripts/longitudinal.sh /path/to/dados_stieger --root /path/to/mi-replicacao --download
```

This reuses `results/practice.parts/` and saves **`results/longitudinal-local.zip`** before any network request. Omit `--root` to search common directories, including `~/Datasets/mi-replicacao` and the folder beside `dados_stieger`. With `--download`, missing [Zhou ZIPs](https://zenodo.org/records/18988317) go to `~/Datasets/Zhou2020` or `--zhou DIR`. Keep the computer awake and the drive mounted. Allow several GB of space. The launcher tries to inhibit sleep. It appends to `results/longitudinal.log`. Repeat to reuse completed downloads and checkpoints. For offline use, omit `--download` and optionally supply `--zhou DIR` with existing S01.zip through S20.zip.

The combined report is **`results/longitudinal.zip`**. Missing Zhou subjects produce **`results/longitudinal-partial.zip`** and exit code 2. Open Study.html for three figures, Figures.pptx for editing and Results.xlsx for individual estimates, coverage and the protocol. Keep these records private.

The [Zhou study](https://doi.org/10.3389/fnhum.2021.701091) has seven visits without feedback. We use [MOABB event and channel conventions](https://github.com/NeuroTechX/moabb/blob/5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/moabb/datasets/zhou2020.py). All sites use the same seven sensors and the +2 to +3 s window. Only Zhou supplies new participants. Test accuracy on later visits after training on S1 (S5 for Stieger). Compare full covariance against log variances and a fixed 25% external mixture against the full personal model. Relate individual slopes of first-half beta lateralization to second-half hand separation. Two-visit datasets support changes only. Secondary controls add 21 correlations to log variances or use an RBF SVM on full features. Each dataset has its own Holm families of three primary and two secondary contrasts. No hyperparameters use follow-up scores.

</details>
