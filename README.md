# Hand motor imagery across sessions and datasets

How does task timing affect hand decoding? Which changes in EEG track cursor performance within a person? Can a reference from other people improve classification while preserving individual differences?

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
