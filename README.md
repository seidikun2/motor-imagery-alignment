# Hand motor imagery across sessions and datasets

How does task timing affect hand decoding? Which changes in EEG track cursor performance within a person? Can a reference from other people improve classification while preserving individual differences?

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
