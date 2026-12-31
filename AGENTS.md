# Motor imagery research workflow

Start with the [study record](scripts/audit/README.md#consolidated-review), [chronology](scripts/audit/studies.csv) and [review skill](.agents/skills/mi-review/SKILL.md). The study asks whether reproducible motor imagery EEG differences support better control. [questions.py](scripts/audit/questions.py) defines the nine questions. Keep discovery, validation and changes proposed for a future run separate.

## MI-12 recording protocol

Use the [stage 32 protocol](scripts/trajectory/Methods.md) for current MI-12 decisions. Select the last complete Trn ending before each same-day BarTrn, based on exactly 20 original cues per leg before signal exclusions. Skip verified incomplete repeats. Never replace a failed selected Trn with a better earlier run. Verify original WAP trial masks, losses by participant and date, late quality changes and sensitivity to screening. Fit only on Trn for the primary replay. Keep the historical within-block, cross-day and recorded behavioral outcomes separate.

## Scientific writing

Before answering or drafting or reviewing a report, look for [SCIENTIFIC_WRITING_STYLE.md](SCIENTIFIC_WRITING_STYLE.md) in the project root. If present, read it and apply its guidance subject to the current request. Otherwise follow the current prompt. Use the same evidence in every language. Lead with the finding, its comparator, uncertainty and main limitation. Cite primary sources beside claims and distinguish examples from measurements. The project guide adapts version 0.6 and preserves the Portuguese terminology.

## Independent review

When independent agents are requested, give each a fresh context, the same verified measurement packet, its extraction code and a single role. Withhold correspondence, prior conclusions and other reviews. Ask for numerical evidence and counterexamples before interpretation. Record disagreements, unavailable checks and the response to each material concern.

| Role | Required check |
| --- | --- |
| Electrophysiology | Reconstruct power or geometry. Check reference, event timing, artifacts, reliability and competing sources. |
| Scientific methods | Reconstruct contrasts and denominators. Check leakage, dependence, uncertainty, multiplicity and calibration costs. |
| Research priorities | Rank at most three decisions. Give a competing explanation and a falsifiable comparison for each. |
| Software and presentation | Trace data to tables and figures. Test malformed inputs. Check labels, units, formatting, duplication and library usage. |

The editor reconciles these reviews after collection. Record self-review explicitly if independent review is unavailable. A second rendering is not an independent analysis. Use [the literature prompt](docs/literature.md) for unresolved external evidence.

## Decisions and stopping rules

Start each review by defining the decision for each affected study question. Use the existing [review skill](.agents/skills/mi-review/SKILL.md) to inventory the evidence and schedule independent checks before fitting models. Record what could change the decision, the available inputs and the stopping rule. Keep this record with the private evidence. Reopen a completed comparison only for a documented error, a change in the target question or informative new evidence.

## Engineering and release

- Reuse the existing reader, model, statistical and reporting modules. Keep methods and estimands next to their definitions. Prefer tested NumPy, SciPy, MNE, pyRiemann, scikit-learn and statsmodels functions. Explain only choices that change interpretation. Add a module only for a distinct responsibility.
- Use named units, explicit chronological splits and reproducible seeds. Never change a historical result in place. Version protocol changes, document effects on caches, add synthetic regressions and verify the private packet after editing selectors.
- Use English for repository prose and code. Use common numerical records in both report languages. Verify effect direction and scales against the tables. Write the conclusion, its main limitation and the decision it supports.
- Keep all measurements, outputs, ledgers, identifiable records, WAP code and reviewer materials private under **results/** or on protected external storage. Review staged paths before sharing. Only reviewed integration code, synthetic tests and documentation may enter the public project.
