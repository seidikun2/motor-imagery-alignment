# Motor imagery research workflow

Start with the [review skill and reusable prompt](.agents/skills/mi-review/SKILL.md). The [study register](scripts/audit/studies.csv) is the history. The [audit guide](scripts/audit/README.md) describes the private evidence. Keep each question, measurement and interpretation limit in [questions.py](scripts/audit/questions.py). Use the current analysis identifier in every comparison.

| Responsibility | Input | Deliverable |
| --- | --- | --- |
| Analysis | Frozen protocol, source hashes and identified split | Numerical records, eligibility and regression checks |
| Independent methods review | Private reviewer JSON and methods, with previous conclusions withheld | Reconstructed estimates, plausible alternatives and disagreements |
| Scientific editing | Checked numerical records and reviewer findings | Readable figures, direct interpretation and explicit uncertainty |

These are separate responsibilities. When agents are requested, separate analysis from evaluation and isolate the reviewer's context. Record if only self-review was available. Never claim independent review based on a second rendering. A reviewer can disagree even when the estimates match.

Keep MI-12 data, results, private mappings, local WAP code and all reviewer packets out of Git. Use an access-controlled local results folder. Only share reviewed code, tests and documentation under the existing permissions. Avoid logging identifying records. Use English for repository documentation and code. Generate both report languages from the same private evidence.
