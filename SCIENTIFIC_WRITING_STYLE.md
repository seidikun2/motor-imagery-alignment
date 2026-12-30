# Scientific writing for motor imagery EEG

Project adaptation of the Brazilian Portuguese scientific writing guide, version 0.6. Apply these principles to messages, manuscripts, reports, captions and reviews. Follow the specific request first. Preserve approved wording and paragraph structure where possible. Write project documentation in English and use Brazilian Portuguese for the Portuguese report.

## Findings and interpretation

- Open with a concise answer, the central result or the question still under investigation. Give the magnitude, condition, comparator and any limitation that changes the conclusion. For a short question, one or two paragraphs usually suffice.
- Put the main claim in **bold** with its qualification nearby. Write one idea per paragraph. Connect the observation to its interpretation. Keep background brief. Avoid rhetorical questions, promotional phrasing and invented terms.
- Use “we observed” or “we obtained” (“observamos”, “obtivemos”) for team analyses. Identify published evidence, project observations, mathematical properties and hypotheses separately. Mark synthetic examples clearly.
- Organize results by the scientific question. A hypothesis can be a heading if the first paragraph answers it. Prefer descriptive method headings. When a result is the priority, state it first. Write a brief synthesis at the start of longer reports.
- Keep the measured outcome explicit. Imagining, attempting and executing movement are distinct instructions. Cue decoding, instructed phase discrimination, target hits and voluntary online control are distinct outcomes. Specify whether the classes are left and right limbs, both limbs or rest.
- For an alignment effect, hold the decoder, preprocessing and evaluation trials fixed with and without alignment. Identify the reference, feature space, calibration trials, label access, preprocessing fitted on the target and excluded observations. Describe competing methods and differences in acquisition cost.
- Across-subject decoding tests shared discriminative information. A claim of common geometry also needs a comparison of representations in independent data. Separate transfer performance, class geometry and electrophysiological evidence under one question. When they diverge, state the observation and the additional measurement needed to evaluate each interpretation.

## Quantitative and visual reporting

1. State the task, timing, baseline, bands, channels, feature dimensions, units and direction of each difference. Distinguish relative percent change from percentage points. Name the independent unit. Report participant, block and trial denominators separately.
2. Report matched effects with uncertainty, tests and multiplicity family. Distinguish unadjusted intervals and adjusted p values. Reserve “statistically significant” for supported comparisons. Small differences alone do not demonstrate equivalence. State the practical relevance of an effect separately.
3. Use tables for exact values and figures for distributions, changes over time or individual trajectories. Give axes, units, sample sizes, comparators and the meaning of intervals and missing cells. Refer to the panel and the pattern it shows. Interpret the most informative comparison without repeating every entry.
4. For μ and β power, specify the reference interval and sign convention. A negative task-to-baseline dB ratio indicates lower power. Explain any limitation on cortical interpretation. Keep post-imagery rebound separate from power changes during imagery.
5. Present a useful equation in a Markdown quotation or a lightly shaded box. Introduce the purpose and source of a specialized concept. Define symbols, units and dimensions, describe the operation in words, and state what follows under its assumptions. The main result should be understandable without the equation.
6. Cite verified original studies near their claims with author and year, including the opening synthesis where needed. Use reviews for context. Provide full references and DOI or stable links. Check the population, task and measure. Keep citations when shortening the text. Do not complete missing details from memory. Identify claims awaiting primary-source confirmation.

## Brazilian Portuguese vocabulary

Use conventional English terms when translation obscures meaning. Explain their function on first use when helpful. Keep the chosen terms consistent and preserve original code identifiers.

| Termo | Forma preferida em português brasileiro |
|---|---|
| Feature | característica |
| Feature extraction | extração de características |
| Feature space | espaço de características ou espaço de features |
| Latent space | espaço latente |
| Embedding | embedding |
| Manifold | manifold |
| Low-dimensional representation | representação de baixa dimensionalidade |
| Dimensionality reduction | redução de dimensionalidade |
| Class separability | separabilidade de classes ou discriminabilidade de classes, conforme a medida |
| Within-class variability | variabilidade intra-classe |
| Across-subject variability | variabilidade inter-sujeitos |
| Cross-session | inter-sessões ou entre sessões |
| Within-subject | intra-sujeito ou para um mesmo sujeito |
| Transfer learning | transfer learning |
| Domain adaptation | domain adaptation ou adaptação de domínio |
| Spatial filtering | filtragem espacial |
| Motor imagery | imagética motora |
| Motor attempt | tentativa motora |
| Motor execution | execução motora |
| Brain-computer interface | interface cérebro-máquina (ICM), também interface cérebro-computador |
| Trial | tentativa |
| Epoch | época |
| Baseline | baseline |
| Ground truth | padrão-ouro quando houver um padrão-ouro estabelecido. Para anotações ou classes da tarefa, usar rótulo de referência ou classe de referência |
| Performance | performance |
| Accuracy | acurácia |
| Chance level | nível do acaso ou acurácia esperada ao acaso |
| Pipeline | pipeline, no feminino |
| Framework | framework |
| Benchmark | benchmark |

Quando “tentativa” puder designar tanto uma repetição do protocolo quanto uma tentativa motora, explicite a condição. Por exemplo, “Cada bloco incluiu 20 tentativas na condição de imagética motora e 20 na condição de tentativa motora”.

## Final review

Check the text, tables and figures against the same analysis ID. Verify denominators, signs, timing, reference conditions, statistical conclusions and sources. A reader should be able to identify what was measured, what was inferred and which questions remain open.
