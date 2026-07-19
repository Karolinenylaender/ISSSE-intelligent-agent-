# Experiment and Results

This document describes the completed local LLM experiment, its analysis procedure, numerical results, and limitations. All generation calls use the fixed structured uncertainty-aware prompt and real Ollama model responses.

## Scenario Scope

The experiment uses autonomous emergency braking at a pedestrian crossing as its CPS scenario family. [CARLA ScenarioRunner](https://github.com/carla-simulator/scenario_runner) and its [pedestrian-crossing scenario](https://github.com/carla-simulator/scenario_runner/blob/master/srunner/scenarios/pedestrian_crossing.py) provide the reference ecosystem. The generated scenarios are not executed in CARLA during this experiment.

This scenario family provides a safety-critical setting where uncertainty can appear in perception, timing, environmental conditions, and scenario parameters.

## Model Selection

The experiment compares three open-weight model families to test whether the workflow depends on one model lineage. Open weights and local Ollama execution support reproducibility and keep the model choice explicit.

### Qwen

Qwen is included for its instruction-following and structured-reasoning capabilities. These capabilities are relevant when the model must follow a JSON schema containing parameters, uncertainty labels, and explanations. See the [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B) and [Qwen3 technical report](https://arxiv.org/abs/2505.09388).

### Mistral

Mistral represents a separate open-weight family designed for efficient deployment and general instruction following. It provides a comparison for model-dependent differences in structured scenario generation. See [Mistral Small 3.1](https://mistral.ai/news/mistral-small-3-1/).

### Gemma

Gemma provides a third independent model lineage designed for practical open-model use. Its inclusion increases model-family diversity. See the [Gemma 2 report](https://arxiv.org/abs/2408.00118).

## Prompt Design

Prompt structure affects how models interpret a task, constraints, and required output. The prototype and experiment therefore use the same fixed `prompts/structured_prompt.txt`. The prompt requires scenario parameters, generated code, rationale, developer feedback, confidence, realism, coverage intent, reproduction likelihood, and uncertainty labels.

Using one prompt keeps the webpage and experiment consistent, but prevents a prompt-sensitivity comparison. This is a construct-validity limitation. Relevant prompt-design background includes the [Prompt Pattern Catalog](https://arxiv.org/abs/2302.11382), [systematic prompt-engineering survey](https://arxiv.org/abs/2402.07927), and [Prompt Report](https://arxiv.org/abs/2406.06608).

## Uncertainty Taxonomy

The taxonomy combines uncertainty concerns from LLM confidence and calibration research with realism, coverage, and representativeness concerns from scenario-based testing. The labels are explainability signals indicating where review may be needed; they are not correctness measurements.

- `specification_uncertainty`: requirements or expected behavior are incomplete.
- `semantic_uncertainty`: natural language, source code, or an issue report is ambiguous.
- `realism_uncertainty`: physical or simulator plausibility is uncertain.
- `coverage_uncertainty`: the exercised behavior region or test objective is uncertain.
- `reproduction_uncertainty`: a generated scenario may not reproduce the reported failure.
- `model_uncertainty`: outputs vary across model families or repeated calls.
- `generation_uncertainty`: multiple valid scenarios may satisfy the same request.

Relevant background includes surveys of [LLM uncertainty quantification](https://arxiv.org/abs/2503.15850) and [rank calibration](https://arxiv.org/abs/2404.03163), together with work on [scenario representativeness](https://arxiv.org/abs/2202.12025) and [scenario-based testing for automated driving](https://arxiv.org/abs/2005.04045).

## Running the Experiment

From the repository root, run:

```bash
caffeinate -i .venv/bin/python src/experiments.py
```

Every completed call is appended to `data/results/experiment_checkpoint.jsonl`. Restarting the command skips completed calls and continues from the first unfinished condition. Final CSV and JSON summaries are rebuilt when all calls are complete.

## Experiment Design

The experiment covers:

- 3 model families: Qwen, Mistral, and Gemma.
- 3 input modes: existing code, natural-language request, and issue report.
- 1 fixed structured uncertainty-aware prompt.
- 3 developer goals: realism, coverage, and issue reproduction.
- 3 examples for each input mode.
- 3 repeated runs.
- 3 evaluation modes: single model, same-model ensemble, and multi-model ensemble.

Single-model generation produces:

```text
3 models x 3 input modes x 1 prompt x 3 goals x 3 examples x 3 runs
= 243 selected records
```

Same-model ensembles produce another 243 selected records. Each result is selected from three independent calls to the same model.

Multi-model ensembles produce:

```text
1 ensemble x 3 input modes x 1 prompt x 3 goals x 3 examples x 3 runs
= 81 selected records
```

The final dataset contains `243 + 243 + 81 = 567` selected records. Candidate generation requires `243 + (243 x 3) + (81 x 3) = 1,215` Ollama calls.

## Ensemble Selection

- `single_model`: one model makes one generation.
- `single_model_ensemble`: one model makes three independent generations.
- `multi_model_ensemble`: Qwen, Mistral, and Gemma each make one generation.

Only valid candidates are eligible for selection. The configured score is:

```text
score = 0.4 * realism_score - 0.3 * confidence - 0.3 * (1 - ambiguity_score)
```

Realism and confidence come from the LLM output. Ambiguity is derived from that output by `src/uncertainty_analyzer.py`. If every candidate is invalid, the selected record remains invalid and retains its validation errors.

## Analysis Procedure

The checkpoint contains all 1,215 raw calls, including invalid responses. The detailed result files contain the 567 selected records. Summaries group selected records by evaluation mode, model family, input mode, and developer goal.

Validity rates include every selected record. Confidence, realism, taxonomy size, ambiguity, reproduction likelihood, and variability averages use valid selected outputs because invalid responses do not provide a complete comparable schema.

The main output files are:

- `multi_input_detailed_results.csv` and `.json`: one selected record per condition.
- `multi_input_summary_metrics.csv` and `.json`: grouped condition summaries.
- `model_comparison_summary.csv` and `.json`: model and evaluation-mode summaries.

## Metrics

The metrics are operational measures defined for this prototype. Prior research
motivates what they examine, but the exact formulas are not presented as
standardized CPS-safety metrics.

- `validity_rate` is valid selected outputs divided by all selected outputs. It measures structural reliability: whether a response follows the required schema and parameter constraints. This is an implementation-defined measure calculated independently by `src/validator.py`; it does not measure scenario safety.
- `avg_confidence` is the mean LLM-reported confidence over valid outputs. Model self-evaluation has been studied by [Kadavath et al.](https://arxiv.org/abs/2207.05221), while broader limitations and calibration methods are reviewed in the [LLM uncertainty-quantification survey](https://arxiv.org/abs/2503.15850). The prototype records confidence as a self-report and does not assume it is calibrated.
- `avg_realism_score` is the mean LLM-reported realism over valid outputs. Its motivation comes from work on scenario representativeness and realistic scenario-based testing, including [de Gelder et al.](https://arxiv.org/abs/2202.12025) and [Neurohr et al.](https://arxiv.org/abs/2005.04045). It remains a model estimate until checked by experts or a simulator.
- `avg_taxonomy_size` is the mean number of uncertainty labels attached by the LLM. It is a prototype-defined summary of how many uncertainty categories the model identifies, informed by LLM uncertainty taxonomies such as [Liu et al.](https://arxiv.org/abs/2503.15850). More labels do not necessarily mean that an output is less correct.
- `avg_ambiguity_score` is the mean ambiguity value calculated from fields in valid model responses. This is a prototype-defined screening score combining input mode, uncertainty labels, and reproduction information. It is not a calibrated probability.
- `generation_variability` is unique valid scenario signatures divided by valid outputs. It is a simple prototype proxy for output diversity, motivated by the need for broad and representative scenario sets in scenario-based testing [de Gelder et al.](https://arxiv.org/abs/2202.12025). It does not measure behavioral test coverage in CARLA.
- `avg_reproduction_likelihood` is the mean LLM estimate for issue-report inputs where the field is provided. It is a prototype-defined self-report that must eventually be compared with actual issue reproduction.

## Results

The completed run contains 1,215 Ollama calls and 567 selected records. Of the selected records, 490 are valid, giving an overall validity rate of 86.4%.

| Evaluation mode | Model | Outputs | Validity | Confidence | Realism | Ambiguity | Variability |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single model | Gemma | 81 | 0.667 | 0.825 | 0.772 | 0.494 | 1.000 |
| Single model | Mistral | 81 | 0.988 | 0.846 | 0.798 | 0.483 | 0.900 |
| Single model | Qwen | 81 | 0.617 | 0.841 | 0.806 | 0.525 | 0.980 |
| Same-model ensemble | Gemma | 81 | 0.926 | 0.801 | 0.786 | 0.501 | 0.987 |
| Same-model ensemble | Mistral | 81 | 1.000 | 0.842 | 0.810 | 0.494 | 0.914 |
| Same-model ensemble | Qwen | 81 | 0.864 | 0.839 | 0.832 | 0.567 | 0.986 |
| Multi-model ensemble | All models | 81 | 0.988 | 0.826 | 0.811 | 0.532 | 0.963 |

At call level, Mistral produced 402 valid responses from 405 calls (99.3%), Qwen produced 275 (67.9%), and Gemma produced 264 (65.2%). Same-model ensembles increased selected-output validity from 75.7% to 93.0%. The multi-model ensemble produced 80 valid outputs from 81 conditions (98.8%) and selected Mistral 43 times, Qwen 25 times, and Gemma 13 times.

Across evaluation modes, issue-report inputs had 91.5% validity, natural-language requests 88.4%, and seed code 79.4%. Issue reports had the highest average ambiguity (0.648). Valid seed-code outputs had the highest confidence (0.852) and realism (0.821). The realism goal produced the highest realism score (0.850), while issue reproduction produced the highest ambiguity (0.554).

## Interpretation

Mistral is the strongest model for following the fixed prompt and schema. This is a structural-output result; it does not establish that Mistral produces the safest or most physically realistic scenarios.

Ensemble validity improves because additional candidates increase the chance that at least one response passes validation. Same-model ensembling increases Gemma validity by 25.9 percentage points and Qwen validity by 24.7 points. Mistral gains 1.2 points because its single generations are already highly valid.

Seed-code outputs combine the lowest validity with the highest self-reported confidence. Model confidence is therefore not a reliable indicator of schema compliance. Issue-report ambiguity is partly influenced by the analysis formula because reproduction uncertainty and reproduction likelihood contribute to ambiguity.

The selection score rewards higher realism, lower confidence, and higher ambiguity when the highest score is selected. The ensemble validity gain should therefore be attributed to multiple candidates and validation filtering, not calibrated uncertainty reduction. The score signs and weights require sensitivity analysis.

Among 274 invalid calls, 112 contain numeric type or range failures, 100 omit required fields, 36 lack a valid reproduction likelihood, and 22 fail through timeout, HTTP, or malformed JSON. Categories can overlap. Among valid selected outputs, `realism_uncertainty` appears in 410 of 490 records (83.7%) and is the dominant label.

## Discussion and Limitations

The experiment demonstrates real local generation, schema validation, model comparison, and ensemble comparison. It does not execute generated scenarios in CARLA, so it cannot establish physical realism, safety, or test effectiveness.

Confidence, realism, reproduction likelihood, and uncertainty labels are model self-reports rather than calibrated measurements. The experiment also uses one structured prompt, controlled examples, three candidates per ensemble, and a manually weighted selection score.

Future work should compare independently designed prompt formulations, test alternative selection-score signs and weights, obtain developer assessments of the explanations and uncertainty labels, and execute a selected subset using independently maintained simulator scenarios.

## Conclusion

Across 1,215 real Ollama calls, Mistral is the most reliable model for satisfying the required structured schema. Same-model and multi-model ensembles improve selected-output validity through candidate multiplicity and validation filtering. High self-reported confidence does not guarantee schema validity, and the reported uncertainty requires external validation before the generated scenarios can support safety claims.
