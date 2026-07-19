"""Experiment runner using only real local Ollama generations."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd

from scenario_generator import MODEL_MAP, generate_scenario_output
from schema import (
    DEVELOPER_GOALS,
    MODEL_FAMILIES,
    DeveloperGoal,
    ModelFamily,
    PromptStyle,
    ScenarioInput,
    ScenarioOutput,
)
from uncertainty_analyzer import analyze_output_uncertainty, generation_variability
from validator import ValidationResult, validate_output


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUTS_PATH = PROJECT_ROOT / "data" / "experiments" / "scenario_inputs.json"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
CHECKPOINT_PATH = RESULTS_DIR / "experiment_checkpoint.jsonl"

RUNS = 3
SELF_ENSEMBLE_CANDIDATES = 3
EXPERIMENT_PROMPT_STYLES: tuple[PromptStyle, ...] = ("structured",)
TOTAL_GENERATION_CALLS = 1215
_generation_call_count = 0
_completed_attempts: dict[str, "GenerationAttempt"] = {}


@dataclass(frozen=True)
class GenerationAttempt:
    raw_output: dict[str, Any]
    output: ScenarioOutput | None
    validation: ValidationResult
    backend: str


def _load_checkpoint() -> dict[str, GenerationAttempt]:
    """Load completed calls; ignore a partially written final JSONL line."""
    attempts: dict[str, GenerationAttempt] = {}
    if not CHECKPOINT_PATH.exists():
        return attempts
    with CHECKPOINT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
                validation = ValidationResult(**record["validation"])
                raw_output = record["raw_output"]
                output = ScenarioOutput.from_dict(raw_output) if validation.valid else None
                attempts[record["call_id"]] = GenerationAttempt(
                    raw_output=raw_output,
                    output=output,
                    validation=validation,
                    backend=record["backend"],
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return attempts


def _save_checkpoint(call_id: str, attempt: GenerationAttempt) -> None:
    """Persist one completed Ollama call before the experiment continues."""
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "call_id": call_id,
        "raw_output": attempt.raw_output,
        "validation": attempt.validation.to_dict(),
        "backend": attempt.backend,
    }
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
        file.flush()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def _load_inputs() -> list[ScenarioInput]:
    with INPUTS_PATH.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    return [ScenarioInput(**item) for item in payload]


def _summarize(group_df: pd.DataFrame, group_fields: tuple[str, ...]) -> dict[str, Any]:
    summary = {field: group_df.iloc[0][field] for field in group_fields}
    valid_df = group_df[group_df["valid"]]
    summary.update(
        {
            "n_outputs": int(len(group_df)),
            "validity_rate": round(float(group_df["valid"].mean()), 3),
            "avg_confidence": _mean_or_none(valid_df["confidence"]),
            "avg_realism_score": _mean_or_none(valid_df["realism_score"]),
            "avg_taxonomy_size": _mean_or_none(valid_df["taxonomy_size"]),
            "avg_ambiguity_score": _mean_or_none(valid_df["ambiguity_score"]),
            "generation_variability": generation_variability(valid_df.to_dict(orient="records")),
            "avg_reproduction_likelihood": _mean_or_none(valid_df["reproduction_likelihood"]),
        }
    )
    return summary


def _mean_or_none(series: pd.Series) -> float | None:
    values = series.dropna()
    return round(float(values.mean()), 3) if not values.empty else None


def _candidate_score(output: ScenarioOutput) -> float:
    """Apply the specified score using only LLM output and its uncertainty analysis."""
    uncertainty = analyze_output_uncertainty(output.to_dict())
    return round(
        0.4 * output.realism_score
        - 0.3 * output.confidence
        - 0.3 * (1.0 - uncertainty.ambiguity_score),
        4,
    )


def _risk_disagreement(attempts: list[GenerationAttempt]) -> float | None:
    valid_outputs = [attempt.output for attempt in attempts if attempt.output is not None]
    if len(valid_outputs) < 2:
        return None
    intents = {output.coverage_intent for output in valid_outputs}
    return round((len(intents) - 1) / (len(valid_outputs) - 1), 3)


def _select_candidate(
    attempts: list[GenerationAttempt],
) -> tuple[GenerationAttempt, float | None]:
    scored = [
        (attempt, _candidate_score(attempt.output))
        for attempt in attempts
        if attempt.output is not None
    ]
    if not scored:
        return attempts[0], None
    return max(scored, key=lambda item: item[1])


def _generate_candidate(
    scenario_input: ScenarioInput,
    model_family: ModelFamily,
    prompt_style: PromptStyle,
    developer_goal: DeveloperGoal,
    call_id: str,
) -> GenerationAttempt:
    global _generation_call_count
    _generation_call_count += 1
    call_number = _generation_call_count
    backend = f"ollama:{MODEL_MAP[model_family]}"
    if call_id in _completed_attempts:
        attempt = _completed_attempts[call_id]
        status = "VALID" if attempt.validation.valid else "INVALID"
        print(
            f"[{call_number}/{TOTAL_GENERATION_CALLS}] RESUMED {status}: {call_id}",
            flush=True,
        )
        return attempt
    print(
        f"[{call_number}/{TOTAL_GENERATION_CALLS}] Calling {MODEL_MAP[model_family]} "
        f"for {scenario_input.input_id}, {prompt_style}, {developer_goal}...",
        flush=True,
    )
    try:
        raw_output = generate_scenario_output(
            scenario_input=scenario_input,
            model_family=model_family,
            prompt_style=prompt_style,
            developer_goal=developer_goal,
        )
    except Exception as exc:
        validation = ValidationResult(
            valid=False,
            errors=[f"Ollama generation failed: {type(exc).__name__}: {exc}"],
        )
        print(f"[{call_number}/{TOTAL_GENERATION_CALLS}] ERROR: {validation.errors[0]}", flush=True)
        attempt = GenerationAttempt({}, None, validation, backend)
        _save_checkpoint(call_id, attempt)
        _completed_attempts[call_id] = attempt
        return attempt

    validation = validate_output(
        raw_output,
        expected_input_id=scenario_input.input_id,
        expected_input_mode=scenario_input.input_mode,
        expected_model_family=model_family,
        expected_prompt_style=prompt_style,
        expected_developer_goal=developer_goal,
    )
    if not validation.valid:
        print(
            f"[{call_number}/{TOTAL_GENERATION_CALLS}] INVALID: "
            f"{' | '.join(validation.errors)}",
            flush=True,
        )
        attempt = GenerationAttempt(raw_output, None, validation, backend)
        _save_checkpoint(call_id, attempt)
        _completed_attempts[call_id] = attempt
        return attempt
    try:
        output = ScenarioOutput.from_dict(raw_output)
    except (KeyError, TypeError, ValueError) as exc:
        validation = ValidationResult(
            valid=False,
            errors=[*validation.errors, f"schema parsing failed: {type(exc).__name__}: {exc}"],
        )
        print(f"[{call_number}/{TOTAL_GENERATION_CALLS}] INVALID: {validation.errors[-1]}", flush=True)
        attempt = GenerationAttempt(raw_output, None, validation, backend)
        _save_checkpoint(call_id, attempt)
        _completed_attempts[call_id] = attempt
        return attempt
    print(
        f"[{call_number}/{TOTAL_GENERATION_CALLS}] VALID: {output.scenario_id}",
        flush=True,
    )
    attempt = GenerationAttempt(raw_output, output, validation, backend)
    _save_checkpoint(call_id, attempt)
    _completed_attempts[call_id] = attempt
    return attempt


def _row_from_attempt(
    attempt: GenerationAttempt,
    scenario_input: ScenarioInput,
    model_family: str,
    prompt_style: PromptStyle,
    developer_goal: DeveloperGoal,
    evaluation_mode: str,
    ensemble_id: str,
    ensemble_members: list[str],
    attempts: list[GenerationAttempt],
    selected_candidate_score: float | None,
    run_index: int,
) -> dict[str, Any]:
    raw = attempt.raw_output
    parameters = raw.get("parameters") if isinstance(raw.get("parameters"), dict) else {}
    uncertainty = (
        analyze_output_uncertainty(attempt.output.to_dict()).to_dict()
        if attempt.output is not None
        else {}
    )
    candidate_errors = [item.validation.errors for item in attempts if not item.validation.valid]
    return {
        "evaluation_mode": evaluation_mode,
        "ensemble_id": ensemble_id,
        "ensemble_members": "|".join(ensemble_members),
        "candidate_count": len(attempts),
        "valid_candidate_count": sum(item.validation.valid for item in attempts),
        "selected_candidate_score": selected_candidate_score,
        "ensemble_disagreement": _risk_disagreement(attempts),
        "model_family": model_family,
        "selected_model_family": raw.get("model_family"),
        "input_mode": scenario_input.input_mode,
        "prompt_style": prompt_style,
        "developer_goal": developer_goal,
        "run_index": run_index,
        "input_id": scenario_input.input_id,
        "scenario_id": raw.get("scenario_id"),
        "ego_speed_kmh": parameters.get("ego_speed_kmh"),
        "pedestrian_distance_m": parameters.get("pedestrian_distance_m"),
        "pedestrian_crossing_speed_mps": parameters.get("pedestrian_crossing_speed_mps"),
        "pedestrian_start_delay_s": parameters.get("pedestrian_start_delay_s"),
        "weather": parameters.get("weather"),
        "visibility": parameters.get("visibility"),
        "road_condition": parameters.get("road_condition"),
        "sensor_noise_m": parameters.get("sensor_noise_m"),
        "change_summary": raw.get("change_summary"),
        "rationale": raw.get("rationale"),
        "confidence": raw.get("confidence"),
        "realism_score": raw.get("realism_score"),
        "coverage_intent": raw.get("coverage_intent"),
        "reproduction_likelihood": raw.get("reproduction_likelihood"),
        "uncertainty_taxonomy": "|".join(raw.get("uncertainty_taxonomy", []))
        if isinstance(raw.get("uncertainty_taxonomy"), list)
        else None,
        "valid": attempt.validation.valid,
        "validation_errors": "|".join(attempt.validation.errors),
        "candidate_validation_errors": json.dumps(candidate_errors),
        "taxonomy_size": uncertainty.get("taxonomy_size"),
        "confidence_band": uncertainty.get("confidence_band"),
        "realism_band": uncertainty.get("realism_band"),
        "ambiguity_score": uncertainty.get("ambiguity_score"),
        "developer_feedback": raw.get("developer_feedback"),
        "generated_code": raw.get("generated_code"),
        "backend": attempt.backend,
        "raw_model_output": json.dumps(raw),
    }


def run_experiments() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the 567-record, structured-prompt design with real Ollama calls."""
    global _generation_call_count, _completed_attempts
    _generation_call_count = 0
    _completed_attempts = _load_checkpoint()
    if _completed_attempts:
        print(
            f"Resuming with {len(_completed_attempts)} completed Ollama calls from "
            f"{CHECKPOINT_PATH}",
            flush=True,
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scenario_inputs = _load_inputs()
    detailed_rows: list[dict[str, Any]] = []

    for input_mode in ("seed_code", "nl_request", "issue_report"):
        mode_inputs = [item for item in scenario_inputs if item.input_mode == input_mode]
        for prompt_style in EXPERIMENT_PROMPT_STYLES:
            for developer_goal in DEVELOPER_GOALS:
                for run_index in range(1, RUNS + 1):
                    for scenario_input in mode_inputs:
                        for model_family in MODEL_FAMILIES:
                            attempt = _generate_candidate(
                                scenario_input,
                                model_family,
                                prompt_style,
                                developer_goal,
                                call_id=(
                                    f"single::{model_family}::{input_mode}::{prompt_style}::"
                                    f"{developer_goal}::{run_index}::{scenario_input.input_id}"
                                ),
                            )
                            detailed_rows.append(
                                _row_from_attempt(
                                    attempt,
                                    scenario_input,
                                    model_family,
                                    prompt_style,
                                    developer_goal,
                                    "single_model",
                                    model_family,
                                    [model_family],
                                    [attempt],
                                    None,
                                    run_index,
                                )
                            )

                        for model_family in MODEL_FAMILIES:
                            attempts = [
                                _generate_candidate(
                                    scenario_input,
                                    model_family,
                                    prompt_style,
                                    developer_goal,
                                    call_id=(
                                        f"self::{model_family}::{candidate_index}::{input_mode}::"
                                        f"{prompt_style}::{developer_goal}::{run_index}::"
                                        f"{scenario_input.input_id}"
                                    ),
                                )
                                for candidate_index in range(1, SELF_ENSEMBLE_CANDIDATES + 1)
                            ]
                            selected, selected_score = _select_candidate(attempts)
                            detailed_rows.append(
                                _row_from_attempt(
                                    selected,
                                    scenario_input,
                                    model_family,
                                    prompt_style,
                                    developer_goal,
                                    "single_model_ensemble",
                                    f"{model_family}_self_ensemble",
                                    [model_family],
                                    attempts,
                                    selected_score,
                                    run_index,
                                )
                            )

                        attempts = [
                            _generate_candidate(
                                scenario_input,
                                model_family,
                                prompt_style,
                                developer_goal,
                                call_id=(
                                    f"multi::{model_family}::{input_mode}::{prompt_style}::"
                                    f"{developer_goal}::{run_index}::{scenario_input.input_id}"
                                ),
                            )
                            for model_family in MODEL_FAMILIES
                        ]
                        selected, selected_score = _select_candidate(attempts)
                        detailed_rows.append(
                            _row_from_attempt(
                                selected,
                                scenario_input,
                                "all_models",
                                prompt_style,
                                developer_goal,
                                "multi_model_ensemble",
                                "all_models_ensemble",
                                list(MODEL_FAMILIES),
                                attempts,
                                selected_score,
                                run_index,
                            )
                        )

    detailed_df = pd.DataFrame(detailed_rows)
    summary_fields = (
        "evaluation_mode",
        "model_family",
        "input_mode",
        "prompt_style",
        "developer_goal",
    )
    summary_rows = [
        _summarize(group_df, summary_fields)
        for _, group_df in detailed_df.groupby(list(summary_fields), sort=True)
    ]
    summary_df = pd.DataFrame(summary_rows).sort_values(list(summary_fields)).reset_index(drop=True)
    model_summary_rows = [
        _summarize(group_df, ("evaluation_mode", "model_family"))
        for _, group_df in detailed_df.groupby(["evaluation_mode", "model_family"], sort=True)
    ]
    model_summary_df = pd.DataFrame(model_summary_rows).sort_values(
        ["evaluation_mode", "model_family"]
    ).reset_index(drop=True)

    detailed_df.to_csv(RESULTS_DIR / "multi_input_detailed_results.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / "multi_input_summary_metrics.csv", index=False)
    model_summary_df.to_csv(RESULTS_DIR / "model_comparison_summary.csv", index=False)
    _write_json(RESULTS_DIR / "multi_input_detailed_results.json", detailed_rows)
    _write_json(RESULTS_DIR / "multi_input_summary_metrics.json", summary_rows)
    _write_json(RESULTS_DIR / "model_comparison_summary.json", model_summary_rows)

    print("\nScenario Agent Model Summary")
    print(model_summary_df.to_string(index=False))
    print("\nScenario Agent Condition Summary")
    print(summary_df.to_string(index=False))
    return detailed_df, summary_df, model_summary_df


if __name__ == "__main__":
    run_experiments()
