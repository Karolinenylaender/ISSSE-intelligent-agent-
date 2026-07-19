"""Validation for untrusted structured LLM scenario outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from schema import (
    DEVELOPER_GOALS,
    INPUT_MODES,
    MODEL_FAMILIES,
    PROMPT_STYLES,
    ScenarioOutput,
    UNCERTAINTY_LABELS,
)


ALLOWED_WEATHER = {"clear", "rain", "fog"}
ALLOWED_VISIBILITY = {"high", "medium", "low"}
ALLOWED_ROAD_CONDITIONS = {"dry", "wet"}
REQUIRED_FIELDS = {
    "scenario_id",
    "input_id",
    "input_mode",
    "model_family",
    "prompt_style",
    "developer_goal",
    "generated_code",
    "parameters",
    "change_summary",
    "rationale",
    "developer_feedback",
    "confidence",
    "uncertainty_taxonomy",
    "realism_score",
    "coverage_intent",
    "reproduction_likelihood",
}
REQUIRED_PARAMETER_FIELDS = {
    "ego_speed_kmh",
    "pedestrian_distance_m",
    "pedestrian_crossing_speed_mps",
    "pedestrian_start_delay_s",
    "weather",
    "visibility",
    "road_condition",
    "sensor_noise_m",
}


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    errors: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _number_in_range(value: Any, low: float, high: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


def validate_output(
    output: ScenarioOutput | Mapping[str, Any],
    *,
    expected_input_id: str | None = None,
    expected_input_mode: str | None = None,
    expected_model_family: str | None = None,
    expected_prompt_style: str | None = None,
    expected_developer_goal: str | None = None,
) -> ValidationResult:
    """Validate a model response without repairing or filling missing values."""
    if isinstance(output, ScenarioOutput):
        payload = output.to_dict()
    elif isinstance(output, Mapping):
        payload = dict(output)
    else:
        return ValidationResult(False, ["output must be a JSON object"])

    errors: list[str] = []
    missing = sorted(REQUIRED_FIELDS - payload.keys())
    if missing:
        errors.append(f"missing required fields: {missing}")

    for field_name in (
        "scenario_id",
        "input_id",
        "generated_code",
        "change_summary",
        "rationale",
        "developer_feedback",
        "coverage_intent",
    ):
        if field_name in payload and (
            not isinstance(payload[field_name], str) or not payload[field_name].strip()
        ):
            errors.append(f"{field_name} must be a non-empty string")

    if payload.get("input_mode") not in INPUT_MODES:
        errors.append("input_mode must be one of the supported modes")
    if payload.get("model_family") not in MODEL_FAMILIES:
        errors.append("model_family must be one of the supported model families")
    if payload.get("prompt_style") not in PROMPT_STYLES:
        errors.append("prompt_style must be one of the supported prompt styles")
    if payload.get("developer_goal") not in DEVELOPER_GOALS:
        errors.append("developer_goal must be one of the supported developer goals")

    expected_values = {
        "input_id": expected_input_id,
        "input_mode": expected_input_mode,
        "model_family": expected_model_family,
        "prompt_style": expected_prompt_style,
        "developer_goal": expected_developer_goal,
    }
    for field_name, expected in expected_values.items():
        if expected is not None and payload.get(field_name) != expected:
            errors.append(f"{field_name} must match the request value {expected!r}")

    parameters = payload.get("parameters")
    if not isinstance(parameters, Mapping):
        errors.append("parameters must be a JSON object")
    else:
        missing_parameters = sorted(REQUIRED_PARAMETER_FIELDS - parameters.keys())
        if missing_parameters:
            errors.append(f"parameters missing required fields: {missing_parameters}")
        ranges = {
            "ego_speed_kmh": (20.0, 60.0),
            "pedestrian_distance_m": (5.0, 40.0),
            "pedestrian_crossing_speed_mps": (0.8, 2.0),
            "pedestrian_start_delay_s": (0.0, 4.0),
            "sensor_noise_m": (0.0, 5.0),
        }
        for name, (low, high) in ranges.items():
            if name in parameters and not _number_in_range(parameters[name], low, high):
                errors.append(f"{name} must be a number between {low} and {high}")
        if parameters.get("weather") not in ALLOWED_WEATHER:
            errors.append("weather must be one of ['clear', 'rain', 'fog']")
        if parameters.get("visibility") not in ALLOWED_VISIBILITY:
            errors.append("visibility must be one of ['high', 'medium', 'low']")
        if parameters.get("road_condition") not in ALLOWED_ROAD_CONDITIONS:
            errors.append("road_condition must be one of ['dry', 'wet']")

    for name in ("confidence", "realism_score"):
        if name in payload and not _number_in_range(payload[name], 0.0, 1.0):
            errors.append(f"{name} must be a number between 0.0 and 1.0")

    labels = payload.get("uncertainty_taxonomy")
    if not isinstance(labels, list):
        errors.append("uncertainty_taxonomy must be a list")
    else:
        invalid_labels = [label for label in labels if label not in UNCERTAINTY_LABELS]
        if invalid_labels:
            errors.append(f"uncertainty_taxonomy contains unsupported labels: {invalid_labels}")
        if payload.get("prompt_style") == "structured" and not labels:
            errors.append("structured outputs must include uncertainty taxonomy labels")

    reproduction = payload.get("reproduction_likelihood")
    if payload.get("input_mode") == "issue_report":
        if not _number_in_range(reproduction, 0.0, 1.0):
            errors.append("issue_report outputs require reproduction_likelihood between 0.0 and 1.0")
    elif reproduction is not None and not _number_in_range(reproduction, 0.0, 1.0):
        errors.append("reproduction_likelihood must be null or between 0.0 and 1.0")

    return ValidationResult(valid=not errors, errors=errors)
