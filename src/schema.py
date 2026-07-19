"""Shared schema for the multi-input scenario agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


InputMode = Literal["seed_code", "nl_request", "issue_report"]
PromptStyle = Literal["structured"]
ModelFamily = Literal["qwen3_8b", "mistral_small_3_1", "gemma_2_9b_it"]
DeveloperGoal = Literal["realism", "coverage", "reproduce_issue"]
EvaluationMode = Literal["single_model", "single_model_ensemble", "multi_model_ensemble"]
UncertaintyLabel = Literal[
    "specification_uncertainty",
    "semantic_uncertainty",
    "realism_uncertainty",
    "coverage_uncertainty",
    "reproduction_uncertainty",
    "model_uncertainty",
    "generation_uncertainty",
]

INPUT_MODES: tuple[InputMode, ...] = ("seed_code", "nl_request", "issue_report")
PROMPT_STYLES: tuple[PromptStyle, ...] = ("structured",)
MODEL_FAMILIES: tuple[ModelFamily, ...] = ("qwen3_8b", "mistral_small_3_1", "gemma_2_9b_it")
DEVELOPER_GOALS: tuple[DeveloperGoal, ...] = ("realism", "coverage", "reproduce_issue")
EVALUATION_MODES: tuple[EvaluationMode, ...] = (
    "single_model",
    "single_model_ensemble",
    "multi_model_ensemble",
)
UNCERTAINTY_LABELS: tuple[UncertaintyLabel, ...] = (
    "specification_uncertainty",
    "semantic_uncertainty",
    "realism_uncertainty",
    "coverage_uncertainty",
    "reproduction_uncertainty",
    "model_uncertainty",
    "generation_uncertainty",
)


@dataclass(frozen=True)
class ScenarioParameters:
    ego_speed_kmh: float
    pedestrian_distance_m: float
    pedestrian_crossing_speed_mps: float
    pedestrian_start_delay_s: float
    weather: str
    visibility: str
    road_condition: str
    sensor_noise_m: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScenarioInput:
    input_id: str
    input_mode: InputMode
    source_text: str
    source_code: str | None = None
    source_reference: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScenarioOutput:
    scenario_id: str
    input_id: str
    input_mode: InputMode
    model_family: ModelFamily
    prompt_style: PromptStyle
    developer_goal: DeveloperGoal
    generated_code: str
    parameters: ScenarioParameters
    change_summary: str
    rationale: str
    developer_feedback: str
    confidence: float
    uncertainty_taxonomy: list[UncertaintyLabel]
    realism_score: float
    coverage_intent: str
    reproduction_likelihood: float | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["parameters"] = self.parameters.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ScenarioOutput":
        """Parse an already validated model response without adding defaults."""
        return cls(
            scenario_id=payload["scenario_id"],
            input_id=payload["input_id"],
            input_mode=payload["input_mode"],
            model_family=payload["model_family"],
            prompt_style=payload["prompt_style"],
            developer_goal=payload["developer_goal"],
            generated_code=payload["generated_code"],
            parameters=ScenarioParameters(**payload["parameters"]),
            change_summary=payload["change_summary"],
            rationale=payload["rationale"],
            developer_feedback=payload["developer_feedback"],
            confidence=payload["confidence"],
            uncertainty_taxonomy=payload["uncertainty_taxonomy"],
            realism_score=payload["realism_score"],
            coverage_intent=payload["coverage_intent"],
            reproduction_likelihood=payload["reproduction_likelihood"],
        )
