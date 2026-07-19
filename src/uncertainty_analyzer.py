"""Uncertainty analysis for the multi-input scenario agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class OutputUncertaintyResult:
    taxonomy_size: int
    confidence_band: str
    realism_band: str
    ambiguity_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _band(value: float) -> str:
    if value >= 0.8:
        return "high"
    if value >= 0.5:
        return "medium"
    return "low"


def analyze_output_uncertainty(output: dict[str, Any]) -> OutputUncertaintyResult:
    """Derive comparison metrics from fields supplied by the LLM.

    This function does not create or repair uncertainty labels. It only analyzes
    the taxonomy and scores already present in a validated model response.
    """
    taxonomy = output.get("uncertainty_taxonomy", [])
    confidence = float(output["confidence"])
    realism_score = float(output["realism_score"])
    reproduction_likelihood = output.get("reproduction_likelihood")

    ambiguity_score = 0.15 * len(taxonomy)
    if output["input_mode"] == "nl_request":
        ambiguity_score += 0.2
    if output["input_mode"] == "issue_report":
        ambiguity_score += 0.15
    if reproduction_likelihood is not None:
        ambiguity_score += 1.0 - float(reproduction_likelihood)
    ambiguity_score += max(0.0, 0.7 - confidence) * 0.5

    return OutputUncertaintyResult(
        taxonomy_size=len(taxonomy),
        confidence_band=_band(confidence),
        realism_band=_band(realism_score),
        ambiguity_score=round(min(1.0, ambiguity_score), 3),
    )


def generation_variability(outputs: list[dict[str, Any]]) -> float:
    if not outputs:
        return 0.0
    signatures = {
        (
            output["input_mode"],
            output.get("ego_speed_kmh", output.get("parameters", {}).get("ego_speed_kmh")),
            output.get("pedestrian_distance_m", output.get("parameters", {}).get("pedestrian_distance_m")),
            output.get("weather", output.get("parameters", {}).get("weather")),
            output.get("visibility", output.get("parameters", {}).get("visibility")),
            output["coverage_intent"],
        )
        for output in outputs
    }
    return round(len(signatures) / len(outputs), 3)
