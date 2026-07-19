"""Strict Ollama-backed scenario generation.

This module contains no scenario fallback. A generation either comes from the
selected Ollama model or raises an error that the caller must report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib import request

from schema import DeveloperGoal, ModelFamily, PromptStyle, ScenarioInput


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = PROJECT_ROOT / "prompts"
OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL_MAP: dict[ModelFamily, str] = {
    "qwen3_8b": "qwen3:8b",
    "mistral_small_3_1": "mistral-small:latest",
    "gemma_2_9b_it": "gemma2:9b",
}

REQUIRED_OUTPUT_SCHEMA = {
    "scenario_id": "string",
    "input_id": "string copied from the request",
    "input_mode": "seed_code | nl_request | issue_report",
    "model_family": "qwen3_8b | mistral_small_3_1 | gemma_2_9b_it",
    "prompt_style": "structured",
    "developer_goal": "realism | coverage | reproduce_issue",
    "generated_code": "string containing Python scenario code",
    "parameters": {
        "ego_speed_kmh": "number, 20 to 60",
        "pedestrian_distance_m": "number, 5 to 40",
        "pedestrian_crossing_speed_mps": "number, 0.8 to 2.0",
        "pedestrian_start_delay_s": "number, 0.0 to 4.0",
        "weather": "clear | rain | fog",
        "visibility": "high | medium | low",
        "road_condition": "dry | wet",
        "sensor_noise_m": "number, 0.0 to 5.0",
    },
    "change_summary": "string",
    "rationale": "string",
    "developer_feedback": "natural-language string for a developer",
    "confidence": "number, 0.0 to 1.0",
    "uncertainty_taxonomy": [
        "zero or more supported uncertainty label strings"
    ],
    "realism_score": "number, 0.0 to 1.0",
    "coverage_intent": "string",
    "reproduction_likelihood": "number, 0.0 to 1.0 for issue_report; otherwise null",
}


def load_prompt(prompt_style: PromptStyle) -> str:
    """Load the fixed structured prompt verbatim from the repository."""
    path = PROMPTS_DIR / f"{prompt_style}_prompt.txt"
    return path.read_text(encoding="utf-8")


def build_generation_prompt(
    scenario_input: ScenarioInput,
    model_family: ModelFamily,
    prompt_style: PromptStyle,
    developer_goal: DeveloperGoal,
) -> str:
    """Add the experimental condition and strict output contract to a prompt."""
    source_code = scenario_input.source_code or "Not provided"
    schema_text = json.dumps(REQUIRED_OUTPUT_SCHEMA, indent=2)
    return (
        f"{load_prompt(prompt_style).strip()}\n\n"
        "EXPERIMENT CONDITION\n"
        f"Input ID: {scenario_input.input_id}\n"
        f"Input mode: {scenario_input.input_mode}\n"
        f"Model family label: {model_family}\n"
        f"Prompt style label: {prompt_style}\n"
        f"Developer goal: {developer_goal}\n\n"
        "SCENARIO INPUT\n"
        f"{scenario_input.source_text}\n\n"
        "SOURCE CODE, IF AVAILABLE\n"
        f"{source_code}\n\n"
        "REQUIRED OUTPUT SCHEMA\n"
        f"{schema_text}\n\n"
        "Return one JSON object only. Do not omit fields and do not wrap it in Markdown."
    )


def generate_scenario_output(
    scenario_input: ScenarioInput,
    model_family: ModelFamily,
    prompt_style: PromptStyle,
    developer_goal: DeveloperGoal,
    *,
    timeout: int = 180,
) -> dict[str, Any]:
    """Call one real local model and return its unmodified JSON object."""
    body = {
        "model": MODEL_MAP[model_family],
        "prompt": build_generation_prompt(
            scenario_input=scenario_input,
            model_family=model_family,
            prompt_style=prompt_style,
            developer_goal=developer_goal,
        ),
        "stream": False,
        "format": "json",
        # Prevent large model families from remaining loaded together on
        # memory-constrained machines during the multi-model experiment.
        "keep_alive": 0,
    }
    req = request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with request.urlopen(req, timeout=timeout) as response:
        ollama_payload = json.loads(response.read().decode("utf-8"))

    model_response = ollama_payload.get("response")
    if not isinstance(model_response, str):
        raise ValueError("Ollama response did not contain a text response")
    parsed = json.loads(model_response)
    if not isinstance(parsed, dict):
        raise ValueError("Model response must be a JSON object")
    return parsed
