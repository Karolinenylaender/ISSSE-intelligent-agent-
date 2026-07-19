"""Local webpage server backed exclusively by real Ollama model calls."""

from __future__ import annotations

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from scenario_generator import MODEL_MAP, generate_scenario_output
from schema import MODEL_FAMILIES, ScenarioInput, ScenarioOutput
from uncertainty_analyzer import analyze_output_uncertainty
from validator import validate_output


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
WEB_PROMPT_STYLE = "structured"


class InvalidModelOutputError(ValueError):
    """Raised when Ollama responds but no candidate satisfies the schema."""


def _candidate_score(output: ScenarioOutput) -> float:
    uncertainty = analyze_output_uncertainty(output.to_dict())
    return round(
        0.4 * output.realism_score
        - 0.3 * output.confidence
        - 0.3 * (1.0 - uncertainty.ambiguity_score),
        4,
    )


def _scenario_input(payload: dict[str, Any]) -> ScenarioInput:
    input_mode = payload.get("inputMode", "nl_request")
    text = str(payload.get("scenarioInput", ""))
    return ScenarioInput(
        input_id=str(payload.get("inputId", "web_input")),
        input_mode=input_mode,
        source_text=text,
        source_code=text if input_mode == "seed_code" else None,
    )


def _call_candidate(
    payload: dict[str, Any], model_family: str
) -> tuple[ScenarioOutput | None, list[str], dict[str, Any]]:
    try:
        raw = generate_scenario_output(
            scenario_input=_scenario_input(payload),
            model_family=model_family,
            prompt_style=WEB_PROMPT_STYLE,
            developer_goal=payload.get("goal", "realism"),
        )
    except Exception as exc:
        return None, [f"Ollama generation failed: {type(exc).__name__}: {exc}"], {}
    scenario_input = _scenario_input(payload)
    validation = validate_output(
        raw,
        expected_input_id=scenario_input.input_id,
        expected_input_mode=scenario_input.input_mode,
        expected_model_family=model_family,
        expected_prompt_style=WEB_PROMPT_STYLE,
        expected_developer_goal=payload.get("goal", "realism"),
    )
    if not validation.valid:
        return None, validation.errors, raw
    try:
        return ScenarioOutput.from_dict(raw), [], raw
    except (KeyError, TypeError, ValueError) as exc:
        return None, [f"schema parsing failed: {type(exc).__name__}: {exc}"], raw


def _generate(payload: dict[str, Any]) -> dict[str, Any]:
    evaluation_mode = payload.get("evaluationMode", "single_model")
    selected_model = payload.get("modelFamily", "qwen3_8b")
    if selected_model not in MODEL_MAP:
        raise ValueError(f"Unsupported model family: {selected_model}")

    if evaluation_mode == "single_model_ensemble":
        model_families = [selected_model, selected_model, selected_model]
        members = [selected_model]
    elif evaluation_mode == "multi_model_ensemble":
        model_families = list(MODEL_FAMILIES)
        members = list(MODEL_FAMILIES)
    elif evaluation_mode == "single_model":
        model_families = [selected_model]
        members = [selected_model]
    else:
        raise ValueError(f"Unsupported evaluation mode: {evaluation_mode}")

    candidates = []
    for index, model in enumerate(model_families, start=1):
        print(
            f"Ollama candidate {index}/{len(model_families)}: "
            f"{MODEL_MAP[model]}",
            flush=True,
        )
        candidates.append(_call_candidate(payload, model))
    valid_candidates = [candidate for candidate, _, _ in candidates if candidate is not None]
    if not valid_candidates:
        errors = [errors for _, errors, _ in candidates]
        if all(
            candidate_errors
            and candidate_errors[0].startswith("Ollama generation failed:")
            for candidate_errors in errors
        ):
            raise RuntimeError(json.dumps(errors))
        raise InvalidModelOutputError(json.dumps(errors))

    scored = sorted(
        ((candidate, _candidate_score(candidate)) for candidate in valid_candidates),
        key=lambda item: item[1],
        reverse=True,
    )
    selected, selected_score = scored[0]
    result = selected.to_dict()
    result.update(
        {
            "backend": f"ollama:{MODEL_MAP[selected.model_family]}",
            "evaluation_mode": evaluation_mode,
            "ensemble_members": members,
            "candidate_count": len(candidates),
            "valid_candidate_count": len(valid_candidates),
            "selected_candidate_score": selected_score,
            "ensemble_candidates": [
                {
                    "scenario_id": candidate.scenario_id,
                    "model_family": candidate.model_family,
                    "confidence": candidate.confidence,
                    "realism_score": candidate.realism_score,
                    "ambiguity_score": analyze_output_uncertainty(
                        candidate.to_dict()
                    ).ambiguity_score,
                    "score": score,
                }
                for candidate, score in scored
            ],
        }
    )
    return result


class ScenarioAgentHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(DOCS_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - http.server uses this name
        if self.path != "/api/generate":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            print(
                "Generation request accepted: "
                f"{payload.get('evaluationMode', 'single_model')}",
                flush=True,
            )
            result = _generate(payload)
        except json.JSONDecodeError as exc:
            self._send_json(400, {"error": f"Invalid request JSON: {exc}"})
            return
        except InvalidModelOutputError as exc:
            print(f"Model output failed validation: {exc}", flush=True)
            self._send_json(
                422,
                {"error": "Ollama returned invalid scenario output", "validation_errors": str(exc)},
            )
            return
        except Exception as exc:
            self._send_json(
                503,
                {
                    "error": "Ollama generation failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                },
            )
            return

        self._send_json(200, result)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), ScenarioAgentHandler)
    print("Scenario Agent running at http://127.0.0.1:8000")
    print("Scenario generation requires Ollama at http://localhost:11434")
    server.serve_forever()


if __name__ == "__main__":
    main()
