const examples = {
  seed_code: `# Simplified from CARLA ScenarioRunner PedestrianCrossing.
def scenario():
    ego_speed_kmh = 30
    pedestrian_distance_m = 20
    pedestrian_crossing_speed_mps = 1.2
    pedestrian_start_delay_s = 1.0
    weather = "clear"
    visibility = "high"

Task: adapt this into a more challenging near-miss variant.`,
  nl_request:
    "Create a realistic pedestrian crossing scenario in fog where braking barely succeeds.",
  issue_report:
    "The ego vehicle failed to brake in time when a pedestrian entered late from the right under low visibility.",
};

function renderOutput(output) {
  const labels = output.uncertainty_taxonomy || [];
  document.querySelector("#feedback").textContent = output.developer_feedback;
  document.querySelector("#scenarioChange").textContent = output.change_summary;
  document.querySelector("#confidence").textContent = Number(output.confidence).toFixed(2);
  document.querySelector("#realism").textContent = Number(output.realism_score).toFixed(2);
  document.querySelector("#coverage").textContent = output.coverage_intent;
  document.querySelector("#backend").textContent = output.backend;
  document.querySelector("#structuredOutput").textContent = JSON.stringify(
    {
      parameters: output.parameters,
      change_summary: output.change_summary,
      rationale: output.rationale,
      uncertainty_taxonomy: output.uncertainty_taxonomy,
      confidence: output.confidence,
      realism_score: output.realism_score,
      coverage_intent: output.coverage_intent,
    },
    null,
    2,
  );
  document.querySelector("#jsonOutput").textContent = JSON.stringify(output, null, 2);
  document.querySelector("#uncertaintyTags").innerHTML = labels
    .map((label) => `<span class="tag">${label}</span>`)
    .join("");
}

function renderError(message) {
  document.querySelector("#feedback").textContent = message;
  document.querySelector("#scenarioChange").textContent = "No scenario was generated.";
  document.querySelector("#confidence").textContent = "-";
  document.querySelector("#realism").textContent = "-";
  document.querySelector("#coverage").textContent = "-";
  document.querySelector("#backend").textContent = "Ollama error";
  document.querySelector("#uncertaintyTags").innerHTML = "";
  document.querySelector("#structuredOutput").textContent = "{}";
  document.querySelector("#jsonOutput").textContent = "{}";
}

function syncModelFamilyControl() {
  const evaluationMode = document.querySelector("#evaluationMode").value;
  const modelFamily = document.querySelector("#modelFamily");
  const hint = document.querySelector("#modelFamilyHint");
  const usesAllModels = evaluationMode === "multi_model_ensemble";
  modelFamily.disabled = usesAllModels;
  hint.textContent = usesAllModels
    ? "All-model ensemble automatically uses Qwen, Mistral, and Gemma."
    : "";
}

async function generateScenario() {
  const button = document.querySelector("#generateButton");
  const feedback = document.querySelector("#feedback");
  const payload = {
    inputMode: document.querySelector("#inputMode").value,
    modelFamily: document.querySelector("#modelFamily").value,
    evaluationMode: document.querySelector("#evaluationMode").value,
    goal: document.querySelector("#goal").value,
    scenarioInput: document.querySelector("#scenarioInput").value.trim(),
  };

  const callDescription =
    payload.evaluationMode === "single_model"
      ? "one model call"
      : "three sequential model calls";
  const startedAt = Date.now();
  let elapsedSeconds = 0;

  button.disabled = true;
  button.textContent = "Generating... 0s";
  feedback.textContent = `Request accepted. Running ${callDescription} through Ollama. Ensemble modes can take several minutes.`;
  document.querySelector("#scenarioChange").textContent = "Waiting for the model response...";
  const timer = window.setInterval(() => {
    elapsedSeconds = Math.floor((Date.now() - startedAt) / 1000);
    button.textContent = `Generating... ${elapsedSeconds}s`;
  }, 1000);
  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) {
      const validationDetails = result.validation_errors
        ? ` Validation details: ${result.validation_errors}`
        : "";
      throw new Error(
        `${result.detail || result.error || `HTTP ${response.status}`}${validationDetails}`,
      );
    }
    renderOutput(result);
  } catch (error) {
    renderError(`Generation failed. ${error.message}`);
  } finally {
    window.clearInterval(timer);
    button.disabled = false;
    button.textContent = "Generate Scenario";
  }
}

document.querySelector("#exampleButton").addEventListener("click", () => {
  const mode = document.querySelector("#inputMode").value;
  document.querySelector("#scenarioInput").value = examples[mode];
});

document.querySelector("#generateButton").addEventListener("click", generateScenario);
document.querySelector("#evaluationMode").addEventListener("change", syncModelFamilyControl);
document.querySelector("#inputMode").addEventListener("change", () => {
  const mode = document.querySelector("#inputMode").value;
  document.querySelector("#scenarioInput").value = examples[mode];
});

document.querySelector("#fileInput").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  document.querySelector("#scenarioInput").value = await file.text();
});

document.querySelector("#scenarioInput").value = examples.seed_code;
syncModelFamilyControl();
