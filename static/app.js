const form = document.querySelector("#prediction-form");
const resultPanel = document.querySelector("#prediction-result");
const resultName = document.querySelector("#prediction-name");
const errorMessage = document.querySelector("#form-error");
const predictButton = form.querySelector("button");

function formatParameters(parameters) {
  if ("kernel" in parameters) {
    return `C=${parameters.C}, ${parameters.kernel}`;
  }
  return `k=${parameters.n_neighbors}`;
}

function renderComparisons(comparisons) {
  const chart = document.querySelector("#comparison-chart");
  chart.replaceChildren();

  comparisons.forEach((item) => {
    const row = document.createElement("div");
    row.className = "chart-row";

    const label = document.createElement("div");
    label.className = "chart-label";
    label.textContent = item.model;
    label.title = `${item.model} · ${formatParameters(item.parameters)}`;

    const track = document.createElement("div");
    track.className = "chart-track";
    track.setAttribute("aria-label", `${item.model} cross-validation accuracy`);

    const fill = document.createElement("div");
    fill.className = "chart-fill";
    const scaledScore = ((item.cv_accuracy - 0.9) / 0.1) * 100;
    fill.style.width = `${Math.min(100, Math.max(0, scaledScore))}%`;
    track.append(fill);

    const score = document.createElement("div");
    score.className = "chart-score";
    score.textContent = item.cv_accuracy.toFixed(3);

    row.append(label, track, score);
    chart.append(row);
  });
}

async function loadMetrics() {
  const response = await fetch("/api/metrics");
  if (!response.ok) {
    throw new Error("Could not load the model results.");
  }
  const metrics = await response.json();
  document.querySelector("#row-count").textContent = metrics.dataset.rows;
  document.querySelector("#row-detail").textContent =
    `${metrics.dataset.training_rows} train · ${metrics.dataset.test_rows} test rows`;
  document.querySelector("#cv-score").textContent =
    `${(metrics.comparisons[0].cv_accuracy * 100).toFixed(1)}%`;
  document.querySelector("#test-score").textContent =
    `${(metrics.test_accuracy * 100).toFixed(1)}%`;
  document.querySelector("#test-detail").textContent =
    `${metrics.dataset.test_rows} held-out samples`;
  renderComparisons(metrics.comparisons);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorMessage.textContent = "";
  predictButton.disabled = true;
  predictButton.firstElementChild.textContent = "Predicting…";

  const measurements = Object.fromEntries(
    [...new FormData(form)].map(([name, value]) => [name, Number(value)])
  );

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(measurements),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Prediction failed. Please try again.");
    }
    resultName.textContent = result.prediction;
    resultPanel.className = `prediction-result ${result.prediction}`;
  } catch (error) {
    errorMessage.textContent = error.message;
  } finally {
    predictButton.disabled = false;
    predictButton.firstElementChild.textContent = "Predict species";
  }
});

loadMetrics().catch((error) => {
  document.querySelector("#comparison-chart").textContent = error.message;
  errorMessage.textContent = error.message;
});
