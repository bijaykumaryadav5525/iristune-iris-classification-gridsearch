from math import isfinite
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
import joblib


ROOT = Path(__file__).resolve().parent
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
MODEL_PATH = ROOT / "models" / "iris_tuned_model.joblib"

app = Flask(__name__, static_folder="static", static_url_path="/static")


def load_notebook_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Notebook model not found at {MODEL_PATH}. Run all cells in "
            "GridSearchCV.ipynb, including its export cell, before starting the app."
        )

    bundle = joblib.load(MODEL_PATH)
    required_keys = {"model", "species", "metrics"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError(f"Model bundle at {MODEL_PATH} is missing required data.")

    model = bundle["model"]
    species = bundle["species"]
    metrics = bundle["metrics"]
    if not callable(getattr(model, "predict", None)):
        raise TypeError(f"Model bundle at {MODEL_PATH} does not contain a prediction model.")
    if not isinstance(species, list) or not all(isinstance(name, str) for name in species):
        raise ValueError(f"Model bundle at {MODEL_PATH} has an invalid species list.")
    if not isinstance(metrics, dict):
        raise ValueError(f"Model bundle at {MODEL_PATH} has invalid metrics.")

    return model, species, metrics


model, species_names, model_metrics = load_notebook_model()


@app.route("/")
def dashboard():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/notebook")
def download_notebook():
    return send_from_directory(ROOT, "GridSearchCV.ipynb", as_attachment=True)


@app.route("/api/metrics")
def get_metrics():
    return jsonify(model_metrics)


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object with the four flower measurements."}), 400

    values = []
    for feature in FEATURES:
        value = payload.get(feature)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return jsonify({"error": f"'{feature}' must be a number."}), 400
        try:
            value = float(value)
        except (OverflowError, ValueError):
            return jsonify({"error": f"'{feature}' must be a finite number."}), 400
        if not isfinite(value):
            return jsonify({"error": f"'{feature}' must be a finite number."}), 400
        if not 0 < value <= 10:
            return jsonify({"error": f"'{feature}' must be above 0 and at most 10 cm."}), 400
        values.append(value)

    prediction_index = int(model.predict(pd.DataFrame([values], columns=FEATURES))[0])
    if not 0 <= prediction_index < len(species_names):
        raise ValueError(f"Model returned an unknown species index: {prediction_index}")
    return jsonify({"prediction": species_names[prediction_index]})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
