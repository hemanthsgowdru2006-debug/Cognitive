"""
NEO-EYE  —  predict_model.py  (fixed)
=======================================
FIXES:
  1. Feature names now match train_model.py exactly
  2. Uses snake_case keys matching what server.js sends
  3. Returns structured JSON instead of just a number
  4. Graceful error handling with fallback

Called by server.js as:
  python predict_model.py '{"eye_movement":2.77,"fixation":0.43,...}'
"""

import joblib
import sys
import json
import os

# ── Label map ─────────────────────────────────────────────────
COGNITIVE_LABELS = {
    0: "Normal — No significant concern detected",
    1: "Mild Concern — Some attention or fatigue indicators",
    2: "Significant Concern — Multiple indicators present"
}

# ── Feature order MUST match train_model.py exactly ──────────
FEATURE_COLS = ["eye_movement", "fixation", "pupil", "pursuit", "blink_rate"]

def main():
    # Parse input
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No input data provided", "prediction": 0, "label": COGNITIVE_LABELS[0]}))
        sys.exit(1)

    try:
        data = json.loads(sys.argv[1])
    except json.JSONDecodeError as e:
        print(json.dumps({"error": f"Invalid JSON: {e}", "prediction": 0, "label": COGNITIVE_LABELS[0]}))
        sys.exit(1)

    # Load model
    model_path = os.path.join(os.path.dirname(__file__), "cognitive_model.pkl")
    if not os.path.exists(model_path):
        print(json.dumps({"error": "Model file not found", "prediction": 0, "label": COGNITIVE_LABELS[0]}))
        sys.exit(1)

    try:
        model = joblib.load(model_path)
    except Exception as e:
        print(json.dumps({"error": f"Model load failed: {e}", "prediction": 0, "label": COGNITIVE_LABELS[0]}))
        sys.exit(1)

    # Build feature vector in correct order
    try:
        features = [[
            float(data.get("eye_movement", 0)),
            float(data.get("fixation",     0)),
            float(data.get("pupil",        0)),
            float(data.get("pursuit",      0)),
            float(data.get("blink_rate",   0))
        ]]
    except (ValueError, TypeError) as e:
        print(json.dumps({"error": f"Feature parse error: {e}", "prediction": 0, "label": COGNITIVE_LABELS[0]}))
        sys.exit(1)

    # Predict
    prediction = model.predict(features)[0]

    confidence = None
    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = float(max(probabilities))

    # Build response
    result = {
        "prediction": int(prediction),
        "label": COGNITIVE_LABELS.get(prediction, "Unknown"),
        "confidence": confidence,
        "probabilities": {
            "normal":      round(probabilities[0] * 100, 1) if probabilities is not None else None,
            "mild":        round(probabilities[1] * 100, 1) if probabilities is not None and len(probabilities) > 1 else None,
            "significant": round(probabilities[2] * 100, 1) if probabilities is not None and len(probabilities) > 2 else None
        }
    }

    print(json.dumps(result))

    result = {
        "prediction":    prediction,
        "label":         COGNITIVE_LABELS[prediction],
        "confidence":    confidence,
        "probabilities": {
            "normal":      round(probabilities[0] * 100, 1),
            "mild":        round(probabilities[1] * 100, 1) if len(probabilities) > 1 else 0,
            "significant": round(probabilities[2] * 100, 1) if len(probabilities) > 2 else 0
        }
    }

    print(json.dumps(result))

if __name__ == "__main__":
    main()