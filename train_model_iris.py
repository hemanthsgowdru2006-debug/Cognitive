"""
NEO-EYE  —  train_model.py  (fixed)
=====================================
CRITICAL FIX: Train ONLY on the 5 features that
predict_model.py actually sends at runtime:
  eye_movement, fixation, pupil, pursuit, blink_rate

Do NOT train on age / gender / emotion —
those are not reliably available during prediction.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# ── Load data ────────────────────────────────────────────────
df = pd.read_csv("neo_eye_dataset_1500.csv")

print("Dataset loaded:", df.shape)
print("\nCognitive label distribution:")
print(df["cognitive"].value_counts().sort_index())

# ── FIXED: Use only the 5 features predict_model.py will send ─
FEATURE_COLS = ["eye_movement", "fixation", "pupil", "pursuit", "blink_rate"]

X = df[FEATURE_COLS]
y = df["cognitive"]

print(f"\nTraining on features: {FEATURE_COLS}")

# ── Train/test split ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train RandomForest ────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    class_weight="balanced",   # handles imbalanced classes
    random_state=42
)

model.fit(X_train, y_train)

# ── Evaluate ─────────────────────────────────────────────────
accuracy = model.score(X_test, y_test)
y_pred   = model.predict(X_test)

print(f"\nModel Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=["Normal (0)", "Mild Concern (1)", "High Concern (2)"]))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nFeature Importances:")
for feat, imp in sorted(zip(FEATURE_COLS, model.feature_importances_),
                         key=lambda x: x[1], reverse=True):
    print(f"  {feat:<16} {imp:.4f}")

# ── Save model ────────────────────────────────────────────────
joblib.dump(model, "cognitive_model.pkl")
print("\nModel saved: cognitive_model.pkl")
print("Feature order saved — predict_model.py must use same order:")
print(f"  {FEATURE_COLS}")