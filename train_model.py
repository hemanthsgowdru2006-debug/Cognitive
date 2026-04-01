import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ==============================
# 1. Load Dataset
# ==============================

df = pd.read_csv("cognitive_speech_dataset_5000.csv")

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Dataset size:", len(df))


# ==============================
# 2. Separate Features & Target
# ==============================

X = df.drop("risk_level", axis=1)
y = df["risk_level"]


# ==============================
# 3. Encode Target Labels
# ==============================

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)


# ==============================
# 4. Train-Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42
)


# ==============================
# 5. Train Model
# ==============================

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05
)

model.fit(X_train, y_train)


# ==============================
# 6. Model Evaluation
# ==============================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ==============================
# 7. Cross Validation
# ==============================

scores = cross_val_score(model, X, y_encoded, cv=5)

print("\nCross Validation Accuracy:", scores.mean())


# ==============================
# 8. Feature Importance
# ==============================

importance = model.feature_importances_
feature_names = X.columns

print("\nFeature Importance:")

for name, score in zip(feature_names, importance):
    print(f"{name} : {score:.4f}")


# Save feature importance file
importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
})

importance_df.to_csv("feature_importance.csv", index=False)


# ==============================
# 9. Save Model
# ==============================

joblib.dump(model, "cognitive_model.pkl")
joblib.dump(encoder, "label_encoder.pkl")

print("\nModel saved successfully!")


# ==============================
# 10. Save Metadata
# ==============================

metadata = {
    "model": "XGBoost",
    "dataset_size": len(df),
    "features": list(X.columns),
    "accuracy": float(accuracy)
}

joblib.dump(metadata, "model_metadata.pkl")

print("Metadata saved!")