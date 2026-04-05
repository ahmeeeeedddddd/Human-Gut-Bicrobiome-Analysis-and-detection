import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    f1_score, roc_auc_score, accuracy_score,
    classification_report, ConfusionMatrixDisplay
)
from xgboost import XGBClassifier
import joblib

# Ensure output directories exist
os.makedirs("plots/model", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ============================================================
# Load Preprocessed Data
# ============================================================
print("=" * 60)
print("Loading Preprocessed Data")
print("=" * 60)

X_train = pd.read_csv("preprocessed_data/X_train.csv")
X_test  = pd.read_csv("preprocessed_data/X_test.csv")
y_train = pd.read_csv("preprocessed_data/y_train.csv").squeeze()
y_test  = pd.read_csv("preprocessed_data/y_test.csv").squeeze()

print(f"X_train: {X_train.shape}  |  X_test: {X_test.shape}")
print(f"y_train classes: {sorted(y_train.unique())}\n")

num_classes = y_train.nunique()

# ============================================================
# 2.1. Pipeline Construction
# ============================================================
print("=" * 60)
print("2.1. Pipeline Construction")
print("=" * 60)

clf_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("xgb_clf", XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        random_state=42,
        eval_metric="mlogloss",
        use_label_encoder=False,
        n_jobs=-1
    ))
])

print("Pipeline created:")
for step_name, step_obj in clf_pipeline.steps:
    print(f"  -> {step_name}: {type(step_obj).__name__}")
print()

# ============================================================
# 2.2. Model Training & Hyperparameters
# ============================================================
print("=" * 60)
print("2.2. Model Training & Hyperparameters")
print("=" * 60)

param_dist = {
    "xgb_clf__n_estimators":      [100, 200, 300],
    "xgb_clf__max_depth":         [3, 5, 7],
    "xgb_clf__learning_rate":     [0.01, 0.05, 0.1, 0.2],
    "xgb_clf__subsample":         [0.7, 0.8, 1.0],
    "xgb_clf__colsample_bytree":  [0.7, 0.8, 1.0],
    "xgb_clf__gamma":             [0, 0.1, 0.3],
    "xgb_clf__reg_lambda":        [1, 1.5, 2],
}

search = RandomizedSearchCV(
    clf_pipeline,
    param_distributions=param_dist,
    n_iter=20,
    scoring="f1_weighted",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("Running RandomizedSearchCV (20 iterations, 5-fold CV)...")
search.fit(X_train, y_train)

best_model = search.best_estimator_
print(f"\nBest Parameters:")
for k, v in search.best_params_.items():
    print(f"  {k}: {v}")
print(f"\nBest CV F1 (weighted): {search.best_score_:.4f}\n")

# Save the best model
joblib.dump(best_model, "models/xgb_classifier.pkl")
print("Model saved to 'models/xgb_classifier.pkl'\n")

# ============================================================
# 2.3. AI Model Evaluation — Classification
# ============================================================
print("=" * 60)
print("2.3. AI Model Evaluation — Classification")
print("=" * 60)

y_pred      = best_model.predict(X_test)
y_pred_prob = best_model.predict_proba(X_test)

# 2.3.1.1 — F1-Score
f1_macro    = f1_score(y_test, y_pred, average="macro")
f1_weighted = f1_score(y_test, y_pred, average="weighted")
print(f"2.3.1.1  F1-Score (macro):    {f1_macro:.4f}")
print(f"         F1-Score (weighted): {f1_weighted:.4f}")

# 2.3.1.2 — ROC-AUC Score
roc_auc = roc_auc_score(y_test, y_pred_prob, multi_class="ovr", average="weighted")
print(f"2.3.1.2  ROC-AUC Score:       {roc_auc:.4f}")

# 2.3.1.3 — Accuracy
acc = accuracy_score(y_test, y_pred)
print(f"2.3.1.3  Accuracy:            {acc:.4f}")

# 2.3.1.4 — Classification Report
print("\n2.3.1.4  Classification Report:")
print(classification_report(y_test, y_pred))

# --- Plot: Confusion Matrix ---
fig, ax = plt.subplots(figsize=(8, 6))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues")
ax.set_title("Confusion Matrix — XGBoost Classifier")
plt.tight_layout()
plt.savefig("plots/model/confusion_matrix.png", dpi=150)
plt.close()
print("Confusion matrix saved to 'plots/model/confusion_matrix.png'\n")

# --- Plot: Feature Importance ---
xgb_model = best_model.named_steps["xgb_clf"]
importances = xgb_model.feature_importances_
feat_names  = X_train.columns
top_n = 20
top_idx = np.argsort(importances)[::-1][:top_n]

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(feat_names[top_idx][::-1], importances[top_idx][::-1], color="steelblue")
ax.set_xlabel("Feature Importance (F-score)")
ax.set_title(f"Top {top_n} Feature Importances — XGBoost")
plt.tight_layout()
plt.savefig("plots/model/feature_importance.png", dpi=150)
plt.close()
print(f"Feature importance plot saved to 'plots/model/feature_importance.png'\n")

# ============================================================
# Summary
# ============================================================
print("=" * 60)
print("SECTION 2 — SUMMARY")
print("=" * 60)
print(f"  2.3 Classification  |  Accuracy: {acc:.4f}  |  F1 (weighted): {f1_weighted:.4f}  |  ROC-AUC: {roc_auc:.4f}")
print("=" * 60)
