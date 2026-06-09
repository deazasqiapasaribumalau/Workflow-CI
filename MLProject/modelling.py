"""
modelling.py — MLflow Project entry point
==========================================
Digunakan oleh workflow CI untuk re-training otomatis.
Menyimpan artefak ke DagsHub MLflow Tracking.
"""

import os
import json
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

# ============================================================
# SETUP TRACKING — bisa lokal atau DagsHub via env variable
# ============================================================
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "mlruns")
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("CreditScoring_CI")

# ============================================================
# LOAD DATA
# ============================================================
DATA_DIR = os.environ.get("DATA_DIR", "credit_scoring_preprocessing")

X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
X_test  = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).squeeze()
y_test  = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze()

print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")

# ============================================================
# HYPERPARAMETER TUNING
# ============================================================
param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10],
    "min_samples_split": [2, 5],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)

best_model  = grid_search.best_estimator_
best_params = grid_search.best_params_

# ============================================================
# PREDICTIONS & METRICS
# ============================================================
y_pred      = best_model.predict(X_test)
y_pred_prob = best_model.predict_proba(X_test)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_pred_prob)
cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="accuracy")

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def save_confusion_matrix(y_true, y_pred, path="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    classes = ["Not Default (0)", "Default (1)"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks); ax.set_xticklabels(classes, rotation=45)
    ax.set_yticks(tick_marks); ax.set_yticklabels(classes)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
    ax.set_title("Confusion Matrix")
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()
    return path

def save_roc_curve(y_true, y_prob, roc_auc, path="roc_curve.png"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC={roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "navy", lw=1, linestyle="--")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()
    return path

def save_feature_importance(model, feature_names, path="feature_importance.png"):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(indices)), importances[indices])
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis(); ax.set_xlabel("Importance"); ax.set_title("Feature Importance")
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()
    return path

# ============================================================
# MLFLOW LOGGING
# ============================================================
with mlflow.start_run(run_name="CI_RandomForest_GridSearchCV", nested=True):

    # Parameters
    mlflow.log_param("model", "RandomForestClassifier")
    mlflow.log_param("n_estimators", best_params["n_estimators"])
    mlflow.log_param("max_depth", best_params["max_depth"])
    mlflow.log_param("min_samples_split", best_params["min_samples_split"])
    mlflow.log_param("cv_folds", 5)

    # Metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("roc_auc", roc_auc)
    mlflow.log_metric("cv_mean", cv_scores.mean())
    mlflow.log_metric("cv_std", cv_scores.std())

    # Model
    mlflow.sklearn.log_model(best_model, "model")

    # Artifacts
    cm_path = save_confusion_matrix(y_test, y_pred)
    mlflow.log_artifact(cm_path)

    roc_path = save_roc_curve(y_test, y_pred_prob, roc_auc)
    mlflow.log_artifact(roc_path)

    fi_path = save_feature_importance(best_model, list(X_train.columns))
    mlflow.log_artifact(fi_path)

    report = classification_report(y_test, y_pred, output_dict=True)
    with open("classification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    mlflow.log_artifact("classification_report.json")

    cv_df = pd.DataFrame(grid_search.cv_results_)
    cv_df.to_csv("gridsearch_cv_results.csv", index=False)
    mlflow.log_artifact("gridsearch_cv_results.csv")

    run_id = mlflow.active_run().info.run_id
    print(f"\n✅ Training selesai! Run ID: {run_id}")
    print(f"   Accuracy : {accuracy:.4f}")
    print(f"   F1-Score : {f1:.4f}")
    print(f"   ROC-AUC  : {roc_auc:.4f}")

# Cleanup
for f in [cm_path, roc_path, fi_path, "classification_report.json", "gridsearch_cv_results.csv"]:
    if os.path.exists(f):
        os.remove(f)
