"""
train_signals.py — Migration + logging des modèles Signal Detection vers MLflow
Lance : python src/training/train_signals.py
"""

import mlflow
import mlflow.sklearn
import pickle
import json
from pathlib import Path
from datetime import datetime

# ================================================================
# CONFIG
# ================================================================
MODELS_DIR  = Path("models")
import os
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT  = "signal_detection"

mlflow.set_tracking_uri(MLFLOW_URI)
print(f"  Tracking URI : {mlflow.get_tracking_uri()}")

# ================================================================
# TEST DE CONNEXION
# ================================================================
try:
    mlflow.set_experiment(EXPERIMENT)
    print(f"  Expérience   : {EXPERIMENT}")
except Exception as e:
    print(f"  MLflow non accessible : {e}")
    raise

# ================================================================
# CHARGEMENT DES MÉTRIQUES DEPUIS metadata_signals.json
# ================================================================
metadata = {}
meta_path = MODELS_DIR / "metadata_signals.json"
if meta_path.exists():
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    print(f"  Metadata chargé | best={metadata.get('best_classifier')}")
else:
    print("  metadata_signals.json absent")

# Extraire les métriques RF et DT
rf_metrics = metadata.get("metrics", {}).get("random_forest", {})
dt_metrics = metadata.get("metrics", {}).get("decision_tree", {})
thresholds = metadata.get("thresholds", {})

# ================================================================
# MIGRATION VERS MLFLOW
# ================================================================
def migrate_signal_models():
    print("\n  Migration Signal models → MLflow...")

    run_name = f"signals_{datetime.now().strftime('%Y%m%d_%H%M')}"

    with mlflow.start_run(run_name=run_name) as run:

        # ── Paramètres ─────────────────────────────────────────
        mlflow.log_param("best_classifier",  metadata.get("best_classifier", "unknown"))
        mlflow.log_param("contamination",    metadata.get("contamination", 0.35))
        mlflow.log_param("n_train",          metadata.get("n_train", 0))
        mlflow.log_param("n_test",           metadata.get("n_test", 0))
        mlflow.log_param("n_flagged",        metadata.get("n_flagged", 0))
        mlflow.log_param("p33_threshold",    thresholds.get("p33", 0))
        mlflow.log_param("p66_threshold",    thresholds.get("p66", 0))
        mlflow.log_param("iso_weight",       0.6)
        mlflow.log_param("clf_weight",       0.4)

        # ── Métriques Random Forest ────────────────────────────
        if rf_metrics:
            mlflow.log_metric("rf_accuracy",  rf_metrics.get("Accuracy",  0))
            mlflow.log_metric("rf_precision", rf_metrics.get("Precision", 0))
            mlflow.log_metric("rf_recall",    rf_metrics.get("Recall",    0))
            mlflow.log_metric("rf_f1",        rf_metrics.get("F1-Score",  0))
            roc = rf_metrics.get("ROC-AUC")
            if roc:
                mlflow.log_metric("rf_roc_auc", roc)
            print(f"  RF — F1={rf_metrics.get('F1-Score')}% | Acc={rf_metrics.get('Accuracy')}%")

        # ── Métriques Decision Tree ────────────────────────────
        if dt_metrics:
            mlflow.log_metric("dt_accuracy",  dt_metrics.get("Accuracy",  0))
            mlflow.log_metric("dt_precision", dt_metrics.get("Precision", 0))
            mlflow.log_metric("dt_recall",    dt_metrics.get("Recall",    0))
            mlflow.log_metric("dt_f1",        dt_metrics.get("F1-Score",  0))
            print(f"  DT — F1={dt_metrics.get('F1-Score')}% | Acc={dt_metrics.get('Accuracy')}%")

        # ── Random Forest → MLflow Model Registry ─────────────
        rf_path = MODELS_DIR / "random_forest_signal.pkl"
        if rf_path.exists():
            with open(rf_path, "rb") as f:
                rf_model = pickle.load(f)
            mlflow.sklearn.log_model(
                rf_model,
                artifact_path="random_forest",
                registered_model_name="RandomForest_Signal"
            )
            print("  ✅ RandomForest enregistré dans Model Registry")
        else:
            print("  ⚠️  random_forest_signal.pkl absent")

        # ── Isolation Forest ───────────────────────────────────
        iso_path = MODELS_DIR / "isolation_forest_signal.pkl"
        if iso_path.exists():
            with open(iso_path, "rb") as f:
                iso_model = pickle.load(f)
            mlflow.sklearn.log_model(
                iso_model,
                artifact_path="isolation_forest",
                registered_model_name="IsolationForest_Signal"
            )
            print("  ✅ IsolationForest enregistré")
        else:
            print("  ⚠️  isolation_forest_signal.pkl absent")

        # ── Scaler ─────────────────────────────────────────────
        scaler_path = MODELS_DIR / "scaler_signal.pkl"
        if scaler_path.exists():
            with open(scaler_path, "rb") as f:
                scaler = pickle.load(f)
            mlflow.sklearn.log_model(
                scaler,
                artifact_path="scaler",
                registered_model_name="Scaler_Signal"
            )
            print("  ✅ Scaler enregistré")

        # ── Artifacts (metadata + encoders) ────────────────────
        # ✅ FIX : str() obligatoire, pas Path()
        if meta_path.exists():
            mlflow.log_artifact(str(meta_path), artifact_path="metadata")
            print("  ✅ metadata_signals.json loggué")

        enc_path = MODELS_DIR / "encoders_signal.pkl"
        if enc_path.exists():
            mlflow.log_artifact(str(enc_path), artifact_path="preprocessors")
            print("  ✅ encoders_signal.pkl loggué")

        dt_path = MODELS_DIR / "decision_tree_signal.pkl"
        if dt_path.exists():
            mlflow.log_artifact(str(dt_path), artifact_path="models")
            print("  ✅ decision_tree_signal.pkl loggué")

        print(f"\n  Run ID : {run.info.run_id}")
        print(f"  URL    : {MLFLOW_URI}/#/experiments/1/runs/{run.info.run_id}")

    print("\n  Migration terminée !")
    print("  → Va sur MLflow UI → Models → RandomForest_Signal")
    print("  → Clique sur la version → Ajoute l'alias 'production'")


# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    migrate_signal_models()