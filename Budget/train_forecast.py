"""
train_forecast.py — Migration + logging des modèles Forecast vers MLflow
Lance : python src/training/train_forecast.py
"""

import mlflow
import mlflow.sklearn
import mlflow.pyfunc
import pickle
import json
from pathlib import Path
from datetime import datetime
import os

# ================================================================
# CONFIG
# ================================================================
MODELS_DIR = Path("models")

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT = "budget_forecast"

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
# CHARGEMENT METADATA
# ================================================================
metadata = {}
meta_path = MODELS_DIR / "metadata.json"
if meta_path.exists():
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    print(f"  Metadata chargé | best_model={metadata.get('best_model')}")
else:
    print("  metadata.json absent")

# ================================================================
# WRAPPER PYFUNC — même approche que sklearn mais pour ARIMA/SARIMA
# ================================================================
class TimeSeriesWrapper(mlflow.pyfunc.PythonModel):
    """
    Wrapper identique à l'approche train_signals.py
    mais adapté aux modèles statsmodels ARIMA/SARIMA
    """
    def load_context(self, context):
        import pickle
        model_path = context.artifacts["model_pkl"]
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

    def predict(self, context, model_input):
        import numpy as np
        import pandas as pd
        steps = int(model_input["steps"].iloc[0]) \
                if hasattr(model_input, "iloc") else 4
        forecast = self.model.get_forecast(steps=steps)
        values   = np.maximum(forecast.predicted_mean, 0).tolist()
        return pd.DataFrame({
            "predictions": [round(v, 2) for v in values]
        })

# ================================================================
# MIGRATION
# ================================================================
def migrate_forecast_models():
    print("\n  Migration Forecast models → MLflow...")

    run_name = f"forecast_{datetime.now().strftime('%Y%m%d_%H%M')}"

    with mlflow.start_run(run_name=run_name) as run:

        # ── Paramètres ─────────────────────────────────────────
        mlflow.log_param("best_model",   metadata.get("best_model",  "sarima"))
        mlflow.log_param("best_order",   metadata.get("best_order",  "unknown"))
        mlflow.log_param("n_train",      metadata.get("n_train",     0))
        mlflow.log_param("N",            metadata.get("N",           0))
        mlflow.log_param("dates_freq",   metadata.get("dates_freq",  "W"))

        # ── Métriques depuis metadata ──────────────────────────
        series_mean = metadata.get("series_mean")
        if series_mean:
            mlflow.log_metric("series_mean", series_mean)
            print(f"  Série mean = {series_mean}")

        # ── ARIMA → artifact brut + pyfunc ────────────────────
        arima_path = MODELS_DIR / "arima_model.pkl"
        if arima_path.exists():
            try:
                # Log comme artifact brut (même approche que train_signals)
                mlflow.log_artifact(
                    str(arima_path),
                    artifact_path="models"
                )

                # Log comme pyfunc pour le Model Registry
                mlflow.pyfunc.log_model(
                    artifact_path="arima",
                    python_model=TimeSeriesWrapper(),
                    artifacts={"model_pkl": str(arima_path)},
                    registered_model_name="ARIMA_BudgetForecast",
                    pip_requirements=[
                        "statsmodels",
                        "numpy",
                        "pandas"
                    ]
                )
                print("  ✅ ARIMA enregistré dans Model Registry")
            except Exception as e:
                print(f"  ❌ ARIMA erreur : {e}")
        else:
            print(f"  ⚠️  arima_model.pkl absent dans {MODELS_DIR}")

        # ── SARIMA → même approche ─────────────────────────────
        sarima_path = MODELS_DIR / "sarima_model.pkl"
        if sarima_path.exists():
            try:
                mlflow.log_artifact(
                    str(sarima_path),
                    artifact_path="models"
                )

                mlflow.pyfunc.log_model(
                    artifact_path="sarima",
                    python_model=TimeSeriesWrapper(),
                    artifacts={"model_pkl": str(sarima_path)},
                    registered_model_name="SARIMA_BudgetForecast",
                    pip_requirements=[
                        "statsmodels",
                        "numpy",
                        "pandas"
                    ]
                )
                print("  ✅ SARIMA enregistré dans Model Registry")
            except Exception as e:
                print(f"  ❌ SARIMA erreur : {e}")
        else:
            print(f"  ⚠️  sarima_model.pkl absent dans {MODELS_DIR}")

        # ── Prophet ───────────────────────────────────────────
        prophet_path = MODELS_DIR / "prophet_model.pkl"
        if prophet_path.exists():
            try:
                # Log artifact brut
                mlflow.log_artifact(
                    str(prophet_path),
                    artifact_path="models"
                )

                # Prophet — log via artifact uniquement
                # mlflow.prophet ne marche pas toujours avec pkl
                # donc on utilise pyfunc comme pour ARIMA
                class ProphetWrapper(mlflow.pyfunc.PythonModel):
                    def load_context(self, context):
                        import pickle
                        with open(context.artifacts["model_pkl"], "rb") as f:
                            self.model = pickle.load(f)

                    def predict(self, context, model_input):
                        import pandas as pd
                        import numpy as np
                        steps = int(model_input["steps"].iloc[0]) \
                                if hasattr(model_input, "iloc") else 4
                        future_dates = pd.date_range(
                            start=pd.Timestamp.now(),
                            periods=steps,
                            freq="W"
                        )
                        future_df = pd.DataFrame({"ds": future_dates})
                        forecast  = self.model.predict(future_df)
                        values    = np.maximum(
                            forecast["yhat"].values, 0
                        ).tolist()
                        return pd.DataFrame({
                            "predictions": [round(v, 2) for v in values],
                            "dates": [
                                d.strftime("%Y-%m-%d")
                                for d in future_dates
                            ]
                        })

                mlflow.pyfunc.log_model(
                    artifact_path="prophet",
                    python_model=ProphetWrapper(),
                    artifacts={"model_pkl": str(prophet_path)},
                    registered_model_name="Prophet_BudgetForecast",
                    pip_requirements=[
                        "prophet",
                        "numpy",
                        "pandas"
                    ]
                )
                print("  ✅ Prophet enregistré dans Model Registry")
            except Exception as e:
                print(f"  ❌ Prophet erreur : {e}")
        else:
            print(f"  ⚠️  prophet_model.pkl absent dans {MODELS_DIR}")

        # ── Artifacts metadata ─────────────────────────────────
        if meta_path.exists():
            mlflow.log_artifact(
                str(meta_path),
                artifact_path="metadata"
            )
            print("  ✅ metadata.json loggué")

        # ── Tags ───────────────────────────────────────────────
        mlflow.set_tags({
            "project":     "budget_scout",
            "domain":      "forecast",
            "environment": "production",
            "migrated_at": datetime.now().isoformat()
        })

        print(f"\n  Run ID : {run.info.run_id}")
        print(
            f"  URL    : {MLFLOW_URI}/#/experiments/"
            f"1/runs/{run.info.run_id}"
        )

    print("\n  Migration terminée !")
    print("  → Va sur MLflow UI → Models")
    print("  → ARIMA_BudgetForecast → version → alias 'production'")
    print("  → SARIMA_BudgetForecast → version → alias 'production'")
    print("  → Prophet_BudgetForecast → version → alias 'production'")

# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    migrate_forecast_models()