"""
app.py — Budget Scout API — fichier unique
"""

import os
import json
import pickle
import warnings
import datetime
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

warnings.filterwarnings('ignore')

MODELS_DIR = Path(__file__).parent / "models"

# ================================================================
# STORES
# ================================================================
class ForecastStore:
    arima    = None
    sarima   = None
    prophet  = None
    metadata = {}
    loaded   = False

class SignalStore:
    rf       = None
    dt       = None
    iso      = None
    scaler   = None
    encoders = {}
    metadata = {}
    loaded   = False

forecast_store = ForecastStore()
signal_store   = SignalStore()

# ================================================================
# LOAD FORECAST MODELS
# ================================================================
def load_forecast_models():
    print("="*60)
    print("LOADING FORECAST MODELS")
    print("="*60)

    meta_path = Path(MODELS_DIR) / "metadata.json"
    if meta_path.exists():
        with open(meta_path, 'r', encoding='utf-8') as f:
            forecast_store.metadata = json.load(f)
        print(f"✅ metadata.json loaded")

    arima_path = Path(MODELS_DIR) / "arima_model.pkl"
    if arima_path.exists():
        with open(arima_path, 'rb') as f:
            forecast_store.arima = pickle.load(f)
        print("✅ ARIMA loaded")

    sarima_path = Path(MODELS_DIR) / "sarima_model.pkl"
    if sarima_path.exists():
        with open(sarima_path, 'rb') as f:
            forecast_store.sarima = pickle.load(f)
        print("✅ SARIMA loaded")

    prophet_path = Path(MODELS_DIR) / "prophet_model.pkl"
    if prophet_path.exists():
        with open(prophet_path, 'rb') as f:
            forecast_store.prophet = pickle.load(f)
        print("✅ Prophet loaded")

    forecast_store.loaded = True
    print("✅ FORECAST MODELS READY\n")

# ================================================================
# LOAD SIGNAL MODELS
# ================================================================
def load_signal_models():
    print("="*60)
    print("LOADING SIGNAL MODELS")
    print("="*60)

    meta_path = Path(MODELS_DIR) / "metadata_signals.json"
    if meta_path.exists():
        with open(meta_path, 'r', encoding='utf-8') as f:
            signal_store.metadata = json.load(f)
        print("✅ metadata_signals.json loaded")
    else:
        raise RuntimeError("❌ metadata_signals.json not found")

    scaler_path = Path(MODELS_DIR) / "scaler_signal.pkl"
    if scaler_path.exists():
        with open(scaler_path, 'rb') as f:
            signal_store.scaler = pickle.load(f)
        print("✅ Scaler loaded")
    else:
        raise RuntimeError("❌ scaler_signal.pkl not found")

    rf_path = Path(MODELS_DIR) / "random_forest_signal.pkl"
    if rf_path.exists():
        with open(rf_path, 'rb') as f:
            signal_store.rf = pickle.load(f)
        print("✅ Random Forest loaded")
    else:
        raise RuntimeError("❌ random_forest_signal.pkl not found")

    dt_path = Path(MODELS_DIR) / "decision_tree_signal.pkl"
    if dt_path.exists():
        with open(dt_path, 'rb') as f:
            signal_store.dt = pickle.load(f)
        print("✅ Decision Tree loaded")

    iso_path = Path(MODELS_DIR) / "isolation_forest_signal.pkl"
    if iso_path.exists():
        with open(iso_path, 'rb') as f:
            signal_store.iso = pickle.load(f)
        print("✅ Isolation Forest loaded")

    enc_path = Path(MODELS_DIR) / "encoders_signal.pkl"
    if enc_path.exists():
        with open(enc_path, 'rb') as f:
            signal_store.encoders = pickle.load(f)
        print("✅ Encoders loaded")
    else:
        raise RuntimeError("❌ encoders_signal.pkl not found")

    signal_store.loaded = True
    print("✅ SIGNAL MODELS READY\n")

# ================================================================
# LIFESPAN
# ================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n🚀 Starting Budget Scout API...")
    load_forecast_models()
    load_signal_models()
    print("🟢 ALL MODELS LOADED — API READY\n")
    yield
    print("🛑 Shutting down")

# ================================================================
# MAIN APP
# ================================================================
app = FastAPI(
    title="Budget Scout API",
    description="Forecasting (SARIMA) + Weak Signal Detection",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================================================================
# FORECAST ROUTER
# ================================================================
forecast_router = APIRouter()

QUARTER_WEIGHTS = {1: 0.5, 2: 0.7, 3: 0.9, 4: 1.2}

class PredictRequest(BaseModel):
    steps:           int  = Field(default=4, ge=1, le=100)
    model:           str  = Field(default="sarima")
    return_conf_int: bool = Field(default=False)

class QuarterForecast(BaseModel):
    quarter:    str
    budget_tnd: float

class ForecastHealthResponse(BaseModel):
    status:        str
    models_loaded: Dict[str, bool]
    metadata:      Dict[str, Any]

class PredictResponse(BaseModel):
    season:                     str
    forecast_season_budget_tnd: float
    average_per_quarter_tnd:    float
    quarterly_forecast:         List[QuarterForecast]
    trend:                      str
    risk_level:                 str
    decision:                   str
    message:                    str
    report_date:                str

@forecast_router.get("/health", response_model=ForecastHealthResponse)
async def forecast_health():
    return ForecastHealthResponse(
        status="healthy" if forecast_store.loaded else "loading",
        models_loaded={
            "arima":   forecast_store.arima   is not None,
            "sarima":  forecast_store.sarima  is not None,
            "prophet": forecast_store.prophet is not None,
        },
        metadata={
            "best_model": forecast_store.metadata.get("best_model"),
            "n_train":    forecast_store.metadata.get("n_train"),
        }
    )

@forecast_router.post("/predict", response_model=PredictResponse)
async def forecast_predict(request: PredictRequest):
    if not forecast_store.loaded:
        raise HTTPException(503, "Forecast models not loaded yet")

    model_name = request.model.lower().strip()

    if model_name == "sarima" and forecast_store.sarima:
        preds = _predict_sarima(request.steps, request.return_conf_int)
    elif model_name == "arima" and forecast_store.arima:
        preds = _predict_arima(request.steps, request.return_conf_int)
    elif model_name == "prophet" and forecast_store.prophet:
        preds = _predict_prophet(request.steps)
    else:
        available = []
        if forecast_store.arima:   available.append("arima")
        if forecast_store.sarima:  available.append("sarima")
        if forecast_store.prophet: available.append("prophet")
        raise HTTPException(400, f"Model '{model_name}' not available. Available: {available}")

    values = preds["values"]
    total  = round(sum(values), 2)
    avg    = round(total / len(values), 2)

    if values[-1] > values[0] * 1.1:   trend = "INCREASING"
    elif values[-1] < values[0] * 0.9: trend = "DECREASING"
    else:                               trend = "STABLE"

    volatility = max(values) - min(values)
    if volatility > 2000 or total > 12000: risk_level = "HIGH"
    elif volatility > 1000 or total > 8000: risk_level = "MEDIUM"
    else:                                   risk_level = "LOW"

    if trend == "INCREASING" and risk_level == "HIGH":
        decision = "REVIEW_AND_CUT"
        message  = "Budget is increasing and high. Review expenses before season starts."
    elif trend == "INCREASING":
        decision = "MONITOR_BUDGET"
        message  = "Budget is increasing. Monitor spending closely next season."
    else:
        decision = "MAINTAIN_BUDGET"
        message  = "Budget is stable. Proceed with standard season planning."

    year_start = datetime.datetime.now().year
    quarterly  = [
        QuarterForecast(
            quarter=f"Q{i+1} {year_start if i < 2 else year_start+1}",
            budget_tnd=round(v, 2)
        )
        for i, v in enumerate(values[:4])
    ]

    return PredictResponse(
        season=f"{year_start}–{year_start+1}",
        forecast_season_budget_tnd=total,
        average_per_quarter_tnd=avg,
        quarterly_forecast=quarterly,
        trend=trend,
        risk_level=risk_level,
        decision=decision,
        message=message,
        report_date=datetime.datetime.utcnow().isoformat() + "Z"
    )

def _predict_sarima(steps, conf_int=False):
    forecast = forecast_store.sarima.get_forecast(steps=steps)
    values   = np.maximum(forecast.predicted_mean, 0).tolist()
    result   = {"values": [round(v, 2) for v in values]}
    if conf_int:
        ci = forecast.conf_int()
        result["conf_int_lower"] = np.maximum(ci.iloc[:, 0], 0).round(2).tolist()
        result["conf_int_upper"] = np.maximum(ci.iloc[:, 1], 0).round(2).tolist()
    return result

def _predict_arima(steps, conf_int=False):
    forecast = forecast_store.arima.get_forecast(steps=steps)
    values   = np.maximum(forecast.predicted_mean, 0).tolist()
    result   = {"values": [round(v, 2) for v in values]}
    if conf_int:
        ci = forecast.conf_int()
        result["conf_int_lower"] = np.maximum(ci.iloc[:, 0], 0).round(2).tolist()
        result["conf_int_upper"] = np.maximum(ci.iloc[:, 1], 0).round(2).tolist()
    return result

def _predict_prophet(steps):
    last_date    = pd.to_datetime(forecast_store.metadata.get("dates_start", "2025-01-01"))
    N_total      = forecast_store.metadata.get("N", 100)
    freq         = forecast_store.metadata.get("dates_freq", "W")
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(weeks=N_total),
        periods=steps, freq=freq
    )
    future_df = pd.DataFrame({"ds": future_dates})
    forecast  = forecast_store.prophet.predict(future_df)
    return {
        "values": np.maximum(forecast["yhat"].values, 0).round(2).tolist(),
        "dates":  [d.strftime("%Y-%m-%d") for d in future_dates],
    }

# ================================================================
# SIGNALS ROUTER
# ================================================================
signals_router = APIRouter()

class ActivityInput(BaseModel):
    activity_id:        int
    activity_name:      str
    planned_budget:     float = Field(..., gt=0)
    actual_expense:     float = Field(..., ge=0)
    quarter:            int   = Field(..., ge=1, le=4)
    scout_season:       str
    category_label:     str
    unit_type:          str
    exec_mean_history:  Optional[float] = Field(None)
    budget_growth_rate: Optional[float] = Field(0.0)

class DetectRequest(BaseModel):
    activities: List[ActivityInput]

class BatchRequest(BaseModel):
    requests: List[DetectRequest]

class SignalResult(BaseModel):
    activity_id:    int
    activity_name:  str
    planned_budget: float
    actual_expense: float
    taux_execution: float
    signal_score:   float
    signal_level:   str
    reason:         str
    recommendation: str

class DetectResponse(BaseModel):
    report_date: str
    total:       int
    flagged:     int
    results:     List[SignalResult]
    summary:     Dict[str, int]
    status:      str

class BatchResponse(BaseModel):
    batch_results: List[DetectResponse]
    count:         int

class SignalHealthResponse(BaseModel):
    status:          str
    models_loaded:   Dict[str, bool]
    best_classifier: str
    features:        List[str]

@signals_router.get("/health", response_model=SignalHealthResponse)
async def signals_health():
    return SignalHealthResponse(
        status="healthy" if signal_store.loaded else "loading",
        models_loaded={
            "random_forest":    signal_store.rf     is not None,
            "decision_tree":    signal_store.dt     is not None,
            "isolation_forest": signal_store.iso    is not None,
            "scaler":           signal_store.scaler is not None,
        },
        best_classifier=signal_store.metadata.get("best_classifier", "unknown"),
        features=signal_store.metadata.get("features", []),
    )

@signals_router.post("/detect", response_model=DetectResponse)
async def detect(request: DetectRequest):
    if not signal_store.loaded:
        raise HTTPException(503, "Modèles de détection non chargés")

    results: List[SignalResult] = []

    for act in request.activities:
        taux       = round(act.actual_expense / act.planned_budget * 100, 2)
        exec_mean  = act.exec_mean_history if act.exec_mean_history is not None else taux
        exec_drift = round(taux - exec_mean, 2)
        qw         = QUARTER_WEIGHTS.get(act.quarter, 1.0)
        growth     = act.budget_growth_rate or 0.0

        X        = _build_features(act, taux, exec_mean, exec_drift, qw, growth)
        X_scaled = signal_store.scaler.transform(X)

        best_clf = signal_store.rf if signal_store.rf else signal_store.dt
        proba    = best_clf.predict_proba(X_scaled)
        rf_prob  = (
            0.0 if proba.shape[1] == 1 and best_clf.classes_[0] == 0
            else 1.0 if proba.shape[1] == 1
            else round(float(proba[0, 1]) * 100, 1)
        )

        if signal_store.iso:
            raw     = signal_store.iso.decision_function(X_scaled)[0]
            anomaly = round(float(np.clip((0.3 - raw) / 0.6 * 100, 0, 100)), 1)
        else:
            anomaly = rf_prob

        score = round(0.6 * anomaly + 0.4 * rf_prob, 1)
        level = _signal_level(score)

        results.append(SignalResult(
            activity_id=act.activity_id,
            activity_name=act.activity_name,
            planned_budget=act.planned_budget,
            actual_expense=act.actual_expense,
            taux_execution=taux,
            signal_score=score,
            signal_level=level,
            reason=_reason(taux, exec_drift, growth, qw),
            recommendation=_recommendation(level),
        ))

    results.sort(key=lambda r: r.signal_score, reverse=True)
    flagged = [r for r in results if r.signal_level != "NORMAL"]
    summary = {
        "NORMAL":        sum(1 for r in results if r.signal_level == "NORMAL"),
        "WEAK SIGNAL":   sum(1 for r in results if r.signal_level == "WEAK SIGNAL"),
        "MODERATE RISK": sum(1 for r in results if r.signal_level == "MODERATE RISK"),
        "HIGH RISK":     sum(1 for r in results if r.signal_level == "HIGH RISK"),
    }

    return DetectResponse(
        report_date=datetime.datetime.utcnow().isoformat() + "Z",
        total=len(results),
        flagged=len(flagged),
        results=results,
        summary=summary,
        status=_global_status(summary),
    )

@signals_router.post("/detect/batch", response_model=BatchResponse)
async def detect_batch(batch: BatchRequest):
    if not signal_store.loaded:
        raise HTTPException(503, "Modèles de détection non chargés")
    results = []
    for req in batch.requests:
        results.append(await detect(req))
    return BatchResponse(batch_results=results, count=len(results))

def _build_features(act, taux, exec_mean, exec_drift, qw, growth):
    def safe_encode(encoder, value):
        classes = list(encoder.classes_)
        return classes.index(value) if value in classes else 0
    return np.array([[
        act.planned_budget, exec_mean, exec_drift, growth, qw,
        taux * qw, 0.0,
        safe_encode(signal_store.encoders['le_cat'],  act.category_label),
        safe_encode(signal_store.encoders['le_unit'], act.unit_type),
        safe_encode(signal_store.encoders['le_seas'], act.scout_season),
        float(act.quarter),
    ]], dtype=float)

def _signal_level(score):
    if score < 40:   return "NORMAL"
    elif score < 65: return "WEAK SIGNAL"
    elif score < 80: return "MODERATE RISK"
    else:            return "HIGH RISK"

def _global_status(summary):
    if summary.get("HIGH RISK", 0) > 0:     return "🔴 CRITIQUE — Intervention immédiate requise"
    elif summary.get("MODERATE RISK", 0) > 0: return "🟠 ATTENTION — Révision recommandée"
    elif summary.get("WEAK SIGNAL", 0) > 0:  return "🟡 SURVEILLANCE — Signaux faibles détectés"
    else:                                     return "🟢 NORMAL — Aucune anomalie détectée"

def _reason(taux, exec_drift, growth, qw):
    reasons = []
    if exec_drift < -15:        reasons.append("Taux d'exécution en baisse par rapport à l'historique")
    if growth > 0.2:            reasons.append("Budget en hausse anormale par rapport aux saisons précédentes")
    if taux < 90 and qw >= 0.9: reasons.append("Sous-exécution durant un trimestre critique (Q3/Q4)")
    if taux < 80:               reasons.append("Budget sur-planifié mais très peu utilisé")
    if not reasons:             reasons.append("Déviation subtile du comportement habituel de dépense")
    return " | ".join(reasons)

def _recommendation(level):
    return {
        "NORMAL":        "Aucune action requise.",
        "WEAK SIGNAL":   "Surveiller de près. Réviser avant le prochain trimestre.",
        "MODERATE RISK": "Investiguer les dépenses. Envisager une réallocation budgétaire.",
        "HIGH RISK":     "Révision immédiate requise. Escalader au comité financier.",
    }.get(level, "Réviser le budget de l'activité.")

# ================================================================
# INCLUDE ROUTERS — à la fin, après leur définition
# ================================================================
app.include_router(forecast_router, prefix="/forecast", tags=["Forecast"])
app.include_router(signals_router,  prefix="/signals",  tags=["Signals"])

# ================================================================
# ROOT
# ================================================================
@app.get("/", tags=["Root"])
async def root():
    return {
        "service":  "Budget Scout API",
        "version":  "2.1.0",
        "swagger":  "http://localhost:8000/docs",
        "forecast": "http://localhost:8000/forecast/health",
        "signals":  "http://localhost:8000/signals/health",
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)