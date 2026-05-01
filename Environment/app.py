"""
api.py
======
API FastAPI — Scout AI ML Serving
Lance : uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import json
import os
from datetime import datetime

app = FastAPI(
    title="Scout AI — ML API",
    description="API de prédiction ML pour les zones polluées en Tunisie",
    version="1.0.0"
)

# CORS — autorise Flask et n8n à appeler l'API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Charge les modèles au démarrage ───────────────────────
MODELS_DIR = "models"

try:
    kmeans         = joblib.load(f"{MODELS_DIR}/kmeans.pkl")
    rf             = joblib.load(f"{MODELS_DIR}/random_forest.pkl")
    svm            = joblib.load(f"{MODELS_DIR}/svm.pkl")
    scaler_cluster = joblib.load(f"{MODELS_DIR}/scaler_cluster.pkl")
    scaler_clf     = joblib.load(f"{MODELS_DIR}/scaler_clf.pkl")
    le             = joblib.load(f"{MODELS_DIR}/label_encoder.pkl")
    features_cluster = joblib.load(f"{MODELS_DIR}/features_cluster.pkl")
    features_clf     = joblib.load(f"{MODELS_DIR}/features_clf.pkl")

    with open(f"{MODELS_DIR}/metadata.json") as f:
        metadata = json.load(f)

    print("✓ Tous les modèles chargés")

except Exception as e:
    print(f"✗ Erreur chargement modèles : {e}")
    print("  Lance d'abord : python pipeline.py")


# ── Schéma de données input ────────────────────────────────
class ZoneInput(BaseModel):
    Pollution_Score:    float
    Valeur_Mesuree:     float
    Rayon_Impact_km:    float
    Niveau_Risque:      str
    Type_Pollution:     str
    jours_depuis_mesure: float = 365.0

    class Config:
        json_schema_extra = {
            "example": {
                "Pollution_Score":     98.0,
                "Valeur_Mesuree":      245.0,
                "Rayon_Impact_km":     5.0,
                "Niveau_Risque":       "Très élevé",
                "Type_Pollution":      "Plastique",
                "jours_depuis_mesure": 400.0
            }
        }


# ══════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════

@app.get("/")
def root():
    return {
        "api":     "Scout AI ML API",
        "version": "1.0.0",
        "status":  "running",
        "endpoints": ["/predict", "/health", "/models/info", "/docs"]
    }


@app.get("/health")
def health():
    return {
        "status":     "healthy",
        "models_loaded": ["kmeans", "random_forest", "svm"],
        "timestamp":  datetime.now().isoformat()
    }


@app.get("/models/info")
def models_info():
    return {
        "metadata":     metadata,
        "models": {
            "kmeans":        "K-Means Clustering (3 clusters)",
            "random_forest": "Random Forest Classifier",
            "svm":           "SVM Classifier (kernel=rbf)"
        }
    }


@app.post("/predict")
def predict(zone: ZoneInput):
    try:
        # ── Encode les inputs catégoriels ──────────────────
        risque_map = {
            'Faible':1, 'Moyen':2, 'Élevé':3, 'Très élevé':4
        }
        nettoyable = {
            'Déchets':1.0, 'Plastique':1.0, 'Sol':0.8,
            'Eaux usées':0.5, 'Air':0.2, 'Industrielle':0.3
        }

        risque_num       = risque_map.get(zone.Niveau_Risque, 2)
        nettoyable_score = nettoyable.get(zone.Type_Pollution, 0.5)
        priorite_scout   = round(
            zone.Pollution_Score * 0.45 +
            risque_num * 10      * 0.30 +
            nettoyable_score * 20 * 0.25, 2
        )

        # ── Prédiction K-Means ─────────────────────────────
        X_cluster = scaler_cluster.transform([[
            zone.Pollution_Score,
            risque_num,
            nettoyable_score,
            zone.Rayon_Impact_km
        ]])
        cluster_raw  = int(kmeans.predict(X_cluster)[0])
        cluster_labels = {0:'Priorité basse',
                          1:'Priorité moyenne',
                          2:'Priorité haute'}
        cluster_label = cluster_labels.get(cluster_raw, 'Inconnu')

        # ── Prédiction Random Forest ───────────────────────
        X_clf = scaler_clf.transform([[
            zone.Pollution_Score,
            zone.Valeur_Mesuree,
            zone.Rayon_Impact_km,
            risque_num,
            nettoyable_score,
            zone.jours_depuis_mesure
        ]])
        rf_pred       = rf.predict(X_clf)[0]
        rf_proba      = rf.predict_proba(X_clf)[0]
        rf_label      = le.inverse_transform([rf_pred])[0]
        rf_confidence = round(float(max(rf_proba)) * 100, 1)

        # ── Prédiction SVM ─────────────────────────────────
        svm_pred  = svm.predict(X_clf)[0]
        svm_label = le.inverse_transform([svm_pred])[0]

        # ── SDGs recommandés ───────────────────────────────
        sdg_map = {
            'Déchets':      ['ODD 11','ODD 15'],
            'Plastique':    ['ODD 14','ODD 15','ODD 11'],
            'Sol':          ['ODD 15','ODD 13'],
            'Eaux usées':   ['ODD 6', 'ODD 14'],
            'Air':          ['ODD 13','ODD 11'],
            'Industrielle': ['ODD 9', 'ODD 13','ODD 15']
        }
        sdgs = sdg_map.get(zone.Type_Pollution, ['ODD 15'])

        # ── Recommandation finale ──────────────────────────
        if cluster_raw == 2 and rf_label == 'Très élevé':
            recommandation = "ACTION URGENTE — Nettoyer dans les 30 jours"
            urgence        = "haute"
        elif cluster_raw >= 1:
            recommandation = "Planifier une action dans les 3 mois"
            urgence        = "moyenne"
        else:
            recommandation = "Surveiller — pas d'action immédiate requise"
            urgence        = "basse"

        return {
            "succes": True,
            "input":  zone.dict(),
            "predictions": {
                "kmeans": {
                    "cluster":      cluster_raw,
                    "label":        cluster_label,
                    "priorite_score": priorite_scout
                },
                "random_forest": {
                    "niveau_risque": rf_label,
                    "confidence":   f"{rf_confidence}%"
                },
                "svm": {
                    "niveau_risque": svm_label
                }
            },
            "recommandation": recommandation,
            "urgence":        urgence,
            "sdgs":           sdgs,
            "predicted_at":   datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))