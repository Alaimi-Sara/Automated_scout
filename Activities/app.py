from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import joblib, numpy as np, mlflow, logging, os
from datetime import datetime
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

# â”€â”€ Logging â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR  = Path("/app/logs")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=str(LOG_DIR / "api.log"),
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
try:
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("scout-predictions")
    MLFLOW_OK = True
    log.info(f"âœ… MLflow connectÃ© : {MLFLOW_URI}")
except Exception as e:
    MLFLOW_OK = False
    log.warning(f"âš ï¸ MLflow non disponible : {e}")

M = Path("/app/models")
tfidf     = joblib.load(M / "tfidf.pkl")
svd       = joblib.load(M / "svd.pkl")
emb_tn    = np.load(M / "emb_tn.npy")
clf_trans = joblib.load(M / "transferability.pkl")
km        = joblib.load(M / "kmeans.pkl")
iforest   = joblib.load(M / "iforest.pkl")
log.info("âœ… Tous les modÃ¨les chargÃ©s")
app = FastAPI(title="Scout ML API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# â”€â”€ SchÃ©mas â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
class ActivityInput(BaseModel):
    activity_name: str
    category: str = "Autre"

class MonitoringInput(BaseModel):
    unit_name: str
    monthly_counts: list[float]

# â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def embed(text: str):
    return normalize(svd.transform(tfidf.transform([text])))

def pad(X, n: int):
    if X.shape[1] < n:
        return np.hstack([X, np.zeros((1, n - X.shape[1]))])
    return X[:, :n]

def log_mlflow(run_name: str, params: dict, metrics: dict):
    """Log vers MLflow â€” silencieux si MLflow non dispo."""
    if not MLFLOW_OK:
        return
    try:
        with mlflow.start_run(run_name=run_name):
            for k, v in params.items():
                mlflow.log_param(k, v)
            for k, v in metrics.items():
                mlflow.log_metric(k, v)
    except Exception as e:
        log.warning(f"MLflow log Ã©chouÃ© : {e}")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# ENDPOINT /predict/full
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
@app.post("/predict/full")
def full(data: ActivityInput):
    try:
        X        = embed(data.activity_name)
        sim      = cosine_similarity(X, emb_tn)
        max_sim  = float(sim.max())
        mean_sim = float(sim.mean())
        novelty  = round(1 - max_sim, 4)
        score    = round(0.6 * novelty + 0.4 * mean_sim, 4)
        cid      = int(km.predict(pad(X, km.n_features_in_))[0])

        names = {
            0: "SolidaritÃ© & Social",
            1: "Environnement & Nature",
            2: "Formation & Ã‰ducatif",
            3: "Ã‰vÃ©nement & Traditionnel"
        }

        result = {
            "activity"          : data.activity_name,
            "inspiration_score" : score,
            "novelty_score"     : novelty,
            "recommendation"    : "âœ… TrÃ¨s inspirant" if score > 0.5
                             else "ðŸŸ¡ Moyen"          if score > 0.35
                             else "âŒ Peu pertinent",
            "cluster_id"        : cid,
            "cluster_label"     : names.get(cid, f"Groupe {cid}"),
            "similarity_max_tn" : round(max_sim, 4)
        }

        log_mlflow(
            run_name = f"predict_{datetime.now().strftime('%H%M%S')}",
            params   = {"activity_name": data.activity_name,
                        "category": data.category,
                        "model_version": "v1.0"},
            metrics  = {"inspiration_score": score,
                        "novelty_score": novelty,
                        "similarity_tn": max_sim,
                        "cluster_id": float(cid)}
        )

        log.info(f"FULL | {data.activity_name} | score={score}")
        return result

    except Exception as e:
        log.error(f"ERREUR /predict/full | {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# ENDPOINT /predict/monitoring
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
@app.post("/predict/monitoring")
def monitoring(data: MonitoringInput):
    try:
        if len(data.monthly_counts) < 3:
            raise HTTPException(400, "Minimum 3 mois requis")

        counts = np.array(data.monthly_counts, dtype=float)
        mean   = counts.mean()
        std    = counts.std() + 1e-6
        z      = (counts - mean) / std

        # âœ… IsolationForest entraÃ®nÃ© localement sur cette sÃ©rie
        from sklearn.ensemble import IsolationForest as IF
        diff  = np.diff(counts, prepend=counts[0])
        roll  = np.convolve(counts, np.ones(3)/3, mode='same')
        X_if  = np.column_stack([counts, diff, roll])

        # EntraÃ®ner sur la sÃ©rie elle-mÃªme (unsupervised)
        local_if = IF(contamination=0.15, random_state=42)
        local_if.fit(X_if)
        n_anom = int((local_if.predict(X_if) == -1).sum())

        last3  = float(counts[-3:].mean())
        risk   = int((z < -1.5).sum())*3 + int((z > 2.0).sum()) + n_anom*1.5
        if last3      == 0: risk += 5
        if counts[-1] == 0: risk += 3
        risk = round(risk, 1)

        log.info(f"MONITOR | {data.unit_name} | risk={risk}")
        return {
            "unit"              : data.unit_name,
            "risk_score"        : risk,
            "risk_level"        : "ðŸ”´ CRITIQUE"  if risk >= 8
                             else "ðŸŸ¡ ATTENTION" if risk >= 3
                             else "ðŸŸ¢ SAIN",
            "alert"             : risk >= 3,
            "n_anomalies"       : n_anom,
            "n_inactive_months" : int((z < -1.5).sum()),
            "n_surge_months"    : int((z > 2.0).sum()),
            "last_3m_average"   : round(last3, 2),
            "z_scores"          : z.tolist()
        }
    except Exception as e:
        log.error(f"ERREUR /predict/monitoring | {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# ENDPOINT /predict/inspiration
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
@app.post("/predict/inspiration")
def inspiration(data: ActivityInput):
    try:
        X        = embed(data.activity_name)
        sim      = cosine_similarity(X, emb_tn)
        max_sim  = float(sim.max())
        mean_sim = float(sim.mean())
        novelty  = round(1 - max_sim, 4)
        score    = round(0.6 * novelty + 0.4 * mean_sim, 4)

        log.info(f"INSPIRATION | {data.activity_name} | score={score}")
        return {
            "activity"          : data.activity_name,
            "inspiration_score" : score,
            "novelty_score"     : novelty,
            "similarity_tn"     : round(max_sim, 4),
            "recommendation"    : "âœ… TrÃ¨s inspirant" if score > 0.5
                             else "ðŸŸ¡ Moyen"          if score > 0.35
                             else "âŒ Peu pertinent"
        }
    except Exception as e:
        log.error(f"ERREUR /predict/inspiration | {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# ENDPOINT /predict/transferability
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
@app.post("/predict/transferability")
def transferability(data: ActivityInput):
    try:
        X       = embed(data.activity_name)
        max_sim = float(cosine_similarity(X, emb_tn).max())
        fv      = pad(np.hstack([X, [[max_sim]]]), clf_trans.n_features_in_)
        pred    = int(clf_trans.predict(fv)[0])
        proba   = float(clf_trans.predict_proba(fv)[0].max())

        log.info(f"TRANSFER | {data.activity_name} | pred={pred}")
        return {
            "activity"    : data.activity_name,
            "transferable": bool(pred),
            "confidence"  : round(proba, 3),
            "label"       : "ðŸŸ¢ Haut potentiel" if pred == 1
                       else "ðŸ”´ Faible potentiel"
        }
    except Exception as e:
        log.error(f"ERREUR /predict/transferability | {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# ENDPOINT /predict/cluster
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
@app.post("/predict/cluster")
def cluster(data: ActivityInput):
    try:
        X   = pad(embed(data.activity_name), km.n_features_in_)
        cid = int(km.predict(X)[0])
        names = {
            0: "SolidaritÃ© & Social",
            1: "Environnement & Nature",
            2: "Formation & Ã‰ducatif",
            3: "Ã‰vÃ©nement & Traditionnel"
        }
        log.info(f"CLUSTER | {data.activity_name} | cluster={cid}")
        return {
            "activity"     : data.activity_name,
            "cluster_id"   : cid,
            "cluster_label": names.get(cid, f"Groupe {cid}")
        }
    except Exception as e:
        log.error(f"ERREUR /predict/cluster | {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# â”€â”€ Health â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.get("/health")
def health():
    return {
        "status"      : "ok",
        "models"      : "loaded",
        "mlflow"      : MLFLOW_URI,
        "mlflow_ok"   : MLFLOW_OK,
        "version"     : "2.0",
        "timestamp"   : datetime.now().isoformat()
    }

# â”€â”€ Logs â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.get("/logs/last")
def last_logs():
    try:
        log_file = LOG_DIR / "api.log"
        lines = log_file.read_text(encoding="utf-8").splitlines()
        return {"logs": lines[-20:]}
    except:
        return {"logs": []}


# ============================================================
# MLFLOW-BACKED DASHBOARD ROUTES
# ============================================================
import requests as _requests

MLFLOW_URL = "http://mlflow:5000"

def _search_runs(experiment_name: str):
    """Search MLflow runs by experiment name. Returns [] if experiment missing or no runs."""
    try:
        # Get experiment id by name
        r = _requests.get(
            f"{MLFLOW_URL}/api/2.0/mlflow/experiments/get-by-name",
            params={"experiment_name": experiment_name},
            timeout=5
        )
        if r.status_code != 200:
            return []
        exp_id = r.json()["experiment"]["experiment_id"]

        # Search runs
        r2 = _requests.post(
            f"{MLFLOW_URL}/api/2.0/mlflow/runs/search",
            json={"experiment_ids": [exp_id], "max_results": 100},
            timeout=5
        )
        if r2.status_code != 200:
            return []
        return r2.json().get("runs", [])
    except Exception:
        return []

def _metric(run, key, default=None):
    for m in run.get("data", {}).get("metrics", []):
        if m["key"] == key:
            return m["value"]
    return default

def _param(run, key, default=None):
    for p in run.get("data", {}).get("params", []):
        if p["key"] == key:
            return p["value"]
    return default


@app.get("/activities", tags=["Dashboard"])
def get_activities_mlflow():
    """Fetch scout activities from MLflow experiment 'activities'."""
    runs = _search_runs("scout-training-pipeline")
    if not runs:
        # Fallback: return static data when no MLflow runs exist yet
        return [
            {"id": "1", "name": "Randonnee en foret Ain Draham", "category": "Nature", "participantCount": 24, "date": "2025-04-10", "status": "completed", "risk_level": "low", "participation_score": 0.85},
            {"id": "2", "name": "Atelier premiers secours", "category": "Formation", "participantCount": 18, "date": "2025-04-15", "status": "completed", "risk_level": "low", "participation_score": 0.90},
            {"id": "3", "name": "Collecte alimentaire Ramadan", "category": "Solidarite", "participantCount": 35, "date": "2025-04-20", "status": "completed", "risk_level": "low", "participation_score": 0.78},
            {"id": "4", "name": "Camp de printemps Zaghouan", "category": "Evenement", "participantCount": 52, "date": "2025-04-25", "status": "active", "risk_level": "medium", "participation_score": 0.72},
            {"id": "5", "name": "Nettoyage plage Hammamet", "category": "Environnement", "participantCount": 30, "date": "2025-05-01", "status": "active", "risk_level": "low", "participation_score": 0.88},
            {"id": "6", "name": "Tournoi sportif inter-unites", "category": "Sport", "participantCount": 60, "date": "2025-05-05", "status": "planned", "risk_level": "low", "participation_score": 0.65},
            {"id": "7", "name": "Visite musee du Bardo", "category": "Culture", "participantCount": 22, "date": "2025-05-10", "status": "planned", "risk_level": "low", "participation_score": 0.80},
            {"id": "8", "name": "Plantation arbres Bizerte", "category": "Environnement", "participantCount": 40, "date": "2025-05-15", "status": "planned", "risk_level": "low", "participation_score": 0.75},
            {"id": "9", "name": "Escalade Djebel Ressas", "category": "Nature", "participantCount": 15, "date": "2025-05-20", "status": "planned", "risk_level": "high", "participation_score": 0.60},
            {"id": "10", "name": "Journee portes ouvertes", "category": "Evenement", "participantCount": 80, "date": "2025-05-25", "status": "planned", "risk_level": "low", "participation_score": 0.70}
        ]


    result = []
    for i, run in enumerate(runs):
        info = run.get("info", {})
        from datetime import datetime as _dt
        ts = info.get("start_time", 0)
        date_str = _dt.fromtimestamp(ts / 1000).strftime("%Y-%m-%d") if ts else "2025-01-01"
        f1      = float(_metric(run, "f1_score", 0.0))
        anomaly = float(_metric(run, "anomaly_ratio", 0.0))
        sil     = float(_metric(run, "silhouette_score", 0.0))
        risk    = "high" if anomaly > 0.3 else "medium" if anomaly > 0.1 else "low"
        result.append({
            "id": info.get("run_id", str(i))[:8],
            "name": _param(run, "model", f"Scout Model {i+1}"),
            "category": _param(run, "model_version", "v1.0"),
            "participantCount": int(float(_metric(run, "train_size", 0))),
            "date": date_str,
            "status": "completed",
            "risk_level": risk,
            "participation_score": round(f1, 3),
            "silhouette_score": round(sil, 4),
            "anomaly_ratio": round(anomaly, 4),
            "f1_score": round(f1, 4),
        })
    return result




