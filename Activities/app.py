from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import joblib, numpy as np, mlflow, logging, os
from datetime import datetime
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

# ── Logging ───────────────────────────────────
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
    log.info(f"✅ MLflow connecté : {MLFLOW_URI}")
except Exception as e:
    MLFLOW_OK = False
    log.warning(f"⚠️ MLflow non disponible : {e}")

M = Path("/app/models")
tfidf     = joblib.load(M / "tfidf.pkl")
svd       = joblib.load(M / "svd.pkl")
emb_tn    = np.load(M / "emb_tn.npy")
clf_trans = joblib.load(M / "transferability.pkl")
km        = joblib.load(M / "kmeans.pkl")
iforest   = joblib.load(M / "iforest.pkl")
log.info("✅ Tous les modèles chargés")
app = FastAPI(title="Scout ML API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ── Schémas ───────────────────────────────────
class ActivityInput(BaseModel):
    activity_name: str
    category: str = "Autre"

class MonitoringInput(BaseModel):
    unit_name: str
    monthly_counts: list[float]

# ── Helpers ───────────────────────────────────
def embed(text: str):
    return normalize(svd.transform(tfidf.transform([text])))

def pad(X, n: int):
    if X.shape[1] < n:
        return np.hstack([X, np.zeros((1, n - X.shape[1]))])
    return X[:, :n]

def log_mlflow(run_name: str, params: dict, metrics: dict):
    """Log vers MLflow — silencieux si MLflow non dispo."""
    if not MLFLOW_OK:
        return
    try:
        with mlflow.start_run(run_name=run_name):
            for k, v in params.items():
                mlflow.log_param(k, v)
            for k, v in metrics.items():
                mlflow.log_metric(k, v)
    except Exception as e:
        log.warning(f"MLflow log échoué : {e}")

# ════════════════════════════════════════════
# ENDPOINT /predict/full
# ════════════════════════════════════════════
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
            0: "Solidarité & Social",
            1: "Environnement & Nature",
            2: "Formation & Éducatif",
            3: "Événement & Traditionnel"
        }

        result = {
            "activity"          : data.activity_name,
            "inspiration_score" : score,
            "novelty_score"     : novelty,
            "recommendation"    : "✅ Très inspirant" if score > 0.5
                             else "🟡 Moyen"          if score > 0.35
                             else "❌ Peu pertinent",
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

# ════════════════════════════════════════════
# ENDPOINT /predict/monitoring
# ════════════════════════════════════════════
@app.post("/predict/monitoring")
def monitoring(data: MonitoringInput):
    try:
        if len(data.monthly_counts) < 3:
            raise HTTPException(400, "Minimum 3 mois requis")

        counts = np.array(data.monthly_counts, dtype=float)
        mean   = counts.mean()
        std    = counts.std() + 1e-6
        z      = (counts - mean) / std

        diff   = np.diff(counts, prepend=counts[0])
        roll   = np.convolve(counts, np.ones(3)/3, mode='same')
        X_if   = np.column_stack([counts, diff, roll])
        n_anom = int((iforest.predict(X_if) == -1).sum())

        last3  = float(counts[-3:].mean())
        risk   = int((z < -1.5).sum())*3 + int((z > 2.0).sum()) + n_anom*1.5
        if last3      == 0: risk += 5
        if counts[-1] == 0: risk += 3
        risk = round(risk, 1)

        result = {
            "unit"              : data.unit_name,
            "risk_score"        : risk,
            "risk_level"        : "🔴 CRITIQUE"  if risk >= 8
                             else "🟡 ATTENTION" if risk >= 3
                             else "🟢 SAIN",
            "alert"             : risk >= 3,
            "n_anomalies"       : n_anom,
            "n_inactive_months" : int((z < -1.5).sum()),
            "n_surge_months"    : int((z > 2.0).sum()),
            "last_3m_average"   : round(last3, 2),
            "z_scores"          : z.tolist()
        }

        log_mlflow(
            run_name = f"monitor_{data.unit_name}_{datetime.now().strftime('%H%M%S')}",
            params   = {"unit_name": data.unit_name,
                        "n_months": len(data.monthly_counts)},
            metrics  = {"risk_score": risk,
                        "n_anomalies": float(n_anom),
                        "last_3m_avg": last3}
        )

        log.info(f"MONITOR | {data.unit_name} | risk={risk}")
        return result

    except Exception as e:
        log.error(f"ERREUR /predict/monitoring | {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ════════════════════════════════════════════
# ENDPOINT /predict/inspiration
# ════════════════════════════════════════════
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
            "recommendation"    : "✅ Très inspirant" if score > 0.5
                             else "🟡 Moyen"          if score > 0.35
                             else "❌ Peu pertinent"
        }
    except Exception as e:
        log.error(f"ERREUR /predict/inspiration | {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ════════════════════════════════════════════
# ENDPOINT /predict/transferability
# ════════════════════════════════════════════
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
            "label"       : "🟢 Haut potentiel" if pred == 1
                       else "🔴 Faible potentiel"
        }
    except Exception as e:
        log.error(f"ERREUR /predict/transferability | {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ════════════════════════════════════════════
# ENDPOINT /predict/cluster
# ════════════════════════════════════════════
@app.post("/predict/cluster")
def cluster(data: ActivityInput):
    try:
        X   = pad(embed(data.activity_name), km.n_features_in_)
        cid = int(km.predict(X)[0])
        names = {
            0: "Solidarité & Social",
            1: "Environnement & Nature",
            2: "Formation & Éducatif",
            3: "Événement & Traditionnel"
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

# ── Health ────────────────────────────────────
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

# ── Logs ──────────────────────────────────────
@app.get("/logs/last")
def last_logs():
    try:
        log_file = LOG_DIR / "api.log"
        lines = log_file.read_text(encoding="utf-8").splitlines()
        return {"logs": lines[-20:]}
    except:
        return {"logs": []}