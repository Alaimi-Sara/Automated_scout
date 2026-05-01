from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List
from pathlib import Path
from datetime import datetime
import json
import os
import subprocess

# ---------------- Paths ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# ------------ Local models -------------
from model_churn import predict_churn
from model_segmentation import predict_segment
from model_recommendation import generate_recommendation

# ---------------------------------------
app = FastAPI(
    title="Scout ML API",
    description="Pipeline ML Churn + Segmentation + Recommandation",
    version="4.0"
)

# ------------ Schema -------------------
class ScoutData(BaseModel):
    membre_id: int
    presence_score: float
    participation_score: float
    discipline_score: float
    categories_visited: float
    nb_accidents: float
    scout_level_num: float
    n_saisons: float


# ------------ Helpers ------------------
def save_log(result: dict):
    log_path = DATA_DIR / "predictions_log.json"

    logs = []
    if log_path.exists():
        try:
            with open(log_path,"r",encoding="utf-8") as f:
                logs = json.load(f)
        except:
            logs=[]

    logs.append(result)

    with open(log_path,"w",encoding="utf-8") as f:
        json.dump(logs,f,indent=2,ensure_ascii=False)


# ------------ Routes -------------------
@app.get("/")
def dashboard():
    page=BASE_DIR/"dashboard.html"
    if page.exists():
        return FileResponse(page)
    return {
        "message":"Scout ML API running",
        "docs":"/docs"
    }


@app.get("/health")
def health():
    return {
        "status":"ok",
        "timestamp":datetime.now().isoformat(),
        "models_loaded":{
            "churn":(MODELS_DIR/"churn_model.pkl").exists(),
            "segmentation":(MODELS_DIR/"segmentation_model.pkl").exists()
        }
    }


@app.post("/predict/churn")
def churn_endpoint(data: ScoutData):
    try:
        result = predict_churn(data.dict())

        return {
            **result,
            "membre_id":data.membre_id,
            "timestamp":datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(500,str(e))


@app.post("/predict/segment")
def segment_endpoint(data: ScoutData):
    try:
        result=predict_segment(data.dict())

        return {
            **result,
            "membre_id":data.membre_id,
            "timestamp":datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(500,str(e))


@app.post("/predict/full")
def full_pipeline(data: ScoutData):

    try:
        churn_result = predict_churn(data.dict())

        seg_result = predict_segment(data.dict())

        reco_result = generate_recommendation(
            churn_result["churn_probability"],
            seg_result["segment"],
            int(data.n_saisons)
        )

        result={
            "membre_id":data.membre_id,
            "timestamp":datetime.now().isoformat(),
            **churn_result,
            **seg_result,
            **reco_result
        }

        save_log(result)

        return result

    except Exception as e:
        raise HTTPException(500,str(e))


@app.post("/predict")
def predict_alias(data: ScoutData):
    return full_pipeline(data)


@app.post("/predict/batch")
def batch_pipeline(scouts: List[ScoutData]):

    results=[]

    for data in scouts:
        try:
            churn_result = predict_churn(data.dict())
            seg_result = predict_segment(data.dict())

            reco_result=generate_recommendation(
                churn_result["churn_probability"],
                seg_result["segment"],
                int(data.n_saisons)
            )

            r={
                "membre_id":data.membre_id,
                "timestamp":datetime.now().isoformat(),
                **churn_result,
                **seg_result,
                **reco_result,
                "status":"success"
            }

            save_log(r)
            results.append(r)

        except Exception as e:
            results.append({
                "membre_id":data.membre_id,
                "status":"error",
                "error":str(e)
            })

    return {
        "total":len(results),
        "results":results
    }


@app.get("/logs/predictions")
def get_logs(limit:int=20):

    log_path=DATA_DIR/"predictions_log.json"

    if not log_path.exists():
        return {
            "count":0,
            "predictions":[]
        }

    with open(log_path,encoding="utf-8") as f:
        logs=json.load(f)

    return {
        "count":len(logs),
        "predictions":logs[-limit:]
    }


@app.post("/retrain/trigger")
def retrain_trigger():

    try:
        log_file = LOG_DIR / f"retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

        result = subprocess.run(
            ["python","train_and_save.py"],
            capture_output=True,
            text=True,
            timeout=300
        )

        with open(log_file,"w",encoding="utf-8") as f:
            f.write(result.stdout + result.stderr)

        if result.returncode != 0:
            raise HTTPException(
                500,
                result.stderr[-500:]
            )

        return {
            "status":"success",
            "log_file":str(log_file)
        }

    except subprocess.TimeoutExpired:
        raise HTTPException(504,"timeout retrain")


@app.get("/logs/retrain")
def get_retrain_logs():

    files=sorted(os.listdir(LOG_DIR))

    return {
        "count":len(files),
        "files":files
    }


@app.get("/data/scouts")
def get_scouts_from_csv():

    try:
        import pandas as pd
    except:
        raise HTTPException(
            500,
            "pandas non installé"
        )

    csv_path = DATA_DIR/"model1_scores_real.csv"

    if not csv_path.exists():
        raise HTTPException(
            404,
            "CSV non trouvé"
        )

    features=[
        "membre_id",
        "presence_score",
        "participation_score",
        "discipline_score",
        "categories_visited",
        "nb_accidents",
        "scout_level_num",
        "n_saisons"
    ]

    df=pd.read_csv(csv_path)[features].dropna()
    df["membre_id"]=df["membre_id"].astype(int)

    return {
        "total":len(df),
        "scouts":df.to_dict("records")
    }