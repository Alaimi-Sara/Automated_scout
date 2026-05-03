
import mlflow
import xgboost as xgb
import pandas as pd
import numpy as np
import pickle, json, os
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from database import get_conn


MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI")
MODEL_DIR  = os.path.dirname(os.path.abspath(__file__))

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("scout_safety_inference")

def fetch_training_data():
    try:
        conn   = get_conn()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                alert_type,
                urgency_level,
                urgency_numeric,
                action_code,
                ISNULL(detection_confidence, 0.75) AS detection_confidence,
                ISNULL(battery_avg_pct, 80.0)      AS battery_avg_pct,
                ISNULL(dist_from_group_m, 0.0)     AS dist_from_group_m,
                CAST(sos_active AS INT)             AS sos_active,
                CAST(fall_detected_dossard AS INT)  AS fall_detected_dossard
            FROM dbo.fact_Emergency
            WHERE alert_type IS NOT NULL
              AND urgency_level IN ('CRITICAL','HIGH','MEDIUM','LOW')
        """)
        cols = [d[0] for d in cursor.description]
        # Safe row-by-row parsing instead of bulk DataFrame constructor
        records = []
        for row in cursor.fetchall():
            records.append(dict(zip(cols, row)))
        conn.close()

        df = pd.DataFrame.from_records(records)
        print(f"✅ Fetched {len(df)} rows from DB")
        print(f"   Columns: {list(df.columns)}")
        print(f"   Urgency: {df['urgency_level'].value_counts().to_dict()}")
        return df
    except Exception as e:
        print(f"⚠️  DB fetch failed: {e}")
        return None

def make_synthetic_data(n=200):
    """Fallback: generate synthetic training data."""
    alert_types   = ['fire','drowning','collapsed','isolated','crowd_danger','smoke','battery_low']
    urgency_map   = {'fire':'CRITICAL','drowning':'CRITICAL','collapsed':'CRITICAL',
                     'crowd_danger':'HIGH','isolated':'HIGH',
                     'smoke':'MEDIUM','battery_low':'MEDIUM','battery_low':'LOW'}
    action_map    = {'fire':'evacuate','drowning':'water_rescue','collapsed':'first_aid',
                     'crowd_danger':'crowd_control','isolated':'search_rescue',
                     'smoke':'notify_leader','battery_low':'notify_leader'}

    np.random.seed(42)
    rows = []
    for _ in range(n):
        at = np.random.choice(alert_types)
        rows.append({
            'alert_type':             at,
            'urgency_level':          urgency_map[at],
            'urgency_numeric':        {'CRITICAL':3,'HIGH':2,'MEDIUM':1,'LOW':0}[urgency_map[at]],
            'detection_confidence':   round(np.random.uniform(0.5, 1.0), 2),
            'battery_avg_pct':        round(np.random.uniform(10, 100), 1),
            'dist_from_group_m':      round(np.random.uniform(0, 500), 1),  # ← ajouter
            'sos_active':             int(at in ['collapsed','drowning']),
            'fall_detected_dossard':  int(at == 'collapsed'),
            'action_code':            action_map[at],
        })
    return pd.DataFrame(rows)


def retrain():
    print(f"\n{'='*50}")
    print(f"🔄 RETRAIN — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*50}")

    # ── Load data ────────────────────────────────────────
    df = fetch_training_data()
    if df is None or len(df) < 20:
        print("⚠️  Not enough real data — using synthetic")
        df = make_synthetic_data(300)

# ── Features ─────────────────────────────────────────
    alert_map = {v: i for i, v in enumerate(sorted(df['alert_type'].unique()))}
    df['alert_enc'] = df['alert_type'].map(alert_map).fillna(0).astype(int)

    action_map = {v: i for i, v in enumerate(sorted(df['action_code'].unique()))}
    df['action_enc'] = df['action_code'].map(action_map).fillna(0).astype(int)

    features = [
        'alert_enc', 'action_enc',
        'detection_confidence', 'battery_avg_pct',
        'dist_from_group_m', 'sos_active', 'fall_detected_dossard'
    ]
    X = df[features].fillna(0)
    y = df['urgency_numeric'].clip(0, 3).astype(int)
    y = y - y.min()

  

    # Need at least 2 classes to train
    if len(y.unique()) < 2:
        print("⚠️  Only one urgency class in data — adding one synthetic CRITICAL row")
        synthetic = X.iloc[[0]].copy()
        synthetic['sos_active'] = 1
        synthetic['fall_detected_dossard'] = 1
        X = pd.concat([X, synthetic], ignore_index=True)
        y = pd.concat([y, pd.Series([3])], ignore_index=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(y.unique()) > 1 else None
    )

    n_classes = len(y.unique())
    params = {
        'n_estimators':  100,
        'max_depth':     4,
        'learning_rate': 0.1,
        'subsample':     0.8,
        'eval_metric':   'mlogloss' if n_classes > 2 else 'logloss',
        'objective':     'multi:softmax' if n_classes > 2 else 'binary:logistic',
    }
    if n_classes > 2:
        params['num_class'] = n_classes

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

    # ── Evaluate ──────────────────────────────────────────
    y_pred  = model.predict(X_test)
    acc     = accuracy_score(y_test, y_pred)
    f1      = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print(f"   Accuracy : {acc:.3f}")
    print(f"   F1 score : {f1:.3f}")
    print(f"   Rows     : {len(df)}")

    # ── MLflow log ────────────────────────────────────────
    with mlflow.start_run(run_name=f"retrain_{datetime.now().strftime('%Y%m%d_%H%M')}"):
        # Params
        mlflow.log_param("alert_types",   str(list(alert_map.keys())))
        mlflow.log_param("n_classes",     n_classes)
        mlflow.log_param("features",      str(features))

        # Metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("train_size", len(X_train))

        # Tags
        mlflow.set_tag("model_type",  "xgboost")
        mlflow.set_tag("trigger",     "retrain_script")
        mlflow.set_tag("environment", "production")

        # Log model as artifact
        # Save model locally then log as artifact (compatible with MLflow 2.11)
        model_save_path = os.path.join(MODEL_DIR, 'model_urgency_retrained.pkl')
        with open(model_save_path, 'wb') as f:
            pickle.dump(model, f)
        mlflow.log_artifact(model_save_path, artifact_path="model")
        mlflow.set_tag("model_path", model_save_path)


        run_id = mlflow.active_run().info.run_id
        print(f"✅ MLflow run logged: {run_id}")

    # ── Save new model locally ────────────────────────────
    model_path = os.path.join(MODEL_DIR, 'model_urgency_retrained.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✅ Model saved → {model_path}")

    return {"accuracy": acc, "f1": f1, "run_id": run_id}


if __name__ == "__main__":
    result = retrain()
    print(f"\n{'='*50}")
    print(f"✅ RETRAIN COMPLETE")
    print(f"   Accuracy : {result['accuracy']:.3f}")
    print(f"   F1       : {result['f1']:.3f}")
    print(f"   Run ID   : {result['run_id']}")
    print(f"{'='*50}") 


