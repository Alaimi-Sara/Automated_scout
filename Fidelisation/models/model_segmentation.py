import joblib
import pandas as pd

_bundle = None

def load_model():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load('models/segmentation_model.pkl')
    return _bundle

def predict_segment(data: dict) -> dict:
    bundle = load_model()
    features = bundle['features']
    df = pd.DataFrame([data])[features]
    X_scaled = bundle['scaler'].transform(df)
    cluster_id = int(bundle['kmeans'].predict(X_scaled)[0])
    labels = {0: 'Très Loyal', 1: 'Irrégulier', 2: 'À Risque'}
    return {"cluster_id": cluster_id, "segment": labels.get(cluster_id, 'Inconnu')}