import joblib
import pandas as pd

FEATURES = ['presence_score','participation_score','discipline_score',
            'categories_visited','nb_accidents','scout_level_num','n_saisons']

_model = None

def load_model():
    global _model
    if _model is None:
        _model = joblib.load('models/churn_model.pkl')
    return _model

def predict_churn(data: dict) -> dict:
    model = load_model()
    df = pd.DataFrame([data])[FEATURES]
    prob = float(model.predict_proba(df)[0][1])
    label = 'Critique' if prob >= 0.70 else ('À Risque' if prob >= 0.40 else 'Stable')
    return {"churn_probability": round(prob, 3), "risk_label": label}