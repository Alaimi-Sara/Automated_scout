from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from datetime import datetime
import pickle, json, os, re
import pandas as pd
import numpy as np
import joblib
from scipy.sparse import hstack, csr_matrix
import mlflow
import mlflow.sklearn

# ─── IMPORTS DATABASE ─────────────────────────────────────
try:
    from database import get_active_alerts, get_scout_positions
except ImportError:
    def get_active_alerts(): return []
    def get_scout_positions(): return []

# ─── CONSTANTES (inchangées) ──────────────────────────────
ACTION_TEXTS = {
    'observe_and_wait': 'Surveiller la situation, aucune action immédiate requise',
    'notify_leader':    'Notifier le chef de troupe immédiatement',
    'call_emergency':   'Appeler les secours: SAMU 190 / Pompiers 198',
    'evacuate':         'Évacuer la zone immédiatement — point de rassemblement',
    'first_aid':        'Appliquer les premiers secours — protocole scout',
    'search_rescue':    'Lancer une équipe de recherche et secours',
    'water_rescue':     'Lancer la bouée — NE PAS SAUTER — appeler SAMU 190',
    'crowd_control':    'Disperser le groupe — sifflet 3 coups — sortie secondaire',
}

URGENCY_STEPS = {
    'CRITICAL': [
        "1. Appelez les secours IMMÉDIATEMENT",
        "2. Ne bougez pas la victime sauf danger immédiat",
        "3. Appliquez les premiers secours si formé",
        "4. Envoyez quelqu'un guider les secours à l'entrée",
        "5. Prévenez les parents / responsables",
    ],
    'HIGH': [
        "1. Alertez le chef de troupe maintenant",
        "2. Sécurisez la zone (éloignez les autres scouts)",
        "3. Évaluez si appel secours nécessaire",
        "4. Restez avec la personne concernée",
    ],
    'MEDIUM': [
        "1. Notifiez le responsable de groupe",
        "2. Surveillez l'évolution de la situation",
        "3. Préparez-vous à escalader si ça empire",
    ],
    'LOW': [
        "1. Notez l'incident dans le registre",
        "2. Continuez la surveillance normale",
    ],
}

EMERGENCY_NUMBERS = {
    'CRITICAL': "📞 SAMU: 190 | Pompiers: 198 | Police: 197",
    'HIGH':     "📞 Chef de troupe + SAMU 190 en attente",
    'MEDIUM':   "📞 Chef de troupe si ça empire",
    'LOW':      "",
}

URGENCY_ICONS = {
    'CRITICAL': '🔴',
    'HIGH':     '🟠',
    'MEDIUM':   '🟡',
    'LOW':      '✅',
}

# ─── CHARGEMENT MODÈLES XGBOOST ───────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
def load_xgboost_models():
    try:
        with open(os.path.join(MODEL_DIR, 'model_urgency.pkl'),    'rb') as f: model_urgency    = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'model_action.pkl'),     'rb') as f: model_action     = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'encoder_urgency.pkl'),  'rb') as f: le_urgency       = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'encoder_action.pkl'),   'rb') as f: le_action        = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'encoders_features.pkl'),'rb') as f: encoders         = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'model_metadata.json'),  'r')  as f: metadata         = json.load(f)
        print("✅ Modèles XGBoost chargés")
        return model_urgency, model_action, le_urgency, le_action, encoders, metadata, None
    except FileNotFoundError as e:
        print(f"⚠️  XGBoost manquant: {e}")
        return None, None, None, None, None, None, str(e)

model_urgency, model_action, le_urgency, le_action, encoders, metadata, load_error = load_xgboost_models()


# ═══════════════════════════════════════════════════════════
# NOUVEAU : Chargement NLP LOCAL (remplace Claude API)
# Fichiers produits par le notebook Google Colab
# ═══════════════════════════════════════════════════════════
def load_nlp_models():
    """Charge les modèles NLP entraînés sur Colab."""
    try:
        tfidf       = joblib.load(os.path.join(MODEL_DIR, 'nlp_tfidf.pkl'))
        scaler      = joblib.load(os.path.join(MODEL_DIR, 'nlp_scaler.pkl'))
        clf_alert   = joblib.load(os.path.join(MODEL_DIR, 'nlp_clf_alert.pkl'))
        clf_urgency = joblib.load(os.path.join(MODEL_DIR, 'nlp_clf_urgency.pkl'))
        clf_action  = joblib.load(os.path.join(MODEL_DIR, 'nlp_clf_action.pkl'))
        le_alert    = joblib.load(os.path.join(MODEL_DIR, 'nlp_le_alert.pkl'))
        le_urg_nlp  = joblib.load(os.path.join(MODEL_DIR, 'nlp_le_urgency.pkl'))
        le_act_nlp  = joblib.load(os.path.join(MODEL_DIR, 'nlp_le_action.pkl'))
        print("✅ Modèles NLP locaux chargés")
        return tfidf, scaler, clf_alert, clf_urgency, clf_action, le_alert, le_urg_nlp, le_act_nlp, None
    except FileNotFoundError as e:
        print(f"⚠️  NLP local non disponible: {e} — fallback keyword activé")
        return None, None, None, None, None, None, None, None, str(e)

(nlp_tfidf, nlp_scaler, nlp_clf_alert, nlp_clf_urgency, nlp_clf_action,
 nlp_le_alert, nlp_le_urgency, nlp_le_action, nlp_load_error) = load_nlp_models()

NLP_LOCAL_AVAILABLE = False


# ─── APP ──────────────────────────────────────────────────
app = FastAPI(title="Scout Safety Chatbot — NLP Local")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── MODÈLES PYDANTIC ─────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    conversation_history: list = []

class ChatResponse(BaseModel):
    response: str
    alerts_count: int
    urgency: str = ""
    action: str = ""
    confidence: str = ""


# ═══════════════════════════════════════════════════════════
# NLP LOCAL — predict_nlp_local()
# Remplace extract_params_with_claude()
# Utilise TF-IDF + LR entraîné sur Colab
# ═══════════════════════════════════════════════════════════
def preprocess_text(text: str) -> str:
    """Normalise le texte comme pendant l'entraînement."""
    text = str(text).lower()
    text = re.sub(r"[^\w\sàâéèêëîïôùûüç]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_nlp_local(text: str, temperature=28, humidity=60,
                       wind_speed=10, sos_active=0, fall_detected=0) -> dict:
    """
    Prédit alert_type, urgency et action depuis le texte.
    Retourne un dict compatible avec run_model().
    """
    text_clean = preprocess_text(text)
    tfidf_vec  = nlp_tfidf.transform([text_clean])
    num_vec    = nlp_scaler.transform([[temperature, humidity, wind_speed,
                                        sos_active, fall_detected]])
    X = hstack([tfidf_vec, csr_matrix(num_vec)])

    alert_pred   = nlp_clf_alert.predict(X)[0]
    urgency_pred = nlp_clf_urgency.predict(X)[0]
    action_pred  = nlp_clf_action.predict(X)[0]

    alert_proba   = nlp_clf_alert.predict_proba(X)[0].max()
    urgency_proba = nlp_clf_urgency.predict_proba(X)[0].max()

    alert_type = nlp_le_alert.inverse_transform([alert_pred])[0]
    interpretation = f"NLP local: {alert_type} (conf {alert_proba:.0%})"

    return {
        "alert_type":      alert_type,
        "confidence":      float(alert_proba),
        "urgency_nlp":     nlp_le_urgency.inverse_transform([urgency_pred])[0],
        "urgency_conf":    float(urgency_proba),
        "_interpretation": interpretation,
    }


# ═══════════════════════════════════════════════════════════
# EXTRACTION PARAMS — remplace extract_params_with_claude()
# Synchrone, pas besoin d'async/httpx
# ═══════════════════════════════════════════════════════════
def extract_params(message: str, alerts: list, scouts: list) -> dict:
    """
    Extrait les paramètres du scénario depuis le message.
    Utilise NLP local si disponible, sinon fallback keywords.
    """
    now = datetime.now()
    batteries = [s.get('battery', 80) for s in scouts if s.get('battery')]
    battery_avg = float(np.mean(batteries)) if batteries else 80.0
    sos_active   = 1 if any(s.get('status') == 'sos'  for s in scouts) else 0
    fall_detected= 1 if any(s.get('status') == 'fall' for s in scouts) else 0

    # Base params
    params = {
        'alert_type':      'isolated',
        'n_scouts':        len(scouts),
        'temperature':     28,
        'humidity':        60,
        'wind_speed':      10,
        'weather':         'sunny',
        'terrain':         'forest',
        'hour':            now.hour,
        'confidence':      0.80,
        'dist_from_group': 0,
        'battery_avg':     battery_avg,
        'sos_active':      sos_active,
        'fall_detected':   fall_detected,
        'n_alerts_1h':     len(alerts),
        'response_time':   5,
        '_interpretation': 'Analyse keyword (fallback)',
    }

    # ── A) NLP local ───────────────────────────────────────
    if NLP_LOCAL_AVAILABLE:
        try:
            nlp_result = predict_nlp_local(
                message,
                temperature=params['temperature'],
                humidity=params['humidity'],
                wind_speed=params['wind_speed'],
                sos_active=sos_active,
                fall_detected=fall_detected,
            )
            params['alert_type']      = nlp_result['alert_type']
            params['confidence']      = nlp_result['confidence']
            params['_interpretation'] = nlp_result['_interpretation']
            return params
        except Exception as e:
            print(f"⚠️ NLP local error: {e} — fallback keywords")

    params['_interpretation'] = 'Analyse par mots-clés (fallback)'
    msg = message.lower()

    if alerts:
        a = alerts[0]
        type_map = {
            'fire': 'fire', 'feu': 'fire', 'fumee': 'fire',
            'drowning': 'drowning', 'noyade': 'drowning',
            'collapsed': 'collapsed', 'fall': 'collapsed', 'chute': 'collapsed',
            'fight': 'crowd_danger', 'bagarre': 'crowd_danger',
            'isolated': 'isolated', 'isole': 'isolated', 'sos': 'isolated',
        }
        alert_type = a.get('alert_type', 'isolated').lower()
        params['alert_type'] = type_map.get(alert_type, alert_type)
        params['confidence'] = float(a.get('confidence', 0.80))

    if any(w in msg for w in ['feu', 'fire', 'brule', 'fumee', 'incendie']):    params['alert_type'] = 'fire'
    if any(w in msg for w in ['noyade', 'noy', 'drowning', 'eau', 'riviere']): params['alert_type'] = 'drowning'
    if any(w in msg for w in ['collapsed', 'chute', 'tombe', 'inconscient']):   params['alert_type'] = 'collapsed'
    if any(w in msg for w in ['bagarre', 'fight', 'foule', 'panique']):         params['alert_type'] = 'crowd_danger'
    if any(w in msg for w in ['isole', 'perdu', 'isolated', 'disparu']):        params['alert_type'] = 'isolated'
    if any(w in msg for w in ['sos']): params['sos_active'] = 1

    return params


# ─── MODÈLE XGBOOST (inchangé) ────────────────────────────
def run_model(params: dict) -> dict:
    if model_urgency is None:
        return None
    feature_cols = metadata['feature_cols']
    cat_cols     = metadata['cat_cols']
    hour = params['hour']
    time_of_day = ('morning' if hour < 12 else 'afternoon' if hour < 17 else
                   'evening' if hour < 20 else 'night')
    row = {
        'alert_type':              params['alert_type'],
        'n_scouts_nearby':         params['n_scouts'],
        'n_cameras_active':        2,
        'temperature_C':           params['temperature'],
        'humidity_pct':            params['humidity'],
        'wind_speed_kmh':          params['wind_speed'],
        'weather':                 params['weather'],
        'terrain_type':            params['terrain'],
        'hour_of_day':             hour,
        'time_of_day':             time_of_day,
        'detection_confidence':    params['confidence'],
        'dist_from_group_m':       params['dist_from_group'],
        'battery_avg_pct':         params['battery_avg'],
        'sos_active':              params['sos_active'],
        'fall_detected_dossard':   params['fall_detected'],
        'n_alerts_last_1h':        params['n_alerts_1h'],
        'response_time_min':       params['response_time'],
    }
    df_input = pd.DataFrame([row])
    for col in cat_cols:
        le  = encoders[col]
        val = df_input[col].iloc[0]
        if val not in le.classes_: val = le.classes_[0]
        df_input[col] = le.transform([val])
    X_input = df_input[feature_cols]
    urg_pred  = model_urgency.predict(X_input)[0]
    act_pred  = model_action.predict(X_input)[0]
    urg_proba = model_urgency.predict_proba(X_input)[0]
    act_proba = model_action.predict_proba(X_input)[0]
    urgency   = le_urgency.inverse_transform([urg_pred])[0]
    action    = le_action.inverse_transform([act_pred])[0]
    return {
        'urgency':        urgency,
        'urgency_conf':   f'{urg_proba.max():.0%}',
        'action_code':    action,
        'recommendation': ACTION_TEXTS.get(action, action),
        'action_conf':    f'{act_proba.max():.0%}',
    }


# ═══════════════════════════════════════════════════════════
# RÉPONSE STRUCTURÉE — remplace generate_rich_response()
# Template rapide, zéro appel réseau
# ═══════════════════════════════════════════════════════════
def format_response(result: dict, params: dict, alerts: list, scouts: list) -> str:
    """Génère une réponse formatée depuis la prédiction XGBoost."""
    urgency        = result['urgency']
    icon           = URGENCY_ICONS.get(urgency, '⚪')
    steps          = URGENCY_STEPS.get(urgency, [])
    phone          = EMERGENCY_NUMBERS.get(urgency, '')
    interpretation = params.get('_interpretation', '')

    sos_count  = sum(1 for s in scouts if s.get('status') == 'sos')
    fall_count = sum(1 for s in scouts if s.get('status') == 'fall')
    iso_count  = sum(1 for s in scouts if s.get('status') == 'isolated')

    lines = [
        f"{icon} NIVEAU: {urgency} (confiance: {result['urgency_conf']})",
        f"📋 ACTION: {result['recommendation']} (confiance: {result['action_conf']})",
        f"🔍 NLP: {interpretation}",
        "",
        "📌 Étapes:",
    ]
    lines += steps

    if phone:
        lines += ["", phone]

    if sos_count or fall_count or iso_count:
        lines += ["", "⚠️ Scouts nécessitant attention:"]
        if sos_count:  lines.append(f"  🆘 {sos_count} scout(s) SOS actif")
        if fall_count: lines.append(f"  🔴 {fall_count} scout(s) chute détectée")
        if iso_count:  lines.append(f"  🟡 {iso_count} scout(s) isolé(s)")

    if alerts:
        lines += ["", f"📡 {len(alerts)} alerte(s) active(s) dans le système"]

    return "\n".join(lines)


# ─── ENDPOINT PRINCIPAL ────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        if load_error:
            raise HTTPException(
                status_code=503,
                detail=f"Modèles XGBoost non chargés: {load_error}. "
                       f"Assure-toi que les fichiers .pkl sont présents."
            )

        alerts = get_active_alerts()
        scouts = get_scout_positions()

        # NLP local (synchrone — plus besoin d'await ni httpx)
        params = extract_params(request.message, alerts, scouts)

        # Prédiction XGBoost (inchangée)
        result = run_model(params)
        if result is None:
            raise HTTPException(status_code=503, detail="Modèle XGBoost non disponible")

        # Réponse formatée (template, pas de LLM)
        response_text = format_response(result, params, alerts, scouts)

        return ChatResponse(
            response=response_text,
            alerts_count=len(alerts),
            urgency=result['urgency'],
            action=result['action_code'],
            confidence=result['urgency_conf'],
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── ENDPOINTS UTILITAIRES ─────────────────────────────────
@app.get("/alerts")
def get_alerts():
    return get_active_alerts()

@app.get("/scouts")
def get_scouts():
    return get_scout_positions()

@app.get("/health")
def health():
    return {
        "status":              "ok" if model_urgency is not None else "degraded",
        "time":                datetime.now().isoformat(),
        "xgboost_loaded":      model_urgency is not None,
        "nlp_local_loaded":    NLP_LOCAL_AVAILABLE,
        "nlp_fallback":        "keyword-based" if not NLP_LOCAL_AVAILABLE else "none",
        "model_type":          "XGBoost + NLP Local (TF-IDF + LR)",
        "no_external_api":     True,
        "xgboost_error":       load_error,
        "nlp_error":           nlp_load_error,
    }

class PredictRequest(BaseModel):
    alert_type: str        # "fire", "drowning", "collapsed", "crowd_danger", "isolated", "smoke"
    n_scouts: int = 5
    temperature: float = 28.0
    humidity: float = 60.0
    wind_speed: float = 10.0
    weather: str = "sunny"
    terrain: str = "forest"
    hour: int = 14
    confidence: float = 0.85
    dist_from_group: float = 0.0
    battery_avg: float = 80.0
    sos_active: int = 0
    fall_detected: int = 0
    n_alerts_1h: int = 0
    response_time: float = 5.0

class PredictResponse(BaseModel):
    urgency: str
    urgency_confidence: str
    action_code: str
    recommendation: str
    action_confidence: str

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    params = req.dict()
    params["n_scouts"] = req.n_scouts
    result = run_model(params)
    if result is None:
        raise HTTPException(status_code=503, detail="XGBoost model not loaded")
    return PredictResponse(
        urgency=result["urgency"],
        urgency_confidence=result["urgency_conf"],
        action_code=result["action_code"],
        recommendation=result["recommendation"],
        action_confidence=result["action_conf"],
    )


# ── INTERFACE WEB (inchangée, juste le tag modèle mis à jour) ──
@app.get("/", response_class=HTMLResponse)
def chat_ui():
    return """<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>Scout Safety — NLP Local</title>
    <link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg:#0b0f1a;--panel:#111827;--border:#1e2d40;
            --accent:#00e5ff;--accent2:#ff6b35;
            --low:#22c55e;--medium:#f59e0b;--high:#f97316;--critical:#ef4444;
            --text:#e2e8f0;--muted:#64748b;
        }
        *{box-sizing:border-box;margin:0;padding:0}
        body{font-family:'DM Mono',monospace;background:var(--bg);color:var(--text);
             min-height:100vh;display:grid;grid-template-columns:260px 1fr;grid-template-rows:auto 1fr}
        header{grid-column:1/-1;padding:16px 28px;border-bottom:1px solid var(--border);
               display:flex;align-items:center;gap:14px;background:var(--panel)}
        header .logo{font-family:'Syne',sans-serif;font-weight:800;font-size:1.2em;color:var(--accent)}
        header .tag{font-size:0.7em;background:#7c3aed;color:#fff;padding:2px 8px;border-radius:4px;font-weight:700}
        header .status-dot{width:8px;height:8px;border-radius:50%;background:#22c55e;margin-left:auto;box-shadow:0 0 6px #22c55e}
        aside{background:var(--panel);border-right:1px solid var(--border);padding:20px 16px;
              display:flex;flex-direction:column;gap:20px;overflow-y:auto}
        .sidebar-section h3{font-family:'Syne',sans-serif;font-size:0.65em;color:var(--muted);
                             text-transform:uppercase;letter-spacing:1.5px;margin-bottom:10px}
        #alert-bar{padding:10px 12px;border-radius:8px;border:1px solid var(--border);
                   font-size:0.8em;background:#0d2a1f;color:var(--low)}
        #alert-bar.active{background:#2a0f0f;color:var(--critical);border-color:#ef444444}
        #urgency-display{padding:12px;border-radius:8px;border:1px solid var(--border);
                         text-align:center;font-family:'Syne',sans-serif;font-weight:700}
        #urgency-display.CRITICAL{color:var(--critical);border-color:#ef444444;background:#2a0a0a;animation:pulse 1.5s infinite}
        #urgency-display.HIGH{color:var(--high);border-color:#f9731644;background:#2a150a}
        #urgency-display.MEDIUM{color:var(--medium);border-color:#f59e0b44;background:#2a1f0a}
        #urgency-display.LOW{color:var(--low);border-color:#22c55e44;background:#0d2a1f}
        @keyframes pulse{0%,100%{opacity:1}50%{opacity:.6}}
        .chips{display:flex;flex-direction:column;gap:6px}
        .chip{padding:8px 12px;background:transparent;border:1px solid var(--border);border-radius:6px;
              font-size:0.78em;cursor:pointer;color:var(--text);transition:all .15s;text-align:left;font-family:'DM Mono',monospace}
        .chip:hover{border-color:var(--accent);color:var(--accent);background:#00e5ff0d}
        .model-info{font-size:0.7em;color:var(--muted);line-height:1.7}
        .model-info span{color:var(--accent)}
        main{display:flex;flex-direction:column;overflow:hidden}
        #chat{flex:1;overflow-y:auto;padding:24px 32px;display:flex;flex-direction:column;gap:16px;scroll-behavior:smooth}
        #chat::-webkit-scrollbar{width:4px}
        #chat::-webkit-scrollbar-thumb{background:var(--border);border-radius:4px}
        .bubble{max-width:75%;padding:12px 16px;border-radius:12px;line-height:1.65;font-size:0.88em;white-space:pre-wrap;word-break:break-word}
        .user{align-self:flex-end;background:#00e5ff15;border:1px solid #00e5ff40;color:var(--accent)}
        .bot{align-self:flex-start;background:var(--panel);border:1px solid var(--border)}
        .bot.CRITICAL{border-left:3px solid var(--critical)}
        .bot.HIGH{border-left:3px solid var(--high)}
        .bot.MEDIUM{border-left:3px solid var(--medium)}
        .bot.LOW{border-left:3px solid var(--low)}
        .error-bubble{align-self:flex-start;background:#2a0a0a;border:1px solid #ef444444;color:var(--critical)}
        .loading-bubble{align-self:flex-start;background:var(--panel);border:1px solid var(--border);color:var(--muted);font-style:italic}
        .label{font-size:0.65em;color:var(--muted);margin-bottom:4px;font-family:'Syne',sans-serif;letter-spacing:.5px}
        .input-area{padding:16px 32px;border-top:1px solid var(--border);display:flex;gap:10px;background:var(--panel)}
        input{flex:1;padding:12px 16px;border-radius:8px;border:1px solid var(--border);background:var(--bg);
              color:var(--text);font-size:.9em;font-family:'DM Mono',monospace;outline:none;transition:border-color .15s}
        input:focus{border-color:var(--accent)}
        button#btn{padding:12px 22px;background:var(--accent);color:#000;border:none;border-radius:8px;
                   cursor:pointer;font-weight:700;font-family:'Syne',sans-serif;transition:opacity .15s}
        button#btn:hover{opacity:.85}
        button#btn:disabled{opacity:.4;cursor:not-allowed}
        .welcome{align-self:center;text-align:center;color:var(--muted);font-size:.85em;padding:40px 20px}
        .welcome h2{font-family:'Syne',sans-serif;color:var(--accent);margin-bottom:8px}
    </style>
</head>
<body>
<header>
    <div class="logo">🏕️ SCOUT-AI</div>
    <div class="tag">NLP LOCAL</div>
    <div style="font-size:.75em;color:var(--muted);margin-left:8px">XGBoost + TF-IDF — 0 API externe</div>
    <div class="status-dot" id="status-dot"></div>
</header>
<aside>
    <div class="sidebar-section">
        <h3>Alertes actives</h3>
        <div id="alert-bar">⏳ Chargement...</div>
    </div>
    <div class="sidebar-section">
        <h3>Dernière urgence</h3>
        <div id="urgency-display" class="LOW">— En attente —</div>
    </div>
    <div class="sidebar-section">
        <h3>Scénarios rapides</h3>
        <div class="chips">
            <button class="chip" onclick="ask('Un scout a chuté et ne répond plus')">🚑 Scout collapsed</button>
            <button class="chip" onclick="ask('Départ de feu dans la forêt côté est')">🔥 Feu de forêt</button>
            <button class="chip" onclick="ask('Noyade dans la rivière, scout sous l\'eau')">🌊 Noyade</button>
            <button class="chip" onclick="ask('Scout isolé la nuit, batterie faible, SOS déclenché')">🆘 SOS isolé</button>
            <button class="chip" onclick="ask('Bagarre entre groupes au camp')">👥 Bagarre</button>
            <button class="chip" onclick="ask('Situation calme, pas d\'alerte')">✅ Bilan normal</button>
        </div>
    </div>
    <div class="sidebar-section">
        <h3>Système</h3>
        <div class="model-info" id="model-info">⏳ Vérification...</div>
    </div>
</aside>
<main>
    <div id="chat">
        <div class="welcome">
            <h2>Bonjour, chef scout 👋</h2>
            <p>Décris une situation en langage naturel.<br>SCOUT-AI analyse avec XGBoost + NLP local<br>sans aucune API externe.</p>
        </div>
    </div>
    <div class="input-area">
        <input id="input" placeholder="Ex: Un scout a chuté et ne répond plus..."
               onkeypress="if(event.key==='Enter') send()">
        <button id="btn" onclick="send()">Envoyer</button>
    </div>
</main>
<script>
let busy=false;
function ask(t){document.getElementById('input').value=t;send()}
async function send(){
    if(busy)return;
    const inp=document.getElementById('input'),msg=inp.value.trim();
    if(!msg)return;
    busy=true;document.getElementById('btn').disabled=true;inp.value='';
    const chat=document.getElementById('chat');
    const welcome=chat.querySelector('.welcome');if(welcome)welcome.remove();
    const uDiv=document.createElement('div');
    uDiv.innerHTML=`<div class="label">VOUS</div><div class="bubble user">${msg}</div>`;
    chat.appendChild(uDiv);
    const lDiv=document.createElement('div');
    lDiv.innerHTML=`<div class="label">SCOUT-AI</div><div class="bubble loading-bubble" id="loading">⚡ Analyse NLP...</div>`;
    chat.appendChild(lDiv);chat.scrollTop=chat.scrollHeight;
    try{
        const res=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
            body:JSON.stringify({message:msg,conversation_history:[]})});
        const data=await res.json();
        document.getElementById('loading')?.parentElement.remove();
        if(!res.ok){
            const eDiv=document.createElement('div');
            eDiv.innerHTML=`<div class="label">ERREUR</div><div class="bubble error-bubble">❌ ${data.detail||'Erreur inconnue'}</div>`;
            chat.appendChild(eDiv);
        }else{
            const text=data.response||'';const urgency=data.urgency||'';
            const bDiv=document.createElement('div');
            bDiv.innerHTML=`<div class="label">SCOUT-AI ${urgency?'— '+urgency:''}</div><div class="bubble bot ${urgency}">${text}</div>`;
            chat.appendChild(bDiv);
            if(urgency){const icons={CRITICAL:'🔴',HIGH:'🟠',MEDIUM:'🟡',LOW:'✅'};
                const ud=document.getElementById('urgency-display');
                ud.textContent=`${icons[urgency]||''} ${urgency}`;ud.className=urgency;}
        }
    }catch(e){
        document.getElementById('loading')?.parentElement.remove();
        const eDiv=document.createElement('div');
        eDiv.innerHTML=`<div class="label">ERREUR RÉSEAU</div><div class="bubble error-bubble">❌ ${e.message}</div>`;
        chat.appendChild(eDiv);
    }
    chat.scrollTop=chat.scrollHeight;busy=false;
    document.getElementById('btn').disabled=false;inp.focus();
}
async function refreshAlerts(){
    try{const a=await fetch('/alerts').then(r=>r.json());
        const bar=document.getElementById('alert-bar');
        if(!a.length){bar.className='';bar.textContent='✅ Aucune alerte active';}
        else{bar.className='active';const types=[...new Set(a.map(x=>x.alert_type))].join(', ');
             bar.textContent=`🚨 ${a.length} alerte(s): ${types}`;}}catch(_){}
}
async function checkModel(){
    try{const d=await fetch('/health').then(r=>r.json());
        const info=document.getElementById('model-info'),dot=document.getElementById('status-dot');
        const nlp=d.nlp_local_loaded?'<span>✅ NLP local actif</span>':'⚠️ NLP fallback (keywords)';
        if(d.xgboost_loaded){
            info.innerHTML=`<span>✅ XGBoost chargé</span><br>${nlp}<br>🚫 Aucune API externe`;
            dot.style.cssText='background:#22c55e;box-shadow:0 0 6px #22c55e';
        }else{
            info.innerHTML=`<span style="color:var(--critical)">❌ XGBoost non chargé</span><br>${nlp}`;
            dot.style.cssText='background:#ef4444;box-shadow:0 0 6px #ef4444';
        }}catch(_){document.getElementById('status-dot').style.background='#ef4444';}
}
setInterval(refreshAlerts,5000);refreshAlerts();checkModel();
</script>
</body>
</html>"""


MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
# NOTE: experiment is set lazily inside the endpoint — not at startup

class MLflowLogRequest(BaseModel):
    run_name: str = "n8n_inference"
    params: dict = {}
    metrics: dict = {}
    tags: dict = {}

@app.post("/mlflow-log")
def mlflow_log(req: MLflowLogRequest):
    try:
        # Lazy experiment setup — only connects when this endpoint is called
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        try:
            mlflow.set_experiment("scout_safety_inference")
        except Exception:
            pass  # MLflow not running yet — log will still work with default experiment
        with mlflow.start_run(run_name=req.run_name):
            for k, v in req.params.items():
                mlflow.log_param(k, v)
            for k, v in req.metrics.items():
                mlflow.log_metric(k, float(v))
            for k, v in req.tags.items():
                mlflow.set_tag(k, v)
            run_id = mlflow.active_run().info.run_id
        return {"status": "logged", "run_id": run_id}
    except Exception as e:
        # Don't crash the API if MLflow is down — just warn
        return {"status": "mlflow_unavailable", "detail": str(e)}
    
# ─── YOLO PREDICT ENDPOINT ────────────────────────────────
class YoloPredictRequest(BaseModel):
    camera_id: str = "cam_1"
    detection_type: str   # "fire", "smoke", "collapsed", "drowning", "person"
    confidence: float = 0.75
    person_count: int = 1

class YoloPredictResponse(BaseModel):
    alert_triggered: bool
    urgency: str
    action: str
    description: str
    xgboost_result: dict = {}

@app.post("/predict/yolo", response_model=YoloPredictResponse)
def predict_yolo(req: YoloPredictRequest):
    urgency_map = {
        "fire":      "CRITICAL",
        "drowning":  "CRITICAL",
        "collapsed": "CRITICAL",
        "smoke":     "MEDIUM",
        "person":    "LOW",
    }
    action_map = {
        "fire":      "evacuate",
        "drowning":  "water_rescue",
        "collapsed": "first_aid",
        "smoke":     "notify_leader",
        "person":    "observe_and_wait",
    }
    urgency = urgency_map.get(req.detection_type, "LOW")
    action  = action_map.get(req.detection_type, "observe_and_wait")

    # Also run through XGBoost for enriched prediction
    xgb_params = {
        "alert_type":      req.detection_type,
        "n_scouts":        req.person_count,
        "temperature":     28.0,
        "humidity":        60.0,
        "wind_speed":      10.0,
        "weather":         "sunny",
        "terrain":         "forest",
        "hour":            datetime.now().hour,
        "confidence":      req.confidence,
        "dist_from_group": 0.0,
        "battery_avg":     80.0,
        "sos_active":      0,
        "fall_detected":   1 if req.detection_type == "collapsed" else 0,
        "n_alerts_1h":     0,
        "response_time":   5.0,
    }
    xgb_result = run_model(xgb_params) or {}
    if xgb_result:
        urgency = xgb_result["urgency"]
        action  = xgb_result["action_code"]

    return YoloPredictResponse(
        alert_triggered=urgency in ["CRITICAL", "HIGH"],
        urgency=urgency,
        action=action,
        description=ACTION_TEXTS.get(action, action),
        xgboost_result=xgb_result,
    )

if __name__ == "__main__":
    import uvicorn
    print("\n=== Scout Safety Chatbot — NLP LOCAL ===")
    print(f"XGBoost: {'✅ chargé' if model_urgency else '❌ manquant'}")
    print(f"NLP local: {'✅ chargé' if NLP_LOCAL_AVAILABLE else '⚠️ fallback keywords'}")
    print("🌐 http://localhost:8000\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)