from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Literal, List, Dict
from pathlib import Path
import numpy as np
import joblib
import shap
import pulp
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# CHARGEMENT DES MODÈLES
# clf = grid_gb.best_estimator_  → Pipeline [('sc', StandardScaler()), ('clf', GB)]
# reg = grid_xgb.best_estimator_ → Pipeline [('scaler', StandardScaler()), ('reg', XGB)]
# ─────────────────────────────────────────────────────────────
MODELS_DIR = Path(__file__).parent / "models"

clf_model     = joblib.load(MODELS_DIR / "model_classification.pkl")
reg_model     = joblib.load(MODELS_DIR / "model_regression.pkl")
label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")

reg_scaler = reg_model.named_steps['scaler']
xgb_reg    = reg_model.named_steps['reg']

# ✅ SHAP explainer sur le XGBRegressor directement (espace scaled)
shap_explainer = shap.TreeExplainer(xgb_reg)

clf_sc = clf_model.named_steps.get('sc') or clf_model.named_steps.get('scaler')
logger.info(f"[STARTUP] reg_scaler  n_features={reg_scaler.n_features_in_}")
logger.info(f"[STARTUP] clf_scaler  n_features={clf_sc.n_features_in_ if clf_sc else 'N/A'}")

# ─────────────────────────────────────────────────────────────
# FEATURES — ordre exact Colab
# ─────────────────────────────────────────────────────────────
REG_FEAT_HIST  = ['industry_enc', 'contribution_type_enc', 'sponsor_frequency',
                  'season_enc', 'category_id', 'mo', 'value_vs_industry_avg']
REG_FEAT_NLP   = ['nlp_avg_sentiment', 'nlp_avg_quality']
REG_FEAT_SCRAP = ['scraping_industry_avg', 'scraping_industry_nb']
REG_FEATURES   = REG_FEAT_HIST + REG_FEAT_NLP + REG_FEAT_SCRAP  # 11 ✅

CLF_FEAT_HIST  = ['industry_enc', 'sponsor_frequency', 'sponsor_avg_value',
                  'value_vs_industry_avg', 'season_enc', 'category_id', 'mo']
CLF_FEAT_NLP   = ['nlp_avg_sentiment', 'nlp_avg_quality', 'nlp_nb_posts']
CLF_FEAT_SCRAP = ['scraping_industry_avg', 'scraping_industry_nb']
CLF_FEATURES   = CLF_FEAT_HIST + CLF_FEAT_NLP + CLF_FEAT_SCRAP  # 12 ✅

# ─────────────────────────────────────────────────────────────
# CONSTANTES — identiques Colab
# Colab ligne 1203 : cost = shap_predicted_value * 0.1
# Colab ligne 1220 : BUDGET = milp_df['cost_to_acquire'].sum() * 0.6
# Colab ligne 1221 : MAX_C = 12
# ─────────────────────────────────────────────────────────────
COST_RATIO = 0.10   # ✅ identique Colab
MAX_C_DEFAULT = 12  # ✅ identique Colab

# ─────────────────────────────────────────────────────────────
# APPLICATION
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sponsoring ML API",
    version="7.1.0",
    description=(
        "API de recommandation de sponsors :\n"
        "- /optimize/shap-and-milp  → Point principal : SHAP ranking + MILP\n"
        "  Envoyer TOUTES les transactions (pas agrégées) — l'API groupe par sponsor_id\n"
        "  comme le Colab : shap_df.groupby('sponsor_id').agg(mean)\n"
        "- /predict/shap/ranking    → SHAP ranking seul\n"
        "- /optimize/milp           → MILP seul\n"
        "- /predict/full            → Classif + Reg + SHAP pour 1 transaction"
    )
)
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═════════════════════════════════════════════════════════════
# SCHÉMAS PYDANTIC
# ═════════════════════════════════════════════════════════════

class SponsorFeatures(BaseModel):
    """
    Features d'UNE TRANSACTION — même encodage que Colab.
    L'API reçoit toutes les transactions et groupe par sponsor_id.
    """
    # REG (11 features)
    industry_enc:           float = Field(..., example=7.0)
    contribution_type_enc:  float = Field(..., example=1.0)
    sponsor_frequency:      float = Field(..., example=4.0)
    season_enc:             float = Field(..., example=3.0)
    category_id:            int   = Field(..., example=1)
    mo:                     int   = Field(..., example=10)
    value_vs_industry_avg:  float = Field(..., example=1.03)
    nlp_avg_sentiment:      float = Field(..., example=0.36)
    nlp_avg_quality:        float = Field(..., example=0.65)
    scraping_industry_avg:  float = Field(..., example=4140.0)
    scraping_industry_nb:   float = Field(..., example=6.0)
    # CLF-only (2 features supplémentaires)
    sponsor_avg_value:      float = Field(..., example=4009.0)
    nlp_nb_posts:           float = Field(..., example=8.0)


class SponsorTransaction(BaseModel):
    """Une transaction SQL avec ses features encodées."""
    sponsor_id: str
    name:       str
    industry:   str
    features:   SponsorFeatures


class RankingRequest(BaseModel):
    """
    Liste de TOUTES les transactions — l'API groupe par sponsor_id.
    Colab : X_all = df[reg_features].fillna(0)  puis groupby sponsor_id
    """
    sponsors:     List[SponsorTransaction]
    budget_tnd:   Optional[float] = Field(None, description="Budget TND. Si absent : 60% coût total (Colab)")
    max_sponsors: int             = Field(12,   description="Nb max sponsors MILP (Colab: MAX_C=12)")


class SponsorMILP(BaseModel):
    sponsor_id:           str
    name:                 str
    industry:             str
    shap_predicted_value: float
    nlp_quality_avg:      float = 0.5


class MILPRequest(BaseModel):
    sponsors:     List[SponsorMILP]
    budget_tnd:   Optional[float] = Field(None)
    max_sponsors: int             = Field(12)


# ── Inputs pour les endpoints unitaires ───────────────────────
class SponsorInput(BaseModel):
    """Features pour une seule prédiction (endpoints /predict/*)."""
    industry_enc:           float = Field(..., example=7.0)
    contribution_type_enc:  float = Field(..., example=1.0)
    sponsor_frequency:      float = Field(..., example=4.0)
    sponsor_avg_value:      float = Field(..., example=4009.0)
    value_vs_industry_avg:  float = Field(..., example=1.03)
    season_enc:             float = Field(..., example=3.0)
    category_id:            int   = Field(..., example=1)
    mo:                     int   = Field(..., example=10)
    nlp_avg_sentiment:      float = Field(..., example=0.36)
    nlp_avg_quality:        float = Field(..., example=0.65)
    nlp_nb_posts:           float = Field(..., example=8.0)
    scraping_industry_avg:  float = Field(..., example=4140.0)
    scraping_industry_nb:   float = Field(..., example=6.0)


# ── Outputs ────────────────────────────────────────────────────
class ClassificationOutput(BaseModel):
    prediction_label:      Literal["HIGH", "LOW"]
    prediction_proba_high: float
    prediction_proba_low:  float
    status:                str


class RegressionOutput(BaseModel):
    predicted_value_tnd: float
    predicted_value_log: float
    status:              str


class SHAPFeature(BaseModel):
    feature:    str
    shap_value: float
    source:     Literal["SQL", "NLP", "Scraping"]
    direction:  Literal["positive", "negative"]


class SHAPOutput(BaseModel):
    predicted_value_tnd: float
    global_importance:   List[SHAPFeature]
    top3_features:       List[SHAPFeature]
    interpretation:      str
    status:              str


class SponsorRankResult(BaseModel):
    shap_rank:            int
    sponsor_id:           str
    name:                 str
    industry:             str
    shap_predicted_value: float   # ✅ en TND réels
    classification:       Literal["HIGH", "LOW"]
    top3_features:        List[SHAPFeature]
    top3_explanation:     str
    nlp_quality_avg:      float
    nb_transactions:      int


class RankingOutput(BaseModel):
    ranking:        List[SponsorRankResult]
    total_sponsors: int
    status:         str


class MILPSponsorResult(BaseModel):
    sponsor_id:           str
    name:                 str
    industry:             str
    shap_rank:            int
    shap_predicted_value: float
    cost_to_acquire:      float
    adjusted_roi:         float
    roi_ratio:            float
    selected:             bool
    milp_status:          str
    milp_decision:        str
    milp_detail:          str


class MILPOutput(BaseModel):
    status_solver:       str
    total_roi_tnd:       float
    budget_used_tnd:     float
    budget_total_tnd:    float
    budget_pct_used:     float
    nb_selected:         int
    nb_max:              int
    selected_sponsors:   List[MILPSponsorResult]
    backup_sponsors:     List[MILPSponsorResult]
    shap_top1_confirmed: bool
    conclusion:          str
    status:              str


class ShapAndMilpOutput(BaseModel):
    shap_ranking: RankingOutput
    milp:         MILPOutput
    status:       str


class FullPredictionOutput(BaseModel):
    classification: ClassificationOutput
    regression:     RegressionOutput
    shap:           SHAPOutput
    status:         str


# ═════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════

def feature_source(feat: str) -> str:
    if feat in REG_FEAT_NLP:   return "NLP"
    if feat in REG_FEAT_SCRAP: return "Scraping"
    return "SQL"


def build_clf_vector(d: SponsorInput) -> np.ndarray:
    """12 features CLF — ordre exact Colab clf_features."""
    return np.array([[
        d.industry_enc, d.sponsor_frequency, d.sponsor_avg_value,
        d.value_vs_industry_avg, d.season_enc, d.category_id, d.mo,
        d.nlp_avg_sentiment, d.nlp_avg_quality, d.nlp_nb_posts,
        d.scraping_industry_avg, d.scraping_industry_nb,
    ]])


def build_clf_vector_from_avg(avg: dict) -> np.ndarray:
    """
    Construit le vecteur CLF depuis les features MOYENNÉES par sponsor.
    Ordre exact Colab clf_features :
    ['industry_enc','sponsor_frequency','sponsor_avg_value',
     'value_vs_industry_avg','season_enc','category_id','mo',
     'nlp_avg_sentiment','nlp_avg_quality','nlp_nb_posts',
     'scraping_industry_avg','scraping_industry_nb']
    """
    return np.array([[
        avg['industry_enc'],
        avg['sponsor_frequency'],
        avg['sponsor_avg_value'],
        avg['value_vs_industry_avg'],
        avg['season_enc'],
        avg['category_id'],
        avg['mo'],
        avg['nlp_avg_sentiment'],
        avg['nlp_avg_quality'],
        avg['nlp_nb_posts'],
        avg['scraping_industry_avg'],
        avg['scraping_industry_nb'],
    ]])


def build_reg_vector(d: SponsorInput) -> np.ndarray:
    """11 features REG — ordre exact Colab reg_features."""
    return np.array([[
        d.industry_enc, d.contribution_type_enc, d.sponsor_frequency,
        d.season_enc, d.category_id, d.mo, d.value_vs_industry_avg,
        d.nlp_avg_sentiment, d.nlp_avg_quality,
        d.scraping_industry_avg, d.scraping_industry_nb,
    ]])


def build_reg_vector_from_features(d: SponsorFeatures) -> np.ndarray:
    """11 features REG depuis SponsorFeatures — ordre exact Colab."""
    return np.array([[
        d.industry_enc, d.contribution_type_enc, d.sponsor_frequency,
        d.season_enc, d.category_id, d.mo, d.value_vs_industry_avg,
        d.nlp_avg_sentiment, d.nlp_avg_quality,
        d.scraping_industry_avg, d.scraping_industry_nb,
    ]])


def compute_shap_single(d_features: SponsorFeatures):
    """
    ✅ Pipeline identique Colab lignes 1054-1064 :
      1. X_all = df[reg_features].fillna(0)           → features brutes
      2. X_all_scaled = scaler_xgb.transform(X_all)   → normalisé
      3. shap_vals = explainer.shap_values(X_all_scaled)
      4. y_pred_log = xgb_reg.predict(X_all_scaled)
      5. y_pred_real = np.expm1(y_pred_log)            → TND réels
    """
    X        = build_reg_vector_from_features(d_features)
    X_scaled = reg_scaler.transform(X)

    # SHAP sur X_scaled (espace XGB) — identique Colab ligne 1059
    raw_shap = shap_explainer.shap_values(X_scaled)
    sv       = raw_shap[0] if not isinstance(raw_shap, list) else raw_shap[0][0]

    # Prédiction log → TND réels — identique Colab lignes 1063-1064
    y_log  = float(xgb_reg.predict(X_scaled)[0])
    y_real = float(np.expm1(y_log))
    return y_real, np.array(sv)


def build_shap_features(avg_shap: np.ndarray) -> List[SHAPFeature]:
    """
    Colab ligne 1095 : avg_shap.abs().sort_values(ascending=False).head(3)
    → tri par |shap_value| décroissant
    """
    feats = [
        SHAPFeature(
            feature=f,
            shap_value=round(float(v), 4),
            source=feature_source(f),
            direction="positive" if v >= 0 else "negative"
        )
        for f, v in zip(REG_FEATURES, avg_shap)
    ]
    feats.sort(key=lambda x: abs(x.shap_value), reverse=True)
    return feats


def run_milp(
    sponsors_milp: List[SponsorMILP],
    budget_tnd: Optional[float],
    max_sponsors: int
) -> MILPOutput:
    """
    ✅ MILP identique Colab lignes 1201-1302.

    Colab :
      milp_df['cost_to_acquire'] = milp_df['shap_predicted_value'] * 0.1
      milp_df['adjusted_roi']    = milp_df['shap_predicted_value'] * (1 + nlp_quality_avg * 0.2)
      BUDGET = milp_df['cost_to_acquire'].sum() * 0.6  (si non fourni)
      MAX_C  = 12

    IMPORTANT : sponsors_milp est déjà trié par shap_predicted_value décroissant
    (identique à milp_df dans le Colab qui vient de shap_ranking_df trié).
    Le sponsor à l'index 0 est le #1 SHAP.
    """
    n = len(sponsors_milp)

    # ✅ Coûts et ROI — identique Colab lignes 1203 + 1215-1217
    costs        = [sp.shap_predicted_value * COST_RATIO for sp in sponsors_milp]
    adjusted_roi = [
        sp.shap_predicted_value * (1 + sp.nlp_quality_avg * 0.20)
        for sp in sponsors_milp
    ]

    # ✅ Budget — identique Colab ligne 1220
    budget = budget_tnd if budget_tnd else sum(costs) * 0.60
    MAX_C  = max_sponsors

    # ── MILP — identique Colab lignes 1228-1235 ──────────────────────────────
    prob = pulp.LpProblem("Sponsor_MILP_SHAP", pulp.LpMaximize)
    x    = [pulp.LpVariable(f"x{i}", cat='Binary') for i in range(n)]

    prob += pulp.lpSum(adjusted_roi[i] * x[i] for i in range(n))
    prob += pulp.lpSum(costs[i]        * x[i] for i in range(n)) <= budget
    prob += pulp.lpSum(x[i]                   for i in range(n)) <= MAX_C
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    sel_idx     = [i for i in range(n) if x[i].value() == 1]
    total_roi   = pulp.value(prob.objective) or 0.0
    budget_used = sum(costs[i] for i in sel_idx)

    # ── #1 SHAP = index 0 (sponsors_milp déjà trié) — identique Colab ligne 1243-1244 ──
    # Colab : shap_top1_name = milp_df.iloc[0]['name']
    #         shap_top1_selected = 0 in sel_idx
    shap_top1_name      = sponsors_milp[0].name
    shap_top1_confirmed = 0 in sel_idx

    # ── Explication par sponsor — identique Colab lignes 1256-1273 ───────────
    # shap_rank = position dans la liste triée (index + 1)
    all_results = []
    for i, sp in enumerate(sponsors_milp):
        # ✅ shap_rank = i+1 car sponsors_milp est trié par SHAP décroissant
        shap_rank = i + 1
        ratio     = adjusted_roi[i] / costs[i] if costs[i] > 0 else 0.0
        is_sel    = i in sel_idx

        if is_sel:
            milp_status   = "✅ CONFIRME SHAP"
            milp_decision = (
                f"➜ MILP CONFIRME : contribue au ROI total "
                f"({total_roi:,.0f} TND)"
            )
        else:
            milp_status   = "⚠️ ÉCARTE SHAP"
            milp_decision = (
                f"➜ MILP ÉCARTE : d'autres combinaisons maximisent mieux le ROI "
                f"sous contrainte budget={budget:,.0f} TND / max {MAX_C} sponsors"
            )

        milp_detail = (
            f"  Valeur SHAP    : {sp.shap_predicted_value:,.0f} TND\n"
            f"  Coût           : {costs[i]:,.0f} TND\n"
            f"  ROI ajusté NLP : {adjusted_roi[i]:,.0f} TND\n"
            f"  Ratio ROI/Coût : {ratio:.1f}x"
        )

        all_results.append(MILPSponsorResult(
            sponsor_id=sp.sponsor_id,
            name=sp.name,
            industry=sp.industry,
            shap_rank=shap_rank,
            shap_predicted_value=round(sp.shap_predicted_value, 2),
            cost_to_acquire=round(costs[i], 2),
            adjusted_roi=round(adjusted_roi[i], 2),
            roi_ratio=round(ratio, 2),
            selected=is_sel,
            milp_status=milp_status,
            milp_decision=milp_decision,
            milp_detail=milp_detail,
        ))

    selected_sponsors = [r for r in all_results if r.selected]
    not_selected      = [r for r in all_results if not r.selected]
    # ✅ Backup — identique Colab ligne 1279-1280 : not_sel.nlargest(3, 'ratio')
    backup = sorted(not_selected, key=lambda r: r.roi_ratio, reverse=True)[:3]

    # ── Conclusion — identique Colab lignes 1289-1302 ────────────────────────
    if shap_top1_confirmed:
        conclusion = (
            f"✅ ACCORD TOTAL\n"
            f"  MILP confirme le #1 SHAP ('{shap_top1_name}')\n"
            f"  Budget suffisant + ROI maximal → recommandation fiable."
        )
    else:
        milp_roi   = sum(r.adjusted_roi for r in selected_sponsors)
        shap1_roi  = adjusted_roi[0]
        shap1_cost = costs[0]
        conclusion = (
            f"⚠️ DIVERGENCE DÉTECTÉE\n"
            f"  SHAP recommande '{shap_top1_name}' comme #1\n"
            f"  MILP ne le retient pas car :\n"
            f"  → Coût ({shap1_cost:,.0f} TND) trop élevé pour la contrainte budgétaire\n"
            f"  → ROI seul : {shap1_roi:,.0f} TND vs combinaison MILP : {milp_roi:,.0f} TND\n"
            f"  💡 Ce n'est pas un mauvais sponsor — contrainte budgétaire uniquement."
        )

    return MILPOutput(
        status_solver=pulp.LpStatus[prob.status],
        total_roi_tnd=round(total_roi, 2),
        budget_used_tnd=round(budget_used, 2),
        budget_total_tnd=round(budget, 2),
        budget_pct_used=round(budget_used / budget * 100, 1) if budget > 0 else 0.0,
        nb_selected=len(selected_sponsors),
        nb_max=MAX_C,
        selected_sponsors=selected_sponsors,
        backup_sponsors=backup,
        shap_top1_confirmed=shap_top1_confirmed,
        conclusion=conclusion,
        status="success"
    )


# ═════════════════════════════════════════════════════════════
# CORE : groupe transactions par sponsor_id + calcule moyenne
# ═════════════════════════════════════════════════════════════

def compute_ranking_from_transactions(
        transactions: List[SponsorTransaction]) -> List[dict]:
    """
    ✅ Pipeline identique au Colab lignes 1054-1081 :

    Colab :
      1. X_all = df[reg_features].fillna(0)
      2. X_all_scaled = scaler_xgb.transform(X_all)
      3. shap_vals = explainer.shap_values(X_all_scaled)           ← par transaction
      4. y_pred_real = np.expm1(xgb_reg.predict(X_all_scaled))    ← TND réels par tx
      5. shap_df = pd.DataFrame({'sponsor_id':..., 'predicted_value':..., ...shap_vals})
      6. result = shap_df.groupby(['sponsor_id','name','industry']).agg(mean) ← moyenne
      7. result.sort_values('shap_predicted_value', ascending=False)

    ✅ Classement sur avg_y (TND réels moyens par sponsor).
    """
    # Toutes les features CLF nécessaires pour la classification
    CLF_ATTRS = [
        'industry_enc', 'sponsor_frequency', 'sponsor_avg_value',
        'value_vs_industry_avg', 'season_enc', 'category_id', 'mo',
        'nlp_avg_sentiment', 'nlp_avg_quality', 'nlp_nb_posts',
        'scraping_industry_avg', 'scraping_industry_nb',
    ]

    sponsor_data: Dict[str, dict] = {}

    # ✅ Calcul SHAP + y_real par transaction (identique Colab boucle sur X_all)
    for tx in transactions:
        sid    = tx.sponsor_id
        y_real, sv = compute_shap_single(tx.features)

        if sid not in sponsor_data:
            sponsor_data[sid] = {
                "sponsor_id":  sid,
                "name":        tx.name,
                "industry":    tx.industry,
                "y_reals":     [],
                "shap_arrays": [],
                "clf_acc":     {attr: [] for attr in CLF_ATTRS},
            }

        sponsor_data[sid]["y_reals"].append(y_real)
        sponsor_data[sid]["shap_arrays"].append(sv)

        f = tx.features
        for attr in CLF_ATTRS:
            sponsor_data[sid]["clf_acc"][attr].append(float(getattr(f, attr)))

    results = []
    for sid, data in sponsor_data.items():
        nb_tx = len(data["y_reals"])

        # ✅ Moyenne des y_real TND par sponsor — identique Colab groupby.agg(mean) ligne 1076
        avg_y    = float(np.mean(data["y_reals"]))
        # ✅ Moyenne des SHAP values par feature par sponsor
        avg_shap = np.mean(data["shap_arrays"], axis=0)

        # Features moyennées pour classification
        avg_clf = {attr: float(np.mean(vals))
                   for attr, vals in data["clf_acc"].items()}

        # ✅ Classification via clf_model (Gradient Boosting)
        X_clf = build_clf_vector_from_avg(avg_clf)
        pred  = int(clf_model.predict(X_clf)[0])
        classification = "HIGH" if pred == 1 else "LOW"

        # Top 3 features SHAP triées par |shap_value| décroissant
        all_feats = build_shap_features(avg_shap)
        top3      = all_feats[:3]

        lines = [
            f"{'▲' if f.direction == 'positive' else '▼'} "
            f"{f.feature} ({f.shap_value:+.3f}) [{f.source}]"
            for f in top3
        ]

        # ✅ nlp_quality_avg — identique Colab ligne 1206-1212 (mean de nlp_avg_quality par sponsor)
        avg_nlp = float(np.mean(data["clf_acc"]["nlp_avg_quality"]))

        results.append({
            "sponsor_id":           sid,
            "name":                 data["name"],
            "industry":             data["industry"],
            "shap_predicted_value": avg_y,      # TND réels moyens
            "classification":       classification,
            "top3_features":        top3,
            "top3_explanation":     " | ".join(lines),
            "nlp_quality_avg":      avg_nlp,
            "nb_transactions":      nb_tx,
        })

    # ✅ Tri par avg_y décroissant — identique Colab ligne 1078
    results.sort(key=lambda x: x["shap_predicted_value"], reverse=True)
    return results


# ═════════════════════════════════════════════════════════════
# ROUTES
# ═════════════════════════════════════════════════════════════

@app.get("/health", tags=["Système"])
def health():
    clf_sc_h = clf_model.named_steps.get('sc') or clf_model.named_steps.get('scaler')
    return {
        "status":               "ok",
        "version":              "7.1.0",
        "clf_n_features":       int(clf_sc_h.n_features_in_) if clf_sc_h else "N/A",
        "reg_n_features":       int(reg_scaler.n_features_in_),
        "reg_features":         REG_FEATURES,
        "clf_features":         CLF_FEATURES,
        "cost_ratio":           COST_RATIO,
        "note":                 "shap_predicted_value is in real TND (expm1 applied)",
    }


@app.post("/optimize/shap-and-milp", response_model=ShapAndMilpOutput, tags=["Principal"])
def shap_and_milp(req: RankingRequest):
    """
    ★ ENDPOINT PRINCIPAL — identique au Colab ★

    Reçoit TOUTES les transactions SQL (pas agrégées).
    1. Calcule SHAP + y_pred sur chaque transaction → TND réels via expm1
    2. Groupe par sponsor_id → moyenne (Colab groupby.agg(mean))
    3. Trie par shap_predicted_value (TND réels) décroissant → classement
    4. Classification sur features moyennées par sponsor
    5. MILP avec valeurs et budgets en TND réels
       → sponsors_milp passés dans l'ordre SHAP (index 0 = #1 SHAP)
    """
    if not req.sponsors:
        raise HTTPException(status_code=400, detail="Liste de sponsors vide.")
    try:
        results = compute_ranking_from_transactions(req.sponsors)

        # ✅ shap_rank = i+1 (résultats déjà triés par SHAP décroissant)
        ranking = [
            SponsorRankResult(
                shap_rank=i + 1,
                sponsor_id=r["sponsor_id"],
                name=r["name"],
                industry=r["industry"],
                shap_predicted_value=round(r["shap_predicted_value"], 2),
                classification=r["classification"],
                top3_features=r["top3_features"],
                top3_explanation=r["top3_explanation"],
                nlp_quality_avg=round(r["nlp_quality_avg"], 4),
                nb_transactions=r["nb_transactions"],
            )
            for i, r in enumerate(results)
        ]

        ranking_out = RankingOutput(
            ranking=ranking, total_sponsors=len(ranking), status="success"
        )

        # ✅ MILP : sponsors dans l'ordre SHAP (index 0 = #1 SHAP)
        # Identique Colab : milp_df = shap_ranking_df.copy() (déjà trié)
        sponsors_milp = [
            SponsorMILP(
                sponsor_id=r.sponsor_id,
                name=r.name,
                industry=r.industry,
                shap_predicted_value=r.shap_predicted_value,
                nlp_quality_avg=r.nlp_quality_avg,
            )
            for r in ranking   # ← ranking déjà trié par SHAP décroissant
        ]
        milp_out = run_milp(sponsors_milp, req.budget_tnd, req.max_sponsors)

        logger.info(
            f"[shap-and-milp] {len(ranking)} sponsors | "
            f"top1={ranking[0].name} ({ranking[0].shap_predicted_value:,.0f} TND) | "
            f"MILP budget={milp_out.budget_total_tnd:,.0f} TND | "
            f"ROI total={milp_out.total_roi_tnd:,.0f} TND | "
            f"sélectionnés={milp_out.nb_selected}"
        )

        return ShapAndMilpOutput(
            shap_ranking=ranking_out, milp=milp_out, status="success"
        )
    except Exception as e:
        logger.error(f"[shap-and-milp ERROR] {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"[shap-and-milp] {str(e)}")


@app.post("/predict/shap/ranking", response_model=RankingOutput, tags=["SHAP"])
def predict_shap_ranking(req: RankingRequest):
    """Classement SHAP seul (sans MILP)."""
    if not req.sponsors:
        raise HTTPException(status_code=400, detail="Liste vide.")
    try:
        results = compute_ranking_from_transactions(req.sponsors)
        ranking = [
            SponsorRankResult(
                shap_rank=i + 1,
                sponsor_id=r["sponsor_id"],
                name=r["name"],
                industry=r["industry"],
                shap_predicted_value=round(r["shap_predicted_value"], 2),
                classification=r["classification"],
                top3_features=r["top3_features"],
                top3_explanation=r["top3_explanation"],
                nlp_quality_avg=round(r["nlp_quality_avg"], 4),
                nb_transactions=r["nb_transactions"],
            )
            for i, r in enumerate(results)
        ]
        return RankingOutput(ranking=ranking, total_sponsors=len(ranking), status="success")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"[shap/ranking] {str(e)}")


@app.post("/optimize/milp", response_model=MILPOutput, tags=["MILP"])
def optimize_milp(req: MILPRequest):
    """
    MILP seul — reçoit la liste des sponsors avec shap_predicted_value en TND.
    ⚠️ La liste doit être triée par shap_predicted_value décroissant
       (le premier élément est le #1 SHAP).
    """
    if not req.sponsors:
        raise HTTPException(status_code=400, detail="Liste vide.")
    try:
        # ✅ Trier par shap_predicted_value décroissant si pas déjà fait
        sponsors_sorted = sorted(
            req.sponsors,
            key=lambda s: s.shap_predicted_value,
            reverse=True
        )
        return run_milp(sponsors_sorted, req.budget_tnd, req.max_sponsors)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"[milp] {str(e)}")


@app.post("/predict/classification", response_model=ClassificationOutput, tags=["Prédiction"])
def predict_classification(data: SponsorInput):
    try:
        X     = build_clf_vector(data)
        proba = clf_model.predict_proba(X)[0]
        pred  = int(clf_model.predict(X)[0])
        return ClassificationOutput(
            prediction_label="HIGH" if pred == 1 else "LOW",
            prediction_proba_high=round(float(np.clip(proba[1], 0, 1)), 4),
            prediction_proba_low=round(float(np.clip(proba[0], 0, 1)), 4),
            status="success"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"[classification] {str(e)}")


@app.post("/predict/regression", response_model=RegressionOutput, tags=["Prédiction"])
def predict_regression(data: SponsorInput):
    try:
        X      = build_reg_vector(data)
        X_sc   = reg_scaler.transform(X)
        y_log  = float(xgb_reg.predict(X_sc)[0])
        y_real = float(np.expm1(y_log))
        return RegressionOutput(
            predicted_value_tnd=round(y_real, 2),
            predicted_value_log=round(y_log, 4),
            status="success"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"[regression] {str(e)}")


@app.post("/predict/shap", response_model=SHAPOutput, tags=["Prédiction"])
def predict_shap(data: SponsorInput):
    try:
        X        = build_reg_vector(data)
        X_scaled = reg_scaler.transform(X)
        raw_shap = shap_explainer.shap_values(X_scaled)
        sv       = raw_shap[0] if not isinstance(raw_shap, list) else raw_shap[0][0]
        y_log    = float(xgb_reg.predict(X_scaled)[0])
        y_real   = float(np.expm1(y_log))

        all_feats = build_shap_features(np.array(sv))
        top3      = all_feats[:3]
        top_feat  = top3[0]
        direction_txt = "augmente" if top_feat.direction == "positive" else "diminue"

        return SHAPOutput(
            predicted_value_tnd=round(y_real, 2),
            global_importance=all_feats,
            top3_features=top3,
            interpretation=(
                f"Feature la plus influente : '{top_feat.feature}' [{top_feat.source}] "
                f"— {direction_txt} la valeur prédite (SHAP={top_feat.shap_value:+.3f}). "
                f"Valeur estimée : {y_real:,.0f} TND."
            ),
            status="success"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"[shap] {str(e)}")


@app.post("/predict/full", response_model=FullPredictionOutput, tags=["Prédiction"])
def predict_full(data: SponsorInput):
    """Classification + Régression + SHAP pour 1 transaction."""
    return FullPredictionOutput(
        classification=predict_classification(data),
        regression=predict_regression(data),
        shap=predict_shap(data),
        status="success"
    )