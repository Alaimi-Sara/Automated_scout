import mlflow
import joblib
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, GradientBoostingClassifier
from sklearn.metrics import silhouette_score, davies_bouldin_score, f1_score
from sklearn.model_selection import train_test_split
from datetime import datetime
import os

# ── Chemins ───────────────────────────────────
IN_DOCKER  = os.path.exists("/.dockerenv")
MODELS_DIR = Path("/app/models") if IN_DOCKER \
             else Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── MLflow ────────────────────────────────────
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI",
    "http://mlflow:5000" if IN_DOCKER else "http://localhost:5001")
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("scout-training-pipeline")

# Silence git warning
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

print(f"📁 Modèles : {MODELS_DIR}")
print(f"📊 MLflow  : {MLFLOW_URI}")
print(f"🐳 Docker  : {IN_DOCKER}")

# ── Données ───────────────────────────────────
TEXTS = [
    "Programme caritatif du Ramadan",
    "Cérémonie de condoléances",
    "Célébration du jour commémoratif",
    "Réunion de partenariat",
    "Camp d'hiver",
    "Stage de formation",
    "Activité scoute",
    "Début de l'aventure",
    "Camp d'été",
    "Activités internationales",
    "Grande sortie du printemps",
    "Nouvelle aventure",
    "Activité castors",
    "Routiers et guides",
    "Collecte de jouets",
    "Nettoyage des rivières",
    "Gestion de réserves naturelles",
    "Vente de bougies Amnesty",
    "Participation bourse matériel scolaire",
    "Opération Caddie Restos du Coeur",
    "Lutte contre les plantes invasives",
    "Chantier environnemental",
    "Distribution de vivres",
    "Tri de matériel scolaire",
    "Sensibilisation droits humains",
]

# ════════════════════════════════════════════════
# RUN 1 — Preprocessing + LSA + KMeans
# ════════════════════════════════════════════════
def run1_lsa_kmeans(texts, n_components=80, n_clusters=4):
    print("\n🚀 Run 1 — LSA + KMeans")

    with mlflow.start_run(
        run_name=f"Run1_LSA_KMeans_{datetime.now().strftime('%Y%m%d_%H%M')}"
    ) as run:

        # ── Paramètres ────────────────────────
        mlflow.log_param("model",         "TF-IDF + SVD + KMeans")
        mlflow.log_param("n_components",  n_components)
        mlflow.log_param("n_clusters",    n_clusters)
        mlflow.log_param("ngram_range",   "(1,2)")
        mlflow.log_param("max_features",  5000)
        mlflow.log_param("training_size", len(texts))
        mlflow.log_param("model_version", "v1.0")

        # ── Preprocessing ─────────────────────
        print("   [1/4] TF-IDF vectorization...")
        tfidf   = TfidfVectorizer(ngram_range=(1,2), min_df=1,
                                   sublinear_tf=True, max_features=5000)
        X_tfidf = tfidf.fit_transform(texts)

        # ── Training ──────────────────────────
        print("   [2/4] SVD (LSA)...")
        svd   = TruncatedSVD(n_components=n_components, random_state=42)
        X_lsa = normalize(svd.fit_transform(X_tfidf))

        print("   [3/4] KMeans clustering...")
        km     = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = km.fit_predict(X_lsa)

        # ── Evaluation ────────────────────────
        print("   [4/4] Evaluation...")
        sil      = float(silhouette_score(X_lsa, labels))
        db       = float(davies_bouldin_score(X_lsa, labels))
        inertia  = float(km.inertia_)
        variance = float(svd.explained_variance_ratio_.sum())

        mlflow.log_metric("silhouette_score",   sil)
        mlflow.log_metric("davies_bouldin",     db)
        mlflow.log_metric("inertia",            inertia)
        mlflow.log_metric("variance_explained", variance)
        mlflow.log_metric("n_clusters_found",   float(len(set(labels))))

        # ── Saving ────────────────────────────
        joblib.dump(tfidf, MODELS_DIR / "tfidf.pkl")
        joblib.dump(svd,   MODELS_DIR / "svd.pkl")
        joblib.dump(km,    MODELS_DIR / "kmeans.pkl")
        np.save(MODELS_DIR / "emb_tn.npy", X_lsa)

        # ── Artifacts ─────────────────────────
        mlflow.log_artifact(str(MODELS_DIR / "tfidf.pkl"),  "models")
        mlflow.log_artifact(str(MODELS_DIR / "svd.pkl"),    "models")
        mlflow.log_artifact(str(MODELS_DIR / "kmeans.pkl"), "models")

        run_id = run.info.run_id
        print(f"   ✅ Silhouette={sil:.4f} | DB={db:.4f} | Variance={variance:.3f}")
        print(f"   ✅ Run ID : {run_id}")
        return tfidf, svd, X_lsa, run_id


# ════════════════════════════════════════════════
# RUN 2 — IsolationForest + GradientBoosting
# ════════════════════════════════════════════════
def run2_monitoring_models(X_lsa, contamination=0.1, n_estimators=100):
    print("\n🚀 Run 2 — IsolationForest + GradientBoosting")

    with mlflow.start_run(
        run_name=f"Run2_IForest_GB_{datetime.now().strftime('%Y%m%d_%H%M')}"
    ) as run:

        # ── Paramètres ────────────────────────
        mlflow.log_param("model",         "IsolationForest + GradientBoosting")
        mlflow.log_param("contamination", contamination)
        mlflow.log_param("n_estimators",  n_estimators)
        mlflow.log_param("learning_rate", 0.1)
        mlflow.log_param("max_depth",     3)
        mlflow.log_param("test_size",     0.25)
        mlflow.log_param("training_size", len(X_lsa))
        mlflow.log_param("model_version", "v1.0")

        # ── IsolationForest ───────────────────
        print("   [1/3] IsolationForest training...")
        iforest       = IsolationForest(contamination=contamination, random_state=42)
        iforest.fit(X_lsa)
        anomaly_ratio = float((iforest.predict(X_lsa) == -1).mean())

        # ── GradientBoosting ──────────────────
        print("   [2/3] GradientBoosting training...")
        y_binary = (iforest.predict(X_lsa) == 1).astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X_lsa, y_binary, test_size=0.25, random_state=42)

        gb = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        gb.fit(X_train, y_train)

        # ── Evaluation ────────────────────────
        print("   [3/3] Evaluation...")
        y_pred = gb.predict(X_test)
        f1     = float(f1_score(y_test, y_pred, zero_division=0))

        mlflow.log_metric("f1_score",      f1)
        mlflow.log_metric("anomaly_ratio", anomaly_ratio)
        mlflow.log_metric("train_size",    float(len(X_train)))
        mlflow.log_metric("test_size_n",   float(len(X_test)))

        # ── Saving ────────────────────────────
        joblib.dump(iforest, MODELS_DIR / "iforest.pkl")
        joblib.dump(gb,      MODELS_DIR / "transferability.pkl")

        # ── Artifacts ─────────────────────────
        mlflow.log_artifact(str(MODELS_DIR / "iforest.pkl"),         "models")
        mlflow.log_artifact(str(MODELS_DIR / "transferability.pkl"), "models")

        run_id = run.info.run_id
        print(f"   ✅ F1={f1:.4f} | AnomalyRatio={anomaly_ratio:.3f}")
        print(f"   ✅ Run ID : {run_id}")
        return run_id


# ════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ════════════════════════════════════════════════
if __name__ == "__main__":
    print("="*55)
    print("  SCOUT ML — AUTOMATED TRAINING PIPELINE")
    print("="*55)

    tfidf, svd, X_lsa, run1_id = run1_lsa_kmeans(TEXTS)
    run2_id = run2_monitoring_models(X_lsa)

    print("\n" + "="*55)
    print("  ✅ PIPELINE TERMINÉ")
    print("="*55)
    print(f"  Run 1 ID : {run1_id}")
    print(f"  Run 2 ID : {run2_id}")
    print(f"  Modèles  : {MODELS_DIR}")
    print(f"  MLflow   : {MLFLOW_URI}")
    print("="*55)

    # ── Comparaison des 2 runs ────────────────
    try:
        runs = mlflow.search_runs(
            experiment_names=["scout-training-pipeline"])
        cols = [
            'tags.mlflow.runName',
            'metrics.silhouette_score',
            'metrics.davies_bouldin',
            'metrics.f1_score',
            'metrics.anomaly_ratio',
            'metrics.variance_explained',
        ]
        available = [c for c in cols if c in runs.columns]
        print("\n── Comparaison des runs ──")
        print(runs[available].to_string(index=False))
    except Exception as e:
        print(f"⚠️ Comparaison non disponible : {e}")