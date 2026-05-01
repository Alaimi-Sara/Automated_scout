"""
pipeline.py
===========
Pipeline MLOps complet — Scout AI
Preprocessing → Training → Evaluation → Saving
Lance : python pipeline.py
"""

import pandas as pd
import numpy as np
import joblib
import os
import mlflow

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, silhouette_score
from datetime import datetime

# ══════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════

DATASET_PATH = "zones_enrichies.csv"
MODELS_DIR   = "/app/models"
MLFLOW_URI   = "http://mlflow:5000"

os.makedirs(MODELS_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════
# ÉTAPE 1 — PREPROCESSING
# ══════════════════════════════════════════════════════════

def preprocess(path: str):
    print("\n[1/4] Preprocessing...")

    df = pd.read_csv(path)

    # Features engineering
    risque_map = {'Faible':1,'Moyen':2,'Élevé':3,'Très élevé':4}
    nettoyable = {'Déchets':1.0,'Plastique':1.0,'Sol':0.8,
                  'Eaux usées':0.5,'Air':0.2,'Industrielle':0.3}

    df['risque_num']       = df['Niveau_Risque'].map(risque_map)
    df['nettoyable_score'] = df['Type_Pollution'].map(nettoyable).fillna(0.5)
    df['priorite_scout']   = (
        df['Pollution_Score']       * 0.45 +
        df['risque_num'] * 10       * 0.30 +
        df['nettoyable_score'] * 20 * 0.25
    ).round(2)

    # Fusion classe Faible → Moyen
    df['Niveau_Risque_2'] = df['Niveau_Risque'].replace({'Faible':'Moyen'})

    features_cluster = ['Pollution_Score','risque_num',
                        'nettoyable_score','Rayon_Impact_km']
    features_clf     = ['Pollution_Score','Valeur_Mesuree',
                        'Rayon_Impact_km','risque_num',
                        'nettoyable_score','jours_depuis_mesure']

    # Normalisation
    scaler_cluster = StandardScaler()
    scaler_clf     = StandardScaler()

    X_cluster = scaler_cluster.fit_transform(
        df[features_cluster].fillna(0))
    X_clf     = scaler_clf.fit_transform(
        df[features_clf].fillna(0))

    le  = LabelEncoder()
    y   = le.fit_transform(df['Niveau_Risque_2'])

    # Sauvegarde scalers et encoder
    joblib.dump(scaler_cluster, f"{MODELS_DIR}/scaler_cluster.pkl")
    joblib.dump(scaler_clf,     f"{MODELS_DIR}/scaler_clf.pkl")
    joblib.dump(le,             f"{MODELS_DIR}/label_encoder.pkl")
    joblib.dump(features_cluster, f"{MODELS_DIR}/features_cluster.pkl")
    joblib.dump(features_clf,     f"{MODELS_DIR}/features_clf.pkl")

    print(f"  ✓ {len(df)} zones chargées")
    print(f"  ✓ Features cluster : {features_cluster}")
    print(f"  ✓ Features clf     : {features_clf}")
    print(f"  ✓ Classes          : {list(le.classes_)}")

    return df, X_cluster, X_clf, y, le, features_cluster, features_clf


# ══════════════════════════════════════════════════════════
# ÉTAPE 2 — TRAINING
# ══════════════════════════════════════════════════════════

def train_kmeans(X_cluster, df):
    print("\n[2/4] Training K-Means...")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("Scout_AI_Pipeline")

    with mlflow.start_run(run_name=f"KMeans_{datetime.now().strftime('%Y%m%d_%H%M')}"):

        km = KMeans(n_clusters=3, random_state=42, n_init=10)
        labels = km.fit_predict(X_cluster)

        silhouette = round(silhouette_score(X_cluster, labels), 4)
        inertie    = round(km.inertia_, 2)

        mlflow.log_param("n_clusters",   3)
        mlflow.log_param("random_state", 42)
        mlflow.log_metric("silhouette_score", silhouette)
        mlflow.log_metric("inertie",          inertie)

        joblib.dump(km, f"{MODELS_DIR}/kmeans.pkl")
        mlflow.log_artifact(f"{MODELS_DIR}/kmeans.pkl", "models")
        print(f"  ✓ Silhouette : {silhouette}")
        print(f"  ✓ Inertie    : {inertie}")

    return km, labels


def train_random_forest(X_clf, y, le):
    print("\n[2/4] Training Random Forest...")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("Scout_AI_Pipeline")

    X_train, X_test, y_train, y_test = train_test_split(
        X_clf, y, test_size=0.25, random_state=42)

    with mlflow.start_run(run_name=f"RF_{datetime.now().strftime('%Y%m%d_%H%M')}"):

        rf = RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight='balanced')
        rf.fit(X_train, y_train)

        y_pred    = rf.predict(X_test)
        accuracy  = round(accuracy_score(y_test, y_pred) * 100, 2)
        cv_scores = cross_val_score(rf, X_clf, y, cv=3)
        cv_mean   = round(cv_scores.mean() * 100, 2)
        cv_std    = round(cv_scores.std()  * 100, 2)

        mlflow.log_param("n_estimators",  100)
        mlflow.log_param("class_weight",  "balanced")
        mlflow.log_metric("accuracy",     accuracy)
        mlflow.log_metric("cv_mean",      cv_mean)
        mlflow.log_metric("cv_std",       cv_std)
        joblib.dump(rf, f"{MODELS_DIR}/random_forest.pkl")
        mlflow.log_artifact(f"{MODELS_DIR}/random_forest.pkl", "models")

        print(f"  ✓ Accuracy : {accuracy}%")
        print(f"  ✓ CV Mean  : {cv_mean}% (±{cv_std}%)")

    return rf, accuracy


def train_svm(X_clf, y):
    print("\n[2/4] Training SVM...")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("Scout_AI_Pipeline")

    X_train, X_test, y_train, y_test = train_test_split(
        X_clf, y, test_size=0.25, random_state=42)

    with mlflow.start_run(run_name=f"SVM_{datetime.now().strftime('%Y%m%d_%H%M')}"):

        svm = SVC(kernel='rbf', C=10, gamma='scale',
                  class_weight='balanced', random_state=42)
        svm.fit(X_train, y_train)

        y_pred   = svm.predict(X_test)
        accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)
        cv_scores = cross_val_score(svm, X_clf, y, cv=3)
        cv_mean  = round(cv_scores.mean() * 100, 2)
        cv_std   = round(cv_scores.std()  * 100, 2)

        mlflow.log_param("kernel",       "rbf")
        mlflow.log_param("C",            10)
        mlflow.log_param("gamma",        "scale")
        mlflow.log_metric("accuracy",    accuracy)
        mlflow.log_metric("cv_mean",     cv_mean)
        mlflow.log_metric("cv_std",      cv_std)
        joblib.dump(svm, f"{MODELS_DIR}/svm.pkl")
        mlflow.log_artifact(f"{MODELS_DIR}/svm.pkl", "models")  

        print(f"  ✓ Accuracy : {accuracy}%")
        print(f"  ✓ CV Mean  : {cv_mean}% (±{cv_std}%)")

    return svm, accuracy


# ══════════════════════════════════════════════════════════
# ÉTAPE 3 — EVALUATION
# ══════════════════════════════════════════════════════════

def evaluate(rf_accuracy, svm_accuracy, silhouette):
    print("\n[3/4] Evaluation...")

    best_model = "RandomForest" if rf_accuracy >= svm_accuracy \
                 else "SVM"

    print(f"  Random Forest : {rf_accuracy}%")
    print(f"  SVM           : {svm_accuracy}%")
    print(f"  K-Means       : silhouette={silhouette}")
    print(f"  ✓ Meilleur modèle classification : {best_model}")

    return best_model


# ══════════════════════════════════════════════════════════
# ÉTAPE 4 — SAVING
# ══════════════════════════════════════════════════════════

def save_metadata(best_model, rf_accuracy, svm_accuracy, silhouette):
    print("\n[4/4] Saving metadata...")

    import json
    metadata = {
        "trained_at":     datetime.now().isoformat(),
        "dataset":        DATASET_PATH,
        "best_model":     best_model,
        "models": {
            "random_forest": {"accuracy": rf_accuracy},
            "svm":           {"accuracy": svm_accuracy},
            "kmeans":        {"silhouette": silhouette}
        }
    }

    with open(f"{MODELS_DIR}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"  ✓ Metadata sauvegardée → models/metadata.json")
    print(f"  ✓ Modèles sauvegardés → models/")


# ══════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════

def run_pipeline():
    print("=" * 55)
    print(" SCOUT AI — PIPELINE MLOPS COMPLET")
    print(f" {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 55)

    # 1. Preprocessing
    df, X_cluster, X_clf, y, le, feat_c, feat_clf = preprocess(DATASET_PATH)

    # 2. Training
    km,  silhouette_val = train_kmeans(X_cluster, df)[0], \
                          round(silhouette_score(X_cluster,
                          KMeans(n_clusters=3,random_state=42,
                          n_init=10).fit_predict(X_cluster)), 4)
    rf,  rf_acc         = train_random_forest(X_clf, y, le)
    svm, svm_acc        = train_svm(X_clf, y)

    # 3. Evaluation
    best = evaluate(rf_acc, svm_acc, silhouette_val)

    # 4. Saving
    save_metadata(best, rf_acc, svm_acc, silhouette_val)

    print("\n" + "=" * 55)
    print(" PIPELINE TERMINÉ AVEC SUCCÈS")
    print(f" Modèles sauvegardés dans → {MODELS_DIR}/")
    print(f" MLflow UI → mlflow ui --backend-store-uri ./mlruns --port 5001")
    print("=" * 55)


if __name__ == "__main__":
    run_pipeline()