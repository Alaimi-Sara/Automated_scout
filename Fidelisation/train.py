import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

mlflow.set_tracking_uri("http://mlflow:5000")
mlflow.set_experiment("scout-churn-pipeline")

df_raw = pd.read_csv('data/model1_scores_real.csv')
df = df_raw.copy()
df['scout_level_num'] = df['scout_level_num'].fillna(df['scout_level_num'].median())
df['role_id']         = df['role_id'].fillna(df['role_id'].mode()[0])
df['name']            = df['name'].fillna('Inconnu')
df['churn']           = (df['score_label'] == 'Critique').astype(int)

FEATURES = ['presence_score','participation_score','discipline_score',
            'categories_visited','nb_accidents','scout_level_num','n_saisons']

X = df[FEATURES]
y = df['churn']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)

with mlflow.start_run(run_name="churn-logistic-regression"):
    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("C", 1)
    mlflow.log_param("penalty", "l2")
    mlflow.log_param("test_size", 0.3)
    mlflow.log_param("smote", True)

    pipe_lr = ImbPipeline([
        ('smote',  SMOTE(random_state=42)),
        ('scaler', StandardScaler()),
        ('model',  LogisticRegression(C=1, penalty='l2', max_iter=1000, random_state=42))
    ])
    pipe_lr.fit(X_train, y_train)

    y_pred = pipe_lr.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, zero_division=0)

    mlflow.log_metric("accuracy", round(acc, 4))
    mlflow.log_metric("f1_score", round(f1, 4))
    mlflow.log_metric("train_size", len(X_train))
    mlflow.log_metric("test_size", len(X_test))
    mlflow.sklearn.log_model(pipe_lr, "churn_model")

    version = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    joblib.dump(pipe_lr, 'models/churn_model.pkl')
    joblib.dump(pipe_lr, f'models/churn_model_v{version}.pkl')
    mlflow.log_artifact("models/churn_model.pkl", artifact_path="pkl_models")

    print(f"✅ churn_model.pkl sauvegardé | accuracy={acc:.3f} | f1={f1:.3f}")
    print(f"✅ Version archivée : churn_model_v{version}.pkl")

CLUST_FEATURES = ['presence_score','participation_score',
                  'discipline_score','categories_visited','nb_accidents']
member_agg = df.groupby('membre_id')[CLUST_FEATURES + ['n_saisons']].mean().reset_index()

scaler_seg = StandardScaler()
X_clust = scaler_seg.fit_transform(member_agg[CLUST_FEATURES])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_clust)

joblib.dump({'kmeans': kmeans, 'scaler': scaler_seg,
             'features': CLUST_FEATURES}, 'models/segmentation_model.pkl')
print("✅ segmentation_model.pkl sauvegardé")