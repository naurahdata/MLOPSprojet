import json
import os
import unicodedata
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

def nettoyer_texte(serie):
    def clean_val(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip().lower()
        s = "".join(
            c for c in unicodedata.normalize("NFD", s)
            if unicodedata.category(c) != "Mn"
        )
        return s.replace("-", "_").replace(" ", "_")
    return serie.apply(clean_val)

# 1. Chargement des données SPSS
df = pd.read_spss("immobilier_location_rapide_projet2 (2).sav")
df = df.dropna(subset=["location_rapide"]).copy()

# 2. Nettoyage des coquilles textuelles 
df["ville"] = nettoyer_texte(df["ville"]).replace({
    "bzv": "brazzaville",
    "brazza_ville": "brazzaville",
    "pnr": "pointe_noire",
    "wesso": "ouesso",
})
df["type_bien"] = nettoyer_texte(df["type_bien"]).replace({
    "stud": "studio",
    "appart": "appartement",
    "maison": "maison_individuelle",
})
df["etat_bien"] = nettoyer_texte(df["etat_bien"])
df["quartier"] = nettoyer_texte(df["quartier"])
df["groupe_ou_forage"] = nettoyer_texte(df["groupe_ou_forage"])
df["acces_route_bitumee"] = nettoyer_texte(df["acces_route_bitumee"])

# 3. Traitement des valeurs aberrantes (< 3 %) 
df.loc[(df["surface_m2"] < 9) | (df["surface_m2"] > 1000), "surface_m2"] = np.nan
df.loc[(df["distance_centre_km"] < 0) | (df["distance_centre_km"] > 50), "distance_centre_km"] = np.nan
df.loc[(df["loyer_mensuel_kfcfa"] < 15) | (df["loyer_mensuel_kfcfa"] > 3000), "loyer_mensuel_kfcfa"] = np.nan

# 4. Ingénierie de variables : loyer au m² 
df["loyer_m2"] = df["loyer_mensuel_kfcfa"] / df["surface_m2"]

# Cible binaire (1 = < 30 jours, 0 = >= 30 jours)
if df["location_rapide"].dtype.name in ["category", "object", "string"]:
    y = df["location_rapide"].astype(str).apply(
        lambda v: 1 if ("< 30" in v or v.strip() in ["1", "1.0"]) else 0
    )
else:
    y = (df["location_rapide"].astype(float) == 1).astype(int)

# Exclusion de id_bien et delai_location_jours (fuite de données)
X = df.drop(columns=["id_bien", "delai_location_jours", "location_rapide"])

# 5. Découpage stratifié 75 % / 25 % (Section 3.4)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 6. Pipeline Prétraitement + XGBoost
num_cols = [
    "latitude", "longitude", "surface_m2",
    "nb_pieces", "distance_centre_km", "loyer_mensuel_kfcfa", "loyer_m2"
]
cat_cols = [
    "ville", "quartier", "type_bien",
    "etat_bien", "groupe_ou_forage", "acces_route_bitumee"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ]
)

xgb_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    ))
])

param_dist = {
    "classifier__n_estimators": list((100, 200, 300)),
    "classifier__max_depth": list((3, 5, 7)),
    "classifier__learning_rate": list((0.01, 0.05, 0.1, 0.2)),
    "classifier__subsample": list((0.8, 1.0)),
    "classifier__colsample_bytree": list((0.8, 1.0))
}

search = RandomizedSearchCV(
    xgb_pipeline,
    param_distributions=param_dist,
    n_iter=10,
    cv=3,
    scoring="roc_auc",
    random_state=42,
    verbose=1,
    n_jobs=-1
)

print("Entraînement XGBoost conforme au cahier des charges...")
search.fit(X_train, y_train)
best_model = search.best_estimator_

# 7. Évaluation complète
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

metrics = {
    "model_name": "XGBoost Classifier",
    "split": "75% Train / 25% Test (stratified, random_state=42)",
    "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "f1_score": round(float(f1_score(y_test, y_pred)), 4),
    "recall": round(float(recall_score(y_test, y_pred)), 4),
    "precision": round(float(precision_score(y_test, y_pred)), 4),
    "best_params": search.best_params_,
    "features_used": num_cols + cat_cols
}

print("\n--- MÉTRIQUES OFFICIELLES XGBOOST (Split 75/25) ---")
for k, v in metrics.items():
    if k not in ["best_params", "features_used"]:
        print(f"{k.upper()} : {v}")
print("\nRapport détaillé :\n", classification_report(y_test, y_pred))

# 8. Sauvegarde des artefacts (.joblib, .json, .csv et graphiques .png)
os.makedirs("artifacts", exist_ok=True)
joblib.dump(best_model, "artifacts/xgboost_pipeline.joblib")

with open("artifacts/xgboost_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4, ensure_ascii=False)

pd.DataFrame({
    "id_bien": df.loc[X_test.index, "id_bien"],
    "y_true": y_test,
    "y_pred": y_pred,
    "y_proba": y_proba
}).to_csv("artifacts/xgboost_predictions.csv", index=False)

# Courbe ROC
fig, ax = plt.subplots(figsize=(7, 5))
RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=ax)
ax.grid(True, linestyle="--", alpha=0.6)
ax.set_title("Courbe ROC - Modèle XGBoost (Split 75/25)")
plt.tight_layout()
plt.savefig("artifacts/xgboost_roc_curve.png", dpi=150)
plt.close()

# Matrice de confusion
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, cmap="Blues", ax=ax)
ax.set_title("Matrice de Confusion - Modèle XGBoost")
plt.tight_layout()
plt.savefig("artifacts/xgboost_confusion_matrix.png", dpi=150)
plt.close()

# Top 15 variables importantes avec échelle (%)
feat_names = best_model.named_steps["preprocessor"].get_feature_names_out()
importances = best_model.named_steps["classifier"].feature_importances_
feat_imp = (pd.Series(importances, index=feat_names) * 100).sort_values(ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(10, 6.5))
bars = ax.barh(feat_imp.index, feat_imp.values, color="#1f77b4", edgecolor="black", height=0.7)
ax.xaxis.grid(True, linestyle="--", alpha=0.7)
ax.set_axisbelow(True)
ax.set_xlim(0, feat_imp.max() * 1.18)
for bar in bars:
    val = bar.get_width()
    ax.text(val + 0.15, bar.get_y() + bar.get_height() / 2, f"{val:.2f} %", va="center", fontsize=9)
ax.set_title("Top 15 des variables les plus importantes (XGBoost)")
ax.set_xlabel("Importance relative (%)")
plt.tight_layout()
plt.savefig("artifacts/xgboost_feature_importance.png", dpi=150)
plt.close()