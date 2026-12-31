import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_STATE

# 1. Charger les données nettoyées 
df = pd.read_csv(PROCESSED_DATA_DIR / "immobilier_propre.csv")

# 2. Création de la variable cible (1 = loué en moins de 30 jours, 0 = sinon)
df["location_rapide"] = (df["delai_location_jours"] < 30).astype(int)

# 3. Calculer le loyer au m² et le prix relatif
df["loyer_m2"] = df["loyer_mensuel_kfcfa"] / df["surface_m2"]
df["prix_relatif"] = df["loyer_m2"] / df.groupby(["type_bien", "ville"])["loyer_m2"].transform("median")
df["nb_pieces"] = df["nb_pieces"].fillna(df["nb_pieces"].median())

# 4. Choisir les variables et transformer les textes en colonnes 0/1
variables_num = ["surface_m2", "nb_pieces", "distance_centre_km", "prix_relatif"]
variables_cat = ["ville", "type_bien", "etat_bien", "groupe_ou_forage", "acces_route_bitumee"]

X = pd.get_dummies(df[variables_num + variables_cat], columns=variables_cat, drop_first=True, dtype=float)
y = df["location_rapide"]

# 5. Séparer en 75% entraînement et 25% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)

# 6. Créer et entraîner le modèle XGBoost
modele_xgb = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.1,
    random_state=RANDOM_STATE
)
modele_xgb.fit(X_train, y_train)

# 7. Calculer les scores sur le jeu de test
probabilites = modele_xgb.predict_proba(X_test)[:, 1]
predictions = (probabilites >= 0.5).astype(int)

print("AUC XGBoost :", round(roc_auc_score(y_test, probabilites), 4))
print("Accuracy    :", round(accuracy_score(y_test, predictions), 4))
print("F1-score    :", round(f1_score(y_test, predictions), 4))

# 8. Sauvegarder le modèle et le graphique des variables importantes
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(modele_xgb, MODELS_DIR / "xgboost_model.joblib")

importance = pd.Series(modele_xgb.feature_importances_, index=X.columns).sort_values()
importance.tail(10).plot.barh(color="steelblue")
plt.title("Top 10 des variables importantes (XGBoost)")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "xgboost_importance.png")
plt.close()