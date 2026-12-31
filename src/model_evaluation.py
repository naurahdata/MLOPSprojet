import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_STATE

# 1. Charger les données nettoyées et refaire le découpage 75% / 25%
df = pd.read_csv(PROCESSED_DATA_DIR / "immobilier_propre.csv")
df["location_rapide"] = (df["delai_location_jours"] < 30).astype(int)
df["loyer_m2"] = df["loyer_mensuel_kfcfa"] / df["surface_m2"]
df["prix_relatif"] = df["loyer_m2"] / df.groupby(["type_bien", "ville"])["loyer_m2"].transform("median")
df["nb_pieces"] = df["nb_pieces"].fillna(df["nb_pieces"].median())

num = ["surface_m2", "nb_pieces", "distance_centre_km", "prix_relatif"]
cat = ["ville", "type_bien", "etat_bien", "groupe_ou_forage", "acces_route_bitumee"]

X = pd.get_dummies(df[num + cat], columns=cat, drop_first=True, dtype=float)
y = df["location_rapide"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)

# 2. Charger XGBoost et entraîner la Régression Logistique
xgb = joblib.load(MODELS_DIR / "xgboost_model.joblib")
logit = LogisticRegression(max_iter=1000).fit(X_train, y_train)

proba_xgb = xgb.predict_proba(X_test)[:, 1]
proba_logit = logit.predict_proba(X_test)[:, 1]

# 3. Comparer les deux modèles (au seuil standard 0.50)
print("AUC Logit   :", round(roc_auc_score(y_test, proba_logit), 4))
print("AUC XGBoost :", round(roc_auc_score(y_test, proba_xgb), 4))
print("F1 Logit    :", round(f1_score(y_test, proba_logit >= 0.50), 4))
print("F1 XGBoost  :", round(f1_score(y_test, proba_xgb >= 0.50), 4))

# 4. Tester le choix du seuil sur XGBoost (0.35 vs 0.50 vs 0.65)
for seuil in [0.35, 0.50, 0.65]:
    pred = (proba_xgb >= seuil).astype(int)
    print(f"\nSeuil {seuil} -> F1: {f1_score(y_test, pred):.3f} | Recall: {recall_score(y_test, pred):.3f} | Precision: {precision_score(y_test, pred):.3f}")

# 5. Sauvegarder les 2 graphiques (Courbe ROC + Matrice de confusion)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

fpr_l, tpr_l, _ = roc_curve(y_test, proba_logit)
fpr_x, tpr_x, _ = roc_curve(y_test, proba_xgb)
plt.plot(fpr_l, tpr_l, label="Logit")
plt.plot(fpr_x, tpr_x, label="XGBoost")
plt.plot([0, 1], [0, 1], "k--")
plt.title("Comparaison des courbes ROC")
plt.legend()
plt.savefig(FIGURES_DIR / "courbes_roc.png")
plt.close()

ConfusionMatrixDisplay.from_predictions(y_test, proba_xgb >= 0.50)
plt.title("Matrice de confusion XGBoost")
plt.savefig(FIGURES_DIR / "matrice_xgb.png")
plt.close()