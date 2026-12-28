from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, chi2_contingency
from config import (
    PROCESSED_DATA_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    RANDOM_STATE,
    TARGET
)

# 1. CONFIGURATION DU PROJET
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 100


# Détection automatique du fichier nettoyé
csv_files = list(PROCESSED_DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("Aucun fichier CSV trouvé dans data/processed.")

if len(csv_files) > 1:
    raise ValueError(f"Plusieurs fichiers CSV trouvés : {csv_files}")

DATA_PATH = csv_files[0]
# Création des dossiers de résultats
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "location_rapide"

VARIABLES_NUMERIQUES = [
    "surface_m2",
    "nb_pieces",
    "distance_centre_km",
    "loyer_mensuel_kfcfa"
]

VARIABLES_QUALITATIVES = [
    "ville",
    "quartier",
    "type_bien",
    "etat_bien",
    "groupe_ou_forage",
    "acces_route_bitumee"
]

print("=" * 65)
print("EXPLORATION ET VISUALISATION DES DONNÉES IMMOBILIÈRES")
print("=" * 65)

# 2. CHARGEMENT DES DONNÉES

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset introuvable : {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset chargé avec succès.")
print("Dimensions :", df.shape)

# 3. EXPLORATION GÉNÉRALE

print("\n" + "=" * 65)
print("3. EXPLORATION GÉNÉRALE")
print("=" * 65)

print("\nAperçu des données :")
print(df.head())

print("\nVariables disponibles :")
print(df.columns.tolist())

print("\nInformations générales :")
df.info()

# 4. QUALITÉ DES DONNÉES

print("\n" + "=" * 65)
print("4. QUALITÉ DES DONNÉES")
print("=" * 65) 
# Valeurs manquantes

manquants = pd.DataFrame({
    "Nombre": df.isnull().sum(),
    "Pourcentage": (df.isnull().mean() * 100).round(2)
})

print("\nValeurs manquantes :")
print(manquants.to_string())

manquants.to_csv(
    TABLES_DIR / "valeurs_manquantes.csv",
    encoding="utf-8-sig"
)

# Doublons

print("\nNombre de doublons :")
print(df.duplicated().sum())


# 5. ANALYSE DES VARIABLES NUMÉRIQUES

print("\n" + "=" * 65)
print("5. ANALYSE DES VARIABLES NUMÉRIQUES")
print("=" * 65)

variables_descriptives = [
    "latitude",
    "longitude",
    "surface_m2",
    "nb_pieces",
    "distance_centre_km",
    "loyer_mensuel_kfcfa",
    "delai_location_jours"
]

statistiques = df[variables_descriptives].describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
).T.round(2)

print("\nStatistiques descriptives détaillées :")
print(statistiques.to_string())

statistiques.to_csv(
    TABLES_DIR / "statistiques_descriptives.csv",
    encoding="utf-8-sig"
)


# 6. ANALYSE DES VARIABLES QUALITATIVES

print("\n" + "=" * 65)
print("6. ANALYSE DES VARIABLES QUALITATIVES")
print("=" * 65)

for colonne in VARIABLES_QUALITATIVES:

    print("\n" + "-" * 50)
    print("VARIABLE :", colonne)
    print("-" * 50)

    print("\nEffectifs :")
    print(df[colonne].value_counts(dropna=False).head(20))

    print("\nPourcentages :")
    print(
        (df[colonne].value_counts(normalize=True, dropna=False) * 100)
        .round(2)
        .head(20)
    )

# 7. ANALYSE DE LA VARIABLE CIBLE
print("\n" + "=" * 65)
print("7. ANALYSE DE LA VARIABLE CIBLE")
print("=" * 65)

effectifs = df[TARGET].value_counts(dropna=False)

pourcentages = (
    df[TARGET].value_counts(normalize=True, dropna=False) * 100
)

print("\nEffectifs :")
print(effectifs)

print("\nPourcentages :")
print(pourcentages.round(2))

plt.figure(figsize=(9, 6))

sns.countplot(
    data=df,
    x=TARGET,
    order=effectifs.index
)

plt.title("Répartition des biens selon la rapidité de location")
plt.xlabel("Catégorie de location")
plt.ylabel("Nombre de biens")
plt.xticks(rotation=10)

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "01_repartition_location_rapide.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()
df_eda = df.copy()

# 8. ANALYSE DES VALEURS EXTRÊMES

print("\n" + "=" * 65)
print("8. ANALYSE DES VALEURS EXTRÊMES")
print("=" * 65)
# Boxplots

for colonne in VARIABLES_NUMERIQUES:

    plt.figure(figsize=(10, 5))

    sns.boxplot(
        data=df_eda,
        x=colonne,
        showfliers=False
    )

    plt.title(f"Distribution et valeurs extrêmes : {colonne}")
    plt.xlabel(colonne)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"02_boxplot_{colonne}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

# 9. ANALYSE UNIVARIÉE : DISTRIBUTIONS

print("\n" + "=" * 65)
print("9. ANALYSE UNIVARIÉE")
print("=" * 65)

# Distribution des surfaces
plt.figure(figsize=(10, 6))
sns.histplot(
    data=df_eda,
    x="surface_m2",
    bins=50,
    color="steelblue"
)

plt.title("Distribution des surfaces immobilières")
plt.xlabel("Surface (m²)")
plt.ylabel("Nombre de biens")

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "03_distribution_surfaces.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

# Distribution des loyers
plt.figure(figsize=(10, 6))
sns.histplot(
    data=df_eda,
    x="loyer_mensuel_kfcfa",
    bins=50,
    color="seagreen"
)

plt.title("Distribution des loyers mensuels")
plt.xlabel("Loyer mensuel (kFCFA)")
plt.ylabel("Nombre de biens")

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "04_distribution_loyers.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()
# Répartition du nombre de pièces
plt.figure(figsize=(9, 6))

sns.countplot(
    data=df_eda,
    x="nb_pieces",
    color="cornflowerblue"
)

plt.title("Répartition selon le nombre de pièces")
plt.xlabel("Nombre de pièces")
plt.ylabel("Nombre de biens")

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "05_repartition_nombre_pieces.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

# Répartition des types de biens
plt.figure(figsize=(10, 6))

sns.countplot(
    data=df_eda,
    y="type_bien",
    order=df_eda["type_bien"].value_counts().index
)

plt.title("Répartition selon le type de bien")
plt.xlabel("Nombre de biens")
plt.ylabel("Type de bien")

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "06_repartition_types_biens.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

# Répartition selon l'état des biens
plt.figure(figsize=(9, 6))

sns.countplot(
    data=df_eda,
    x="etat_bien",
    order=df_eda["etat_bien"].value_counts().index
)

plt.title("Répartition selon l'état des biens")
plt.xlabel("État du bien")
plt.ylabel("Nombre de biens")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "07_repartition_etat_biens.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

# 10. ANALYSE BIVARIÉE : VARIABLES NUMÉRIQUES
print("\n" + "=" * 65)
print("10. ANALYSE BIVARIÉE : VARIABLES NUMÉRIQUES")
print("=" * 65)

comparaison = df_eda.groupby(
    TARGET,
    observed=True
)[VARIABLES_NUMERIQUES].agg(
    ["mean", "median", "std"]
).round(2)

print("\nComparaison selon la rapidité de location :")
print(comparaison.to_string())

comparaison.to_csv(
    TABLES_DIR / "comparaison_numerique_location.csv",
    encoding="utf-8-sig"
)

# Boxplots selon la rapidité de location
for i, colonne in enumerate(VARIABLES_NUMERIQUES, start=8):

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df_eda,
        x=TARGET,
        y=colonne,
        showfliers=False
    )

    plt.title(f"{colonne} selon la rapidité de location")
    plt.xlabel("Catégorie de location")
    plt.ylabel(colonne)
    plt.xticks(rotation=10)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{i:02d}_{colonne}_selon_location.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

# 11. ANALYSE BIVARIÉE : VARIABLES QUALITATIVES

print("\n" + "=" * 65)
print("11. ANALYSE BIVARIÉE : VARIABLES QUALITATIVES")
print("=" * 65)

VARIABLES_QUALITATIVES_ANALYSE = [
    "type_bien",
    "etat_bien",
    "ville",
    "groupe_ou_forage",
    "acces_route_bitumee"
]

for colonne in VARIABLES_QUALITATIVES_ANALYSE:

    tableau = pd.crosstab(
        df_eda[colonne],
        df_eda[TARGET],
        normalize="index"
    ) * 100

    print("\n" + "=" * 55)
    print("RAPIDITÉ DE LOCATION SELON :", colonne)
    print("=" * 55)

    print(tableau.round(2).to_string())

    # Graphique des pourcentages

    tableau.plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.title(f"Rapidité de location selon {colonne}")
    plt.xlabel(colonne)
    plt.ylabel("Pourcentage (%)")
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="Rapidité de location")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"13_{colonne}_selon_location.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    tableau.to_csv(
        TABLES_DIR / f"taux_location_{colonne}.csv",
        encoding="utf-8-sig"
    )

# 12. TESTS STATISTIQUES : MANN-WHITNEY

print("\n" + "=" * 65)
print("12. TESTS DE MANN-WHITNEY")
print("=" * 65)

resultats_mannwhitney = []

for colonne in VARIABLES_NUMERIQUES:

    groupe_rapide = df_eda.loc[
        df_eda[TARGET] == "Loue en < 30 jours", colonne
    ].dropna()

    groupe_lent = df_eda.loc[
        df_eda[TARGET] == "Delai >= 30 jours", colonne
    ].dropna()

    if len(groupe_rapide) == 0 or len(groupe_lent) == 0:
        continue

    statistique, p_value = mannwhitneyu(
        groupe_rapide,
        groupe_lent,
        alternative="two-sided"
    )

    taille_effet = (
        2 * statistique /
        (len(groupe_rapide) * len(groupe_lent))
    ) - 1

    resultats_mannwhitney.append({
        "Variable": colonne,
        "Statistique_U": statistique,
        "P_value": p_value,
        "Taille_effet": taille_effet,
        "Effectif_rapide": len(groupe_rapide),
        "Effectif_lent": len(groupe_lent)
    })

tableau_mannwhitney = pd.DataFrame(resultats_mannwhitney)

print(tableau_mannwhitney.to_string(index=False))

tableau_mannwhitney.to_csv(
    TABLES_DIR / "tests_mannwhitney.csv",
    index=False,
    encoding="utf-8-sig"
)

# 13. TESTS STATISTIQUES : KHI-DEUX ET V DE CRAMER

print("\n" + "=" * 65)
print("13. TESTS DU KHI-DEUX ET V DE CRAMER")
print("=" * 65)

resultats_chi2 = []

for colonne in VARIABLES_QUALITATIVES_ANALYSE:

    tableau = pd.crosstab(
        df_eda[colonne],
        df_eda[TARGET]
    )

    if tableau.shape[0] < 2 or tableau.shape[1] < 2:
        continue

    chi2, p_value, ddl, effectifs_theoriques = chi2_contingency(
        tableau
    )

    n = tableau.to_numpy().sum()

    nb_lignes, nb_colonnes = tableau.shape

    v_cramer = np.sqrt(
        chi2 / (n * min(nb_lignes - 1, nb_colonnes - 1))
    )
    resultats_chi2.append({
        "Variable": colonne,
        "Chi2": chi2,
        "P_value": p_value,
        "Degrés_liberte": ddl,
        "V_Cramer": v_cramer,
        "Effectif_min_attendu": effectifs_theoriques.min()
    })

tableau_chi2 = pd.DataFrame(resultats_chi2)

print(tableau_chi2.round(6).to_string(index=False))

tableau_chi2.to_csv(
    TABLES_DIR / "tests_chi2_cramer.csv",
    index=False,
    encoding="utf-8-sig"
)

# 14. MATRICE DE CORRÉLATION

print("\n" + "=" * 65)
print("14. MATRICE DE CORRÉLATION")
print("=" * 65)

# Le délai de location est exclu de la matrice de corrélation,
# car il intervient dans la construction de la variable cible
# location_rapide.
variables_correlation = [
    "latitude",
    "longitude",
    "surface_m2",
    "nb_pieces",
    "distance_centre_km",
    "loyer_mensuel_kfcfa"
]

correlation = df_eda[variables_correlation].corr(
    method="pearson"
)

print(correlation.round(3))

correlation.to_csv(
    TABLES_DIR / "matrice_correlation.csv",
    encoding="utf-8-sig"
)

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Matrice de corrélation des variables numériques")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "18_matrice_correlation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# 15. SYNTHÈSE FINALE

print("\n" + "=" * 65)
print("15. SYNTHÈSE DE L'EXPLORATION")
print("=" * 65)

print("\nNombre total d'observations :", len(df_eda))

print("Nombre de variables :", df_eda.shape[1])

proportion_rapide = (
    df_eda[TARGET] == "Loue en < 30 jours"
).mean() * 100

proportion_lente = (
    df_eda[TARGET] == "Delai >= 30 jours"
).mean() * 100
print("Proportion des locations rapides :", round(proportion_rapide, 2), "%")
print("Proportion des locations de 30 jours ou plus :", round(proportion_lente, 2), "%")
print(
    "\nNombre de valeurs manquantes :",
    df_eda.isnull().sum().sum()
)

print(
    "\nNombre de doublons :",
    df_eda.duplicated().sum()
)

print("\nExploration des données terminée.")

print("\nFigures enregistrées dans :", FIGURES_DIR)
print("Tableaux enregistrés dans :", TABLES_DIR)

print("\n" + "=" * 65)
print("FIN DE L'ANALYSE EXPLORATOIRE")
print("=" * 65)