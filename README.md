# MLOPSprojet

**Projet collaboratif de Machine Learning et MLOps appliqué aux données immobilières.**

## 1. Présentation

Ce projet consiste à développer une solution prédictive à partir de données immobilières, en intégrant les différentes étapes du cycle de vie d'un modèle de Machine Learning : préparation des données, exploration, modélisation, évaluation et déploiement.

## 2. Objectifs

- Explorer et préparer les données.
- Réaliser des analyses statistiques.
- Développer plusieurs modèles prédictifs.
- Comparer et évaluer leurs performances.
- Déployer une application interactive.
- Appliquer les bonnes pratiques MLOps.

## 3. Technologies

Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Streamlit, Jupyter, Git, GitHub et uv.

## 4. Architecture

```text
MLOPSprojet/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── acp_acm_mapping.py
│   ├── data_cleaning.py
│   ├── eda_visualization.py
│   ├── logistic_regression.py
│   ├── model_evaluation.py
│   └── xgboost_model.py
│
├── models/
│   └── .gitkeep
│
├── reports/
│   ├── figures/
│   ├── tables/
│   └── synthese_eda.txt
│
├── app/
│   └── app.py
│
├── tests/
│   └── .gitkeep
│
├── .gitignore
├── README.md
├── pyproject.toml
└── uv.lock
```

## 5. Répartition des responsabilités

| Participant | Branche | Responsabilité |
|---|---|---|
| Wilfrid | `feature/data-cleaning` | Nettoyage des données |
| Naura | `feature/eda-visualization` | Exploration et visualisation |
| KVS | `feature/acp-acm-mapping` | ACP, ACM et cartographie |
| Jeune visionnaire | `feature/logistic-regression` | Régression logistique |
| Mathieu | `feature/xgboost` | Modélisation XGBoost |
| Sath | `feature/model-evaluation` | Évaluation des modèles |
| Roldo | `feature/streamlit-mlops` | Application et intégration MLOps |

## 6. Installation

Cloner le dépôt :

```bash
git clone https://github.com/naurahdata/MLOPSprojet.git
cd MLOPSprojet
```

Installer les dépendances :

```bash
uv sync
```

## 7. Collaboration Git

Chaque participant travaille sur sa branche dédiée.

```bash
git checkout nom-de-branche
git pull origin main
```

Enregistrer et publier ses modifications :

```bash
git add .
git commit -m "Description des modifications"
git push origin nom-de-branche
```

L'intégration dans `main` se fait via Pull Request après revue.

---

**MLOPSprojet — From Data to Deployment.**