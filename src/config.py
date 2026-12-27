from pathlib import Path

# CONFIGURATION CENTRALE DU PROJET MLOPS


# Racine du projet
ROOT_DIR = Path(__file__).resolve().parents[1]

# DONNEES

DATA_DIR = ROOT_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


# NOTEBOOKS

NOTEBOOKS_DIR = ROOT_DIR / "notebooks"


# MODELES

MODELS_DIR = ROOT_DIR / "models"

# RAPPORTS ET VISUALISATIONS

REPORTS_DIR = ROOT_DIR / "reports"

FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# APPLICATION

APP_DIR = ROOT_DIR / "app"

# TESTS

TESTS_DIR = ROOT_DIR / "tests"

# PARAMETRES GENERAUX

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = None  # À définir selon le jeu de données