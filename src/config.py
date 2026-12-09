"""Configuration unique du projet : chemins, taille d'image, seed, seuil."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Données
RAW_DIR = ROOT / "data" / "raw" / "acrima"      # contient normal/ et glaucome/
SPLITS_CSV = ROOT / "data" / "splits" / "splits.csv"

# Modèle
MODEL_PATH = ROOT / "models" / "glaucoma_mobilenetv2.keras"

# Prétraitement
IMG_SIZE = (224, 224)
SEED = 42

# Encodage des classes : fixé une fois pour toutes
CLASS_NAMES = ["normal", "glaucome"]   # normal = 0, glaucome = 1
LABEL_NORMAL = 0
LABEL_GLAUCOME = 1

# Découpage 70 / 15 / 15
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15

# Seuil de décision (peut être abaissé pour favoriser le rappel)
THRESHOLD = 0.5
