"""Prétraitement UNIQUE, importé par les notebooks ET par l'application Streamlit.

IMPORTANT : la normalisation des pixels ([-1, 1]) est faite DANS LE MODÈLE (couche Rescaling de src/model.py).
Le modèle doit donc recevoir des images BRUTES (0-255). Ne pas appeler `preprocess` avant le modèle,
sinon l'image est normalisée deux fois et les prédictions sont fausses (sans erreur visible).
"""
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src.config import IMG_SIZE


def load_image(path_or_file) -> np.ndarray:
    """Ouvre une image (chemin ou fichier uploadé), force RGB, redimensionne en 224x224.

    Retourne un tableau float32 de forme (224, 224, 3), valeurs 0-255 (NON normalisées).
    Lève une exception si le fichier n'est pas une image valide (utile pour US12).
    """
    img = Image.open(path_or_file)
    img.load()
    img = img.convert("RGB")          # gère les PNG avec canal alpha
    img = img.resize(IMG_SIZE)
    return np.asarray(img, dtype="float32")


def preprocess(arr: np.ndarray) -> np.ndarray:
    """Normalisation MobileNetV2 vers [-1, 1].

    Utilisée uniquement pour VÉRIFIER (check_preprocessing.py) : c'est la même opération que la couche
    Rescaling du modèle. Ne pas l'appliquer avant le modèle.
    """
    return preprocess_input(arr.copy())


def prepare_for_model(path_or_file) -> np.ndarray:
    """Image prête pour le modèle : tableau (1, 224, 224, 3) en valeurs BRUTES 0-255.

    La normalisation est faite par la couche Rescaling à l'intérieur du modèle.
    """
    return np.expand_dims(load_image(path_or_file), axis=0)
