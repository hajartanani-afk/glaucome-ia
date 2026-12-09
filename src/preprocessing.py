"""Prétraitement UNIQUE, importé par les notebooks ET par l'application Streamlit."""
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src.config import IMG_SIZE


def load_image(path_or_file) -> np.ndarray:
    """Ouvre une image (chemin ou fichier uploadé), force RGB, redimensionne en 224x224.

    Retourne un tableau float32 de forme (224, 224, 3), valeurs 0-255 (non normalisées).
    Lève une exception si le fichier n'est pas une image valide (utile pour US12).
    """
    img = Image.open(path_or_file)
    img.load()
    img = img.convert("RGB")          # gère les PNG avec canal alpha
    img = img.resize(IMG_SIZE)
    return np.asarray(img, dtype="float32")


def preprocess(arr: np.ndarray) -> np.ndarray:
    """Normalisation attendue par MobileNetV2 : pixels dans [-1, 1]."""
    return preprocess_input(arr.copy())


def prepare_for_model(path_or_file) -> np.ndarray:
    """Chaîne complète pour UNE image : retourne un tableau (1, 224, 224, 3)."""
    return np.expand_dims(preprocess(load_image(path_or_file)), axis=0)
