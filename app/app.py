"""Application Streamlit (US9 à US12)."""
import base64
import io
import sys
from pathlib import Path

import streamlit as st
import tensorflow as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du projet

from ui import afficher_avertissement, afficher_erreur
from src.config import MODEL_PATH, THRESHOLD
from src.preprocessing import prepare_for_model
from src.validation import valider_image


@st.cache_resource  # le modèle n'est chargé qu'une seule fois
def charger_modele():
    return tf.keras.models.load_model(MODEL_PATH)


def afficher_image(image, nom):
    """Intègre l'image directement dans la page (évite le chargement séparé qui échoue)."""
    tampon = io.BytesIO()
    image.save(tampon, format="PNG")
    code = base64.b64encode(tampon.getvalue()).decode()
    st.markdown(f'<img src="data:image/png;base64,{code}" width="350">', unsafe_allow_html=True)
    st.caption(nom)


st.title("Glaucoma Detection System")
st.warning("Prototype pédagogique : ceci n'est pas un diagnostic médical.")

modele = charger_modele()  # chargé dès l'ouverture de l'application

# US9 : importer des images du fond d'œil
fichiers = st.file_uploader(
    "Importer des images du fond d'œil",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

for fichier in fichiers:
    # US12 : refuser un fichier invalide sans faire planter l'application
    ok, message = valider_image(fichier)
    if not ok:
        afficher_erreur(f"{fichier.name} : {message}")
        continue  # on passe au fichier suivant
    fichier.seek(0)  # revenir au début du fichier après la vérification

    image = Image.open(fichier).convert("RGB")
    afficher_image(image, fichier.name)

    # US10 : résultat et score de confiance
    x = prepare_for_model(fichier)  # pixels bruts : le modèle normalise lui-même
    p = float(modele.predict(x, verbose=0)[0][0])  # probabilité de glaucome (1 = glaucome)

    if p >= THRESHOLD:
        st.subheader("Signes compatibles avec le glaucome")
        score = p
    else:
        st.subheader("Pas de signes compatibles avec le glaucome")
        score = 1 - p
    st.metric("Score de confiance", f"{score:.1%}")

    # US11 : avertissement à côté de chaque résultat
    afficher_avertissement()