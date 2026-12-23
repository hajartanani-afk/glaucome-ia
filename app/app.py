"""Application Streamlit (US9 à US12)."""
import streamlit as st
from PIL import Image

st.title("Glaucoma Detection System")
st.warning("Prototype pédagogique : ceci n'est pas un diagnostic médical.")

# US9 : importer des images du fond d'œil
fichiers = st.file_uploader(
    "Importer des images du fond d'œil",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

for fichier in fichiers:
    image = Image.open(fichier).convert("RGB")
    st.image(image, caption=fichier.name, width=350)
