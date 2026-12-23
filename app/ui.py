"""Éléments d'interface (US11 et US12), appelés depuis app/app.py.

Usage dans app/app.py :
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # racine du projet (pour `src`)

    from ui import afficher_avertissement, afficher_erreur
    from src.validation import valider_image
"""
import streamlit as st

AVERTISSEMENT = (
    "**Ceci n'est pas un diagnostic médical.** Ce prototype pédagogique indique seulement si l'image "
    "présente des signes *compatibles ou non* avec le glaucome. Il n'est ni certifié ni validé "
    "cliniquement et ne remplace pas l'avis d'un ophtalmologue. En cas de doute ou de symptôme, "
    "consultez un professionnel de santé."
)


def afficher_avertissement() -> None:
    """US11 : à appeler à côté de CHAQUE résultat affiché."""
    st.warning(AVERTISSEMENT, icon="⚠️")


def afficher_erreur(message: str) -> None:
    """US12 : message d'erreur clair, sans plantage."""
    st.error(message, icon="🚫")
