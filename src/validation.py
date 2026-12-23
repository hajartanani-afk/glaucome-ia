"""US12 : valider un fichier importé AVANT de l'envoyer au modèle.

Ne dépend ni de TensorFlow ni de Streamlit (testable seul).
Accepte un chemin, un fichier ouvert ou un `UploadedFile` de Streamlit.
"""
import io
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_SIZE_MB = 10
MIN_SIDE_PX = 64


def _read_bytes(fichier) -> bytes:
    """Lit le contenu sans déplacer durablement le curseur du fichier."""
    if isinstance(fichier, (str, Path)):
        return Path(fichier).read_bytes()
    if hasattr(fichier, "getvalue"):          # UploadedFile de Streamlit
        return fichier.getvalue()
    position = fichier.tell()
    fichier.seek(0)
    data = fichier.read()
    fichier.seek(position)
    return data


def valider_image(fichier) -> tuple[bool, str]:
    """Retourne (True, "") si le fichier est exploitable, sinon (False, message clair en français)."""
    nom = getattr(fichier, "name", str(fichier))
    extension = Path(nom).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        return False, (f"Format non pris en charge ({extension or 'sans extension'}). "
                       "Importez une image JPG ou PNG de fond d'œil.")

    try:
        data = _read_bytes(fichier)
    except Exception:  # noqa: BLE001
        return False, "Impossible de lire le fichier. Essayez de le réimporter."

    if len(data) == 0:
        return False, "Le fichier est vide. Importez une image JPG ou PNG valide."
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        return False, f"Le fichier est trop volumineux (maximum {MAX_SIZE_MB} Mo)."

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()                      # détecte un fichier corrompu
        with Image.open(io.BytesIO(data)) as img:
            img.load()                        # détecte une image tronquée
            largeur, hauteur = img.size
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return False, ("Ce fichier n'est pas une image valide ou il est corrompu. "
                       "Importez une image JPG ou PNG de fond d'œil.")

    if min(largeur, hauteur) < MIN_SIDE_PX:
        return False, (f"L'image est trop petite ({largeur}×{hauteur} px). "
                       f"Minimum : {MIN_SIDE_PX} px de côté.")

    return True, ""
