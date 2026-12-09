"""US1 : ranger ACRIMA en deux dossiers normal/ et glaucome/.

Usage :
    python -m src.organize_acrima CHEMIN_VERS_ACRIMA_DEZIPPE

Dans ACRIMA, la classe se déduit du nom du fichier. Par défaut, on considère qu'un
fichier est "glaucome" si son nom contient le jeton "_g_" (ex. Im001_g_ACRIMA.jpg).
VÉRIFIEZ cette règle sur vos fichiers, puis changez --glaucoma-token si besoin.
Le script affiche les effectifs et avertit s'ils diffèrent de 309 normales / 396 glaucome.
"""
import argparse
import shutil
from pathlib import Path

from src.config import RAW_DIR

EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED = {"normal": 309, "glaucome": 396}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Dossier ACRIMA dézippé")
    parser.add_argument("--glaucoma-token", default="_g_",
                        help="Texte présent dans le nom des images glaucome")
    args = parser.parse_args()

    files = [p for p in args.source.rglob("*") if p.suffix.lower() in EXTENSIONS]
    print(f"{len(files)} images trouvées dans {args.source}")

    for cls in EXPECTED:
        (RAW_DIR / cls).mkdir(parents=True, exist_ok=True)

    counts = {"normal": 0, "glaucome": 0}
    for p in files:
        cls = "glaucome" if args.glaucoma_token in p.name else "normal"
        shutil.copy2(p, RAW_DIR / cls / p.name)
        counts[cls] += 1

    print(f"Résultat : {counts}  (attendu : {EXPECTED})")
    if counts != EXPECTED:
        print("ATTENTION : effectifs différents de l'attendu, vérifiez la règle de nommage.")


if __name__ == "__main__":
    main()
