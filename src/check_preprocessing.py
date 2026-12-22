"""US3 : vérifie que le prétraitement s'exécute sans erreur sur TOUT le dataset.

Usage (depuis la racine du projet) :
    python -m src.check_preprocessing
"""
import time

import numpy as np

from src.config import CLASS_NAMES, IMG_SIZE, RAW_DIR
from src.preprocessing import load_image, preprocess

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main() -> None:
    errors = []
    total = 0
    vmin, vmax = np.inf, -np.inf
    start = time.time()

    for cls in CLASS_NAMES:
        files = sorted(p for p in (RAW_DIR / cls).glob("*") if p.suffix.lower() in EXTENSIONS)
        print(f"{cls} : {len(files)} images")
        for p in files:
            total += 1
            try:
                x = preprocess(load_image(p))
                assert x.shape == (*IMG_SIZE, 3), f"forme inattendue {x.shape}"
                assert not np.isnan(x).any(), "valeurs NaN"
                vmin, vmax = min(vmin, x.min()), max(vmax, x.max())
            except Exception as e:  # noqa: BLE001
                errors.append((p.name, str(e)))

    print(f"\n{total} images traitées en {time.time() - start:.1f} s")
    print(f"Plage des pixels après normalisation : [{vmin:.3f}, {vmax:.3f}]  (attendu : dans [-1, 1])")
    if errors:
        print(f"\n{len(errors)} ERREUR(S) :")
        for name, msg in errors:
            print(f"  - {name} : {msg}")
    else:
        print("\nOK : aucune erreur, le prétraitement fonctionne sur tout le dataset.")


if __name__ == "__main__":
    main()
