"""
US4 – Découpage du dataset ACRIMA en entraînement / validation / test (70 / 15 / 15)

Projet : Glaucoma Detection System (équipe Stellar Sisters)
Story Jira : SCRUM-13 (Epic E1 – Données)
Critère d'acceptation : trois ensembles sans image en double,
                        avec les mêmes proportions de classes.

Ce que fait le script :
  1. lit les images d'ACRIMA (par défaut data/raw/acrima/, rangé par la US1,
     sous-dossiers compris) et déduit l'étiquette du nom du fichier
     ("_g_" = glaucome, sinon normal) ;
  2. vérifie que chaque image s'ouvre correctement et qu'elle est rangée
     dans le bon sous-dossier (normal/ ou glaucome/) ;
  3. détecte les doublons exacts (même contenu) et les quasi-doublons
     (même image légèrement modifiée) et les garde dans le même ensemble,
     pour éviter qu'une image vue à l'entraînement réapparaisse au test ;
  4. découpe de façon stratifiée (mêmes proportions de glaucome dans chaque
     ensemble) avec la graine de src/config.py, donc le résultat est reproductible ;
  5. vérifie automatiquement le critère d'acceptation ;
  6. écrit data/splits/splits.csv, reports/rapport_split.txt et (option --copy)
     les dossiers data_split/{train,val,test}/{normal,glaucome}/ pour Keras.

Les chemins, la graine, les proportions et les noms de classes viennent de
src/config.py, pour rester cohérent avec le reste du projet.

Utilisation (depuis la racine du dépôt) :
  python -m src.split_dataset --copy

Dépendances : numpy, pillow, scikit-learn
"""

import argparse
import csv
import hashlib
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # permet aussi : python src/split_dataset.py
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES, LABEL_GLAUCOME, LABEL_NORMAL, RAW_DIR, SEED, SPLITS_CSV,
    TEST_RATIO, TRAIN_RATIO, VAL_RATIO,
)

NORMAL = CLASS_NAMES[LABEL_NORMAL]       # "normal"
GLAUCOME = CLASS_NAMES[LABEL_GLAUCOME]   # "glaucome"
SPLIT_DIR = ROOT / "data_split"
REPORT_PATH = ROOT / "reports" / "rapport_split.txt"

NAME_PATTERN = re.compile(r"^Im(\d{3})(_g)?_ACRIMA\.(jpg|jpeg|png)$", re.IGNORECASE)
NEAR_DUPLICATE_THRESHOLD = 8  # bits différents sur 256 (dHash 16x16)


def parse_args():
    p = argparse.ArgumentParser(description="Découpage stratifié 70/15/15 du dataset ACRIMA")
    p.add_argument("--images", default=RAW_DIR, type=Path,
                   help=f"Dossier des images ACRIMA, sous-dossiers compris (défaut : {RAW_DIR})")
    p.add_argument("--out", default=SPLIT_DIR, type=Path,
                   help=f"Dossier des copies train/val/test (défaut : {SPLIT_DIR})")
    p.add_argument("--csv", default=SPLITS_CSV, type=Path,
                   help=f"Fichier de référence du découpage (défaut : {SPLITS_CSV})")
    p.add_argument("--report", default=REPORT_PATH, type=Path,
                   help=f"Rapport de vérification (défaut : {REPORT_PATH})")
    p.add_argument("--train", default=TRAIN_RATIO, type=float)
    p.add_argument("--val", default=VAL_RATIO, type=float)
    p.add_argument("--test", default=TEST_RATIO, type=float)
    p.add_argument("--seed", default=SEED, type=int, help="Graine aléatoire (reproductibilité)")
    p.add_argument("--copy", action="store_true",
                   help="Copier les images dans <out>/<split>/<classe>/")
    return p.parse_args()


def label_from_name(name):
    """Retourne 'glaucome' ou 'normal' selon le nom ACRIMA, ou None si le nom est inattendu."""
    m = NAME_PATTERN.match(name)
    if not m:
        return None
    return GLAUCOME if m.group(2) else NORMAL


def file_md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def dhash(img):
    """Empreinte perceptuelle : deux images presque identiques ont des empreintes proches."""
    small = img.convert("L").resize((17, 16), Image.LANCZOS)
    a = np.asarray(small, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def load_dataset(images_dir):
    """Lit toutes les images (sous-dossiers compris), triées par nom de fichier.

    Le tri par nom garantit le même ordre, donc le même découpage, que les images
    soient dans un seul dossier (ACRIMA dézippé) ou rangées en normal/ et glaucome/.
    """
    records, skipped, seen = [], [], set()
    files = sorted((p for p in images_dir.rglob("*") if p.is_file()), key=lambda p: p.name)
    for path in files:
        if path.name.startswith("."):  # .gitkeep, fichiers cachés
            continue
        label = label_from_name(path.name)
        if label is None:
            skipped.append((path.name, "nom de fichier inattendu"))
            continue
        if path.name in seen:
            skipped.append((path.name, f"nom en double, ignoré : {path}"))
            continue
        if path.parent.name in (NORMAL, GLAUCOME) and path.parent.name != label:
            skipped.append((path.name, f"rangé dans {path.parent.name}/ mais le nom indique {label}"))
            continue
        try:
            with Image.open(path) as img:
                img.load()
                fingerprint = dhash(img)
                size = img.size
        except Exception as exc:  # image corrompue ou illisible
            skipped.append((path.name, f"illisible : {exc}"))
            continue
        seen.add(path.name)
        records.append({"file": path.name, "path": path, "label": label,
                        "md5": file_md5(path), "dhash": fingerprint, "size": size})
    return records, skipped


def build_groups(records):
    """Regroupe les doublons exacts et quasi-doublons (union-find) pour les garder ensemble."""
    n = len(records)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    by_md5 = {}
    for i, r in enumerate(records):
        if r["md5"] in by_md5:
            union(i, by_md5[r["md5"]])
        else:
            by_md5[r["md5"]] = i

    hashes = np.array([r["dhash"] for r in records])
    distances = (hashes[:, None, :] != hashes[None, :, :]).sum(-1)
    near_pairs = []
    for i, j in zip(*np.where(np.triu(distances <= NEAR_DUPLICATE_THRESHOLD, 1))):
        union(int(i), int(j))
        near_pairs.append((records[i]["file"], records[j]["file"], int(distances[i, j])))

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values()), near_pairs


def stratified_split(groups, records, train, val, test, seed):
    """Découpe stratifiée en deux étapes : d'abord le test, puis validation / entraînement."""
    group_labels = [Counter(records[i]["label"] for i in g).most_common(1)[0][0] for g in groups]
    idx = np.arange(len(groups))

    rest_idx, test_idx = train_test_split(
        idx, test_size=test, stratify=group_labels, random_state=seed)
    rest_labels = [group_labels[i] for i in rest_idx]
    train_idx, val_idx = train_test_split(
        rest_idx, test_size=val / (train + val), stratify=rest_labels, random_state=seed)

    assignment = {}
    for split_name, chosen in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        for gi in chosen:
            for ri in groups[gi]:
                assignment[ri] = split_name
    return assignment


def check_acceptance(records, assignment):
    """Critère d'acceptation de US4 : aucune image (ni contenu identique) dans deux ensembles."""
    errors = []
    files_by_split, md5_by_split = {}, {}
    for i, r in enumerate(records):
        s = assignment[i]
        files_by_split.setdefault(s, set()).add(r["file"])
        md5_by_split.setdefault(s, set()).add(r["md5"])
    splits = ("train", "val", "test")
    for a in range(3):
        for b in range(a + 1, 3):
            sa, sb = splits[a], splits[b]
            if files_by_split[sa] & files_by_split[sb]:
                errors.append(f"fichiers communs entre {sa} et {sb}")
            if md5_by_split[sa] & md5_by_split[sb]:
                errors.append(f"contenu identique entre {sa} et {sb}")
    if len(assignment) != len(records):
        errors.append("certaines images n'ont pas été attribuées")
    return errors


def main():
    args = parse_args()
    if abs(args.train + args.val + args.test - 1.0) > 1e-6:
        sys.exit("Erreur : train + val + test doit valoir 1.0")
    if not args.images.is_dir():
        sys.exit(f"Erreur : dossier introuvable : {args.images}\n"
                 "Lancez d'abord la US1 : python -m src.organize_acrima CHEMIN_DEZIPPE")

    records, skipped = load_dataset(args.images)
    if not records:
        sys.exit(f"Erreur : aucune image ACRIMA trouvée dans {args.images}")

    groups, near_pairs = build_groups(records)
    assignment = stratified_split(groups, records, args.train, args.val, args.test, args.seed)
    errors = check_acceptance(records, assignment)

    # 1) splits.csv : la référence que toute l'équipe utilise
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "label", "split"])
        for i, r in enumerate(records):
            w.writerow([r["file"], r["label"], assignment[i]])

    # 2) dossiers train/val/test/<classe>/ pour Keras
    if args.copy:
        for split in ("train", "val", "test"):
            for cls in (NORMAL, GLAUCOME):
                d = args.out / split / cls
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(parents=True)
        for i, r in enumerate(records):
            shutil.copy2(r["path"], args.out / assignment[i] / r["label"] / r["file"])

    # 3) rapport
    counts = Counter((assignment[i], r["label"]) for i, r in enumerate(records))
    total = len(records)
    lines = [
        "US4 – Rapport de découpage du dataset ACRIMA",
        "=" * 46,
        f"Images valides : {total} (ignorées : {len(skipped)})",
        f"Proportions demandées : train {args.train:.0%} / val {args.val:.0%} / test {args.test:.0%}",
        f"Graine aléatoire : {args.seed}",
        "",
        f"{'Ensemble':<10}{'Glaucome':>10}{'Normal':>9}{'Total':>8}{'% du total':>12}{'% glaucome':>12}",
    ]
    for split in ("train", "val", "test"):
        g, n = counts[(split, GLAUCOME)], counts[(split, NORMAL)]
        lines.append(f"{split:<10}{g:>10}{n:>9}{g + n:>8}{(g + n) / total:>12.1%}{g / (g + n):>12.1%}")
    g_all = sum(1 for r in records if r["label"] == GLAUCOME)
    lines.append(f"{'TOTAL':<10}{g_all:>10}{total - g_all:>9}{total:>8}{1:>12.1%}{g_all / total:>12.1%}")
    lines += [
        "",
        f"Doublons exacts ou quasi-doublons détectés : {len(near_pairs)}"
        + (" (gardés dans le même ensemble)" if near_pairs else ""),
    ]
    lines += [f"  - {a} ~ {b} (distance {d})" for a, b, d in near_pairs]
    if skipped:
        lines.append("Fichiers ignorés :")
        lines += [f"  - {name} : {why}" for name, why in skipped]
    lines += ["", "Critère d'acceptation (aucune image en double entre les ensembles) : "
              + ("VALIDÉ" if not errors else "ÉCHEC")]
    lines += [f"  ! {e}" for e in errors]
    report = "\n".join(lines)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report + "\n", encoding="utf-8")
    print(report)

    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
