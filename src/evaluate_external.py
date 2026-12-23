"""US14 (SCRUM-23) : tester le modèle sur un SECOND dataset, jamais vu (par défaut RIM-ONE DL).

Critère d'acceptation : métriques calculées sur des images jamais vues.

Pourquoi RIM-ONE DL : comme ACRIMA, ses images sont recadrées autour du disque optique.
ORIGA et REFUGE contiennent le fond d'œil entier : le modèle y serait testé sur un format
d'image qu'il n'a jamais vu, ce qui ne mesurerait pas sa capacité à généraliser.

Ce que fait le script :
  1. parcourt le dossier du dataset (sous-dossiers compris) et déduit la classe du nom
     du dossier parent : glaucoma / glaucome -> glaucome, normal / healthy -> normal ;
  2. si le dataset existe en plusieurs variantes (RIM-ONE DL : partitioned_randomly et
     partitioned_by_hospital, qui contiennent les MÊMES images), ne garde que la variante
     choisie (--variant), puis retire les doublons exacts ;
  3. prédit avec le modèle de la US7, sur des images BRUTES (0-255) comme dans la US8 ;
  4. calcule accuracy, précision, rappel, F1 et AUC au seuil de src/config.py, et les compare
     au test ACRIMA (reports/metrics_test.json, US8) ;
  5. écrit reports/metrics_external_<nom>.md (tableau pour le rapport), .json et
     reports/predictions_external_<nom>.csv.

Aucune image de ce dataset ne sert à entraîner ou régler le modèle.

Utilisation (depuis la racine du dépôt) :
    python -m src.evaluate_external --images CHEMIN_DU_DATASET_DEZIPPE
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.config import CLASS_NAMES, LABEL_GLAUCOME, LABEL_NORMAL, MODEL_PATH, ROOT, THRESHOLD
from src.preprocessing import prepare_for_model

REPORTS_DIR = ROOT / "reports"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
FOLDER_LABELS = {"glaucoma": LABEL_GLAUCOME, "glaucome": LABEL_GLAUCOME,
                 "normal": LABEL_NORMAL, "healthy": LABEL_NORMAL}


def parse_args():
    p = argparse.ArgumentParser(description="US14 : métriques du modèle sur un second dataset")
    p.add_argument("--images", type=Path, required=True, help="Dossier du dataset dézippé")
    p.add_argument("--name", default="rimone_dl", help="Nom court du dataset (noms des fichiers de sortie)")
    p.add_argument("--title", default="RIM-ONE DL", help="Nom du dataset affiché dans le tableau")
    p.add_argument("--variant", default="partitioned_randomly",
                   help="Variante à garder si le dossier en contient plusieurs (défaut : partitioned_randomly)")
    p.add_argument("--model", type=Path, default=MODEL_PATH, help=f"Modèle .keras (défaut : {MODEL_PATH})")
    p.add_argument("--threshold", type=float, default=THRESHOLD,
                   help=f"Seuil de décision (défaut : {THRESHOLD}, valeur de config.py)")
    p.add_argument("--out", type=Path, default=REPORTS_DIR, help=f"Dossier des résultats (défaut : {REPORTS_DIR})")
    return p.parse_args()


def label_from_path(path, root):
    """Classe déduite du dossier le plus proche dont le nom est glaucoma/glaucome/normal/healthy."""
    for part in reversed(path.relative_to(root).parts[:-1]):
        key = part.lower()
        if key in FOLDER_LABELS:
            return FOLDER_LABELS[key]
    return None


def collect_images(root, variant):
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS
                   and not p.name.startswith("."))
    variants_found = sorted({part for p in files for part in p.relative_to(root).parts
                             if part.lower().startswith("partitioned")})
    if variant and any(variant in p.relative_to(root).parts for p in files):
        files = [p for p in files if variant in p.relative_to(root).parts]
    rows, skipped, seen = [], [], {}
    for p in files:
        label = label_from_path(p, root)
        if label is None:
            skipped.append((str(p.relative_to(root)), "classe introuvable dans le nom des dossiers"))
            continue
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        if digest in seen:
            skipped.append((str(p.relative_to(root)), f"doublon exact de {seen[digest]}"))
            continue
        seen[digest] = str(p.relative_to(root))
        rows.append((p, label))
    return rows, skipped, variants_found


def predict(model, paths, batch=64):
    proba, unreadable = [], []
    for i in range(0, len(paths), batch):
        xs, ok = [], []
        for p in paths[i:i + batch]:
            try:
                xs.append(prepare_for_model(p))
                ok.append(True)
            except Exception:  # noqa: BLE001 - image illisible : signalée, pas de plantage
                ok.append(False)
        out = model.predict(np.concatenate(xs), verbose=0).ravel() if xs else []
        it = iter(out)
        for p, good in zip(paths[i:i + batch], ok):
            if good:
                proba.append(float(next(it)))
            else:
                proba.append(None)
                unreadable.append(p)
    return proba, unreadable


def main():
    args = parse_args()
    if not args.images.is_dir():
        sys.exit(f"Erreur : dossier introuvable : {args.images}")
    if not args.model.exists():
        sys.exit(f"Erreur : modèle introuvable {args.model} (US7)")

    rows, skipped, variants = collect_images(args.images, args.variant)
    if not rows:
        sys.exit(f"Erreur : aucune image classée trouvée dans {args.images} "
                 "(dossiers attendus : glaucoma/ et normal/)")

    import tensorflow as tf  # import ici : les messages d'erreur ci-dessus restent rapides
    model = tf.keras.models.load_model(args.model)

    proba, unreadable = predict(model, [p for p, _ in rows])
    kept = [(p, y, pr) for (p, y), pr in zip(rows, proba) if pr is not None]
    skipped += [(str(p.relative_to(args.images)), "image illisible") for p in unreadable]

    y_true = np.array([y for _, y, _ in kept])
    y_prob = np.array([pr for _, _, pr in kept])
    y_pred = (y_prob >= args.threshold).astype(int)
    if len(set(y_true)) < 2:
        sys.exit("Erreur : il faut des images des deux classes pour calculer les métriques")

    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=LABEL_GLAUCOME, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=LABEL_GLAUCOME, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=LABEL_GLAUCOME, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[LABEL_NORMAL, LABEL_GLAUCOME]).ravel()
    n, n_g = len(y_true), int(y_true.sum())

    acrima = None
    acrima_path = REPORTS_DIR / "metrics_test.json"
    if acrima_path.exists():
        acrima = json.loads(acrima_path.read_text(encoding="utf-8"))["metrics"]
    roc_path = REPORTS_DIR / "roc_test.json"
    acrima_auc = json.loads(roc_path.read_text(encoding="utf-8"))["auc"] if roc_path.exists() else None

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"predictions_external_{args.name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "label", "proba_glaucome", "prediction"])
        for (p, y, pr), pred in zip(kept, y_pred):
            w.writerow([str(p.relative_to(args.images)), CLASS_NAMES[y], f"{pr:.6f}", CLASS_NAMES[pred]])

    result = {
        "dataset": args.title, "variant": args.variant if args.variant in variants else None,
        "date": date.today().isoformat(), "model": args.model.name, "threshold": args.threshold,
        "n_images": n, "n_glaucome": n_g, "n_normal": n - n_g,
        "metrics": {k: round(float(v), 4) for k, v in m.items()},
        "counts": {"vrais_positifs": int(tp), "faux_positifs": int(fp),
                   "faux_negatifs": int(fn), "vrais_negatifs": int(tn)},
        "ignored": len(skipped),
    }
    (args.out / f"metrics_external_{args.name}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def cell(v):
        return "–" if v is None else f"{v:.1%}"

    lines = [
        f"# US14 – Test du modèle sur un second dataset : {args.title}",
        "",
        f"Modèle : `{args.model.name}` (entraîné sur ACRIMA uniquement) · {n} images jamais vues "
        f"({n_g} glaucome, {n - n_g} normales) · seuil : {args.threshold} · classe positive : glaucome",
        "",
        f"| Métrique | {args.title} | Test ACRIMA (US8) |",
        "| --- | --- | --- |",
        f"| Accuracy | {cell(m['accuracy'])} | {cell(acrima and acrima['accuracy'])} |",
        f"| Précision | {cell(m['precision'])} | {cell(acrima and acrima['precision'])} |",
        f"| Rappel | {cell(m['recall'])} | {cell(acrima and acrima['recall'])} |",
        f"| F1 | {cell(m['f1'])} | {cell(acrima and acrima['f1'])} |",
        f"| AUC | {m['auc']:.3f} | {'–' if acrima_auc is None else f'{acrima_auc:.3f}'} |",
        "",
        f"Glaucomes manqués (faux négatifs) : {fn} sur {n_g} · fausses alertes (faux positifs) : "
        f"{fp} sur {n - n_g}.",
        "",
        "L'écart avec le test ACRIMA mesure la capacité du modèle à généraliser à des images d'autres "
        "hôpitaux et d'autres appareils. Prototype pédagogique : pas une validation clinique.",
    ]
    if skipped:
        lines += ["", f"Fichiers ignorés : {len(skipped)} (voir la sortie du script)."]
    table = "\n".join(lines)
    (args.out / f"metrics_external_{args.name}.md").write_text(table + "\n", encoding="utf-8")

    print(table)
    if variants:
        print(f"\nVariantes trouvées : {', '.join(variants)} -> gardée : {result['variant']}")
    if skipped:
        print(f"\n{len(skipped)} fichier(s) ignoré(s) :")
        for name, why in skipped[:20]:
            print(f"  - {name} : {why}")
    print(f"\nFichiers écrits dans {args.out} : metrics_external_{args.name}.md, "
          f"metrics_external_{args.name}.json, predictions_external_{args.name}.csv")


if __name__ == "__main__":
    main()
