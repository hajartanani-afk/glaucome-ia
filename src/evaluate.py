"""US8 (SCRUM-17) : évaluer le modèle sur l'ensemble de TEST.

Critère d'acceptation : tableau des 4 métriques (accuracy, précision, rappel, F1)
produit automatiquement.

Ce que fait le script :
  1. charge le modèle entraîné (US7) : models/glaucoma_mobilenetv2.keras ;
  2. lit les images du TEST d'après data/splits/splits.csv (US4).
     Le test n'a servi ni à l'entraînement ni au choix du modèle ;
  3. donne au modèle les images BRUTES (0-255) avec src/preprocessing.py :
     la normalisation est faite dans le modèle (couche Rescaling) ;
  4. applique le seuil de décision de src/config.py (THRESHOLD), sans le régler sur le test ;
  5. calcule accuracy, précision, rappel et F1 (classe positive = glaucome) ;
  6. écrit reports/metrics_test.md (tableau pour le rapport), reports/metrics_test.json
     et reports/predictions_test.csv (une ligne par image, réutilisable pour la US13).

Utilisation (depuis la racine du dépôt) :
    python -m src.evaluate
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.config import (CLASS_NAMES, LABEL_GLAUCOME, LABEL_NORMAL, MODEL_PATH, RAW_DIR, ROOT,
                        SPLITS_CSV, THRESHOLD)
from src.preprocessing import prepare_for_model

REPORTS_DIR = ROOT / "reports"


def parse_args():
    p = argparse.ArgumentParser(description="US8 : métriques du modèle sur l'ensemble de test")
    p.add_argument("--model", type=Path, default=MODEL_PATH, help=f"Modèle .keras (défaut : {MODEL_PATH})")
    p.add_argument("--split", default="test", choices=["train", "val", "test"],
                   help="Ensemble évalué (défaut : test)")
    p.add_argument("--threshold", type=float, default=THRESHOLD,
                   help=f"Seuil de décision (défaut : {THRESHOLD}, valeur de config.py)")
    p.add_argument("--out", type=Path, default=REPORTS_DIR, help=f"Dossier des résultats (défaut : {REPORTS_DIR})")
    return p.parse_args()


def read_split(split):
    """Retourne la liste (fichier, étiquette 0/1, chemin) des images d'un ensemble."""
    if not SPLITS_CSV.exists():
        sys.exit(f"Erreur : {SPLITS_CSV} introuvable. Lancez d'abord : python -m src.split_dataset")
    label_of = {CLASS_NAMES[LABEL_NORMAL]: LABEL_NORMAL, CLASS_NAMES[LABEL_GLAUCOME]: LABEL_GLAUCOME}
    rows = []
    with open(SPLITS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            if r["label"] not in label_of:
                sys.exit(f"Erreur : étiquette inconnue « {r['label']} » dans {SPLITS_CSV}")
            path = RAW_DIR / r["label"] / r["file"]
            if not path.exists():
                sys.exit(f"Erreur : image introuvable {path}\n"
                         "Lancez d'abord : python -m src.organize_acrima CHEMIN_DEZIPPE")
            rows.append((r["file"], label_of[r["label"]], path))
    if not rows:
        sys.exit(f"Erreur : aucune image « {split} » dans {SPLITS_CSV}")
    return rows


def main():
    args = parse_args()
    if not args.model.exists():
        sys.exit(f"Erreur : modèle introuvable {args.model} (US7)")

    import tensorflow as tf  # import ici : les messages d'erreur ci-dessus restent rapides

    rows = read_split(args.split)
    model = tf.keras.models.load_model(args.model)

    # Images brutes 0-255 : la normalisation est faite par la couche Rescaling du modèle
    X = np.concatenate([prepare_for_model(path) for _, _, path in rows])
    y_true = np.array([label for _, label, _ in rows])
    proba = model.predict(X, batch_size=32, verbose=0).ravel()
    y_pred = (proba >= args.threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=LABEL_GLAUCOME, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=LABEL_GLAUCOME, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=LABEL_GLAUCOME, zero_division=0),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[LABEL_NORMAL, LABEL_GLAUCOME]).ravel()
    n_g, n_n = int(y_true.sum()), int(len(y_true) - y_true.sum())

    args.out.mkdir(parents=True, exist_ok=True)

    # 1) prédictions détaillées (réutilisables pour la matrice de confusion et la ROC, US13)
    with open(args.out / f"predictions_{args.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "label", "proba_glaucome", "prediction"])
        for (name, label, _), p, pred in zip(rows, proba, y_pred):
            w.writerow([name, CLASS_NAMES[label], f"{p:.6f}", CLASS_NAMES[pred]])

    # 2) résultats bruts
    result = {
        "split": args.split,
        "date": date.today().isoformat(),
        "model": args.model.name,
        "threshold": args.threshold,
        "n_images": len(rows), "n_glaucome": n_g, "n_normal": n_n,
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "counts": {"vrais_positifs": int(tp), "faux_positifs": int(fp),
                   "faux_negatifs": int(fn), "vrais_negatifs": int(tn)},
    }
    (args.out / f"metrics_{args.split}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3) tableau pour le rapport (critère d'acceptation de la US8)
    m = metrics
    table = "\n".join([
        f"# US8 – Métriques du modèle sur l'ensemble « {args.split} »",
        "",
        f"Modèle : `{args.model.name}` · {len(rows)} images ({n_g} glaucome, {n_n} normales) · "
        f"seuil de décision : {args.threshold} · classe positive : glaucome",
        "",
        "| Métrique | Valeur | Ce qu'elle mesure |",
        "| --- | --- | --- |",
        f"| Accuracy | {m['accuracy']:.1%} | part des images bien classées ({tp + tn} sur {len(rows)}) |",
        f"| Précision | {m['precision']:.1%} | parmi les images prédites « glaucome », part qui l'est vraiment "
        f"({tp} sur {tp + fp}) |",
        f"| Rappel | {m['recall']:.1%} | parmi les vrais glaucomes, part détectée ({tp} sur {tp + fn}) |",
        f"| F1 | {m['f1']:.1%} | moyenne harmonique de la précision et du rappel |",
        "",
        f"Glaucomes manqués (faux négatifs) : {fn} · fausses alertes (faux positifs) : {fp}.",
        "",
        "Prototype pédagogique : ces chiffres ne valent pas validation clinique.",
    ])
    (args.out / f"metrics_{args.split}.md").write_text(table + "\n", encoding="utf-8")

    print(table)
    print(f"\nFichiers écrits dans {args.out} : metrics_{args.split}.md, metrics_{args.split}.json, "
          f"predictions_{args.split}.csv")


if __name__ == "__main__":
    main()
