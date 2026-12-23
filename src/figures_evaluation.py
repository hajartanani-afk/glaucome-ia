"""US13 (SCRUM-22) : matrice de confusion et courbe ROC sur l'ensemble de TEST.

Critère d'acceptation : deux graphiques enregistrés pour le rapport.

Ce que fait le script :
  1. lit reports/predictions_test.csv, produit par la US8 (python -m src.evaluate) :
     une ligne par image avec la vraie classe et la probabilité de glaucome ;
  2. trace la matrice de confusion au seuil de src/config.py (THRESHOLD) ;
  3. trace la courbe ROC et calcule l'AUC (aire sous la courbe), qui mesure la
     capacité du modèle à séparer les deux classes quel que soit le seuil ;
     le point de fonctionnement actuel (seuil de config.py) est marqué sur la courbe ;
  4. écrit reports/figures/confusion_matrix_test.png, reports/figures/roc_curve_test.png
     et reports/roc_test.json (AUC et point de fonctionnement).

Le seuil n'est PAS choisi sur le test : la courbe ROC sert à décrire le modèle,
un éventuel nouveau seuil se choisit sur la validation.

Utilisation (depuis la racine du dépôt, après la US8) :
    python -m src.figures_evaluation
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on enregistre seulement les images
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import auc, confusion_matrix, roc_curve  # noqa: E402

from src.config import CLASS_NAMES, LABEL_GLAUCOME, LABEL_NORMAL, ROOT, THRESHOLD  # noqa: E402

REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# Couleurs : une seule teinte (bleu) du clair au foncé pour les effectifs ; encres neutres pour le texte
BLUE = "#257de0"
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
CMAP = LinearSegmentedColormap.from_list("bleus", ["#e6f0fc", "#84b9f3", "#2370cd", "#0f4a96"])


def parse_args():
    p = argparse.ArgumentParser(description="US13 : matrice de confusion et courbe ROC")
    p.add_argument("--split", default="test", choices=["train", "val", "test"],
                   help="Ensemble à tracer (défaut : test)")
    p.add_argument("--threshold", type=float, default=THRESHOLD,
                   help=f"Seuil de décision (défaut : {THRESHOLD}, valeur de config.py)")
    p.add_argument("--out", type=Path, default=FIG_DIR, help=f"Dossier des figures (défaut : {FIG_DIR})")
    return p.parse_args()


def read_predictions(split):
    path = REPORTS_DIR / f"predictions_{split}.csv"
    if not path.exists():
        sys.exit(f"Erreur : {path} introuvable. Lancez d'abord la US8 : python -m src.evaluate"
                 + ("" if split == "test" else f" --split {split}"))
    label_of = {CLASS_NAMES[LABEL_NORMAL]: LABEL_NORMAL, CLASS_NAMES[LABEL_GLAUCOME]: LABEL_GLAUCOME}
    y_true, proba = [], []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"] not in label_of:
                sys.exit(f"Erreur : étiquette inconnue « {r['label']} » dans {path}")
            y_true.append(label_of[r["label"]])
            proba.append(float(r["proba_glaucome"]))
    if len(set(y_true)) < 2:
        sys.exit("Erreur : il faut des images des deux classes pour tracer la ROC")
    return np.array(y_true), np.array(proba)


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=10)


def plot_confusion(cm, split, threshold, path):
    labels = ["Normal", "Glaucome"]
    total_row = cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
    ax.imshow(cm, cmap=CMAP, vmin=0, vmax=cm.max())
    names = [["Vrais négatifs", "Faux positifs"], ["Faux négatifs", "Vrais positifs"]]
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > 0.55 * cm.max()
            color = "white" if dark else INK
            ax.text(j, i - 0.12, f"{cm[i, j]}", ha="center", va="center",
                    fontsize=22, fontweight="bold", color=color)
            pct = cm[i, j] / total_row[i, 0] if total_row[i, 0] else 0
            ax.text(j, i + 0.18, f"{names[i][j]}\n{pct:.0%} de la classe réelle",
                    ha="center", va="center", fontsize=8.5, color=color)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Classe prédite par le modèle", color=INK_2, fontsize=10)
    ax.set_ylabel("Classe réelle", color=INK_2, fontsize=10)
    ax.tick_params(length=0, colors=INK, labelsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    n = int(cm.sum())
    ax.set_title(f"Matrice de confusion – ensemble {split}\n{n} images, seuil de décision {threshold}",
                 color=INK, fontsize=11, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_roc(fpr, tpr, roc_auc, op_fpr, op_tpr, split, threshold, path):
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, color=AXIS)
    ax.text(0.62, 0.55, "hasard (AUC = 0,5)", color=INK_2, fontsize=8.5, rotation=38)
    ax.plot(fpr, tpr, color=BLUE, linewidth=2, solid_capstyle="round")
    ax.text(0.30, 0.18, f"Modèle : AUC = {roc_auc:.3f}".replace(".", ","), color=INK, fontsize=11,
            fontweight="bold")
    ax.plot([op_fpr], [op_tpr], marker="o", markersize=8, color=BLUE,
            markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.annotate(f"seuil {threshold} : rappel {op_tpr:.1%},\nfaux positifs {op_fpr:.1%}".replace(".", ","),
                xy=(op_fpr, op_tpr), xytext=(op_fpr + 0.12, op_tpr - 0.22), fontsize=8.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8})
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.03)
    ax.set_xlabel("Taux de faux positifs (normaux classés glaucome)", color=INK_2, fontsize=10)
    ax.set_ylabel("Taux de vrais positifs = rappel (glaucomes détectés)", color=INK_2, fontsize=10)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    ax.set_title(f"Courbe ROC – ensemble {split}", color=INK, fontsize=11, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    y_true, proba = read_predictions(args.split)
    y_pred = (proba >= args.threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[LABEL_NORMAL, LABEL_GLAUCOME])
    tn, fp, fn, tp = cm.ravel()
    fpr, tpr, _ = roc_curve(y_true, proba, pos_label=LABEL_GLAUCOME)
    roc_auc = auc(fpr, tpr)
    op_fpr = fp / (fp + tn) if (fp + tn) else 0.0
    op_tpr = tp / (tp + fn) if (tp + fn) else 0.0

    args.out.mkdir(parents=True, exist_ok=True)
    cm_path = args.out / f"confusion_matrix_{args.split}.png"
    roc_path = args.out / f"roc_curve_{args.split}.png"
    plot_confusion(cm, args.split, args.threshold, cm_path)
    plot_roc(fpr, tpr, roc_auc, op_fpr, op_tpr, args.split, args.threshold, roc_path)

    result = {
        "split": args.split,
        "n_images": int(len(y_true)),
        "auc": round(float(roc_auc), 4),
        "threshold": args.threshold,
        "point_de_fonctionnement": {"taux_vrais_positifs": round(float(op_tpr), 4),
                                    "taux_faux_positifs": round(float(op_fpr), 4)},
        "matrice_de_confusion": {"vrais_negatifs": int(tn), "faux_positifs": int(fp),
                                 "faux_negatifs": int(fn), "vrais_positifs": int(tp)},
    }
    (REPORTS_DIR / f"roc_{args.split}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"US13 – ensemble {args.split} ({len(y_true)} images, seuil {args.threshold})")
    print(f"Matrice de confusion : VN={tn}  FP={fp}  FN={fn}  VP={tp}")
    print(f"AUC (aire sous la courbe ROC) : {roc_auc:.3f}")
    print(f"Figures : {cm_path}\n          {roc_path}")
    print(f"Résultats : {REPORTS_DIR / f'roc_{args.split}.json'}")


if __name__ == "__main__":
    main()
