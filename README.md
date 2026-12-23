# Glaucoma Detection System (STELLAR SISTERS)

Prototype pédagogique de détection de signes compatibles avec le glaucome sur des images du fond d'œil
(transfer learning MobileNetV2 + interface Streamlit).

> **Ce n'est pas un outil de diagnostic médical.** Projet académique, méthode Scrum, suivi sous Jira.

## Structure du dépôt

```
data/raw/acrima/{normal,glaucome}/   # NON versionné (Drive de l'équipe)
data/splits/splits.csv               # liste des fichiers train/val/test (versionné)
notebooks/                           # 01_exploration, 02_preprocessing_split, 03_training, 04_evaluation
src/                                 # config.py, preprocessing.py, model.py, predict.py, organize_acrima.py
app/app.py                           # application Streamlit
models/                              # modèle .keras (non versionné)
reports/figures/                     # graphiques pour le rapport
```

## Installation

```bash
git clone https://github.com/<compte>/glaucome-ia.git
cd glaucome-ia
python -m venv .venv
# Windows : .venv\Scripts\activate    |  Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt
```

## Données

Le dataset **ACRIMA** (705 images : 309 normales, 396 glaucome) n'est pas dans le dépôt.
1. Récupérer l'archive dans le Drive partagé de l'équipe (ou sur figshare, page ACRIMA).
2. Dézipper, puis lancer : `python -m src.organize_acrima CHEMIN_DEZIPPE`
3. Résultat attendu : `data/raw/acrima/normal/` et `data/raw/acrima/glaucome/`.
4. Découpage train / val / test (US4) : `python -m src.split_dataset --copy`
   → `data/splits/splits.csv` (versionné), `reports/rapport_split.txt` et `data_split/{train,val,test}/{normal,glaucome}/` (non versionné).

## Évaluation (US8)

`python -m src.evaluate` : métriques du modèle sur l'ensemble **test** (accuracy, précision, rappel, F1)
→ `reports/metrics_test.md` (tableau pour le rapport), `reports/metrics_test.json` et `reports/predictions_test.csv`.
Le seuil de décision vient de `src/config.py` (`THRESHOLD`) : il ne doit pas être réglé sur le test.

`python -m src.figures_evaluation` (US13, après la US8) : matrice de confusion et courbe ROC du test
→ `reports/figures/confusion_matrix_test.png`, `reports/figures/roc_curve_test.png` et `reports/roc_test.json` (AUC).

## Test sur un second dataset (US14)

RIM-ONE DL (485 images recadrées autour du disque optique, comme ACRIMA) : télécharger le ZIP depuis https://github.com/miag-ull/rim-one-dl, puis le dézipper dans `data/raw/rimone_dl/` (non versionné).

`python -m src.evaluate_external --images data/raw/rimone_dl`
→ `reports/metrics_external_rimone_dl.md` (comparaison avec le test ACRIMA), `.json` et `reports/predictions_external_rimone_dl.csv`.
Aucune image de RIM-ONE DL ne sert à entraîner ou régler le modèle.

Source : Diaz-Pinto et al., 2019 (ACRIMA). Respecter la licence du dataset et le citer dans le rapport.

## Règles de travail

- Une branche par story : `git checkout -b US1-rangement-acrima`
- Pas de push direct sur `main` : Pull Request relue par un autre membre.
- `git pull origin main` avant de commencer.
- Un seul auteur à la fois par notebook.
- Clé du ticket Jira dans les messages de commit.
