# Glaucoma Detection System (STELLAR SISTERS)

Prototype pédagogique qui analyse une image du fond d'œil (recadrée autour du disque optique) et indique
si elle présente des signes **compatibles ou non** avec le glaucome, avec un score de confiance.
Modèle : MobileNetV2 par transfer learning (TensorFlow/Keras). Interface : Streamlit.

> **Ce n'est pas un outil de diagnostic médical.** Projet académique (FSTG Marrakech), méthode Scrum, suivi sous Jira.

## Résultats principaux

| Ensemble évalué | Accuracy | Précision | Rappel | F1 | AUC |
| --- | --- | --- | --- | --- | --- |
| Test ACRIMA (106 images jamais vues) | 93,4 % | 100 % | 88,3 % | 93,8 % | 0,995 |
| RIM-ONE DL (485 images, autre dataset) | 59,2 % | 45,7 % | 79,7 % | 58,1 % | 0,70 |

L'écart entre les deux lignes vient du **décalage de domaine** : le modèle, entraîné sur ACRIMA seulement,
généralise mal à des images d'autres hôpitaux. Détails : `reports/metrics_test.md`, `reports/metrics_external_rimone_dl.md`.

## Installation

Prérequis : **Python 3.11** (version utilisée par l'équipe ; TensorFlow 2.16 ne fonctionne pas avec Python 3.13, celui des Ubuntu récents) et `git`.

**Linux / macOS**, avec [uv](https://docs.astral.sh/uv/), qui télécharge Python 3.11 si besoin :

```bash
git clone https://github.com/hajartanani-afk/glaucome-ia.git
cd glaucome-ia
curl -LsSf https://astral.sh/uv/install.sh | sh     # une seule fois ; rouvrir le terminal ensuite
uv venv -p 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

**Windows**, avec Python 3.11 installé depuis python.org :

```bat
git clone https://github.com/hajartanani-afk/glaucome-ia.git
cd glaucome-ia
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app/app.py
```

L'application s'ouvre dans le navigateur (http://localhost:8501). Importer une ou plusieurs images JPG ou PNG
du fond d'œil : chacune est affichée avec le résultat, le score de confiance et un avertissement.
Un fichier invalide (image corrompue ou trop petite) affiche un message d'erreur sans arrêter l'application.

Le modèle entraîné `models/glaucoma_mobilenetv2.keras` est inclus dans le dépôt :
**l'application n'a besoin d'aucun dataset**.

## Reproduire le travail (données, entraînement, évaluation)

Les datasets ne sont pas dans le dépôt (dossiers `data/raw/` et `data_split/` ignorés par git).

1. **Données ACRIMA (US1)** : 705 images (309 normales, 396 glaucome), sur figshare (page ACRIMA) ou dans le Drive de l'équipe.
   Dézipper, puis : `python -m src.organize_acrima CHEMIN_DEZIPPE`
   → `data/raw/acrima/normal/` et `data/raw/acrima/glaucome/`.
2. **Découpage train / val / test 70/15/15 (US4)** : `python -m src.split_dataset --copy`
   → `data/splits/splits.csv` (versionné), `reports/rapport_split.txt` et `data_split/{train,val,test}/{normal,glaucome}/`.
3. **Vérifier le prétraitement (US3)** : `python -m src.check_preprocessing`
4. **Vérifier l'augmentation (US5, train uniquement)** : `python -m src.augmentation`
5. **Entraîner le modèle (US6, US7)** : exécuter `notebooks/03_training.ipynb` (Jupyter ou Google Colab).
   Les poids ImageNet de MobileNetV2 sont téléchargés au premier lancement (connexion internet nécessaire).
   Sortie : `models/glaucoma_mobilenetv2.keras`, `reports/training_history.json`, `reports/figures/training_curves.png`.
6. **Évaluer sur le test (US8)** : `python -m src.evaluate`
   → `reports/metrics_test.md`, `reports/metrics_test.json`, `reports/predictions_test.csv`.
   Le seuil de décision vient de `src/config.py` (`THRESHOLD`) : il ne doit pas être réglé sur le test.
7. **Matrice de confusion et courbe ROC (US13)** : `python -m src.figures_evaluation`
   → `reports/figures/confusion_matrix_test.png`, `reports/figures/roc_curve_test.png`, `reports/roc_test.json`.
8. **Second dataset (US14)** : télécharger le ZIP de RIM-ONE DL depuis https://github.com/miag-ull/rim-one-dl,
   le dézipper dans `data/raw/rimone_dl/`, puis : `python -m src.evaluate_external --images data/raw/rimone_dl`
   → `reports/metrics_external_rimone_dl.md` (comparaison avec le test ACRIMA). Aucune image de RIM-ONE DL ne sert à l'entraînement.

L'exploration du dataset (US2) est dans `notebooks/US2_exploration_leger.ipynb`.

## Structure du dépôt

```
app/app.py                    # application Streamlit (US9 à US12)
app/ui.py                     # avertissement et messages d'erreur (US11, US12)
src/config.py                 # chemins, taille d'image, graine, noms de classes, seuil : réglages uniques
src/organize_acrima.py        # US1 : ranger ACRIMA en normal/ et glaucome/
src/split_dataset.py          # US4 : découpage stratifié train / val / test
src/preprocessing.py          # US3 : chargement et prétraitement des images (utilisé partout)
src/check_preprocessing.py    # US3 : vérification du prétraitement
src/augmentation.py           # US5 : augmentation des données (train uniquement)
src/model.py                  # US6 : modèle MobileNetV2
src/validation.py             # US12 : vérification des fichiers importés
src/evaluate.py               # US8 : métriques sur le test
src/figures_evaluation.py     # US13 : matrice de confusion et courbe ROC
src/evaluate_external.py      # US14 : test sur un second dataset
notebooks/                    # US2 (exploration) et US7 (03_training.ipynb)
models/                       # modèle entraîné .keras (versionné)
data/splits/splits.csv        # découpage train / val / test (versionné)
data/raw/                     # datasets (non versionnés)
reports/                      # métriques, prédictions et figures
```

## Sources

- ACRIMA : Diaz-Pinto et al., 2019. Respecter la licence du dataset et le citer.
- RIM-ONE DL : Fumero et al., 2020.

## Règles de travail

- Une branche par story : `git checkout -b US17-readme-installation`
- Pas de push direct sur `main` : Pull Request relue et approuvée par un autre membre.
- `git pull origin main` avant de commencer.
- Un seul auteur à la fois par notebook.
- Clé du ticket Jira dans les messages de commit.
