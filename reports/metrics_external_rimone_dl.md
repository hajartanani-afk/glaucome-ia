# US14 – Test du modèle sur un second dataset : RIM-ONE DL

Modèle : `glaucoma_mobilenetv2.keras` (entraîné sur ACRIMA uniquement) · 485 images jamais vues (172 glaucome, 313 normales) · seuil : 0.5 · classe positive : glaucome

| Métrique | RIM-ONE DL | Test ACRIMA (US8) |
| --- | --- | --- |
| Accuracy | 59.2% | 93.4% |
| Précision | 45.7% | 100.0% |
| Rappel | 79.7% | 88.3% |
| F1 | 58.1% | 93.8% |
| AUC | 0.700 | 0.995 |

Glaucomes manqués (faux négatifs) : 35 sur 172 · fausses alertes (faux positifs) : 163 sur 313.

L'écart avec le test ACRIMA mesure la capacité du modèle à généraliser à des images d'autres hôpitaux et d'autres appareils. Prototype pédagogique : pas une validation clinique.
