# US8 – Métriques du modèle sur l'ensemble « test »

Modèle : `glaucoma_mobilenetv2.keras` · 106 images (60 glaucome, 46 normales) · seuil de décision : 0.5 · classe positive : glaucome

| Métrique | Valeur | Ce qu'elle mesure |
| --- | --- | --- |
| Accuracy | 93.4% | part des images bien classées (99 sur 106) |
| Précision | 100.0% | parmi les images prédites « glaucome », part qui l'est vraiment (53 sur 53) |
| Rappel | 88.3% | parmi les vrais glaucomes, part détectée (53 sur 60) |
| F1 | 93.8% | moyenne harmonique de la précision et du rappel |

Glaucomes manqués (faux négatifs) : 7 · fausses alertes (faux positifs) : 0.

Prototype pédagogique : ces chiffres ne valent pas validation clinique.
