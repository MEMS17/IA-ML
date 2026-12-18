# IA et ML • Fiche pratique

## Les outils à savoir utiliser

| Besoin | Outil et réflexe |
|---|---|
| Inspecter | Pandas avec `head`, `info`, `describe`, `isna`, `duplicated`, `value_counts`, `groupby` |
| Voir les données | Matplotlib avec histogramme, nuage de points, courbes et barres. Toujours indiquer unités et effectifs. |
| Découper | `train_test_split(stratify=y)` si les observations sont indépendantes. `TimeSeriesSplit` pour le futur. `GroupKFold` pour des individus distincts. |
| Transformer | `SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`, `TfidfVectorizer` |
| Assembler | `ColumnTransformer` par colonne, puis `Pipeline` pour enchaîner les étapes |
| Optimiser | `GridSearchCV` explore la grille. `RandomizedSearchCV` échantillonne. Hyperband augmente progressivement le budget des candidats prometteurs. |
| Évaluer | `confusion_matrix`, `classification_report`, `roc_auc_score`, `brier_score_loss` |
| Explorer | `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `silhouette_score`, `PCA`, `IsolationForest` |
| Images | Keras avec `image_dataset_from_directory`, `Conv2D`, `MaxPooling2D`, `Dense`, `EarlyStopping` |
| Modèles préentraînés | Hugging Face avec `pipeline`, tokenizer et checkpoint. PyTorch avec `train()`, `eval()` et `no_grad()`. |
| Tracer | MLflow avec `start_run`, `log_params`, `log_metrics`, `log_artifact`, `log_model`, `load_model` |

## Les distinctions à maîtriser

- `fit` apprend. `transform` applique. `fit_transform` fait les deux sur le train. `predict` décide. `predict_proba` estime les probabilités dans l’ordre de `classes_`.
- Un poids est appris. Un hyperparamètre comme la profondeur est choisi. Trois modèles à trois configurations chacun sur cinq plis donnent 45 ajustements de validation, puis un réentraînement si une seule recherche globale utilise refit.
- Un identifiant de run distingue les essais. La graine stabilise les tirages. Aucun des deux ne remplace la conservation des données et des versions.

## Les calculs essentiels

| Mesure | Calcul ou lecture |
|---|---|
| Accuracy | Prédictions correctes / total |
| Précision | Vrais positifs / positifs prédits |
| Rappel | Vrais positifs / positifs réels |
| F1 | 2 × précision × rappel / (précision + rappel) |
| ROC-AUC | Qualité du classement des exemples. 0,5 correspond au hasard en moyenne. |
| Brier binaire | Moyenne de (p − y)². Plus petit est meilleur. |
| Résidu | Réel − prédit. Négatif si le modèle surestime. |
| MAE, RMSE, R² | Erreur absolue moyenne, racine de l’erreur quadratique moyenne, comparaison à la moyenne. R² peut être négatif. |
| Standardisation | (x − moyenne du train) / écart type du train |
| Silhouette | De −1 à 1. Près de 0, les groupes se chevauchent. |
| Association A vers B | Support = fréquence de A et B ensemble. Confiance = support du couple / fréquence de A. Lift = confiance / fréquence de B. |
| Lots par époque | Arrondir N / taille du lot au supérieur si le dernier lot est conservé. En général une mise à jour par lot. |

**Génération.** La température module la concentration des probabilités. Top-k limite le nombre de candidats et top-p retient une masse cumulée. BLEU et ROUGE comparent des formulations à des références. Pour la parole, WER = (substitutions + suppressions + insertions) / mots de référence.
