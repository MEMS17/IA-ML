# IA et machine learning • Les dix idées à retenir

**Fil conducteur.** Avant d’ouvrir Python, complète cette phrase. « À quel moment, pour qui, avec quelles informations et pour prendre quelle décision ? » En tennis de table, prévoir une victoire avant le match exclut le score final. Cette seule contrainte guide déjà le projet.

## 1. IA, ML et deep learning

L’IA regroupe les techniques qui permettent à une machine de résoudre des tâches comme reconnaître une image. Le machine learning apprend des régularités à partir d’exemples. Le deep learning utilise des réseaux à plusieurs couches. Le nombre de données nécessaire dépend de la tâche, du modèle et de ce qu’il a déjà appris.

## 2. Reconnaître la tâche

Une ligne représente une observation. X contient les informations disponibles. y est la réponse observée, ŷ la réponse prédite. Le nombre de prédictions vaut `len(y_pred)`.

- **Supervisé** avec réponses connues. Une catégorie implique une classification, une quantité une régression. Un vainqueur codé 0 ou 1 reste une catégorie.
- **Non supervisé** pour explorer une structure. Regrouper des joueurs similaires relève du clustering.
- **Renforcement** pour apprendre une politique d’action par les récompenses. **Semi-supervisé** pour exploiter peu d’exemples étiquetés avec beaucoup d’exemples sans étiquette.

## 3. Préparer les données

Vérifie sens des colonnes, types, doublons, valeurs absentes, déséquilibre et cohérence. Un zéro peut signifier « aucune piscine ». Une surface inconnue demande un traitement différent. Découpe les données avant d’apprendre médianes, échelles et vocabulaire. Standardise surtout pour les distances. Encode les catégories sans ordre avec OneHotEncoder. Le texte peut devenir un vecteur TF-IDF.

## 4. Comprendre les modèles

| Modèle | Intuition |
|---|---|
| Régression linéaire | Pondérer les variables pour estimer une quantité |
| Régression logistique | Transformer un score en probabilité de classe |
| KNN | Consulter les exemples les plus proches |
| Arbre et forêt | Apprendre des questions, puis combiner plusieurs arbres pour stabiliser la décision |
| SVM | Séparer les classes avec une grande marge |
| Naive Bayes | Combiner les indices selon la classe, utile pour le texte |

## 5. Organiser une expérience fiable

**ColumnTransformer** distribue les colonnes aux transformations adaptées. **Pipeline** enchaîne transformations et modèle. **GridSearchCV** essaie les réglages sur plusieurs découpages du train. Le test sert au bilan final. Si tu prédis le futur, valide sur des dates postérieures. Si plusieurs photos représentent la même feuille, garde-les ensemble.

## 6. Évaluer et diagnostiquer

Choisis la métrique avec le coût des erreurs. Parmi les alertes, combien sont justes ? Précision. Parmi les vrais cas, combien sont détectés ? Rappel. Pour des probabilités, vérifie aussi la confiance annoncée. Compare toujours à une règle simple.

- Entraînement et validation faibles peuvent signaler un sous-apprentissage.
- Entraînement excellent et validation faible suggèrent un surapprentissage.
- Une information indisponible au moment de décider crée une fuite. Un score élevé seul ne prouve rien.

## 7. Explorer sans cible

K-means alterne affectation aux centres et recalcul des moyennes. Ward fusionne les groupes. DBSCAN repère des zones denses et du bruit. Vérifie silhouette, couverture, tailles et intérêt métier. La PCA aide à visualiser. Isolation Forest repère les cas faciles à isoler. Apriori recherche des produits fréquents ensemble. Une association ne prouve aucune causalité.

## 8. Apprendre sur des images

Un neurone combine les entrées, ajoute un biais et applique une activation. Un MLP empile des couches. Un CNN apprend des filtres locaux. Le pooling réduit les dimensions. Une image RGB contient hauteur × largeur × 3 valeurs. Un batch est un lot, une époque parcourt le train. La perte mesure l’erreur, la rétropropagation calcule les gradients et l’optimiseur ajuste les poids.

Avec un réseau préentraîné, respecte le prétraitement attendu, gèle la base et entraîne la nouvelle sortie. Le fine-tuning ajuste ensuite certains poids à faible taux d’apprentissage. Observe la validation pour décider de l’arrêt.

## 9. Comprendre les Transformers

Un RNN transmet un état. LSTM et GRU contrôlent ce qui reste en mémoire. Un Transformer utilise l’attention pour pondérer les informations du contexte. Les tokens sont convertis en vecteurs avec une information de position.

- **Encodeur** pour comprendre ou classer, comme BERT.
- **Décodeur** pour générer la suite, comme un GPT.
- **Encodeur-décodeur** pour transformer une séquence, comme T5.

Vérifie la fiche du modèle, sa licence, ses langues et sa version. Le RAG recherche des passages avant de rédiger. En cas d’erreur, contrôle d’abord les passages retrouvés puis la fidélité de la réponse. Vérifie les noms et les chiffres même si le score automatique est élevé.

## 10. Rendre le travail réutilisable

L’AutoML automatise une partie de la recherche. MLflow conserve les essais. Enregistre données et versions, réglages, métriques, figures et pipeline complet. Recharge-le et compare ses prédictions. Après déploiement, surveille les changements de données et de performances.

**Test de maîtrise.** Sais-tu expliquer pourquoi la logistique a été retenue en validation alors qu’une forêt a obtenu davantage de bonnes réponses en octobre ? La réponse tient au critère choisi, au rôle du test et à l’incertitude.
