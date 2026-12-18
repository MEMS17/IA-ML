# IA et machine learning • Dix situations à expliquer à voix haute

Réponds en trois phrases par cas. Donne le choix, sa justification et un risque à vérifier. Commence sans notes, puis utilise la correction.

1. Un filtre bloque tout SMS contenant « cadeau ». Un second apprend à partir de messages étiquetés. Lequel apprend et que pourrait-il comprendre de plus ?
2. Un club veut prévoir une victoire, estimer la durée du match et découvrir des profils. Quelles tâches et quelles cibles ?
3. Pour prédire avant la rencontre, tu as la ligue, les Elo, les scores finaux et des valeurs absentes. Que gardes-tu et quand apprends-tu le prétraitement ?
4. Les voisins d’un joueur changent après standardisation. Pourquoi ? Un arbre serait-il aussi sensible ?
5. Trois réglages de KNN et six de forêt sont évalués sur cinq plis. Combien d’ajustements avant réentraînement ? Comment préserver la chronologie ?
6. Un filtre bloque 50 messages, dont 40 vrais spams. Il existe 80 spams au total. Calcule précision et rappel. Peut-on déduire l’accuracy ?
7. DBSCAN obtient une meilleure silhouette que K-means, mais exclut 40 % des joueurs. Que vérifier avant de choisir ? À quoi sert la PCA ?
8. Tu as 65 images RGB de 128 × 128 et des lots de 32. Combien de valeurs par image et de lots ? Où placer les versions augmentées d’une même feuille ?
9. Tu dois classifier un avis, générer sa suite et traduire une phrase. Associe une architecture à chaque tâche. Quel contrôle effectuer si un assistant RAG invente un nombre ?
10. La forêt gagne en accuracy sur le test. La logistique avait le meilleur Brier en validation. Que peux-tu conclure et que dois-tu archiver ?

<details>
<summary>Correction courte et critères de réussite</summary>

1. Le second apprend des associations entre mots et étiquettes. Il peut distinguer un cadeau amical d’un message promotionnel.
2. Classification du vainqueur, régression de la durée, clustering sans cible.
3. Garder ligue et Elo. Exclure les scores. Apprendre imputation, encodage et mise à l’échelle dans chaque pli du train.
4. Les distances dépendent de l’échelle. Une transformation linéaire croissante préserve l’ordre utilisé pour les seuils d’un arbre.
5. (3 + 6) × 5 = 45. Valider chaque fois sur des journées ultérieures, puis réserver une période finale.
6. Précision 40 / 50 = 80 %. Rappel 40 / 80 = 50 %. L’effectif total manque pour calculer l’accuracy.
7. Étudier couverture, effectifs, stabilité et utilité métier. La PCA projette les données en conservant une partie de la variance.
8. 49 152 valeurs et trois lots de 32, 32 et 1. Séparer les feuilles avant augmentation et augmenter le train uniquement.
9. Encodeur, décodeur, encodeur-décodeur. Vérifier le nombre dans le document, le passage retrouvé et la réponse produite.
10. Les métriques et les périodes diffèrent. Maintenir le choix fixé en validation ou réunir un autre test indépendant. Archiver source et version, découpage, paramètres, métriques, figures et pipeline.

</details>
