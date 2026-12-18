# TP Final : Machine Learning non profond – prédiction et analyse exploratoire

## Dataset recommandé : Bank Marketing

Banking Analytics: How Banks Can Benefit from Advanced Technology – Eastern Peak

[Accéder au dataset officiel](https://archive.ics.uci.edu/dataset/222/bank+marketing).

Mon choix pour ce TP que je ne fige pas, je vous laisse travailler vos centres d'intérêt.

**Type de données :** Données tabulaires.

### Spécifications techniques

- Utilisation de MLflow pour les runs, tracking et artefacts.
- Emploi de techniques de l'AutoML : GridSearch, Hyperband, Optuna, etc.
- Pipeline industrialisable !

**Tâches ML : Classification · Clustering**

Le dataset contient des informations sur les clients d'une banque et les campagnes marketing téléphoniques menées pour leur proposer un dépôt à terme.

Il contient notamment :

- Âge, profession, situation matrimoniale et niveau d'études.
- Informations financières et caractéristiques des clients.
- Historique des contacts avec la banque.
- Résultat de la campagne marketing.
- Variable cible indiquant si le client a souscrit au produit (`y`).

## Partie 1 : ML supervisé – construire un modèle prédictif

**Problématique :** peut-on prédire si un client acceptera de souscrire à un dépôt à terme à la suite d'une campagne marketing ?

### Travail demandé

1. Explorer le dataset et comprendre les variables.

2. Identifier la variable cible et distinguer variables explicatives et variable à prédire.

3. Réaliser le preprocessing :
   - Gestion des valeurs manquantes.
   - Encodage des variables catégorielles.
   - Normalisation ou standardisation lorsque nécessaire.
   - Séparation Train / Test.

4. Construire plusieurs modèles de classification avec Scikit-learn :

   **GridSearchCV obligatoire !**

   - Logistic Regression.
   - KNN.
   - Decision Tree.
   - Random Forest.
   - SVM.

5. Évaluer et comparer les modèles :
   - Accuracy, Precision, Recall, F1-score.
   - Matrice de confusion.
   - Classification Report.
   - ROC-AUC lorsque pertinent.

6. Sélectionner le modèle le plus adapté à la problématique métier et justifier ce choix.

7. Tester le modèle sur de nouveaux profils clients.

**Résultat attendu :** un modèle capable de prédire la probabilité qu'un client souscrive au produit bancaire.

## Partie 2 : ML non supervisé – découvrir les profils de clients

**Problématique :** peut-on identifier différents groupes de clients présentant des caractéristiques et comportements similaires, sans connaître leurs catégories à l'avance ?

### Travail demandé

1. Sélectionner les variables pertinentes pour la segmentation.

2. Préparer les données pour les algorithmes de clustering.

3. Appliquer plusieurs méthodes :
   - K-Means.
   - Clustering hiérarchique (Agglomerative Clustering).
   - DBSCAN.

4. Déterminer le nombre de clusters pertinent lorsque nécessaire.

5. Évaluer la qualité des regroupements avec des indicateurs comme le Silhouette Score.

6. Visualiser les clusters, notamment avec une réduction de dimension PCA.

7. Interpréter les groupes obtenus et établir leur profil :
   - Caractéristiques démographiques.
   - Comportements observés.
   - Différences entre les groupes.
   - Opportunités marketing associées.

**Résultat attendu :** une segmentation de la clientèle permettant de faire émerger des profils types et des comportements intéressants.

## Objectif du TP

Le but de ce TP est de vous pousser à croiser les résultats des deux approches dans un contexte métier :

- **Le supervisé :** prédictif.
- **Le non supervisé :** analytique.

### Attention à deux points

- Ne jamais utiliser `y` comme variable d'entrée du clustering.
- Pour une prédiction réalisée avant l'appel marketing, exclure `duration` : cette variable correspond à la durée de l'appel et n'est donc pas connue au moment de la prédiction.

## Livrables attendus

Un notebook Python contenant les deux pipelines, les visualisations, les évaluations et les interprétations métier, accompagné d'une courte synthèse comparative.
