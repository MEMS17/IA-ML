# **TP guidé : MLflow en local avec Python et VS Code**

## **Organisation du projet**

Dans ton dossier MLflow, crée cette structure :

```
MLflow/
├── .venv/
├── 01_baseline.py
├── 02_tracking.py
├── 03_artifacts.py
├── 04_model_registry_local.py
├── 05_automl_mlflow.py
├── 06_best_model.py
└── mlflow.db          # créé automatiquement
```

Les fichiers `mlflow.db` et les dossiers d'artefacts seront créés au fil des exécutions.

## **Étape 0 : Préparer l'environnement**

Dans le terminal intégré de VS Code, place-toi dans le dossier du projet et active ton environnement virtuel :

```
.\.venv\Scripts\Activate.ps1
```

Installe les dépendances si nécessaire :

```
python -m pip install mlflow scikit-learn pandas matplotlib
```

Vérifie que Python utilise bien l'environnement virtuel :

```
python -c "import mlflow; print(mlflow.__version__)"
```

Convention pour tout le TP : nous utilisons la même URI de tracking dans chaque script.

## **Étape 1 : Entraîner un modèle sans MLflow**

Comprendre le point de départ. On entraîne un modèle scikit-learn et on mesure ses performances, sans encore rien enregistrer dans MLflow.

Crée `01_baseline.py` :

Exécute :

```
python 01_baseline.py
```

**Ce que tu remarques :**

Le modèle est entraîné et évalué, mais les résultats ne sont pas conservés automatiquement. Si tu relances le script, tu ne disposes pas d'un historique structuré des expériences.

## **Étape 2 : Ajouter le tracking MLflow**

Conserver les paramètres et les métriques de chaque exécution pour pouvoir comparer les essais.

Crée `02_tracking.py`.

On reprend le même modèle et le même protocole d'évaluation, en ajoutant uniquement MLflow.

Exécute :

```
python 02_tracking.py
```

Relance-le deux ou trois fois pour créer plusieurs exécutions.

### **Afficher les résultats dans l'interface MLflow**

Dans un deuxième terminal VS Code, toujours depuis le dossier du projet :

```
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Ouvre ensuite [http://127.0.0.1:5000](http://127.0.0.1:5000?utm_source=chatgpt.com).

Dans l'interface, retrouve l'expérience `Cours_MLflow` et observe :

- chaque exécution (run) ;
- les paramètres enregistrés ;
- les métriques `test_accuracy` et `test_f1` ;
- les différences entre les exécutions.

Garde ce terminal ouvert pendant la consultation de l'interface.

**Ce que tu retiens :**

Une expérience MLflow regroupe des exécutions ; chaque exécution contient les paramètres, les métriques et éventuellement des fichiers ou des modèles.

## **Étape 3 : Enregistrer des artefacts et le modèle**

Enregistrer autre chose que des nombres : une matrice de confusion et le pipeline entraîné.

Crée `03_artifacts.py` :

Exécute :

```
python 03_artifacts.py
```

Dans l'interface MLflow, ouvre l'exécution `baseline_with_artifact`, puis consulte ses artefacts.

Tu dois pouvoir retrouver la matrice de confusion et le modèle enregistré.

**Quelques notions :**

- **Paramètres :** configuration du modèle, par exemple C=1.
- **Métriques :** résultats numériques, par exemple le F1-score.
- **Artefacts :** fichiers produits pendant l'expérience.
- **Modèle enregistré :** objet réutilisable pour effectuer des prédictions.
- **Signature :** description des entrées et sorties attendues par le modèle.

**Ce que tu remarques :**

Le fichier `confusion_matrix.png` est créé dans le répertoire courant du projet.

MLflow en conserve également une copie dans les artefacts de l'exécution.

## **Étape 4 : Recharger le modèle enregistré**

**Objectif pédagogique :** comprendre qu'un modèle sauvegardé dans MLflow peut être récupéré et utilisé dans un autre script, sans le réentraîner.

Crée `04_load_model.py` :

Exécute :

```
python 04_load_model.py
```

Le F1-score doit correspondre à celui obtenu avec le modèle de l'exécution sélectionnée.

**Important :**

On recharge le pipeline complet, avec son StandardScaler et sa régression logistique. Il ne faut donc pas appliquer une seconde standardisation aux données avant la prédiction (le principe de pipeline).

Cette étape utilise le stockage des modèles associé aux runs MLflow.

Elle ne met pas en place le Model Registry de MLflow, qui constitue une fonctionnalité distincte.

## **Étape 5 : Associer AutoML et MLflow**

Automatiser la recherche d'hyperparamètres, puis conserver chaque essai dans MLflow afin de comparer les modèles.

Nous allons comparer deux algorithmes :

- une régression logistique avec différentes valeurs de C ;
- une forêt aléatoire avec différentes valeurs de `n_estimators` et de `max_depth`.

La recherche utilisera GridSearchCV, une validation croisée à 5 plis et le F1-score comme métrique d'optimisation.

Crée `05_automl_mlflow.py` :

Exécute :

```
python 05_automl_mlflow.py
```

**Qu'as-tu automatisé ?**

- GridSearchCV teste les combinaisons de paramètres et sélectionne la meilleure configuration selon le F1-score moyen de validation croisée.
- MLflow, lui, conserve le résultat de chaque recherche : les paramètres gagnants, la métrique de validation croisée et le pipeline correspondant.

Le terme AutoML désigne ici une automatisation limitée de la sélection d'hyperparamètres et de modèles : ce n'est pas un système AutoML complet qui prendrait en charge toutes les étapes du cycle de vie.

**Attention à l'évaluation :**

Le jeu de test n'intervient pas dans la sélection des hyperparamètres.

Nous le réservons à l'étape suivante, pour évaluer le modèle choisi.

## **Étape 6 : Retrouver et évaluer le meilleur modèle**

Utiliser les résultats enregistrés pour identifier la meilleure exécution, charger son modèle et mesurer ses performances sur le jeu de test.

Crée `06_best_model.py` :

Exécute :

```
python 06_best_model.py
```

Tu obtiens le modèle qui a le meilleur F1-score moyen en validation croisée parmi les exécutions de l'expérience `AutoML_MLflow`, puis ses performances sur le jeu de test.

### **Résultats affichés dans le terminal (capture de la page 6)**

```
Meilleur algorithme : LogisticRegression
Meilleur F1 en CV : 0.984524686809138
Run ID : aa8cfc6c865f40be85dfb5e9e8c7c900

Résultats sur le jeu de test
Accuracy : 0.9736842105263158
F1-score : 0.9793103448275862
```
