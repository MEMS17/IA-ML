# TP 4 • Suivre et comparer des modèles avec MLflow

L’objectif est de retrouver les réglages, les scores et le pipeline entraîné après la fermeture du terminal. Les données intégrées à scikit-learn proviennent de `load_breast_cancer`. Les 569 observations comportent 30 mesures numériques. Le découpage stratifié avec la graine 42 réserve 455 observations à l’entraînement et 114 au test.

## Reproduire les étapes

Ouvrir PowerShell dans ce dossier. Les commandes utilisent directement le Python de l’environnement local. Sur un autre poste, créer d’abord l’environnement avec `python -m venv .venv` puis lancer `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

```powershell
.\.venv\Scripts\python.exe 01_baseline.py
1..3 | ForEach-Object { .\.venv\Scripts\python.exe 02_tracking.py }
.\.venv\Scripts\python.exe 03_artifacts.py
.\.venv\Scripts\python.exe 04_load_model.py
.\.venv\Scripts\python.exe 05_automl_mlflow.py
.\.venv\Scripts\python.exe 06_best_model.py
```

Pour consulter les résultats déjà enregistrés, seule cette commande est nécessaire si le serveur est arrêté.

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
```

Ouvrir [MLflow en local](http://127.0.0.1:5000). Les métadonnées sont dans `mlflow.db`. Conserver aussi `mlruns` pour retrouver les fichiers. Relancer les entraînements ajoute de nouvelles exécutions.

## Du premier score au modèle réutilisable

1. La régression logistique avec C = 1 et standardisation obtient 98,25 % d’accuracy et 98,61 % de F1. Le terminal affiche ces valeurs sans les associer durablement au modèle.
2. Dans `Cours_MLflow`, les trois runs de suivi ont des identifiants distincts et les mêmes scores. Les données, le découpage et les réglages restent identiques.
3. Le run `a97b46ff7d764febaf74ea505628547c` conserve la [matrice de confusion initiale](confusion_matrix.png), le pipeline `classifier`, sa signature et trois exemples d’entrée.
4. Le rechargement du pipeline donne à nouveau 98,61 % de F1 sans nouvel entraînement. Le scaler appris est déjà inclus. Le modèle est rattaché au run sans utilisation du Model Registry.

## Comparaison dans AutoML_MLflow

GridSearchCV compare neuf configurations sur cinq plis, soit 45 ajustements, puis réentraîne le gagnant de chaque famille sur les 455 observations. MLflow conserve un run par recherche et son meilleur pipeline.

| Modèle | Réglages testés | Réglage retenu | F1 moyen en validation |
|---|---|---|---|
| Régression logistique | C parmi 0,1, 1 et 10 | C = 0,1 | 98,45 % |
| Forêt aléatoire | 100 ou 200 arbres, profondeur 5, 10 ou illimitée | 200 arbres, profondeur 10 | 96,84 % |

La régression logistique devance la forêt de 1,61 point en validation. Le script 06 recharge le run `bea696bd637f4efcbc9b355db448b206`. Sur le test, il classe correctement **111 observations sur 114**, soit **97,37 % d’accuracy** et **97,93 % de F1**. Le F1 concerne la classe 1, « bénin ». Pour analyser les erreurs sur la classe « malin », il faudrait mesurer aussi son rappel.

Le premier modèle classe correctement 112 observations. Une seule décision explique l’écart d’accuracy. Le meilleur score moyen sur cinq plis ne garantit pas la première place sur un échantillon précis. Revenir à C = 1 à partir du test ferait intervenir ce jeu dans la sélection. Le test ayant déjà servi à illustrer la baseline, une confirmation indépendante demanderait de nouvelles observations.

## Notes de reproduction

Exécution sous Python 3.14.2. Le paramètre C du sujet fonctionne dans la version installée malgré un avertissement de dépréciation. Le premier enregistrement de la forêt a échoué au contrôle de sérialisation. Le script 05 autorise uniquement le type supplémentaire `sklearn.tree._tree.Tree` pour la forêt entraînée localement. Le nouvel essai a abouti. Le script 06 ignore les runs en échec.
