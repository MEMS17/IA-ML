# TP final • Tennis de table

Le notebook exécuté contient les figures, les interprétations et la synthèse. Le fichier CSV public `tt_ratings_sample_2000.csv` de [lathise2025](https://github.com/lathise2025/table-tennis-elo-dataset) est fourni sans modification sous [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Les indicateurs dérivés et les graphiques sont produits par le notebook.

## Dans VS Code

Ouvrir ce dossier et choisir le noyau Python de `.venv`. Sur le poste de création, l’environnement est déjà prêt. Sur un nouveau poste Windows avec Python 3.14, ouvrir PowerShell dans le dossier décompressé et exécuter les deux premières commandes avant de sélectionner le noyau.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Utiliser « Exécuter tout ». Le notebook écrit les tableaux, les graphiques et les modèles dans `resultats`. Le script utilise uniquement les fichiers joblib générés localement. Chaque exécution complète ajoute six runs à MLflow.

## Suivi local

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///tp_final.db --host 127.0.0.1 --port 5001 --workers 1
```

Consulter [MLflow](http://127.0.0.1:5001) puis l’expérience Tennis_de_table_final. L’archive de partage exclut l’environnement virtuel et le stockage MLflow propres au poste. Les deux sont reproductibles avec les étapes ci-dessus.
