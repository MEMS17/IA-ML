
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 1. Récupérer l'expérience AutoML
experiment = mlflow.get_experiment_by_name("AutoML_MLflow")

if experiment is None:
    raise RuntimeError(
        "Expérience introuvable. Exécute d'abord 05_automl_mlflow.py."
    )

# 2. Trier les exécutions selon leur F1 moyen en validation croisée
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.best_cv_f1 DESC"],
    max_results=1
)

if runs.empty:
    raise RuntimeError("Aucune exécution trouvée.")

best_run = runs.iloc[0]
run_id = best_run["run_id"]
model_uri = f"runs:/{run_id}/model"

print("Meilleur algorithme :", best_run["params.algorithm"])
print("Meilleur F1 en CV :", best_run["metrics.best_cv_f1"])
print("Run ID :", run_id)

# 3. Recharger le meilleur modèle
model = mlflow.sklearn.load_model(model_uri)

# 4. Recréer le jeu de test, sans l'utiliser pour la sélection
X, y = load_breast_cancer(return_X_y=True, as_frame=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Évaluer le modèle retenu sur le jeu de test
y_pred = model.predict(X_test)

print("\nRésultats sur le jeu de test")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))
