
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Retrouver l'expérience
experiment = mlflow.get_experiment_by_name("Cours_MLflow")

if experiment is None:
    raise RuntimeError(
        "Expérience introuvable. Exécute d'abord 03_artifacts.py."
    )

# Retrouver la dernière exécution qui contient le modèle
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="attributes.run_name = 'baseline_with_artifact'",
    order_by=["attributes.start_time DESC"],
    max_results=1
)

if runs.empty:
    raise RuntimeError(
        "Aucune exécution trouvée. Exécute d'abord 03_artifacts.py."
    )

run_id = runs.iloc[0]["run_id"]
model_uri = f"runs:/{run_id}/classifier"

# Charger le pipeline enregistré
model = mlflow.sklearn.load_model(model_uri)

# Tester le modèle rechargé sur le même protocole de test
X, y = load_breast_cancer(return_X_y=True, as_frame=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

y_pred = model.predict(X_test)

print("Run ID :", run_id)
print("F1-score du modèle rechargé :", f1_score(y_test, y_pred))
