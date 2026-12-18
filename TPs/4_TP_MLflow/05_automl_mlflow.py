
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("AutoML_MLflow")

# 1. Charger les données
X, y = load_breast_cancer(return_X_y=True, as_frame=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 2. Définir les modèles et leurs espaces de recherche
candidates = {
    "LogisticRegression": {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000))
        ]),
        "params": {
            "model__C": [0.1, 1, 10]
        }
    },

    "RandomForest": {
        "pipeline": Pipeline([
            ("model", RandomForestClassifier(random_state=42))
        ]),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10, None]
        }
    }
}

# 3. Lancer la recherche pour chaque algorithme
for algorithm, config in candidates.items():

    search = GridSearchCV(
        estimator=config["pipeline"],
        param_grid=config["params"],
        scoring="f1",
        cv=5,
        n_jobs=-1,
        refit=True
    )

    search.fit(X_train, y_train)

    # 4. Enregistrer le meilleur essai de chaque algorithme
    with mlflow.start_run(run_name=algorithm):

        mlflow.log_param("algorithm", algorithm)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_params(search.best_params_)

        mlflow.log_metric("best_cv_f1", search.best_score_)

        # Enregistrer le meilleur pipeline de la recherche
        mlflow.sklearn.log_model(
            sk_model=search.best_estimator_,
            name="model",
            # Uniquement pour la forêt entraînée ici, avec les arbres locaux.
            skops_trusted_types=["sklearn.tree._tree.Tree"] if algorithm == "RandomForest" else [],
            input_example=X_train.head(3)
        )

        print(f"\nAlgorithme : {algorithm}")
        print("Meilleurs paramètres :", search.best_params_)
        print("Meilleur F1 en CV :", search.best_score_)
        print("Run ID :", mlflow.active_run().info.run_id)
