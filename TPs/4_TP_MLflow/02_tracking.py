import mlflow

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Configuration du stockage local
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Cours_MLflow")

# Données
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Un run = une expérimentation
with mlflow.start_run(run_name="baseline_logistic_regression"):

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=2000
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    # Enregistrer les paramètres
    mlflow.log_param("algorithm", "LogisticRegression")
    mlflow.log_param("C", 1.0)
    mlflow.log_param("max_iter", 2000)
    mlflow.log_param("random_state", 42)

    # Enregistrer les métriques
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_f1", f1)

    print("Run ID :", mlflow.active_run().info.run_id)
    print("Accuracy :", accuracy)
    print("F1-score :", f1)