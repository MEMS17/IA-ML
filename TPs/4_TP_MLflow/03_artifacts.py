import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt

from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    ConfusionMatrixDisplay
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Cours_MLflow")

X, y = load_breast_cancer(return_X_y=True, as_frame=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

with mlflow.start_run(run_name="baseline_with_artifact"):

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=1, max_iter=2000))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred)

    mlflow.log_param("algorithm", "LogisticRegression")
    mlflow.log_param("C", 1)
    mlflow.log_metric("test_f1", f1)

    # 1. Créer et enregistrer une matrice de confusion
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Matrice de confusion")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.close()

    mlflow.log_artifact("confusion_matrix.png")

    # 2. Enregistrer le modèle et sa signature
    signature = infer_signature(
        X_train,
        model.predict(X_train)
    )

    mlflow.sklearn.log_model(
        sk_model=model,
        name="classifier",
        signature=signature,
        input_example=X_train.head(3)
    )

    print("F1-score :", f1)
    print("Run ID :", mlflow.active_run().info.run_id)
