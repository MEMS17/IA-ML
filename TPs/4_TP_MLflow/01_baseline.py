from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# 1. Chargement des données
data = load_breast_cancer(as_frame=True)

X = data.data
y = data.target

# 2. Séparation entraînement / test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Construction du modèle
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=1.0,
        max_iter=2000
    ))
])

# 4. Entraînement
model.fit(X_train, y_train)

# 5. Évaluation
predictions = model.predict(X_test)

print("Accuracy :", accuracy_score(y_test, predictions))
print("F1-score :", f1_score(y_test, predictions))