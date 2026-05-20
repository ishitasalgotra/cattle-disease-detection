import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

# Load dataset
df = pd.read_csv("dataset/Training.csv")

# Features and labels
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Models dictionary
models = {

    "Random Forest": RandomForestClassifier(),

    "Decision Tree": DecisionTreeClassifier(),

    "SVM": SVC(),

    "AdaBoost": AdaBoostClassifier()
}

best_accuracy = 0
best_model = None

print("\nMODEL COMPARISON RESULTS\n")

# Train and evaluate models
for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print(f"{name}: {accuracy:.4f}")

    # Save best model
    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

# Save best model
joblib.dump(
    best_model,
    "models/symptom_model.pkl"
)

print("\nBest model saved successfully!")