import matplotlib.pyplot as plt

models = [
    "Random Forest",
    "Decision Tree",
    "SVM",
    "KNN"
]

accuracies = [
    0.98,
    0.95,
    0.92,
    0.89
]

plt.figure(figsize=(8,5))

plt.bar(models, accuracies)

plt.xlabel("Algorithms")

plt.ylabel("Accuracy")

plt.title("Model Comparison")

plt.show()