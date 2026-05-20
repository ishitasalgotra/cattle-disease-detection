import matplotlib.pyplot as plt

# Models
models = [
    "Random Forest",
    "Decision Tree",
    "SVM",
    "AdaBoost"
]

# Example accuracies
accuracies = [
    0.98,
    0.95,
    0.92,
    0.89
]

# Plot graph
plt.figure(figsize=(8, 5))

plt.bar(models, accuracies)

plt.xlabel("Algorithms")

plt.ylabel("Accuracy")

plt.title("Machine Learning Model Comparison")

plt.ylim(0.80, 1.00)

# Show accuracy values
for i, accuracy in enumerate(accuracies):

    plt.text(
        i,
        accuracy + 0.005,
        f"{accuracy:.2f}",
        ha="center"
    )

plt.show()