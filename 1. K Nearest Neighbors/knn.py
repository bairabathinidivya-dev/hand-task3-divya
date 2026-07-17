"""
K-Nearest Neighbors (KNN) for Handwritten Digit Recognition (MNIST)

Compatible with:
- Python 3.10+
- scikit-learn 1.4+
"""

import pickle
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

from MNIST_Dataset_Loader.mnist_loader import MNIST


def load_data():
    print("Loading MNIST Dataset...")

    mnist = MNIST("./MNIST_Dataset_Loader/dataset/")

    train_images, train_labels = mnist.load_training()
    test_images, test_labels = mnist.load_testing()

    return (
        np.array(train_images),
        np.array(train_labels),
        np.array(test_images),
        np.array(test_labels),
    )


def main():

    X, y, X_test_full, y_test_full = load_data()

    print("Preparing Training and Validation Data...")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.1,
        random_state=42,
        stratify=y,
    )

    print("Training KNN Classifier...")

    start = time.time()

    model = KNeighborsClassifier(
        n_neighbors=5,
        algorithm="auto",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    end = time.time()

    print(f"Training Time: {end-start:.2f} seconds")

    # Save model
    with open("MNIST_KNN.pkl", "wb") as file:
        pickle.dump(model, file)

    print("Model saved as MNIST_KNN.pkl")

    # ---------------- Validation ---------------- #

    print("\nEvaluating Validation Data...")

    val_predictions = model.predict(X_val)

    val_accuracy = accuracy_score(y_val, val_predictions)

    print(f"Validation Accuracy: {val_accuracy:.4f}")

    print("\nClassification Report:\n")
    print(classification_report(y_val, val_predictions))

    cm = confusion_matrix(y_val, val_predictions)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title("Validation Confusion Matrix")
    plt.show()

    # ---------------- Test ---------------- #

    print("\nEvaluating Test Dataset...")

    test_predictions = model.predict(X_test_full)

    test_accuracy = accuracy_score(y_test_full, test_predictions)

    print(f"Test Accuracy: {test_accuracy:.4f}")

    print("\nClassification Report:\n")
    print(classification_report(y_test_full, test_predictions))

    cm_test = confusion_matrix(y_test_full, test_predictions)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_test)
    disp.plot(cmap="Greens")
    plt.title("Test Confusion Matrix")
    plt.show()

    # ---------------- Display Sample Predictions ---------------- #

    print("\nDisplaying Random Predictions...")

    random_indices = np.random.choice(len(X_test_full), 20, replace=False)

    for index in random_indices:

        image = X_test_full[index].reshape(28, 28)

        plt.imshow(image, cmap="gray")

        plt.title(
            f"Original: {y_test_full[index]} | Predicted: {test_predictions[index]}"
        )

        plt.axis("off")

        plt.show()


if __name__ == "__main__":
    main()