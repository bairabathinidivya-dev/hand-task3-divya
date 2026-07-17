"""
Support Vector Machine (SVM) for Handwritten Digit Recognition
Compatible with Python 3.10+ and scikit-learn 1.5+
"""

import pickle
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

from MNIST_Dataset_Loader.mnist_loader import MNIST


def load_dataset():
    """Load MNIST dataset."""

    print("Loading MNIST dataset...")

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

    X, y, X_test_full, y_test_full = load_dataset()

    print("Preparing training and validation data...")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.10,
        random_state=42,
        stratify=y,
    )

    print("Training Support Vector Machine...")

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    gamma="scale",
                    C=10,
                ),
            ),
        ]
    )

    start = time.time()
    model.fit(X_train, y_train)
    end = time.time()

    print(f"Training completed in {end-start:.2f} seconds")

    # Save model
    with open("MNIST_SVM.pkl", "wb") as file:
        pickle.dump(model, file)

    print("Model saved successfully.")

    # ---------------- Validation ---------------- #

    validation_predictions = model.predict(X_val)

    validation_accuracy = accuracy_score(
        y_val,
        validation_predictions,
    )

    print(f"\nValidation Accuracy: {validation_accuracy:.4f}")

    print("\nClassification Report\n")
    print(classification_report(y_val, validation_predictions))

    cm = confusion_matrix(y_val, validation_predictions)

    ConfusionMatrixDisplay(
        confusion_matrix=cm
    ).plot(cmap="Blues")

    plt.title("Validation Confusion Matrix")
    plt.show()

    # ---------------- Test ---------------- #

    print("\nEvaluating Test Dataset...")

    test_predictions = model.predict(X_test_full)

    test_accuracy = accuracy_score(
        y_test_full,
        test_predictions,
    )

    print(f"Test Accuracy: {test_accuracy:.4f}")

    print("\nClassification Report\n")
    print(classification_report(y_test_full, test_predictions))

    cm_test = confusion_matrix(
        y_test_full,
        test_predictions,
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm_test
    ).plot(cmap="Greens")

    plt.title("Test Confusion Matrix")
    plt.show()

    # ---------------- Sample Predictions ---------------- #

    random_samples = np.random.choice(
        len(X_test_full),
        15,
        replace=False,
    )

    for index in random_samples:

        image = X_test_full[index].reshape(28, 28)

        plt.imshow(image, cmap="gray")
        plt.axis("off")

        plt.title(
            f"Actual: {y_test_full[index]} | Predicted: {test_predictions[index]}"
        )

        plt.show()


if __name__ == "__main__":
    main()