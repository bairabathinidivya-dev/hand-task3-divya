"""
Train CNN on MNIST
Compatible with:
Python 3.10+
TensorFlow/Keras 2.15+
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from cnn.neural_network import CNN


# ---------------- Command Line Arguments ---------------- #

parser = argparse.ArgumentParser()

parser.add_argument(
    "--epochs",
    type=int,
    default=20,
)

parser.add_argument(
    "--batch_size",
    type=int,
    default=128,
)

args = parser.parse_args()

# ---------------- Load Dataset ---------------- #

print("Loading MNIST Dataset...")

(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Channels Last

X_train = np.expand_dims(X_train, axis=-1)
X_test = np.expand_dims(X_test, axis=-1)

# One-Hot Encoding

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print("Training Images :", X_train.shape)
print("Testing Images  :", X_test.shape)

# ---------------- Build Model ---------------- #

model = CNN.build(
    width=28,
    height=28,
    depth=1,
    total_classes=10,
)

optimizer = SGD(
    learning_rate=0.01,
    momentum=0.9,
    nesterov=True,
)

model.compile(
    optimizer=optimizer,
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ---------------- Callbacks ---------------- #

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    ),

    ModelCheckpoint(
        "mnist_cnn.keras",
        save_best_only=True,
    ),
]

# ---------------- Train ---------------- #

history = model.fit(

    X_train,
    y_train,

    validation_split=0.1,

    epochs=args.epochs,

    batch_size=args.batch_size,

    callbacks=callbacks,

    verbose=1,
)

# ---------------- Evaluate ---------------- #

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1,
)

print(f"\nTest Accuracy : {accuracy*100:.2f}%")
print(f"Test Loss     : {loss:.4f}")

# ---------------- Save Model ---------------- #

model.save("mnist_cnn.keras")

print("Model saved successfully.")

# ---------------- Accuracy Graph ---------------- #

plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"], label="Training")

plt.plot(history.history["val_accuracy"], label="Validation")

plt.title("Model Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.show()

# ---------------- Loss Graph ---------------- #

plt.figure(figsize=(8,5))

plt.plot(history.history["loss"], label="Training")

plt.plot(history.history["val_loss"], label="Validation")

plt.title("Model Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.show()

# ---------------- Sample Predictions ---------------- #

predictions = model.predict(X_test)

random_ids = np.random.choice(len(X_test), 5, replace=False)

for idx in random_ids:

    plt.imshow(X_test[idx].squeeze(), cmap="gray")

    plt.title(
        f"Actual : {np.argmax(y_test[idx])} | Predicted : {np.argmax(predictions[idx])}"
    )

    plt.axis("off")

    plt.show()