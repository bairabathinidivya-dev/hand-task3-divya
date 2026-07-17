"""
CNN Model for MNIST Handwritten Digit Recognition
Compatible with TensorFlow 2.15+ / Keras 3
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    Input,
)


class CNN:

    @staticmethod
    def build(
        width=28,
        height=28,
        depth=1,
        total_classes=10,
        saved_weights_path=None,
    ):

        model = Sequential(
            [
                Input(shape=(height, width, depth)),

                # Block 1
                Conv2D(
                    filters=32,
                    kernel_size=(3, 3),
                    padding="same",
                    activation="relu",
                ),
                MaxPooling2D(pool_size=(2, 2)),

                # Block 2
                Conv2D(
                    filters=64,
                    kernel_size=(3, 3),
                    padding="same",
                    activation="relu",
                ),
                MaxPooling2D(pool_size=(2, 2)),

                # Block 3
                Conv2D(
                    filters=128,
                    kernel_size=(3, 3),
                    padding="same",
                    activation="relu",
                ),
                MaxPooling2D(pool_size=(2, 2)),

                Flatten(),

                Dense(256, activation="relu"),
                Dropout(0.5),

                Dense(total_classes, activation="softmax"),
            ]
        )

        if saved_weights_path:
            model.load_weights(saved_weights_path)

        return model


if __name__ == "__main__":

    model = CNN.build()

    model.summary()