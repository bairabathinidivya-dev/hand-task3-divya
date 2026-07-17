"""
MNIST Dataset Loader
Compatible with Python 3.10+ and Python 3.12
"""

import os
import struct
from array import array
from typing import List, Tuple


class MNIST:
    """Loads the MNIST dataset from IDX format files."""

    def __init__(self, path: str = "."):
        self.path = path

        self.test_img_fname = "t10k-images-idx3-ubyte"
        self.test_lbl_fname = "t10k-labels-idx1-ubyte"

        self.train_img_fname = "train-images-idx3-ubyte"
        self.train_lbl_fname = "train-labels-idx1-ubyte"

        self.train_images = []
        self.train_labels = []

        self.test_images = []
        self.test_labels = []

    def load_training(self) -> Tuple[List[List[int]], List[int]]:
        """Load training images and labels."""

        images, labels = self.load(
            os.path.join(self.path, self.train_img_fname),
            os.path.join(self.path, self.train_lbl_fname),
        )

        self.train_images = images
        self.train_labels = labels

        return images, labels

    def load_testing(self) -> Tuple[List[List[int]], List[int]]:
        """Load testing images and labels."""

        images, labels = self.load(
            os.path.join(self.path, self.test_img_fname),
            os.path.join(self.path, self.test_lbl_fname),
        )

        self.test_images = images
        self.test_labels = labels

        return images, labels

    @staticmethod
    def load(image_path: str, label_path: str) -> Tuple[List[List[int]], List[int]]:
        """Read IDX image and label files."""

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Label file not found: {label_path}")

        with open(label_path, "rb") as lbl_file:

            magic, size = struct.unpack(">II", lbl_file.read(8))

            if magic != 2049:
                raise ValueError(
                    f"Invalid label file. Expected magic number 2049, got {magic}"
                )

            labels = array("B", lbl_file.read())

        with open(image_path, "rb") as img_file:

            magic, size_images, rows, cols = struct.unpack(
                ">IIII", img_file.read(16)
            )

            if magic != 2051:
                raise ValueError(
                    f"Invalid image file. Expected magic number 2051, got {magic}"
                )

            if size != size_images:
                raise ValueError(
                    "Number of images and labels do not match."
                )

            image_data = array("B", img_file.read())

        image_size = rows * cols

        images = [
            list(image_data[i * image_size:(i + 1) * image_size])
            for i in range(size)
        ]

        return images, list(labels)

    @staticmethod
    def display(image: List[int], width: int = 28, threshold: int = 200) -> str:
        """Display an MNIST image as ASCII."""

        rows = []

        for row in range(0, len(image), width):
            pixels = image[row:row + width]
            rows.append(
                "".join("@" if pixel > threshold else "." for pixel in pixels)
            )

        return "\n".join(rows)


if __name__ == "__main__":

    mnist = MNIST("./dataset")

    train_images, train_labels = mnist.load_training()

    print(f"Training Images : {len(train_images)}")
    print(f"Training Labels : {len(train_labels)}")

    print("\nFirst Image:\n")
    print(mnist.display(train_images[0]))

    print("\nLabel:", train_labels[0])