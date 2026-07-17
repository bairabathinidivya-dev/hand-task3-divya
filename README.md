# Handwritten Digit Recognition using Machine Learning and Deep Learning

A Python project that recognizes handwritten digits (0–9) using Machine Learning and Deep Learning algorithms trained on the MNIST dataset.

## Features

- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Random Forest Classifier
- Convolutional Neural Network (CNN)
- Confusion Matrix visualization
- Classification Report
- Model saving and loading
- Compatible with modern Python and TensorFlow

---

## Technologies Used

- Python 3.10+
- TensorFlow / Keras 2.15+
- Scikit-learn 1.5+
- NumPy
- Matplotlib
- OpenCV (optional)

---

## Project Structure

```
Handwritten-Digit-Recognition/
│
├── 1. K Nearest Neighbors/
├── 2. SVM/
├── 3. Random Forest Classifier/
├── CNN_Keras/
├── MNIST_Dataset_Loader/
├── Outputs/
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Handwritten-Digit-Recognition.git

cd Handwritten-Digit-Recognition
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Requirements

```
Python >= 3.10

tensorflow>=2.15

keras>=3.0

scikit-learn>=1.5

numpy>=2.0

matplotlib>=3.8

opencv-python>=4.10
```

---

## Dataset

### Machine Learning Algorithms

Download the MNIST dataset from:

http://yann.lecun.com/exdb/mnist/

Place the files inside:

```
MNIST_Dataset_Loader/
    dataset/
        train-images-idx3-ubyte
        train-labels-idx1-ubyte
        t10k-images-idx3-ubyte
        t10k-labels-idx1-ubyte
```

---

### CNN

The CNN implementation automatically downloads the MNIST dataset using:

```python
tensorflow.keras.datasets.mnist
```

No manual download is required.

---

## Running the Project

### KNN

```bash
cd "1. K Nearest Neighbors"

python knn.py
```

---

### SVM

```bash
cd "2. SVM"

python svm.py
```

---

### Random Forest

```bash
cd "3. Random Forest Classifier"

python random_forest.py
```

---

### CNN

```bash
cd CNN_Keras

python train.py
```

---

## Saving the CNN Model

The trained model is automatically saved as:

```
mnist_cnn.keras
```

To load the saved model:

```python
from tensorflow.keras.models import load_model

model = load_model("mnist_cnn.keras")
```

---

## Expected Accuracy

| Algorithm | Accuracy |
|------------|----------|
| K-Nearest Neighbors | 96–98% |
| Support Vector Machine | 98–99% |
| Random Forest | 96–98% |
| CNN | 99%+ |

Actual accuracy depends on the hardware, TensorFlow version, and training parameters.

---

## Sample Output

The project displays:

- Predicted digit
- Original digit
- Confusion Matrix
- Classification Report
- Training Accuracy
- Validation Accuracy
- Test Accuracy

---

## Future Improvements

- Data Augmentation
- Transfer Learning
- CNN Hyperparameter Tuning
- GUI for Digit Recognition
- Real-time Webcam Recognition
- Model Deployment with Flask or Streamlit

---

## Author

Developed using Python, Scikit-learn, TensorFlow, and Keras.

---

## License

This project is released under the MIT License.

---

## Acknowledgements

- MNIST Dataset
- TensorFlow
- Keras
- Scikit-learn
- OpenCV