
# MNIST Digit Classification (LogReg vs SVM)

## Project Description

This project implements handwritten digit classification using the MNIST dataset. The dataset contains 70,000 grayscale images of digits (0–9), each image is 28×28 pixels (flattened into 784 features). The goal is to train machine learning models that can recognize digits written by hand with high accuracy.

## Dataset

* Source: `fetch_openml('mnist_784', version=1)`
* Size: 70,000 images
* Image dimensions: 28×28 (flattened into 784 features)
* Target: Integer digit from 0 to 9 (10 classes)

Quick stats from the code:

```
Total samples: 70000  | Features per sample: 784 (28x28 = 784)
Number of classes: 10 -> [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
```

## Preprocessing

* Used StandardScaler to normalize features (mean≈0, std≈1).
* Applied through a Pipeline before both models (Logistic Regression and SVM).

## Train/Test Split

* Logistic Regression: used `test_size=1000` for quick evaluation.
* SVM: used `test_size=10000` for a larger test set.
  Both use `stratify=y` to keep classes balanced.

## Models

### Logistic Regression

* Settings:

  * `multi_class='multinomial'`
  * `solver='lbfgs'`
  * `max_iter=300`
* Pipeline: `StandardScaler(with_mean=True) -> LogisticRegression`

Results (on 1,000 test samples):

* Test Accuracy: 0.9170 (≈91.7%)
* Classification Report summary:

  * Strong on digits 0, 1, 6
  * Weaker on digits 5, 8, 9
* Confusion Matrix highlights:

  * True 0: 93 correct, 3 predicted as 5, 2 as 8
  * True 1: 110 correct, with few misclassifications (2, 5, 9)
  * True 8: 83 correct, errors spread across 2, 3, 5, 7

### Support Vector Machine (SVM)

* Settings:

  * `SVC(kernel="linear", random_state=42)`
* Pipeline: `StandardScaler(with_mean=True) -> SVC`

Results (on 10,000 test samples):

* Test Accuracy: 0.9256 (≈92.6%)
* Classification Report summary:

  * Balanced performance across classes
  * Very strong on 0, 1, 6
  * Some confusion on 8 and occasionally 5/9
* Confusion Matrix highlights:

  * Most predictions correct along the diagonal
  * Errors mainly between visually similar digits ( 4 vs 9, 3 vs 5)

## Comparison

| Model               | Test Size | Accuracy |
| ------------------- | --------- | -------- |
| Logistic Regression | 1,000     | 0.9170   |
| SVM (linear)        | 10,000    | 0.9256   |

Note: Different test sizes were used. For a completely fair comparison, run both models on the same test set.

## Tools & Libraries

* Python, NumPy
* scikit-learn (`fetch_openml`, `Pipeline`, `StandardScaler`, `LogisticRegression`, `SVC`)
* Matplotlib for visualizations

## How to Run

1. Install requirements:

```
pip install scikit-learn numpy matplotlib
```

2. Run the script or notebook in order:

* Load data
* Split into train/test
* Train Logistic Regression (fit → predict → evaluate)
* Train SVM (fit → predict → evaluate)
* Optionally plot confusion matrices

## Notes

* Logistic Regression serves as a fast baseline (\~91–92% accuracy).
* SVM (linear) achieved slightly better accuracy (\~92.6%) but is slower to train.
* Most errors come from digits that look similar in handwriting.
* For higher accuracy (\~99%), deep learning models such as CNNs are typically used.

## Reproducibility

* Random state set to 42 where applicable.
* Stratified split to maintain class balance.

## Deliverables

* Code to load and preprocess MNIST
* Two models (Logistic Regression and SVM) using Pipelines with StandardScaler
* Accuracy, classification reports, and confusion matrices for both models
* Clear documentation of workflow and results

