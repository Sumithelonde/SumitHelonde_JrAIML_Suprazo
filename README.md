# Handwritten Digit Classification using Logistic Regression & SVM

**Author:** Sumit Helonde  
**Notebook:** `SumitHelonde_JrAIML_SuPrazo.ipynb`  
**Domain:** Machine Learning / Computer Vision  
**Level:** Junior AI/ML

---

## Overview

This project demonstrates **handwritten digit classification** using two supervised machine learning algorithms — **Logistic Regression** and **Support Vector Machine (SVM/SVC)** — applied to the classic **scikit-learn Digits dataset**.

The notebook walks through the full ML pipeline: data loading, exploration, visualization, model training, evaluation, and prediction visualization.

---

## Dataset

| Property | Details |
|---|---|
| Source | `sklearn.datasets.load_digits` |
| Total Samples | 1,797 |
| Features | 64 (8×8 grayscale pixel values, flattened) |
| Target Classes | 10 (digits 0–9) |
| Feature Range | 0.0 – 16.0 (pixel intensity) |

Each sample is an 8×8 image of a handwritten digit stored as a 64-dimensional feature vector.

---

## Dependencies

```python
from sklearn.datasets import load_digits
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from matplotlib import pyplot as plt
import seaborn as sns
```

Install dependencies via:
```bash
pip install scikit-learn matplotlib seaborn
```

**Python Version:** 3.10.11

---

## Project Structure

```
SumitHelonde_JrAIML_SuPrazo.ipynb
│
├── 1. Logistic Regression
│   ├── Dataset Loading
│   ├── Data Visualization (matshow, pixel arrays)
│   ├── Train/Test Split (80/20)
│   ├── Model Training (LogisticRegression)
│   ├── Prediction Visualization (5 test samples)
│   └── Accuracy Evaluation
│
└── 2. Support Vector Machine (SVC)
    ├── Model Training (SVC with RBF kernel)
    ├── Prediction Visualization (5 test samples)
    └── Accuracy Evaluation → 98.61%
```

---

## Methodology

### 1. Data Preprocessing & Split

```python
X = digit['data']   # shape: (1797, 64)
y = digit['target'] # shape: (1797,)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

- **Training samples:** ~1,437  
- **Test samples:** ~360  
- No feature scaling/normalization was applied (see Known Issues below)

---

### 2. Logistic Regression

```python
model = LogisticRegression()
model.fit(X_train, y_train)
```

> ⚠️ **ConvergenceWarning:** The lbfgs solver failed to converge after 100 iterations. The model's accuracy may be suboptimal as a result. This is a known issue when data is not scaled and `max_iter` is left at its default.

---

### 3. Support Vector Machine (SVC)

```python
model = SVC()
model.fit(X_train, y_train)
```

- **Kernel:** RBF (default)  
- **C:** 1.0 (default)  
- **Test Accuracy: 98.61%**

---

## Results

| Model | Test Accuracy | Notes |
|---|---|---|
| Logistic Regression | Not converged properly | ConvergenceWarning raised; results unreliable |
| SVM (SVC, RBF kernel) | **98.61%** | Fully converged; strong performance |

---

## Visualizations

- **Digit image display** using `plt.matshow()` for individual samples
- **Prediction vs Actual** plots for 5 test samples (both models)
- **Pixel array inspection** for raw feature values

---

## Known Issues & Recommendations

| Issue | Impact | Fix |
|---|---|---|
| No feature scaling/normalization | Logistic Regression does not converge | Apply `StandardScaler` before fitting |
| `max_iter=100` (default) for LR | Premature solver stop | Set `max_iter=1000` or higher |
| No confusion matrix | Hard to identify which digits are misclassified | Add `confusion_matrix` and `classification_report` |
| No cross-validation | Accuracy may be split-dependent | Use `cross_val_score` for robust evaluation |
| No hyperparameter tuning | SVM uses default params | Use `GridSearchCV` for optimal C and kernel |

---

## How to Run

1. Clone or download the notebook.
2. Install dependencies:
   ```bash
   pip install scikit-learn matplotlib seaborn jupyter
   ```
3. Launch Jupyter:
   ```bash
   jupyter notebook SumitHelonde_JrAIML_SuPrazo.ipynb
   ```
4. Run all cells sequentially.

---

## References

- [Scikit-learn Digits Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [Logistic Regression – sklearn docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [SVC – sklearn docs](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)
