# Chapter 3-3 · Classification & Regression — Code Practice

A from-scratch implementation of **linear regression** and **logistic regression**
with gradient descent, for the *Introduction to AI* course (Chapter 3-3, "Classification
& Regression"). Both models are written by hand in NumPy — no `scikit-learn` estimators —
to illustrate exactly how gradient descent works under the hood.

> **Author:** ROY SUDIPTA · **Student ID:** 20243120070

---

## Contents

```
├── data/          # 5 CSV datasets (regression + classification)
├── notebooks/     # Original provided Jupyter notebooks (baseline)
├── src/           # Clean, reusable model + runner scripts
│   ├── models.py                    # Linear_Regression & Logistic_Regression classes
│   ├── run_linear_regression.py     # Task 1 (required) + Task 2 (optional)
│   └── run_binary_classification.py # Task 1 (required)
├── figures/       # 10 result plots (before-training / loss / after-training)
└── report/        # Final report (PDF)
```

## Tasks

| Task | Status | Description |
|------|--------|-------------|
| **Linear Regression — Task 1** | ✅ Required | Single-feature regression (`StudyHours → ExamScore`) on `linear_regression_dataset_02.csv`. |
| **Linear Regression — Task 2** | ✅ Optional | Two-feature regression (`StudyHours + Attendance → ExamScore`) with feature standardisation and 3-D plane visualisation. |
| **Binary Classification — Task 1** | ✅ Required | Logistic regression on the overlapping dataset `binary_classification_dataset_02.csv`. |
| **Binary Classification — Task 2** | ✅ Required (text) | Written explanation of why a linear boundary fails on overlapping data — included in the report PDF. |

## Results at a glance

| Task | Key result |
|------|------------|
| Linear Regression Task 1 | `w = 8.19`, `b = 7.68`, test **MSE = 207.96** |
| Linear Regression Task 2 | `w1 = 13.81`, `w2 = 4.27`, `b = 67.62`, test **MSE = 3.30** (−98.4%) |
| Binary Classification Task 1 | `w1 = 0.956`, `w2 = 0.599`, test **accuracy = 62.50%** (loss 0.54) |

The two-feature model drops the test error by ~98% compared to the single-feature model,
illustrating how a well-chosen extra feature beats a more complex model.

## Getting started

### Requirements

- Python 3.10–3.12
- Dependencies in `requirements.txt`

```bash
pip install -r requirements.txt
```

### Run the experiments

From the project root:

```bash
# Linear regression (Task 1 + optional Task 2)
python src/run_linear_regression.py

# Binary classification (Task 1)
python src/run_binary_classification.py
```

All figures are written to `figures/`, and the numeric results are printed to stdout.

### Reproducibility

Every experiment is deterministic:
- `random_state = 3` and `test_size = 0.2` for all train/test splits.
- Classification additionally uses `stratify=y` to preserve the class ratio.
- Logistic-regression weights use a fixed `np.random.seed(0)`.

Re-running any script reproduces the exact numbers reported above.

## The models

Both models are implemented in `src/models.py`:

- **`Linear_Regression`** — multi-feature least-squares fit via full-batch gradient descent
  (mean squared error loss).
- **`Logistic_Regression`** — binary classification via gradient descent on the
  binary cross-entropy loss, with a numerically stable sigmoid.

## Report

The full write-up (with all figures, tables, and the Task 2 explanation) is in
`report/REPORT.pdf`.
