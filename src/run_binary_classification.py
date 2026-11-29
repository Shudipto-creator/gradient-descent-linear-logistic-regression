"""Binary classification — run the required task.

Task 1 (required): logistic regression on
    ``data/binary_classification_dataset_02.csv`` (an overlapping point
    distribution), producing the decision boundary before/after training and
    the training loss curve.

Figures are written to ``figures/``. Reproducibility: ``random_state=3``,
``test_size=0.2``, ``stratify=y``.

Run from the project root::

    python src/run_binary_classification.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering (no display required)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from models import Logistic_Regression

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 3
TEST_SIZE = 0.2


def plot_decision_boundary(model, scaler, x_test_orig, y_test, title, filename):
    """Scatter the test points and draw the probability=0.5 boundary."""
    plt.figure(figsize=(8, 6))

    plt.scatter(x_test_orig[y_test == 0, 0], x_test_orig[y_test == 0, 1],
                color="red", label="Class 0", alpha=0.7)
    plt.scatter(x_test_orig[y_test == 1, 0], x_test_orig[y_test == 1, 1],
                color="green", label="Class 1", alpha=0.7)

    # Build a grid over the original feature space.
    x1_min, x1_max = x_test_orig[:, 0].min() - 1, x_test_orig[:, 0].max() + 1
    x2_min, x2_max = x_test_orig[:, 1].min() - 1, x_test_orig[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 200),
                           np.linspace(x2_min, x2_max, 200))
    grid = np.c_[xx1.ravel(), xx2.ravel()]
    grid_scaled = scaler.transform(grid)

    probs = model.predict_proba(grid_scaled).reshape(xx1.shape)
    plt.contour(xx1, xx2, probs, levels=[0.5], colors="blue", linewidths=2)

    plt.title(title)
    plt.xlabel("Feature x1")
    plt.ylabel("Feature x2")
    plt.legend()
    plt.grid(True)
    plt.savefig(FIG_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 70)
    print("TASK 1: logistic regression on overlapping dataset_02")
    print("=" * 70)

    data = pd.read_csv(DATA_DIR / "binary_classification_dataset_02.csv")
    x = data[["x1", "x2"]].values
    y = data["y"].values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    model = Logistic_Regression(learning_rate=0.01, no_of_iterations=1500)
    model.initialize_model(x_train, y_train)

    # Plot in the original (un-standardised) feature space.
    x_test_orig = scaler.inverse_transform(x_test)

    plot_decision_boundary(
        model, scaler, x_test_orig, y_test,
        "Logistic Regression Decision Boundary Before Training",
        "bc_task1_before_training.png",
    )

    model.fit()

    print(f"weight w1 = {model.w[0]:.4f}")
    print(f"weight w2 = {model.w[1]:.4f}")
    print(f"bias      = {model.b:.4f}")

    final_loss = model.loss_arry[-1]
    print(f"final binary cross-entropy loss = {final_loss:.4f}")

    test_pred = model.predict(x_test)
    accuracy = float(np.sum(test_pred == y_test) / len(y_test))
    print(f"test accuracy = {accuracy * 100:.2f}%")

    # Loss curve.
    plt.figure(figsize=(8, 5))
    plt.plot(range(len(model.loss_arry)), model.loss_arry,
             color="blue", linewidth=1.5)
    plt.xlabel("Iterations")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title("Training Loss Curve (1500 iterations)")
    plt.grid(True)
    plt.savefig(FIG_DIR / "bc_task1_loss_curve.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    plot_decision_boundary(
        model, scaler, x_test_orig, y_test,
        "Logistic Regression Decision Boundary (After Training)",
        "bc_task1_after_training.png",
    )

    print()
    print("=" * 70)
    print(f"SUMMARY -> w1={model.w[0]:.4f}, w2={model.w[1]:.4f}, "
          f"b={model.b:.4f}, final_loss={final_loss:.4f}, "
          f"accuracy={accuracy * 100:.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
