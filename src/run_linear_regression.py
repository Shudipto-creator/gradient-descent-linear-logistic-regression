"""Linear regression — run both required and optional tasks.

Task 1 (required): single-feature regression on
    ``data/linear_regression_dataset_02.csv`` (StudyHours -> ExamScore).

Task 2 (optional): two-feature regression on
    ``data/linear_regression_dataset_03.csv`` (StudyHours + Attendance ->
    ExamScore), with feature standardisation and 3-D plane visualisation.

All figures are written to ``figures/`` and a summary of metrics is printed.
Reproducibility: ``random_state=3``, ``test_size=0.2`` throughout.

Run from the project root::

    python src/run_linear_regression.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering (no display required)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from models import Linear_Regression, mean_squared_error

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 3
TEST_SIZE = 0.2


def plot_1d_fit(x_test, y_test, x_line, y_line, title, filename):
    """Scatter the test points and draw the 1-D regression line."""
    plt.figure(figsize=(8, 5))
    plt.scatter(x_test, y_test, color="red", label="Actual data")
    plt.plot(x_line, y_line, color="blue", label="Regression line")
    plt.title(title)
    plt.xlabel("StudyHours (X)")
    plt.ylabel("ExamScore (Y)")
    plt.legend()
    plt.savefig(FIG_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_loss_curve(loss_history, title, filename):
    """Plot the training loss vs. iteration."""
    plt.figure(figsize=(8, 5))
    plt.plot(range(len(loss_history)), loss_history, color="blue", linewidth=1.5)
    plt.xlabel("Iterations")
    plt.ylabel("Loss (MSE)")
    plt.title(title)
    plt.grid(True)
    plt.savefig(FIG_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_3d_plane(model, x_test, y_test, title, filename):
    """Scatter test points and overlay the fitted 3-D regression plane."""
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(x_test[:, 0], x_test[:, 1], y_test,
               color="red", label="Actual data", alpha=0.8)

    g0 = np.linspace(x_test[:, 0].min(), x_test[:, 0].max(), 30)
    g1 = np.linspace(x_test[:, 1].min(), x_test[:, 1].max(), 30)
    g0_grid, g1_grid = np.meshgrid(g0, g1)
    grid = np.c_[g0_grid.ravel(), g1_grid.ravel()]
    z = model.predict(grid).reshape(g0_grid.shape)

    ax.plot_surface(g0_grid, g1_grid, z, alpha=0.4, color="blue")
    ax.set_title(title)
    ax.set_xlabel("StudyHours (standardized)")
    ax.set_ylabel("Attendance (standardized)")
    ax.set_zlabel("ExamScore")
    ax.legend()
    plt.savefig(FIG_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def task1():
    """Required: single-feature regression on dataset_02."""
    print("=" * 70)
    print("TASK 1: single-feature linear regression (dataset_02)")
    print("=" * 70)

    data = pd.read_csv(DATA_DIR / "linear_regression_dataset_02.csv")
    x = data.iloc[:, [0]].values   # StudyHours
    y = data.iloc[:, 1].values     # ExamScore

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = Linear_Regression(learning_rate=0.001, no_of_iterations=500)
    model.initialize_model(x_train, y_train)

    # Before training
    x_line = np.linspace(x_test.min(), x_test.max(), 100).reshape(-1, 1)
    plot_1d_fit(x_test, y_test, x_line, model.predict(x_line),
                "Linear Regression Fit on Test Data (Before Training)",
                "lr_task1_before_training.png")

    model.fit()

    print(f"weight = {model.w[0]:.2f}")
    print(f"bias   = {model.b:.2f}")

    final_train_loss = model.loss_arry[-1]
    test_pred = model.predict(x_test)
    test_mse = mean_squared_error(y_test, test_pred)
    print(f"final training MSE = {final_train_loss:.4f}")
    print(f"test MSE           = {test_mse:.4f}")

    plot_loss_curve(model.loss_arry, "Training Loss Curve (500 iterations)",
                    "lr_task1_loss_curve.png")

    x_line = np.linspace(x_test.min(), x_test.max(), 100).reshape(-1, 1)
    plot_1d_fit(x_test, y_test, x_line, model.predict(x_line),
                "Linear Regression Fit on Test Data (After Training)",
                "lr_task1_after_training.png")

    return {
        "weight": round(float(model.w[0]), 2),
        "bias": round(float(model.b), 2),
        "final_train_mse": round(final_train_loss, 4),
        "test_mse": round(test_mse, 4),
    }


def task2():
    """Optional: two-feature regression on dataset_03 with standardisation."""
    print()
    print("=" * 70)
    print("TASK 2 (OPTIONAL): two-feature linear regression (dataset_03)")
    print("=" * 70)

    data = pd.read_csv(DATA_DIR / "linear_regression_dataset_03.csv")
    x = data[["StudyHours", "Attendance"]].values
    y = data["ExamScore"].values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Standardise: StudyHours (~1-12) and Attendance (~60-100) differ by ~10x
    # in scale, which would otherwise slow gradient descent substantially.
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    model = Linear_Regression(learning_rate=0.01, no_of_iterations=500)
    model.initialize_model(x_train_s, y_train)

    plot_3d_plane(model, x_test_s, y_test,
                  "2-Feature Regression Plane (Before Training)",
                  "lr_task2_before_training_3d.png")

    model.fit()

    print(f"w1 (StudyHours)  = {model.w[0]:.4f}")
    print(f"w2 (Attendance)  = {model.w[1]:.4f}")
    print(f"bias             = {model.b:.4f}")

    final_train_loss = model.loss_arry[-1]
    test_pred = model.predict(x_test_s)
    test_mse = mean_squared_error(y_test, test_pred)
    print(f"final training MSE = {final_train_loss:.4f}")
    print(f"test MSE           = {test_mse:.4f}")

    plot_loss_curve(model.loss_arry,
                    "Training Loss Curve (2 features, 500 iterations)",
                    "lr_task2_loss_curve.png")

    plot_3d_plane(model, x_test_s, y_test,
                  "2-Feature Regression Plane (After Training)",
                  "lr_task2_after_training_3d.png")

    # Predicted vs actual scatter as an extra quality check.
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, test_pred, color="blue", alpha=0.7)
    lims = [min(y_test.min(), test_pred.min()),
            max(y_test.max(), test_pred.max())]
    plt.plot(lims, lims, "r--", label="y = x (perfect fit)")
    plt.xlabel("Actual ExamScore")
    plt.ylabel("Predicted ExamScore")
    plt.title("Predicted vs Actual (2-Feature Model)")
    plt.legend()
    plt.grid(True)
    plt.savefig(FIG_DIR / "lr_task2_pred_vs_actual.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "w1": round(float(model.w[0]), 4),
        "w2": round(float(model.w[1]), 4),
        "bias": round(float(model.b), 4),
        "final_train_mse": round(final_train_loss, 4),
        "test_mse": round(test_mse, 4),
    }


if __name__ == "__main__":
    results = {"lr_task1": task1(), "lr_task2": task2()}
    print()
    print("=" * 70)
    print("SUMMARY (linear regression)")
    print("=" * 70)
    for name, metrics in results.items():
        print(name, "->", metrics)
