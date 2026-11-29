"""From-scratch linear and logistic regression models with gradient descent.

Both models implement the training loop manually (no `scikit-learn` estimators)
to illustrate the mechanics of gradient descent, exactly as required by the
course assignment. The classes are kept faithful to the provided notebooks.

Implements
----------
Linear_Regression  : multi-feature least-squares regression via gradient descent.
Logistic_Regression: binary classification via logistic regression + gradient
                     descent, with binary cross-entropy loss.
"""

import numpy as np


class Linear_Regression:
    """Ordinary least-squares regression trained with full-batch gradient descent.

    Parameters
    ----------
    learning_rate : float
        Step size for gradient descent.
    no_of_iterations : int
        Number of full-batch gradient-descent updates.
    """

    def __init__(self, learning_rate: float, no_of_iterations: int):
        self.learning_rate = learning_rate
        self.no_of_iterations = no_of_iterations
        self.loss_arry: list[float] = []

    def initialize_model(self, x, y) -> None:
        """Store the training data and initialise weights to zero."""
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.m, self.n = self.x.shape
        self.w = np.zeros(self.n)
        self.b = 0.0

    def fit(self) -> None:
        """Run ``no_of_iterations`` gradient-descent updates."""
        for _ in range(self.no_of_iterations):
            self.update_weight()

    def update_weight(self) -> None:
        """Perform a single gradient-descent step and record the MSE loss."""
        y_prediction = self.predict(self.x)

        dw = (2 / self.m) * np.dot(self.x.T, (y_prediction - self.y))
        db = (2 / self.m) * np.sum(y_prediction - self.y)

        loss = np.mean((y_prediction - self.y) ** 2)
        self.loss_arry.append(loss)

        self.w -= self.learning_rate * dw
        self.b -= self.learning_rate * db

    def predict(self, x) -> np.ndarray:
        """Return predictions ``x @ w + b``."""
        return np.asarray(x, dtype=float).dot(self.w) + self.b


class Logistic_Regression:
    """Binary logistic regression trained with full-batch gradient descent.

    Parameters
    ----------
    learning_rate : float
        Step size for gradient descent.
    no_of_iterations : int
        Number of full-batch gradient-descent updates.
    """

    def __init__(self, learning_rate: float, no_of_iterations: int):
        self.learning_rate = learning_rate
        self.no_of_iterations = no_of_iterations
        self.loss_arry: list[float] = []

    @staticmethod
    def sigmoid(z) -> np.ndarray:
        """Numerically stable sigmoid (clipped to avoid overflow)."""
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def initialize_model(self, x, y) -> None:
        """Store the training data and initialise small random weights."""
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=int)
        self.m, self.n = self.x.shape

        np.random.seed(0)  # fixed seed for reproducibility
        self.w = np.random.randn(self.n) * 0.01
        self.b = 0.0

    def fit(self) -> None:
        """Run ``no_of_iterations`` gradient-descent updates."""
        for _ in range(self.no_of_iterations):
            self.update_weight()

    def update_weight(self) -> None:
        """Perform a single gradient-descent step and record the BCE loss."""
        y_prediction = self.sigmoid(np.dot(self.x, self.w) + self.b)

        dw = (1 / self.m) * np.dot(self.x.T, (y_prediction - self.y))
        db = (1 / self.m) * np.sum(y_prediction - self.y)

        # Clip to avoid log(0) when computing the cross-entropy loss.
        epsilon = 1e-15
        y_prediction = np.clip(y_prediction, epsilon, 1 - epsilon)

        loss = -np.mean(
            self.y * np.log(y_prediction)
            + (1 - self.y) * np.log(1 - y_prediction)
        )
        self.loss_arry.append(loss)

        self.w -= self.learning_rate * dw
        self.b -= self.learning_rate * db

    def predict_proba(self, x) -> np.ndarray:
        """Return the probability of belonging to class 1."""
        x = np.asarray(x, dtype=float)
        return self.sigmoid(np.dot(x, self.w) + self.b)

    def predict(self, x) -> np.ndarray:
        """Return hard class labels (0 or 1) at the 0.5 threshold."""
        return (self.predict_proba(x) >= 0.5).astype(int)


def mean_squared_error(y_true, y_pred) -> float:
    """Mean squared error between ground-truth and predicted values."""
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))
