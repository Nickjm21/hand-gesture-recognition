"""Train a one-vs-all regularized logistic-regression gesture classifier.

Each gesture class gets its own logistic-regression model, fitted by
minimizing the regularized cross-entropy cost with SciPy's TNC
(truncated Newton) optimizer:
https://en.wikipedia.org/wiki/Truncated_Newton_method

Features are the 60-d landmark vectors produced by
``landmarks.landmarks_to_features``. Run with ``--save`` to overwrite the
stored model.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .landmarks import NUM_FEATURES, sigmoid

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_PATH = DATA_DIR / "gestures.csv"
MODEL_PATH = DATA_DIR / "model.csv"

NUM_LABELS = 3
LAMBDA = 0.1  # L2 regularization strength
MAX_FUN = 400  # max objective evaluations per class (TNC stopping criterion)


def cost(theta, X, y, lambda_):
    """Return the regularized logistic-regression cost and its gradient.

    The bias term ``theta[0]`` is excluded from regularization.
    """
    m = y.shape[0]
    h = sigmoid(X.dot(theta))

    reg = lambda_ / (2 * m) * np.sum(theta[1:] ** 2)
    J = (1 / m) * (-y.dot(np.log(h)) - (1 - y).dot(np.log(1 - h))) + reg

    theta_reg = theta.copy()
    theta_reg[0] = 0
    grad = (1 / m) * (h - y).dot(X) + (lambda_ / m) * theta_reg
    return J, grad


def one_vs_all(X, y, num_labels, lambda_):
    """Fit one logistic-regression classifier per label and stack the weights."""
    n = X.shape[1]
    all_theta = np.zeros((num_labels, n))
    for i in range(num_labels):
        init_theta = np.zeros(n)
        result = minimize(
            cost,
            init_theta,
            args=(X, (y == i + 1).astype(float), lambda_),
            jac=True,
            method="TNC",
            options={"maxfun": MAX_FUN},
        )
        all_theta[i] = result.x
    return all_theta


def load_dataset(path):
    """Load samples, keeping only labelled rows and prepending a bias column."""
    data = np.loadtxt(path, delimiter=",")
    data = data[data[:, NUM_FEATURES] > 0]  # drop unlabelled/empty rows
    X = data[:, :NUM_FEATURES]
    y = data[:, NUM_FEATURES]
    X = np.column_stack((np.ones(X.shape[0]), X))  # bias term
    return X, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        action="store_true",
        help=f"overwrite the trained model at {MODEL_PATH}",
    )
    args = parser.parse_args()

    X, y = load_dataset(DATA_PATH)
    theta = one_vs_all(X, y, NUM_LABELS, LAMBDA)

    scores = sigmoid(X.dot(theta.T))
    predictions = scores.argmax(axis=1) + 1
    accuracy = np.mean(predictions == y) * 100
    print(f"Training accuracy: {accuracy:.1f}% on {len(y)} samples")

    if args.save:
        np.savetxt(MODEL_PATH, theta, delimiter=",")
        print(f"Saved model to {MODEL_PATH}")
    else:
        print("Dry run — pass --save to overwrite the model file.")


if __name__ == "__main__":
    main()
