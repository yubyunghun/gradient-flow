"""Small synthetic datasets, generated with NumPy only."""

import numpy as np


def two_moons(n=200, noise=0.1, seed=0):
    """Two interleaving half circles. Returns X (n, 2) centered, y (n,) in {0, 1}."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    n2 = n - n1
    t1 = rng.uniform(0.0, np.pi, n1)
    t2 = rng.uniform(0.0, np.pi, n2)
    upper = np.column_stack([np.cos(t1), np.sin(t1)])
    lower = np.column_stack([1.0 - np.cos(t2), 0.5 - np.sin(t2)])
    X = np.vstack([upper, lower]) + noise * rng.standard_normal((n, 2))
    y = np.concatenate([np.zeros(n1, dtype=int), np.ones(n2, dtype=int)])
    perm = rng.permutation(n)
    X = X[perm] - X.mean(axis=0)
    return X, y[perm]


def sine_regression(n=100, noise=0.1, seed=0):
    """y = sin(x) + noise on x in [-pi, pi]. Returns X (n, 1), y (n, 1)."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(-np.pi, np.pi, n))
    y = np.sin(x) + noise * rng.standard_normal(n)
    return x[:, None], y[:, None]


def linear_regression(n=100, d=2, condition=10.0, noise=0.1, seed=0):
    """Linear data whose design matrix has a chosen condition number.

    The columns of X are scaled so that the Hessian of the least-squares loss,
    H = X^T X / n, has eigenvalues spread over a factor of roughly `condition`.
    Returns X (n, d), y (n,), w_true (d,).
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, d))
    Q, _ = np.linalg.qr(Z)  # orthonormal columns
    R, _ = np.linalg.qr(rng.standard_normal((d, d)))  # random rotation of the feature space
    scales = np.sqrt(np.geomspace(condition, 1.0, d))
    X = np.sqrt(n) * (Q * scales) @ R.T  # X^T X / n = R diag(scales^2) R^T
    w_true = rng.standard_normal(d)
    y = X @ w_true + noise * rng.standard_normal(n)
    return X, y, w_true
