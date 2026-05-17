"""Optimizers that record the full path they take through parameter space."""

import numpy as np


def gradient_descent(grad, theta0, lr, steps):
    """theta_{k+1} = theta_k - lr * grad(theta_k).

    Returns an array of shape (k + 1, d) holding every iterate. If the
    iterates blow up (an unstable step size), the path stops early.
    """
    theta = np.array(theta0, dtype=float)
    path = [theta.copy()]
    for _ in range(steps):
        theta = theta - lr * grad(theta)
        if not np.all(np.isfinite(theta)) or np.linalg.norm(theta) > 1e12:
            break
        path.append(theta.copy())
    return np.array(path)


def losses_along(objective, path):
    return np.array([objective.loss(theta) for theta in path])
