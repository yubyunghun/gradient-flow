"""Check analytic gradients against finite differences.

Taylor's theorem in several variables gives, for a unit direction v,
    L(theta + eps v) = L + eps grad.v + eps^2/2 v^T H v + O(eps^3).
Subtracting the expansions at +eps and -eps cancels the even terms, so the
central difference (L(theta + eps v) - L(theta - eps v)) / (2 eps) matches the
directional derivative grad.v with error O(eps^2), while the one-sided forward
difference only reaches O(eps). Floating point roundoff adds an error of
order machine_eps / eps, so each method has a best step size.
"""

import numpy as np


def relative_error(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    denom = max(np.linalg.norm(a) + np.linalg.norm(b), 1e-300)
    return np.linalg.norm(a - b) / denom


def numerical_gradient(loss, theta, eps=1e-6):
    """Central-difference gradient, one coordinate at a time."""
    theta = np.asarray(theta, float)
    grad = np.empty_like(theta)
    step = np.zeros_like(theta)
    for i in range(theta.size):
        step[i] = eps
        grad[i] = (loss(theta + step) - loss(theta - step)) / (2 * eps)
        step[i] = 0.0
    return grad


def check_gradient(objective, theta, eps=1e-6):
    """Relative error between the analytic and numerical gradient."""
    return relative_error(objective.grad(theta), numerical_gradient(objective.loss, theta, eps))


def directional_derivative_error(objective, theta, v, eps, method="central"):
    """|finite difference along v - grad.v| for one step size."""
    v = v / np.linalg.norm(v)
    exact = objective.grad(theta) @ v
    if method == "central":
        approx = (objective.loss(theta + eps * v) - objective.loss(theta - eps * v)) / (2 * eps)
    elif method == "forward":
        approx = (objective.loss(theta + eps * v) - objective.loss(theta)) / eps
    else:
        raise ValueError(method)
    return abs(approx - exact)
