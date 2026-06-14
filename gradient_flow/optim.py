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


def heavy_ball(grad, theta0, lr, beta, steps):
    """Polyak momentum: v_{k+1} = beta v_k - lr grad(theta_k), theta_{k+1} = theta_k + v_{k+1}.

    This is the semi-implicit Euler discretization, with time step h, of the
    damped oscillator theta'' + gamma theta' + grad L(theta) = 0, where
    lr = h^2 and beta = 1 - gamma h. See `momentum_to_ode`.
    """
    theta = np.array(theta0, dtype=float)
    v = np.zeros_like(theta)
    path = [theta.copy()]
    for _ in range(steps):
        v = beta * v - lr * grad(theta)
        theta = theta + v
        if not np.all(np.isfinite(theta)) or np.linalg.norm(theta) > 1e12:
            break
        path.append(theta.copy())
    return np.array(path)


def momentum_to_ode(lr, beta):
    """Time step h and damping gamma of the ODE that heavy ball discretizes."""
    h = np.sqrt(lr)
    return h, (1.0 - beta) / h


def losses_along(objective, path):
    return np.array([objective.loss(theta) for theta in path])
