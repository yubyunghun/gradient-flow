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


def sgd(stochastic_grad, theta0, lr, steps, seed=0):
    """theta_{k+1} = theta_k - lr * g(theta_k, rng), with g an unbiased gradient estimate.

    Writing g = grad L + xi with Cov(xi) = Sigma / B, one step is
        theta_{k+1} = theta_k - lr grad L(theta_k) - lr xi_k,
    which is the Euler-Maruyama scheme with time step h = lr for the SDE
        d theta = -grad L dt + sqrt(lr Sigma / B) dW.
    The noise term does not vanish as the iterates approach a minimum.
    """
    rng = np.random.default_rng(seed)
    theta = np.array(theta0, dtype=float)
    path = [theta.copy()]
    for _ in range(steps):
        theta = theta - lr * stochastic_grad(theta, rng)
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
