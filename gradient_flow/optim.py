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


def newton(grad, hess, theta0, steps, damping=0.0, saddle_free=False, lr=1.0, tol=1e-13):
    """Newton's method: solve H(theta_k) p = -grad L(theta_k), then theta_{k+1} = theta_k + lr p.

    The step minimizes the local quadratic (second-order Taylor) model. In the
    eigenbasis of H the solve is a division, p_i = -g_i / lambda_i, so every
    direction is rescaled by its own curvature and the condition number drops
    out. Near a nondegenerate minimum the error squares at each step
    (quadratic convergence).

    Plain Newton jumps to the critical point of the model, which may be a
    saddle. The saddle-free variant (Dauphin et al., 2014) divides by
    |lambda_i| instead, so it moves downhill along negative curvature.
    `damping` adds a constant to the eigenvalues (Levenberg-style), which
    keeps the step finite in flat directions.
    """
    theta = np.array(theta0, dtype=float)
    path = [theta.copy()]
    for _ in range(steps):
        g = grad(theta)
        if np.linalg.norm(g) < tol:
            break
        lam, V = np.linalg.eigh(hess(theta))
        if saddle_free:
            lam = np.abs(lam)
        theta = theta - lr * V @ ((V.T @ g) / (lam + damping))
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
