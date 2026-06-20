"""Gradient descent as a numerical ODE solver.

Training follows the gradient flow ODE
    d theta / dt = -grad L(theta).
One step of gradient descent with learning rate eta is exactly one step of
the forward Euler method with time step h = eta. So GD inherits Euler's
properties: first-order accuracy (global error O(eta)) and a stability limit.

Near a minimum theta*, write theta = theta* + e. Linearizing gives
e' = -H e, whose solution e(t) = exp(-H t) e(0) always decays when H is
positive definite. Euler instead gives e_{k+1} = (I - eta H) e_k, which in the
eigenbasis of H is e_{k+1,i} = (1 - eta lambda_i) e_{k,i}. It decays only if
|1 - eta lambda_i| < 1 for every i, that is eta < 2 / lambda_max.
"""

import numpy as np


def euler(f, y0, h, steps):
    y = np.array(y0, dtype=float)
    path = [y.copy()]
    for _ in range(steps):
        y = y + h * f(y)
        path.append(y.copy())
    return np.array(path)


def rk4(f, y0, h, steps):
    """Classical fourth-order Runge-Kutta, global error O(h^4)."""
    y = np.array(y0, dtype=float)
    path = [y.copy()]
    for _ in range(steps):
        k1 = f(y)
        k2 = f(y + 0.5 * h * k1)
        k3 = f(y + 0.5 * h * k2)
        k4 = f(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(y.copy())
    return np.array(path)


def gradient_flow_field(grad):
    """The vector field of the gradient flow, f(theta) = -grad L(theta)."""
    return lambda theta: -grad(theta)


def heavy_ball_field(grad, gamma):
    """theta'' + gamma theta' + grad L(theta) = 0 as a first-order system.

    The state is y = [theta, v] with v = theta', so
        theta' = v,    v' = -gamma v - grad L(theta).
    """

    def f(y):
        d = len(y) // 2
        theta, v = y[:d], y[d:]
        return np.concatenate([v, -gamma * v - grad(theta)])

    return f


def linear_flow_solution(H, minimizer, theta0, times):
    """Exact gradient flow on L = 1/2 (theta - theta*)^T H (theta - theta*).

    theta' = -H (theta - theta*) is linear with constant coefficients, so
        theta(t) = theta* + exp(-H t) (theta0 - theta*).
    With H = V diag(lambda) V^T (H symmetric), the matrix exponential is
    V diag(exp(-lambda t)) V^T: each eigen-direction decays independently
    at its own rate lambda_i.
    """
    lam, V = np.linalg.eigh(H)
    c0 = V.T @ (np.asarray(theta0, float) - minimizer)  # coordinates in eigenbasis
    times = np.atleast_1d(times)
    coords = np.exp(-np.outer(times, lam)) * c0
    return minimizer + coords @ V.T


def linear_gd_solution(H, minimizer, theta0, lr, steps):
    """Exact gradient descent iterates on the same quadratic: (I - lr H)^k e0."""
    lam, V = np.linalg.eigh(H)
    c0 = V.T @ (np.asarray(theta0, float) - minimizer)
    k = np.arange(steps + 1)[:, None]
    coords = (1.0 - lr * lam) ** k * c0
    return minimizer + coords @ V.T
