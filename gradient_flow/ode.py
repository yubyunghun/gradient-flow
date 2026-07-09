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


def euler_maruyama(f, G, y0, h, steps, seed=0):
    """Euler-Maruyama for the SDE dy = f(y) dt + G dW with a constant matrix G.

    y_{k+1} = y_k + h f(y_k) + sqrt(h) G z_k,  z_k ~ N(0, I).
    """
    rng = np.random.default_rng(seed)
    y = np.array(y0, dtype=float)
    G = np.atleast_2d(G)
    path = [y.copy()]
    for _ in range(steps):
        y = y + h * f(y) + np.sqrt(h) * (G @ rng.standard_normal(G.shape[1]))
        path.append(y.copy())
    return np.array(path)


def stationary_covariance(H, S, lr, discrete=True):
    """Long-run covariance of SGD around a minimum of a quadratic with Hessian H.

    With gradient noise of covariance S per step, the error obeys
    e_{k+1} = (I - lr H) e_k - lr xi_k, so its stationary covariance C solves
    the discrete Lyapunov equation
        C = (I - lr H) C (I - lr H) + lr^2 S.
    In the eigenbasis of H (H = V diag(lambda) V^T, S~ = V^T S V) the
    equation decouples entry by entry:
        C~_ij = lr^2 S~_ij / (1 - (1 - lr lambda_i)(1 - lr lambda_j)).
    As lr -> 0 this becomes the continuous Lyapunov equation H C + C H = lr S,
    with C~_ij = lr S~_ij / (lambda_i + lambda_j).
    """
    lam, V = np.linalg.eigh(H)
    St = V.T @ S @ V
    li, lj = lam[:, None], lam[None, :]
    if discrete:
        Ct = lr**2 * St / (1.0 - (1.0 - lr * li) * (1.0 - lr * lj))
    else:
        Ct = lr * St / (li + lj)
    return V @ Ct @ V.T
