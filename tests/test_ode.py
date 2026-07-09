import numpy as np

from gradient_flow.data import linear_regression
from gradient_flow.objectives import LeastSquares, Quadratic
from gradient_flow.ode import (
    euler,
    euler_maruyama,
    gradient_flow_field,
    heavy_ball_field,
    linear_flow_solution,
    linear_gd_solution,
    rk4,
    stationary_covariance,
)
from gradient_flow.optim import gradient_descent, heavy_ball


def global_error(method, h, T=1.0):
    f = lambda y: -y  # y' = -y, so y(t) = exp(-t)
    path = method(f, np.array([1.0]), h, int(round(T / h)))
    return abs(path[-1, 0] - np.exp(-T))


def test_euler_is_first_order():
    ratio = global_error(euler, 0.01) / global_error(euler, 0.005)
    assert 1.9 < ratio < 2.1


def test_rk4_is_fourth_order():
    ratio = global_error(rk4, 0.1) / global_error(rk4, 0.05)
    assert 15 < ratio < 17


def test_gradient_descent_is_euler_on_gradient_flow():
    q = Quadratic.from_eigenvalues([3.0, 0.5], angle=0.4)
    theta0 = np.array([1.0, -2.0])
    gd = gradient_descent(q.grad, theta0, lr=0.1, steps=50)
    eu = euler(gradient_flow_field(q.grad), theta0, h=0.1, steps=50)
    assert np.allclose(gd, eu)


def test_closed_form_flow_matches_rk4():
    X, y, _ = linear_regression(n=50, d=3, condition=20)
    ls = LeastSquares(X, y)
    theta0 = np.zeros(3)
    h, steps = 0.005, 600  # h * lambda_max ~ 0.1, well inside RK4's accurate range
    numeric = rk4(gradient_flow_field(ls.grad), theta0, h, steps)
    exact = linear_flow_solution(ls.A, ls.minimizer, theta0, h * np.arange(steps + 1))
    assert np.max(np.abs(numeric - exact)) < 1e-6


def test_closed_form_gd_matches_iterates():
    q = Quadratic.from_eigenvalues([4.0, 0.25], angle=1.0, minimizer=[0.5, 0.5])
    theta0 = np.array([-1.0, 2.0])
    assert np.allclose(
        gradient_descent(q.grad, theta0, 0.3, 40),
        linear_gd_solution(q.A, q.minimizer, theta0, 0.3, 40),
    )


def test_gd_stability_threshold():
    q = Quadratic.from_eigenvalues([2.0, 0.1])
    theta0 = np.array([1.0, 1.0])
    stable = gradient_descent(q.grad, theta0, lr=0.99, steps=500)  # 2 / lambda_max = 1
    unstable = gradient_descent(q.grad, theta0, lr=1.01, steps=500)
    assert np.linalg.norm(stable[-1]) < 1e-3
    assert np.linalg.norm(unstable[-1]) > 1e3


def test_heavy_ball_converges_to_damped_oscillator():
    q = Quadratic.from_eigenvalues([1.0, 0.2])
    theta0 = np.array([1.0, 1.0])
    gamma, T = 0.8, 5.0
    h_ref = 1e-3
    exact = rk4(heavy_ball_field(q.grad, gamma), np.r_[theta0, 0, 0], h_ref, int(T / h_ref))[-1, :2]
    errors = []
    for h in [0.02, 0.01]:
        path = heavy_ball(q.grad, theta0, lr=h**2, beta=1 - gamma * h, steps=int(round(T / h)))
        errors.append(np.linalg.norm(path[-1] - exact))
    assert errors[1] < errors[0] / 1.8  # first order in h


def test_stationary_covariance_solves_lyapunov():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((3, 3))
    H = M @ M.T + np.eye(3)
    N = rng.standard_normal((3, 3))
    S = N @ N.T
    lr = 0.05
    C = stationary_covariance(H, S, lr)
    A = np.eye(3) - lr * H
    assert np.allclose(C, A @ C @ A + lr**2 * S)
    Cc = stationary_covariance(H, S, lr, discrete=False)
    assert np.allclose(H @ Cc + Cc @ H, lr * S)


def test_euler_maruyama_matches_stationary_covariance():
    q = Quadratic.from_eigenvalues([2.0, 0.5], angle=0.3)
    lr = 0.1
    S = np.diag([1.0, 0.25])
    f = gradient_flow_field(q.grad)
    # SGD with noise covariance S per step is Euler-Maruyama with G G^T = lr S
    path = euler_maruyama(f, np.sqrt(lr) * np.sqrt(S), np.zeros(2), lr, 200_000, seed=1)
    empirical = np.cov(path[1000:].T)
    assert np.allclose(empirical, stationary_covariance(q.A, S, lr), rtol=0.06, atol=2e-4)
