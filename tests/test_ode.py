import numpy as np

from gradient_flow.objectives import Quadratic
from gradient_flow.ode import euler, gradient_flow_field, heavy_ball_field, rk4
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
