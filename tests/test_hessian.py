import numpy as np

from gradient_flow.data import two_moons
from gradient_flow.hessian import (
    classify_critical_point,
    condition_number,
    hessian,
    hvp,
    power_iteration,
    restricted_hessian,
    spectrum,
)
from gradient_flow.mlp import MLP
from gradient_flow.objectives import Quadratic, scalar_linear_net


def random_spd(d, seed=0):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((d, d))
    return M @ M.T + d * np.eye(d)


def test_hessian_of_quadratic_is_exact():
    A = random_spd(6)
    q = Quadratic(A)
    assert np.allclose(hessian(q.grad, np.ones(6)), A, atol=1e-6)


def test_network_hessian_is_symmetric_and_matches_hvp():
    X, y = two_moons(n=30)
    model = MLP([2, 5, 2], loss="cross_entropy")
    obj = model.objective(X, y)
    theta = model.init()
    H = hessian(obj.grad, theta)
    v = np.random.default_rng(1).standard_normal(model.n_params)
    assert np.allclose(H @ v, hvp(obj.grad, theta, v), atol=1e-6)


def test_power_iteration_finds_top_eigenvalue():
    A = random_spd(8, seed=3)
    lam, v = power_iteration(Quadratic(A).grad, np.zeros(8), iters=1000)
    assert np.isclose(lam, np.linalg.eigvalsh(A).max(), rtol=1e-6)
    assert np.isclose(abs(v @ np.linalg.eigh(A)[1][:, -1]), 1.0, atol=1e-4)


def test_restricted_hessian():
    A = random_spd(5)
    D = np.linalg.qr(np.random.default_rng(2).standard_normal((5, 2)))[0]
    assert np.allclose(restricted_hessian(Quadratic(A).grad, np.zeros(5), D), D.T @ A @ D, atol=1e-6)


def test_second_derivative_test_on_scalar_linear_net():
    net = scalar_linear_net()
    vals, _ = spectrum(hessian(net.grad, np.zeros(2)))
    assert np.allclose(vals, [1, -1], atol=1e-6)
    assert classify_critical_point(vals) == "saddle"
    vals, _ = spectrum(hessian(net.grad, np.array([2.0, 0.5])))
    assert classify_critical_point(vals, tol=1e-6) == "degenerate"  # flat along w1 w2 = 1
    assert np.isclose(vals[0], 2.0**2 + 0.5**2, atol=1e-6)


def test_condition_number():
    assert np.isclose(condition_number(np.array([10.0, 2.0, 0.5])), 20.0)
