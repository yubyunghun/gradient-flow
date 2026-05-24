import numpy as np

from gradient_flow.landscape import (
    gradient_in_plane,
    loss_grid,
    pca_directions,
    project,
    random_directions,
)
from gradient_flow.mlp import MLP
from gradient_flow.objectives import Quadratic


def test_pca_recovers_planar_path():
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.standard_normal((20, 2)))[0]
    coeffs = rng.standard_normal((50, 2)) * [3.0, 1.0]
    center = rng.standard_normal(20)
    path = center + coeffs @ basis.T
    d1, d2, explained = pca_directions(path, center=center)
    coords, residual = project(path, center, d1, d2)
    assert np.isclose(explained[:2].sum(), 1.0)
    assert np.max(residual) < 1e-10
    assert np.isclose(np.linalg.norm(coords), np.linalg.norm(coeffs))


def test_random_directions_are_orthonormal():
    model = MLP([2, 6, 2])
    theta = model.init()
    d1, d2 = random_directions(model, theta)
    assert np.isclose(d1 @ d1, 1) and np.isclose(d2 @ d2, 1) and abs(d1 @ d2) < 1e-12


def test_plane_gradient_is_projected_gradient():
    q = Quadratic(np.diag([1.0, 2.0, 3.0]))
    center = np.zeros(3)
    d1, d2 = np.eye(3)[0], np.eye(3)[2]
    a, b = np.array([0.5]), np.array([-1.0])
    Ga, Gb = gradient_in_plane(q.grad, center, d1, d2, a, b)
    Z = loss_grid(q.loss, center, d1, d2, a, b)
    assert np.isclose(Ga[0, 0], 0.5) and np.isclose(Gb[0, 0], -3.0)
    assert np.isclose(Z[0, 0], 0.5 * (0.25 + 3.0))
