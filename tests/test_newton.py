import numpy as np

from gradient_flow.data import two_moons
from gradient_flow.hessian import hessian
from gradient_flow.mlp import MLP
from gradient_flow.objectives import Quadratic, scalar_linear_net
from gradient_flow.optim import newton


def test_newton_solves_a_quadratic_in_one_step():
    q = Quadratic.from_eigenvalues([100.0, 0.01], angle=0.7, minimizer=[1.0, -2.0])
    path = newton(q.grad, lambda t: q.A, np.array([5.0, 5.0]), steps=1)
    assert np.allclose(path[-1], q.minimizer)


def test_newton_converges_quadratically_on_logistic_regression():
    X, y = two_moons(n=80)
    model = MLP([2, 2], activation="linear", loss="cross_entropy", weight_decay=1e-2)
    obj = model.objective(X, y)
    path = newton(obj.grad, lambda t: hessian(obj.grad, t, eps=1e-4), model.init(), steps=8, tol=0)
    norms = [np.linalg.norm(obj.grad(t)) for t in path]
    # once close, each gradient norm is at most a constant times the square of the previous one
    k = next(i for i, n in enumerate(norms) if n < 1e-2)
    assert norms[k + 1] < 10 * norms[k] ** 2
    assert norms[-1] < 1e-9


def test_plain_newton_is_attracted_to_the_saddle():
    net = scalar_linear_net()
    hess = lambda t: hessian(net.grad, t)
    plain = newton(net.grad, hess, np.array([0.1, -0.15]), steps=30)
    assert np.linalg.norm(plain[-1]) < 1e-6  # converged to the saddle at the origin
    free = newton(net.grad, hess, np.array([0.1, -0.15]), steps=60, saddle_free=True, damping=0.1, lr=0.5)
    w1, w2 = free[-1]
    assert abs(w1 * w2 - 1) < 1e-6  # escaped to the valley of minima
