import numpy as np
import pytest

from gradient_flow.data import sine_regression, two_moons
from gradient_flow.gradcheck import check_gradient, directional_derivative_error
from gradient_flow.losses import mse, softmax_cross_entropy
from gradient_flow.mlp import MLP


@pytest.mark.parametrize("activation", ["tanh", "sigmoid", "linear"])
def test_mlp_regression_gradient(activation):
    X, y = sine_regression(n=30)
    model = MLP([1, 6, 5, 1], activation=activation, loss="mse", weight_decay=1e-3)
    theta = model.init(seed=1)
    assert check_gradient(model.objective(X, y), theta) < 1e-7


def test_mlp_classification_gradient():
    X, y = two_moons(n=40)
    model = MLP([2, 8, 8, 2], activation="tanh", loss="cross_entropy")
    theta = model.init(seed=2)
    assert check_gradient(model.objective(X, y), theta) < 1e-7


def test_relu_gradient_away_from_kinks():
    X, y = sine_regression(n=20)
    model = MLP([1, 8, 1], activation="relu")
    theta = model.init(seed=3)
    assert check_gradient(model.objective(X, y), theta, eps=1e-7) < 1e-5


def test_loss_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((5, 3))
    labels = rng.integers(0, 3, 5)
    for fn, target in [(softmax_cross_entropy, labels), (mse, rng.standard_normal((5, 3)))]:
        _, g = fn(logits, target)
        num = np.zeros_like(logits)
        for idx in np.ndindex(logits.shape):
            e = np.zeros_like(logits)
            e[idx] = 1e-6
            num[idx] = (fn(logits + e, target)[0] - fn(logits - e, target)[0]) / 2e-6
        assert np.allclose(g, num, atol=1e-8)


def test_central_difference_is_second_order():
    X, y = two_moons(n=40)
    model = MLP([2, 8, 2], loss="cross_entropy")
    obj = model.objective(X, y)
    theta = model.init()
    v = np.random.default_rng(0).standard_normal(model.n_params)
    e1 = directional_derivative_error(obj, theta, v, 1e-2)
    e2 = directional_derivative_error(obj, theta, v, 1e-3)
    assert 50 < e1 / e2 < 200  # error ~ eps^2, so 10x smaller eps gives ~100x smaller error


def test_cross_entropy_is_stable_for_large_logits():
    loss, grad = softmax_cross_entropy(np.array([[1000.0, -1000.0]]), np.array([0]))
    assert np.isfinite(loss) and np.all(np.isfinite(grad))
