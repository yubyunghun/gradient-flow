import numpy as np

from gradient_flow.data import two_moons
from gradient_flow.mlp import MLP
from gradient_flow.optim import sgd


def setup():
    X, y = two_moons(n=60)
    model = MLP([2, 6, 2], loss="cross_entropy", weight_decay=1e-3)
    return model, X, y, model.init(seed=1)


def test_per_example_grads_average_to_full_gradient():
    model, X, y, theta = setup()
    G = model.per_example_grads(theta, X, y)
    assert G.shape == (len(X), model.n_params)
    assert np.allclose(G.mean(axis=0), model.loss_and_grad(theta, X, y)[1])


def test_minibatch_gradient_is_unbiased_with_covariance_sigma_over_b():
    model, X, y, theta = setup()
    B = 8
    g = model.minibatch_grad(X, y, B)
    rng = np.random.default_rng(0)
    samples = np.array([g(theta, rng) for _ in range(20_000)])
    G = model.per_example_grads(theta, X, y)
    full = G.mean(axis=0)
    Sigma = np.cov(G.T, bias=True)
    assert np.linalg.norm(samples.mean(axis=0) - full) < 0.03 * np.linalg.norm(full) + 1e-3
    trace_ratio = np.trace(np.cov(samples.T)) / (np.trace(Sigma) / B)
    assert 0.95 < trace_ratio < 1.05


def test_sgd_is_reproducible_and_reduces_loss():
    model, X, y, theta = setup()
    g = model.minibatch_grad(X, y, 16)
    a = sgd(g, theta, 0.2, 300, seed=3)
    b = sgd(g, theta, 0.2, 300, seed=3)
    assert np.array_equal(a, b)
    assert model.loss(a[-1], X, y) < 0.5 * model.loss(theta, X, y)
