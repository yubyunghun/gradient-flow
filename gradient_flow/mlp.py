"""A multilayer perceptron whose parameters live in one flat vector.

Storing every weight and bias in a single vector theta turns training into
plain multivariable calculus on R^d: the loss is a function L: R^d -> R, its
gradient is a vector in R^d, and its Hessian is a d x d matrix. Everything
else in this package (Hessians, landscapes, ODE solvers) works on that vector.

Layer l computes z_l = a_{l-1} W_l + b_l and a_l = sigma(z_l). The last layer
is linear (no activation), so its outputs are logits or regression values.
"""

import numpy as np

from .losses import LOSSES
from .objectives import Objective

# name -> (sigma(z), sigma'(z) written in terms of z and a = sigma(z))
ACTIVATIONS = {
    "tanh": (np.tanh, lambda z, a: 1.0 - a**2),
    "sigmoid": (lambda z: 1.0 / (1.0 + np.exp(-z)), lambda z, a: a * (1.0 - a)),
    "relu": (lambda z: np.maximum(z, 0.0), lambda z, a: (z > 0).astype(z.dtype)),
    "linear": (lambda z: z, lambda z, a: np.ones_like(z)),
}


class MLP:
    def __init__(self, sizes, activation="tanh", loss="mse", weight_decay=0.0):
        if len(sizes) < 2:
            raise ValueError("need at least an input and an output size")
        self.sizes = list(sizes)
        self.activation = activation
        self.sigma, self.dsigma = ACTIVATIONS[activation]
        self.loss_name = loss
        self.loss_fn = LOSSES[loss]
        self.weight_decay = weight_decay

        # (start, end, shape) of every W and b inside theta
        self.slices = []
        offset = 0
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            w = (offset, offset + fan_in * fan_out, (fan_in, fan_out))
            offset = w[1]
            b = (offset, offset + fan_out, (fan_out,))
            offset = b[1]
            self.slices.append((w, b))
        self.n_params = offset

    def init(self, seed=0):
        """Glorot-style init: W ~ N(0, 1/fan_in), b = 0."""
        rng = np.random.default_rng(seed)
        theta = np.zeros(self.n_params)
        for (w0, w1, shape), _ in self.slices:
            theta[w0:w1] = rng.standard_normal(w1 - w0) / np.sqrt(shape[0])
        return theta

    def unpack(self, theta):
        """List of (W, b) views into theta (no copies)."""
        return [
            (theta[w0:w1].reshape(ws), theta[b0:b1].reshape(bs))
            for (w0, w1, ws), (b0, b1, bs) in self.slices
        ]

    def forward(self, theta, X):
        """Return the network output and the activations needed for backprop."""
        layers = self.unpack(theta)
        a = X
        cache = []  # (a_{l-1}, z_l, a_l) for every hidden layer
        for W, b in layers[:-1]:
            z = a @ W + b
            a_next = self.sigma(z)
            cache.append((a, z, a_next))
            a = a_next
        W, b = layers[-1]
        out = a @ W + b
        cache.append((a, out, out))
        return out, cache

    def predict(self, theta, X):
        out, _ = self.forward(theta, X)
        if self.loss_name == "cross_entropy":
            return out.argmax(axis=1)
        return out

    def loss(self, theta, X, y):
        out, _ = self.forward(theta, X)
        value, _ = self.loss_fn(out, y)
        return value + 0.5 * self.weight_decay * theta @ theta

    def loss_and_grad(self, theta, X, y):
        """Loss and its gradient with respect to theta, by reverse-mode chain rule.

        With delta_l = dL/dz_l (a row per example), the chain rule gives
            dL/dW_l     = a_{l-1}^T delta_l
            dL/db_l     = sum over examples of delta_l
            delta_{l-1} = (delta_l W_l^T) * sigma'(z_{l-1})
        The transpose W_l^T is the Jacobian of z_l with respect to a_{l-1},
        applied from the right: backprop is a chain of vector-Jacobian products.
        """
        out, cache = self.forward(theta, X)
        value, delta = self.loss_fn(out, y)
        grad = np.empty_like(theta)
        layers = self.unpack(theta)

        for l in range(len(layers) - 1, -1, -1):
            a_prev = cache[l][0]
            (w0, w1, _), (b0, b1, _) = self.slices[l]
            grad[w0:w1] = (a_prev.T @ delta).ravel()
            grad[b0:b1] = delta.sum(axis=0)
            if l > 0:
                _, z_prev, a_prev_act = cache[l - 1]
                delta = (delta @ layers[l][0].T) * self.dsigma(z_prev, a_prev_act)

        if self.weight_decay:
            value += 0.5 * self.weight_decay * theta @ theta
            grad += self.weight_decay * theta
        return value, grad

    def objective(self, X, y):
        """Freeze a dataset and return the loss as a function of theta alone."""
        return Objective(lambda theta: self.loss_and_grad(theta, X, y), self.n_params)

    def minibatch_grad(self, X, y, batch_size):
        """Stochastic gradient: the gradient on a random minibatch, sampled with replacement.

        Returns g(theta, rng). Sampling with replacement makes g an unbiased
        estimate of the full gradient with covariance exactly Sigma / batch_size,
        where Sigma is the covariance of the per-example gradients.
        """
        n = X.shape[0]

        def g(theta, rng):
            idx = rng.integers(0, n, batch_size)
            return self.loss_and_grad(theta, X[idx], y[idx])[1]

        return g

    def per_example_grads(self, theta, X, y):
        """Matrix whose row i is the gradient of the loss on example i alone."""
        return np.array([self.loss_and_grad(theta, X[i:i + 1], y[i:i + 1])[1] for i in range(X.shape[0])])
