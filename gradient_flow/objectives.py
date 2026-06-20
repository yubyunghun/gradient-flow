"""Differentiable objectives L: R^d -> R with a shared interface.

Every tool in the package (optimizers, Hessians, ODE solvers, landscapes)
takes an Objective, so the same code runs on a neural network and on small
functions whose behavior we can work out exactly by hand.
"""

import numpy as np


class Objective:
    def __init__(self, loss_and_grad, dim):
        self._loss_and_grad = loss_and_grad
        self.dim = dim

    def loss_and_grad(self, theta):
        return self._loss_and_grad(np.asarray(theta, dtype=float))

    def loss(self, theta):
        return self.loss_and_grad(theta)[0]

    def grad(self, theta):
        return self.loss_and_grad(theta)[1]

    def __call__(self, theta):
        return self.loss(theta)


class Quadratic(Objective):
    """L(theta) = 1/2 (theta - theta*)^T A (theta - theta*) with A symmetric.

    Its gradient is A (theta - theta*) and its Hessian is A everywhere, so
    gradient descent and gradient flow on it can be solved in closed form.
    """

    def __init__(self, A, minimizer=None):
        A = np.asarray(A, dtype=float)
        self.A = 0.5 * (A + A.T)
        self.minimizer = np.zeros(len(A)) if minimizer is None else np.asarray(minimizer, float)

        def f(theta):
            r = theta - self.minimizer
            g = self.A @ r
            return 0.5 * r @ g, g

        super().__init__(f, len(A))

    @classmethod
    def from_eigenvalues(cls, eigenvalues, angle=0.0, minimizer=None):
        """2D quadratic with given eigenvalues, eigenvectors rotated by `angle`."""
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, -s], [s, c]])
        return cls(R @ np.diag(eigenvalues) @ R.T, minimizer)


class LeastSquares(Quadratic):
    """L(w) = 1/(2n) ||X w - y||^2, a quadratic with Hessian X^T X / n."""

    def __init__(self, X, y):
        n = X.shape[0]
        A = X.T @ X / n
        w_star = np.linalg.lstsq(X, y, rcond=None)[0]
        super().__init__(A, w_star)
        self.X, self.y = X, y
        self._offset = 0.5 * np.sum((X @ w_star - y) ** 2) / n

    def loss_and_grad(self, theta):
        value, g = super().loss_and_grad(theta)
        return value + self._offset, g
