"""Second-order information: Hessian-vector products, full Hessians, spectra.

The Hessian H = d^2 L / d theta^2 is never formed symbolically. Since H is
the Jacobian of the gradient, a Hessian-vector product is a directional
derivative of the gradient:
    H v ~ (grad(theta + eps v) - grad(theta - eps v)) / (2 eps),
which costs two backward passes and has O(eps^2) error. Applying it to the
standard basis vectors gives H one column at a time.
"""

import numpy as np


def hvp(grad, theta, v, eps=1e-5):
    """Hessian-vector product by central differences of the gradient."""
    norm = np.linalg.norm(v)
    if norm == 0:
        return np.zeros_like(theta)
    u = v / norm
    return norm * (grad(theta + eps * u) - grad(theta - eps * u)) / (2 * eps)


def hessian(grad, theta, eps=1e-5):
    """Full d x d Hessian, symmetrized to remove finite-difference noise."""
    d = len(theta)
    H = np.empty((d, d))
    e = np.zeros(d)
    for i in range(d):
        e[i] = 1.0
        H[:, i] = hvp(grad, theta, e, eps)
        e[i] = 0.0
    return 0.5 * (H + H.T)


def restricted_hessian(grad, theta, directions, eps=1e-5):
    """D^T H D for the columns of D: the Hessian of L restricted to span(D)."""
    D = np.atleast_2d(np.asarray(directions, float))
    if D.shape[0] != len(theta):
        D = D.T
    HD = np.column_stack([hvp(grad, theta, D[:, j], eps) for j in range(D.shape[1])])
    M = D.T @ HD
    return 0.5 * (M + M.T)


def spectrum(H):
    """Eigenvalues (descending) and eigenvectors of a symmetric matrix."""
    vals, vecs = np.linalg.eigh(H)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def power_iteration(grad, theta, iters=200, seed=0, tol=1e-10, v0=None):
    """Largest-magnitude Hessian eigenvalue using only Hessian-vector products.

    Pass the previous eigenvector as v0 to warm-start when tracking the
    sharpness along a training run.
    """
    if v0 is None:
        v0 = np.random.default_rng(seed).standard_normal(len(theta))
    v = v0 / np.linalg.norm(v0)
    lam = 0.0
    for _ in range(iters):
        w = hvp(grad, theta, v)
        lam_new = v @ w  # Rayleigh quotient
        v = w / np.linalg.norm(w)
        if abs(lam_new - lam) < tol * max(1.0, abs(lam_new)):
            lam = lam_new
            break
        lam = lam_new
    return lam, v


def condition_number(eigenvalues, tol=1e-12):
    """lambda_max / lambda_min over the positive eigenvalues."""
    pos = eigenvalues[eigenvalues > tol]
    return pos.max() / pos.min() if len(pos) else np.inf


def classify_critical_point(eigenvalues, tol=1e-8):
    """Second derivative test from the signs of the Hessian eigenvalues."""
    if np.any(np.abs(eigenvalues) <= tol):
        if np.any(eigenvalues > tol) and np.any(eigenvalues < -tol):
            return "saddle"
        return "degenerate"
    if np.all(eigenvalues > 0):
        return "minimum"
    if np.all(eigenvalues < 0):
        return "maximum"
    return "saddle"
