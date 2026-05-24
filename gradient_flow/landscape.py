"""Two-dimensional views of a high-dimensional loss.

The network has hundreds of parameters, so the loss surface can only be drawn
on a 2D slice theta(a, b) = c + a d1 + b d2. Two choices of plane:

* PCA directions: stack the training path as rows of a matrix, subtract the
  center, and take the top two right singular vectors. By the Eckart-Young
  theorem this is the plane that best fits the path in the least-squares
  sense, so the projected path loses as little as possible.
* Random filter-normalized directions (Li et al., 2018): random Gaussian
  directions, rescaled per neuron to match the weights' scale. In high
  dimensions random vectors are nearly orthogonal to any fixed path, so this
  plane shows the local geometry but misses almost all of the path.
"""

import numpy as np


def pca_directions(path, center=None):
    """Top-2 principal directions of a path and the share of variance each explains."""
    center = path[-1] if center is None else center
    M = path - center
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    explained = s**2 / np.sum(s**2)
    return Vt[0], Vt[1], explained


def random_directions(model, theta, seed=0):
    """Two filter-normalized random directions, orthonormalized afterwards.

    Each output unit's incoming weights in the random direction are rescaled
    to have the same norm as that unit's weights in theta; bias entries are
    set to zero. The second direction is then made orthogonal to the first
    (Gram-Schmidt) and both are scaled to unit length.
    """
    rng = np.random.default_rng(seed)
    dirs = []
    for _ in range(2):
        d = rng.standard_normal(model.n_params)
        for ((w0, w1, shape), (b0, b1, _)) in model.slices:
            W = theta[w0:w1].reshape(shape)
            D = d[w0:w1].reshape(shape)
            D *= np.linalg.norm(W, axis=0) / (np.linalg.norm(D, axis=0) + 1e-12)
            d[w0:w1] = D.ravel()
            d[b0:b1] = 0.0
        dirs.append(d)
    d1 = dirs[0] / np.linalg.norm(dirs[0])
    d2 = dirs[1] - (dirs[1] @ d1) * d1
    return d1, d2 / np.linalg.norm(d2)


def project(path, center, d1, d2):
    """Coordinates of each point in the (orthonormal) plane, and the leftover distance.

    For orthonormal d1, d2 the least-squares coordinates are just dot products,
    because D^T D = I makes the normal equations trivial.
    """
    M = path - center
    coords = np.column_stack([M @ d1, M @ d2])
    residual = np.linalg.norm(M - coords[:, :1] * d1 - coords[:, 1:] * d2, axis=1)
    return coords, residual


def loss_grid(loss, center, d1, d2, alphas, betas):
    """Z[i, j] = L(center + alphas[j] d1 + betas[i] d2), ready for contour plots."""
    Z = np.empty((len(betas), len(alphas)))
    for i, b in enumerate(betas):
        for j, a in enumerate(alphas):
            Z[i, j] = loss(center + a * d1 + b * d2)
    return Z


def gradient_in_plane(grad, center, d1, d2, alphas, betas):
    """Gradient of the restricted function g(a, b) = L(c + a d1 + b d2).

    By the chain rule, dg/da = grad L . d1 and dg/db = grad L . d2: the
    plane's gradient is the orthogonal projection of the full gradient.
    """
    Ga = np.empty((len(betas), len(alphas)))
    Gb = np.empty_like(Ga)
    for i, b in enumerate(betas):
        for j, a in enumerate(alphas):
            g = grad(center + a * d1 + b * d2)
            Ga[i, j], Gb[i, j] = g @ d1, g @ d2
    return Ga, Gb
