"""The loss landscape around the training path, and the path drawn on it.

The path theta_0, ..., theta_K lives in R^218. Stacking it as the rows of a
matrix and taking the SVD gives the 2D plane that best fits the path, so the
projection loses as little of the trajectory as possible. A random plane
through the same point, by contrast, misses almost all of it.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from _common import COLORS, log_levels, save, setup_style, train_reference
from gradient_flow.landscape import loss_grid, pca_directions, project, random_directions


def plane_window(coords, margin=0.25, n=61):
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    span = hi - lo
    a = np.linspace(lo[0] - margin * span[0], hi[0] + margin * span[0], n)
    b = np.linspace(lo[1] - margin * span[1], hi[1] + margin * span[1], n)
    return a, b


def main():
    setup_style()
    model, obj, X, y, path = train_reference()
    center = path[-1]

    d1, d2, explained = pca_directions(path, center)
    coords, residual = project(path, center, d1, d2)
    r1, r2 = random_directions(model, center, seed=0)
    rcoords, rresidual = project(path, center, r1, r2)

    total = np.sum((path - center) ** 2)
    pca_share = np.sum(coords**2) / total
    rand_share = np.sum(rcoords**2) / total
    print(f"PCA plane captures {pca_share:.1%} of the path's squared distance "
          f"(PC1 {explained[0]:.1%}, PC2 {explained[1]:.1%}); random plane captures {rand_share:.2%}")

    alphas, betas = plane_window(coords)
    Z = loss_grid(obj.loss, center, d1, d2, alphas, betas)
    A, B = np.meshgrid(alphas, betas)

    fig = plt.figure(figsize=(15, 4.8))

    ax = fig.add_subplot(1, 3, 1)
    cs = ax.contourf(A, B, Z, levels=log_levels(Z), norm=LogNorm(), cmap="viridis", extend="max")
    ax.contour(A, B, Z, levels=log_levels(Z), colors="white", linewidths=0.3, alpha=0.5)
    ax.plot(*coords.T, color=COLORS["orange"], lw=2, label="gradient descent path")
    ax.plot(*coords[0], "o", color="white", mec="k", ms=7, label="$\\theta_0$")
    ax.plot(*coords[-1], "*", color=COLORS["red"], mec="k", ms=13, label="$\\theta_K$")
    ax.set_xlabel(f"PC1 ({explained[0]:.0%} of path variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.0%})")
    ax.set_title("Loss on the plane of the top-2 singular vectors")
    ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.9)
    fig.colorbar(cs, ax=ax, label="loss", format="%.2g")

    ax = fig.add_subplot(1, 3, 2, projection="3d")
    logZ = np.log10(Z)
    ax.plot_surface(A, B, logZ, cmap="viridis", linewidth=0, antialiased=True, alpha=0.85)
    path_loss = np.log10([obj.loss(t) for t in path])
    ax.plot(coords[:, 0], coords[:, 1], path_loss + 0.02, color=COLORS["orange"], lw=2.5, zorder=10)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("$\\log_{10}$ loss")
    ax.view_init(elev=32, azim=-128)
    ax.set_title("Same slice as a surface")

    ax = fig.add_subplot(1, 3, 3)
    ra = np.linspace(-1.0, 1.0, 61)
    Zr = loss_grid(obj.loss, center, r1 * np.linalg.norm(center), r2 * np.linalg.norm(center), ra, ra)
    RA, RB = np.meshgrid(ra, ra)
    cs = ax.contourf(RA, RB, Zr, levels=log_levels(Zr), norm=LogNorm(), cmap="viridis", extend="max")
    scale = np.linalg.norm(center)
    ax.plot(*(rcoords / scale).T, color=COLORS["orange"], lw=2)
    ax.plot(0, 0, "*", color=COLORS["red"], mec="k", ms=13)
    ax.set_xlabel("random direction 1 (units of $\\|\\theta_K\\|$)")
    ax.set_ylabel("random direction 2")
    ax.set_title(f"Random plane: path almost invisible ({rand_share:.1%} captured)")
    fig.colorbar(cs, ax=ax, label="loss", format="%.2g")

    save(fig, "03_landscape.png")


if __name__ == "__main__":
    main()
