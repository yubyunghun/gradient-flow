"""Gradient field and second-order Taylor model on the PCA plane.

Restrict the loss to the plane, g(a, b) = L(c + a d1 + b d2). By the chain
rule its gradient is (grad L . d1, grad L . d2), the projection of the full
gradient, and its Hessian is the 2x2 matrix M = D^T H D with D = [d1 d2].

Left: -grad g is perpendicular to every level curve and points downhill.
Right: near the end point the quadratic model
    g(a, b) ~ g(0) + grad g(0) . u + 1/2 u^T M u,   u = (a, b),
traces the true level curves, and the eigenvectors of M give the axes of
its elliptical level sets.
"""

import matplotlib.pyplot as plt
import numpy as np

from _common import COLORS, save, setup_style, train_reference
from gradient_flow.hessian import restricted_hessian
from gradient_flow.landscape import gradient_in_plane, loss_grid, pca_directions, project


def main():
    setup_style()
    model, obj, X, y, path = train_reference()
    center = path[-1]
    d1, d2, _ = pca_directions(path, center)
    coords, _ = project(path, center, d1, d2)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))

    # Gradient field over the region the path crosses
    ax = axes[0]
    a = np.linspace(-1.5, 7.0, 71)
    b = np.linspace(-2.0, 4.5, 55)
    A, B = np.meshgrid(a, b)
    Z = loss_grid(obj.loss, center, d1, d2, a, b)
    levels = np.quantile(Z, np.linspace(0.01, 0.97, 22))
    ax.contour(A, B, Z, levels=levels, cmap="viridis", linewidths=1.0)
    qa, qb = a[::5], b[::5]
    Ga, Gb = gradient_in_plane(obj.grad, center, d1, d2, qa, qb)
    norm = np.hypot(Ga, Gb) + 1e-12
    QA, QB = np.meshgrid(qa, qb)
    ax.quiver(QA, QB, -Ga / norm, -Gb / norm, np.log(norm), cmap="magma_r",
              scale=28, width=0.004, alpha=0.9)
    ax.plot(*coords.T, color=COLORS["orange"], lw=2.2, label="GD path")
    ax.plot(0, 0, "*", color=COLORS["red"], mec="k", ms=13)
    ax.set_aspect("equal")
    ax.set_xlim(a[0], a[-1])
    ax.set_ylim(b[0], b[-1])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("$-\\nabla g$ (unit arrows) is orthogonal to the level curves")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Quadratic Taylor model around the end point
    ax = axes[1]
    r = 1.6
    a = np.linspace(-r, r, 81)
    A, B = np.meshgrid(a, a)
    Z = loss_grid(obj.loss, center, d1, d2, a, a)
    g0 = obj.loss(center)
    gvec = np.array([obj.grad(center) @ d1, obj.grad(center) @ d2])
    M = restricted_hessian(obj.grad, center, np.column_stack([d1, d2]))
    U = np.stack([A, B], axis=-1)
    Q = g0 + U @ gvec + 0.5 * np.einsum("...i,ij,...j->...", U, M, U)

    levels = g0 + np.array([0.002, 0.005, 0.01, 0.02, 0.04, 0.07, 0.11])
    ct = ax.contour(A, B, Z, levels=levels, colors=COLORS["blue"], linewidths=1.6)
    ax.contour(A, B, Q, levels=levels, colors=COLORS["orange"], linewidths=1.4, linestyles="--")
    ax.clabel(ct, fmt=lambda v: f"+{v - g0:.3f}", fontsize=7)

    # The model's level set {Q = min Q + delta} is an ellipse centered at u* = -M^{-1} grad g,
    # with semi-axes sqrt(2 delta / lambda_i) along the eigenvectors of M.
    lam, V = np.linalg.eigh(M)
    u_star = -np.linalg.solve(M, gvec)
    q_min = g0 + 0.5 * gvec @ u_star
    delta = levels[0] - q_min
    for i in range(2):
        v = V[:, i] * np.sqrt(2 * delta / lam[i])
        ax.annotate("", xy=u_star + v, xytext=u_star - v,
                    arrowprops=dict(arrowstyle="<->", color=COLORS["red"], lw=1.6))
        ax.text(*(u_star + v * 1.08), f"$\\lambda_{i + 1}$={lam[i]:.4f}", color=COLORS["red"], fontsize=9)
    ax.plot([], [], color=COLORS["blue"], label="true loss $g(a,b)$")
    ax.plot([], [], "--", color=COLORS["orange"], label="2nd-order Taylor model")
    ax.plot([], [], color=COLORS["red"], label="eigenvectors of $D^THD$")
    ax.set_aspect("equal")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Quadratic approximation around $\\theta_K$")
    ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.9)
    print(f"restricted Hessian eigenvalues: {lam}")

    save(fig, "04_gradient_field.png")


if __name__ == "__main__":
    main()
