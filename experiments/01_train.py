"""Train the reference network with full-batch gradient descent.

Shows that the hand-written forward and backward passes actually learn: the
loss falls, the gradient norm falls, and the decision boundary bends to fit
the two moons.
"""

import matplotlib.pyplot as plt
import numpy as np

from _common import COLORS, LR, STEPS, save, setup_style, train_reference
from gradient_flow.optim import losses_along


def main():
    setup_style()
    model, obj, X, y, path = train_reference()
    losses = losses_along(obj, path)
    grad_norms = np.array([np.linalg.norm(obj.grad(t)) for t in path[::10]])
    theta = path[-1]
    acc = (model.predict(theta, X) == y).mean()
    print(f"{model.n_params} parameters, final loss {losses[-1]:.4f}, accuracy {acc:.1%}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.semilogy(losses, color=COLORS["blue"], label="loss $L(\\theta_k)$")
    ax.semilogy(np.arange(len(path))[::10], grad_norms, color=COLORS["orange"],
                label="gradient norm $\\|\\nabla L(\\theta_k)\\|$")
    ax.set_xlabel("step $k$")
    ax.set_title(f"Full-batch gradient descent, $\\eta$ = {LR}, {STEPS} steps")
    ax.legend()

    ax = axes[1]
    pad = 0.5
    xs = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 300)
    ys = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 300)
    XX, YY = np.meshgrid(xs, ys)
    grid = np.column_stack([XX.ravel(), YY.ravel()])
    logits, _ = model.forward(theta, grid)
    z = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(z[:, 1]) / np.exp(z).sum(axis=1)
    ax.contourf(XX, YY, prob.reshape(XX.shape), levels=20, cmap="RdBu_r", alpha=0.55)
    ax.contour(XX, YY, prob.reshape(XX.shape), levels=[0.5], colors="k", linewidths=1.5)
    ax.scatter(*X[y == 0].T, s=14, color=COLORS["blue"], edgecolor="white", linewidth=0.4)
    ax.scatter(*X[y == 1].T, s=14, color=COLORS["red"], edgecolor="white", linewidth=0.4)
    ax.set_title(f"Decision boundary ({acc:.0%} train accuracy)")
    ax.set_aspect("equal")
    ax.grid(False)

    save(fig, "01_training.png")


if __name__ == "__main__":
    main()
