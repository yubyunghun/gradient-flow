"""Newton's method: using the Hessian instead of fighting it.

Gradient descent's speed is set by the condition number because one step
size has to serve every curvature. Newton's method minimizes the local
quadratic Taylor model, which means solving H p = -grad L. In the Hessian's
eigenbasis that solve is a division by each lambda_i, so every direction gets
its own step size.

(a) On a strongly convex problem (L2-regularized logistic regression) the
    error squares every step once Newton is close: 1e-2, 1e-4, 1e-8, ...
(b) The model's critical point need not be a minimum. On the two-parameter
    linear net, plain Newton converges to the saddle from a large region.
    Dividing by |lambda_i| instead (saddle-free Newton) turns negative
    curvature into a reason to move away.
(c) On the 218-parameter network the Hessian has negative and nearly zero
    eigenvalues, so plain Newton diverges. Damped saddle-free Newton passes
    gradient descent's final loss after 6 iterations, but
    each iteration builds and diagonalizes a 218 x 218 Hessian (436 gradient
    evaluations), so it wins on iterations, not on raw compute.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from _common import COLORS, LR, STEPS, save, setup_style, train_reference
from gradient_flow.data import two_moons
from gradient_flow.hessian import classify_critical_point, hessian, spectrum
from gradient_flow.mlp import MLP
from gradient_flow.objectives import scalar_linear_net
from gradient_flow.optim import gradient_descent, losses_along, newton


def main():
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # (a) Quadratic convergence on logistic regression
    X, y = two_moons(n=200, noise=0.15)
    logreg = MLP([2, 2], activation="linear", loss="cross_entropy", weight_decay=1e-2)
    obj = logreg.objective(X, y)
    theta0 = logreg.init(seed=0) * 3
    H = lambda t: hessian(obj.grad, t, eps=1e-4)
    nt = newton(obj.grad, H, theta0, steps=12, tol=0)
    gd = gradient_descent(obj.grad, theta0, 1.0, 60)
    g_nt = np.array([np.linalg.norm(obj.grad(t)) for t in nt])
    g_gd = np.array([np.linalg.norm(obj.grad(t)) for t in gd])
    print("logistic regression, Newton gradient norms:", " ".join(f"{g:.0e}" for g in g_nt[:8]))

    ax = axes[0]
    ax.semilogy(g_gd, "o-", ms=3, color=COLORS["orange"], label="gradient descent, $\\eta$ = 1")
    ax.semilogy(g_nt, "s-", ms=5, color=COLORS["blue"], label="Newton")
    for k in range(1, 6):
        if 1e-15 < g_nt[k] < 1e-1:
            ax.annotate(f"{g_nt[k]:.0e}", (k, g_nt[k]), textcoords="offset points", xytext=(8, 2), fontsize=8,
                        color=COLORS["blue"])
    ax.set_ylim(1e-16, 10)
    ax.set_xlabel("iteration")
    ax.set_ylabel("$\\|\\nabla L\\|$")
    ax.set_title("(a) Logistic regression: digits double each step")
    ax.legend(fontsize=8)

    # (b) Where plain Newton ends up on L = 1/2 (w1 w2 - 1)^2
    net = scalar_linear_net()
    Hn = lambda t: hessian(net.grad, t)
    g = np.linspace(-2, 2, 81)
    outcome = np.zeros((len(g), len(g)))  # 0 minimum, 1 saddle, 2 neither
    for i, b in enumerate(g):
        for j, a in enumerate(g):
            end = newton(net.grad, Hn, np.array([a, b]), steps=60)[-1]
            if abs(end[0] * end[1] - 1) < 1e-6:
                outcome[i, j] = 0
            elif np.linalg.norm(end) < 1e-6:
                outcome[i, j] = 1
            else:
                outcome[i, j] = 2
    share = np.mean(outcome == 1)
    print(f"plain Newton converges to the saddle from {share:.0%} of starting points in [-2, 2]^2")

    ax = axes[1]
    cmap = ListedColormap(["#bfe3cf", "#c9d6f5", "#e5e7eb"])
    ax.pcolormesh(g, g, outcome, cmap=cmap, vmin=-0.5, vmax=2.5, shading="nearest")
    pos = np.linspace(0.5, 2, 100)
    ax.plot(pos, 1 / pos, color=COLORS["green"], lw=2.5)
    ax.plot(-pos, -1 / pos, color=COLORS["green"], lw=2.5)
    ax.plot(0, 0, "X", color="white", mec="k", ms=11)
    for start in [np.array([0.6, -0.5]), np.array([-0.3, 0.7]), np.array([0.9, -1.3])]:
        plain = newton(net.grad, Hn, start, steps=40)
        free = newton(net.grad, Hn, start, steps=200, saddle_free=True, damping=0.1, lr=0.5)
        ax.plot(*plain.T, "o-", ms=3, lw=1.2, color=COLORS["blue"])
        ax.plot(*free.T, "-", lw=1.8, color=COLORS["red"])
        ax.plot(*start, "o", color="white", mec="k", ms=6, zorder=5)
    ax.fill_between([], [], color="#bfe3cf", label="plain Newton $\\to$ a minimum")
    ax.fill_between([], [], color="#c9d6f5", label=f"plain Newton $\\to$ the saddle ({share:.0%})")
    ax.plot([], [], "o-", ms=3, color=COLORS["blue"], label="plain Newton paths")
    ax.plot([], [], color=COLORS["red"], lw=1.8, label="saddle-free Newton ($|\\lambda|$)")
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_aspect("equal")
    ax.set_xlabel("$w_1$")
    ax.set_ylabel("$w_2$")
    ax.set_title("(b) Plain Newton is attracted to saddles")
    ax.legend(fontsize=7.5, loc="lower left", frameon=True, framealpha=0.9)

    # (c) The network
    model, nobj, Xm, ym, gd_path = train_reference()
    start_k = 300
    start = gd_path[start_k]
    Hm = lambda t: hessian(nobj.grad, t, eps=1e-4)
    sfn = newton(nobj.grad, Hm, start, steps=40, saddle_free=True, damping=1e-3)
    plain = newton(nobj.grad, Hm, start, steps=12)
    lam, _ = spectrum(Hm(sfn[-1]))
    print(f"network: GD after {STEPS} steps {nobj.loss(gd_path[-1]):.4f}; "
          f"saddle-free Newton after {len(sfn) - 1} iterations {nobj.loss(sfn[-1]):.4f} "
          f"(Hessian there: min eigenvalue {lam[-1]:.1e}, {classify_critical_point(lam, 1e-6)})")

    ax = axes[2]
    k_gd = np.arange(start_k, len(gd_path))
    ax.loglog(k_gd - start_k + 1, losses_along(nobj, gd_path[start_k:]), color=COLORS["orange"], lw=2,
              label=f"gradient descent, $\\eta$ = {LR}")
    ax.loglog(np.arange(1, len(sfn) + 1), losses_along(nobj, sfn), "s-", ms=4, color=COLORS["blue"],
              label="saddle-free Newton, damping $10^{-3}$")
    ax.loglog(np.arange(1, len(plain) + 1), losses_along(nobj, plain), "x-", ms=6, color=COLORS["red"],
              label="plain Newton (diverges)")
    ax.set_ylim(0.06, 1e3)
    ax.set_xlabel(f"iteration (starting from GD step {start_k})")
    ax.set_ylabel("training loss")
    sfn_losses = losses_along(nobj, sfn)
    beat = int(np.argmax(sfn_losses < nobj.loss(gd_path[-1])))
    print(f"saddle-free Newton passes GD's final loss after {beat} iterations")
    ax.set_title(f"(c) Network: {beat} Newton steps beat {STEPS - start_k} GD steps")
    ax.legend(fontsize=8, loc="upper right")

    save(fig, "12_newton.png")


if __name__ == "__main__":
    main()
