"""Stochastic gradient descent as a stochastic differential equation.

A minibatch gradient is the full gradient plus noise xi with Cov(xi) = Sigma / B,
where Sigma is the covariance of per-example gradients. SGD is then the
Euler-Maruyama scheme for
    d theta = -grad L(theta) dt + sqrt(eta Sigma / B) dW.
Near a minimum the drift is -H (theta - theta*), an Ornstein-Uhlenbeck
process, so SGD never settles: it fluctuates with a stationary covariance C
that solves the Lyapunov equation
    H C + C H = (eta / B) Sigma.
Taking the trace against H gives the average excess loss
    E[L - L*] = 1/2 tr(H C) = eta tr(Sigma) / (4 B),
which does not depend on H at all. Halving the learning rate or doubling
the batch size halves the noise floor.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from _common import COLORS, LR, SEED, save, setup_style, train_reference
from gradient_flow.objectives import Quadratic
from gradient_flow.ode import euler_maruyama, gradient_flow_field, stationary_covariance
from gradient_flow.optim import gradient_descent, losses_along, sgd


def covariance_ellipse(ax, C, n_std, **kwargs):
    lam, V = np.linalg.eigh(C)
    angle = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    w, h = 2 * n_std * np.sqrt(lam[::-1])
    ax.add_patch(Ellipse((0, 0), w, h, angle=angle, fill=False, **kwargs))


def main():
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # (a) Ornstein-Uhlenbeck on a quadratic: cloud vs the Lyapunov prediction
    q = Quadratic.from_eigenvalues([2.0, 0.25], angle=0.6)
    S = np.array([[1.0, 0.3], [0.3, 0.5]])
    eta = 0.1
    G = np.linalg.cholesky(eta * S)
    path = euler_maruyama(gradient_flow_field(q.grad), G, np.array([2.5, -2.0]), eta, 30_000, seed=2)
    C = stationary_covariance(q.A, S, eta)
    empirical = np.cov(path[2000:].T)
    print(f"stationary covariance, Lyapunov:\n{C}\nempirical:\n{empirical}")

    ax = axes[0]
    ax.plot(*path[2000::3].T, ".", ms=1.2, color=COLORS["blue"], alpha=0.12)
    ax.plot(*path[:150].T, "-", lw=0.9, color=COLORS["orange"], label="first 150 SGD steps")
    gd = gradient_descent(q.grad, path[0], eta, 150)
    ax.plot(*gd.T, "-", lw=1.5, color="k", label="gradient descent (no noise)")
    for k, ls in [(1, "-"), (2, "--")]:
        covariance_ellipse(ax, C, k, color=COLORS["red"], lw=2, ls=ls, zorder=6)
    ax.plot([], [], color=COLORS["red"], label="$1\\sigma, 2\\sigma$ from $C = (I-\\eta H)C(I-\\eta H)+\\eta^2 S$")
    ax.set_aspect("equal")
    ax.set_xlim(-2.2, 2.8)
    ax.set_ylim(-2.4, 2.2)
    ax.set_title("(a) SGD on a quadratic settles into a Gaussian cloud")
    ax.legend(fontsize=7.5, loc="lower left")

    # (b) The network: SGD plateaus at a noise floor that depends on the batch size
    model, obj, X, y, gd_path = train_reference()
    theta0 = model.init(SEED)
    ax = axes[1]
    k = np.arange(0, len(gd_path), 10)
    ax.semilogy(k, losses_along(obj, gd_path[::10]), color="k", lw=2, label="full-batch GD", zorder=5)
    for B, color in [(4, COLORS["red"]), (16, COLORS["orange"]), (64, COLORS["blue"])]:
        p = sgd(model.minibatch_grad(X, y, B), theta0, LR, len(gd_path) - 1, seed=1)
        ax.semilogy(k, losses_along(obj, p[::10]), color=color, lw=1, alpha=0.85, label=f"SGD, batch {B}")
    ax.set_ylim(0.06, 1)
    ax.set_xlabel("step $k$")
    ax.set_ylabel("full training loss")
    ax.set_title(f"(b) Network, $\\eta$ = {LR}: smaller batches, higher floor")
    ax.legend(fontsize=8)

    # (c) Noise floor vs eta / B, against eta tr(Sigma) / (4B)
    theta_star = gradient_descent(obj.grad, gd_path[-1], LR, 3000)[-1]
    base = obj.loss(theta_star)
    Sigma = np.cov(model.per_example_grads(theta_star, X, y).T, bias=True)
    tr = np.trace(Sigma)
    settings = [(0.025, 4), (0.05, 2), (0.05, 8), (0.1, 8), (0.1, 32), (0.2, 8), (0.2, 32), (0.3, 64), (0.3, 16)]
    ratio, excess = [], []
    for eta_n, B in settings:
        p = sgd(model.minibatch_grad(X, y, B), theta_star, eta_n, 4000, seed=7)
        excess.append(losses_along(obj, p[1000::5]).mean() - base)
        ratio.append(eta_n / B)
    ratio, excess = np.array(ratio), np.array(excess)
    theory = ratio * tr / 4
    print(f"tr(Sigma) = {tr:.3f}; measured / predicted excess loss: {np.round(excess / theory, 2)}")

    ax = axes[2]
    xs = np.geomspace(ratio.min() / 1.5, ratio.max() * 1.5, 50)
    ax.loglog(xs, xs * tr / 4, "-", color=COLORS["red"], lw=2,
              label=f"theory $\\eta\\,\\mathrm{{tr}}\\,\\Sigma/(4B)$, tr $\\Sigma$ = {tr:.2f}")
    ax.loglog(ratio, excess, "o", ms=7, color=COLORS["blue"], mec="k", label="measured (average over 3000 steps)")
    for (eta_n, B), r, e in zip(settings, ratio, excess):
        ax.annotate(f"{eta_n}/{B}", (r, e), textcoords="offset points", xytext=(5, -10), fontsize=7)
    ticks = [0.003, 0.01, 0.03]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("$\\eta / B$")
    ax.set_ylabel("stationary excess loss $E[L] - L^*$")
    ax.set_title("(c) The noise floor scales with $\\eta/B$")
    ax.legend(fontsize=8, loc="upper left")

    save(fig, "11_sgd_noise.png")


if __name__ == "__main__":
    main()
