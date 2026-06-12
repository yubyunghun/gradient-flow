"""The step-size limit eta < 2 / lambda_max, in theory and in a real network.

Gradient descent is forward Euler on the gradient flow. Linearized at a
minimum, one step multiplies the error component along the Hessian
eigenvector v_i by (1 - eta lambda_i). The flow itself always decays, but the
discretization decays only when |1 - eta lambda_i| < 1 for every i, so
eta < 2 / lambda_max. Past that, the sharpest direction flips sign every step
and grows.

In the network, lambda_max (the sharpness) is not fixed: it rises during
training. With eta = 0.5 it crosses 2 / eta = 4, the top direction starts to
oscillate and grow, the loss spikes, and gradient descent ends up bouncing
across the valley in a period-2 orbit instead of converging.
"""

import matplotlib.pyplot as plt
import numpy as np

from _common import COLORS, SEED, reference_problem, save, setup_style
from gradient_flow.hessian import power_iteration
from gradient_flow.objectives import Quadratic
from gradient_flow.optim import gradient_descent, losses_along

UNSTABLE_LR = 0.5
STEPS = 2500


def main():
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    fig.subplots_adjust(hspace=0.42, wspace=0.4)

    # (a) A quadratic with lambda_max = 2: GD on both sides of eta = 2 / lambda_max = 1
    q = Quadratic.from_eigenvalues([2.0, 0.3], angle=0.5)
    theta0 = np.array([1.0, 1.0])
    ax = axes[0, 0]
    for ratio, color in [(0.5, COLORS["blue"]), (1.0, COLORS["green"]), (1.9, COLORS["purple"]),
                         (2.04, COLORS["red"])]:
        eta = ratio / 2.0
        path = gradient_descent(q.grad, theta0, eta, 120)
        ax.semilogy(losses_along(q, path), color=color, label=f"$\\eta\\lambda_{{max}}$ = {ratio}")
    ax.set_xlabel("step $k$")
    ax.set_ylabel("loss")
    ax.set_title("(a) Quadratic: stable iff $\\eta\\lambda_{max} < 2$")
    ax.legend(fontsize=8)

    # (b) The amplification factor of one Euler step vs the exact flow
    ax = axes[0, 1]
    z = np.linspace(0, 3, 400)
    ax.plot(z, np.abs(1 - z), color=COLORS["orange"], lw=2, label="GD / Euler: $|1-\\eta\\lambda|$")
    ax.plot(z, np.exp(-z), color=COLORS["blue"], lw=2, label="exact flow over time $\\eta$: $e^{-\\eta\\lambda}$")
    ax.axhline(1, color="k", lw=0.8)
    ax.axvspan(2, 3, color=COLORS["red"], alpha=0.1)
    ax.text(2.08, 1.6, "unstable:\nerror grows", color=COLORS["red"])
    ax.axvspan(1, 2, color=COLORS["purple"], alpha=0.07)
    ax.text(1.08, 1.6, "stable but\noscillating", color=COLORS["purple"])
    ax.set_xlabel("$\\eta\\lambda$")
    ax.set_ylabel("factor per step")
    ax.set_ylim(0, 2.1)
    ax.set_title("(b) Per-step amplification along an eigenvector")
    ax.legend(fontsize=8, loc="upper left")

    # (c) and (d): the network, trained with eta = 0.5
    model, obj, X, y = reference_problem()
    path = gradient_descent(obj.grad, model.init(SEED), UNSTABLE_LR, STEPS)
    losses = losses_along(obj, path)
    every = 20
    ks = np.arange(0, len(path), every)
    sharp, vecs = [], []
    v = None
    for k in ks:
        lam, v = power_iteration(obj.grad, path[k], iters=60 if v is not None else 300, v0=v)
        sharp.append(lam)
        vecs.append(v)
    sharp = np.array(sharp)
    cross = ks[np.argmax(sharp > 2 / UNSTABLE_LR)]
    print(f"sharpness crosses 2/eta = {2 / UNSTABLE_LR} at step ~{cross}; "
          f"final sharpness {sharp[-1]:.3f}, final loss {losses[-1]:.4f}")

    ax = axes[1, 0]
    ax.plot(ks, sharp, color=COLORS["blue"], lw=2, label="sharpness $\\lambda_{max}(\\theta_k)$")
    ax.axhline(2 / UNSTABLE_LR, color=COLORS["red"], ls="--", label=f"$2/\\eta$ = {2 / UNSTABLE_LR:.0f}")
    ax.axvline(cross, color=COLORS["gray"], ls=":", lw=1)
    ax.set_xlabel("step $k$")
    ax.set_ylabel("$\\lambda_{max}$")
    ax2 = ax.twinx()
    ax2.semilogy(losses, color=COLORS["orange"], alpha=0.8, lw=1.2)
    ax2.set_ylabel("loss", color=COLORS["orange"])
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.plot([], [], color=COLORS["orange"], label="loss (right axis)")
    ax.set_title(f"(c) Network, $\\eta$ = {UNSTABLE_LR}: sharpness rises past $2/\\eta$")
    ax.legend(fontsize=8, loc="center right")

    # The oscillating part of the motion along the top eigenvector. The second difference
    # theta_{k+1} - 2 theta_k + theta_{k-1} cancels slow downhill drift, and for a mode that
    # flips sign every step (factor 1 - eta*lambda < -1) it is 4x that mode's amplitude.
    ax = axes[1, 1]
    _, v_top = power_iteration(obj.grad, path[cross + 300], iters=1000)
    second = path[2:] - 2 * path[1:-1] + path[:-2]
    proj = second @ v_top
    window = slice(cross - 300, cross + 900)
    k_axis = np.arange(1, len(path) - 1)[window]
    late = proj[cross + 600:cross + 900]
    flips = np.mean(np.sign(late[1:]) != np.sign(late[:-1]))
    ax.semilogy(k_axis, np.abs(proj[window]), lw=0.8, color=COLORS["purple"],
                label=f"after the spike, sign flips on {flips:.0%} of steps")
    ax.axvline(cross, color=COLORS["gray"], ls=":", lw=1, label="$\\lambda_{max}$ crosses $2/\\eta$")
    ax.set_xlabel("step $k$")
    ax.set_ylabel("$|(\\theta_{k+1}-2\\theta_k+\\theta_{k-1})\\cdot v_{max}|$")
    ax.set_title("(d) Top-eigenvector motion grows geometrically,\nthen saturates in a period-2 oscillation")
    ax.legend(fontsize=8, loc="upper left")

    save(fig, "06_stability.png")


if __name__ == "__main__":
    main()
