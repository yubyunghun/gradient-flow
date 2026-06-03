"""The Hessian spectrum, and why conditioning controls gradient descent.

Top: eigenvalues of the full 218 x 218 Hessian at initialization and after
training. A handful of large eigenvalues sit above a bulk of near-zero ones,
so the network's loss is extremely ill-conditioned.

Bottom: on a quadratic, gradient descent decouples in the Hessian's
eigenbasis. Writing e_k = theta_k - theta* = sum_i c_{k,i} v_i, each
coordinate evolves on its own: c_{k,i} = (1 - eta lambda_i)^k c_{0,i}.
A step size small enough for the sharpest direction (eta < 2 / lambda_max)
makes the flattest direction crawl, at rate 1 - lambda_min / lambda_max ~ 1 - 1/kappa.
"""

import matplotlib.pyplot as plt
import numpy as np

from _common import COLORS, LR, SEED, WEIGHT_DECAY, save, setup_style, train_reference
from gradient_flow.hessian import classify_critical_point, condition_number, hessian, spectrum
from gradient_flow.objectives import Quadratic
from gradient_flow.optim import gradient_descent


def main():
    setup_style()
    model, obj, X, y, path = train_reference()

    lam0, _ = spectrum(hessian(obj.grad, model.init(SEED)))
    lamK, _ = spectrum(hessian(obj.grad, path[-1]))
    kappa = condition_number(lamK)
    print(f"end of training: lambda_max = {lamK[0]:.3f}, lambda_min = {lamK[-1]:.2e}, "
          f"condition number of the positive part = {kappa:.0f}, negative eigenvalues: {(lamK < -1e-6).sum()}, "
          f"second derivative test: {classify_critical_point(lamK, tol=1e-6)}")
    print(f"2 / eta = {2 / LR:.2f} > lambda_max, so GD is stable here")

    fig = plt.figure(figsize=(13, 8.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.38, wspace=0.3)

    ax = fig.add_subplot(gs[0, :2])
    idx = np.arange(1, len(lamK) + 1)
    ax.plot(idx, lam0, "o", ms=3, color=COLORS["gray"], alpha=0.7, label="at initialization")
    ax.plot(idx, lamK, "o", ms=3, color=COLORS["blue"], label="after training")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(2 / LR, color=COLORS["red"], ls="--", lw=1.2, label=f"$2/\\eta$ = {2 / LR:.2f}")
    ax.axhline(WEIGHT_DECAY, color=COLORS["green"], ls=":", lw=1.2,
               label="weight decay $10^{-3}$: directions the data never uses")
    n_neg = int((lamK < -1e-6).sum())
    ax.set_xlabel("eigenvalue index $i$ (sorted)")
    ax.set_ylabel("$\\lambda_i$ (symlog)")
    ax.set_title(f"Hessian spectrum, {model.n_params} parameters: $\\lambda_{{max}}$ = {lamK[0]:.2f}, "
                 f"{n_neg} eigenvalues down to {lamK[-1]:.0e}\n"
                 "(the end point is a nearly flat saddle region, not yet a strict minimum)")
    ax.legend(loc="upper right", fontsize=8)

    ax = fig.add_subplot(gs[0, 2])
    pos = lamK[lamK > 1e-8]
    ax.hist(np.log10(pos), bins=30, color=COLORS["blue"], alpha=0.8)
    ax.set_xlabel("$\\log_{10}\\lambda_i$")
    ax.set_ylabel("count")
    ax.set_title("Positive eigenvalues:\na few sharp directions, a flat bulk")

    # Ill-conditioned quadratic: zig-zag in parameter space, clean decay in the eigenbasis
    lams = np.array([5.0, 0.2])
    q = Quadratic.from_eigenvalues(lams, angle=np.pi / 5)
    theta0 = np.array([-2.0, 1.4])
    eta = 0.37  # just under 2 / lambda_max = 0.4
    gd = gradient_descent(q.grad, theta0, eta, 60)

    ax = fig.add_subplot(gs[1, 0])
    g = np.linspace(-2.4, 2.4, 200)
    A, B = np.meshgrid(g, g)
    P = np.stack([A, B], axis=-1)
    Z = 0.5 * np.einsum("...i,ij,...j->...", P, q.A, P)
    ax.contour(A, B, Z, levels=np.geomspace(0.01, 15, 14), cmap="viridis", linewidths=0.9)
    ax.plot(*gd.T, "o-", ms=2.5, lw=1, color=COLORS["orange"])
    _, V = np.linalg.eigh(q.A)
    for i, name in [(1, "$v_1$"), (0, "$v_2$")]:
        ax.annotate("", xy=V[:, i] * 1.8, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=1.5))
        ax.text(*(V[:, i] * 2.0), name, color=COLORS["red"])
    ax.set_aspect("equal")
    ax.set_title(f"GD zig-zags, $\\kappa$ = {lams[0] / lams[1]:.0f}, $\\eta$ = {eta}")

    ax = fig.add_subplot(gs[1, 1])
    _, V = np.linalg.eigh(q.A)  # ascending: column 0 is lambda_min
    C = (gd - q.minimizer) @ V
    k = np.arange(len(gd))
    for col, lam, color in [(1, lams[0], COLORS["red"]), (0, lams[1], COLORS["blue"])]:
        factor = 1 - eta * lam
        ax.semilogy(k, np.abs(C[:, col]), "o", ms=3, color=color,
                    label=f"$|c_k|$ along $\\lambda$={lam}")
        ax.semilogy(k, np.abs(C[0, col]) * np.abs(factor) ** k, "-", color=color, alpha=0.6,
                    label=f"$|1-\\eta\\lambda|^k$ = {abs(factor):.3f}$^k$")
    ax.set_xlabel("step $k$")
    ax.set_title("In the eigenbasis: independent geometric decay")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 2])
    kappas = np.logspace(0.3, 3, 40)
    steps_needed = np.log(1e-3) / np.log(1 - 1 / kappas)  # eta = 1 / lambda_max
    ax.loglog(kappas, steps_needed, color=COLORS["purple"], lw=2)
    ax.loglog(kappas, 6.9 * kappas, "--", color=COLORS["gray"], label="$\\approx 6.9\\,\\kappa$")
    ax.set_xlabel("condition number $\\kappa$")
    ax.set_ylabel("steps to shrink error 1000x")
    ax.set_title("Iterations grow linearly with $\\kappa$")
    ax.legend()

    save(fig, "05_hessian_spectrum.png")


if __name__ == "__main__":
    main()
