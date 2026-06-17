"""Momentum is a damped harmonic oscillator.

Heavy-ball momentum discretizes theta'' + gamma theta' + grad L(theta) = 0.
On a quadratic, each Hessian eigen-direction becomes a scalar oscillator
    x'' + gamma x' + lambda x = 0,
with characteristic equation r^2 + gamma r + lambda = 0, so
    r = (-gamma +- sqrt(gamma^2 - 4 lambda)) / 2.
gamma < 2 sqrt(lambda): complex roots, underdamped (overshoots and rings)
gamma = 2 sqrt(lambda): repeated root, critically damped (fastest without overshoot)
gamma > 2 sqrt(lambda): real roots, overdamped (sluggish)
One gamma cannot be critical for every eigenvalue, which is why momentum
helps most on ill-conditioned problems: it can be tuned between them.
"""

import matplotlib.pyplot as plt
import numpy as np

from _common import COLORS, save, setup_style
from gradient_flow.objectives import Quadratic
from gradient_flow.ode import heavy_ball_field, rk4
from gradient_flow.optim import gradient_descent, heavy_ball, losses_along, momentum_to_ode


def oscillator_exact(lam, gamma, x0, t):
    """Closed-form solution of x'' + gamma x' + lam x = 0 with x(0) = x0, x'(0) = 0."""
    disc = gamma**2 - 4 * lam
    if disc < -1e-12:
        a, w = -gamma / 2, np.sqrt(-disc) / 2
        return x0 * np.exp(a * t) * (np.cos(w * t) - a / w * np.sin(w * t))
    if abs(disc) <= 1e-12:
        r = -gamma / 2
        return x0 * np.exp(r * t) * (1 - r * t)
    r1, r2 = (-gamma + np.sqrt(disc)) / 2, (-gamma - np.sqrt(disc)) / 2
    return x0 * (r2 * np.exp(r1 * t) - r1 * np.exp(r2 * t)) / (r2 - r1)


def main():
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # (a) Three damping regimes on x'' + gamma x' + x = 0: exact solution vs RK4
    ax = axes[0]
    lam = 1.0
    t = np.linspace(0, 15, 600)
    h = t[1] - t[0]
    q1 = Quadratic(np.array([[lam]]))
    for gamma, name, color in [(0.4, "underdamped", COLORS["red"]),
                               (2.0, "critical", COLORS["green"]),
                               (6.0, "overdamped", COLORS["blue"])]:
        ax.plot(t, oscillator_exact(lam, gamma, 1.0, t), color=color, lw=2,
                label=f"$\\gamma$ = {gamma} ({name})")
        num = rk4(heavy_ball_field(q1.grad, gamma), np.array([1.0, 0.0]), h, len(t) - 1)
        ax.plot(t[::25], num[::25, 0], "o", ms=3.5, color=color, mfc="white")
    ax.axhline(0, color="k", lw=0.6)
    ax.plot([], [], "o", color="k", mfc="white", ms=3.5, label="RK4 on the first-order system")
    ax.set_xlabel("time $t$")
    ax.set_ylabel("$x(t)$")
    ax.set_title("(a) $x'' + \\gamma x' + x = 0$: lines exact, dots RK4")
    ax.legend(fontsize=8)

    # (b) Ill-conditioned quadratic: GD vs heavy ball paths
    lams = np.array([10.0, 0.1])
    kappa = lams[0] / lams[1]
    q = Quadratic.from_eigenvalues(lams, angle=np.pi / 6)
    theta0 = np.array([-2.0, 1.5])
    steps = 150
    L, mu = lams
    eta = 1.0 / L
    gd = gradient_descent(q.grad, theta0, eta, steps)
    # With step eta, mode lambda obeys z^2 - (1 + beta - eta lambda) z + beta = 0. Its roots
    # coincide (critical damping) for the slowest mode when beta = (1 - sqrt(eta mu))^2. In the
    # ODE picture that is gamma = (1 - beta) / sqrt(eta), close to 2 sqrt(mu).
    beta_hb = (1 - np.sqrt(eta * mu)) ** 2
    _, gamma = momentum_to_ode(eta, beta_hb)
    print(f"beta = {beta_hb:.2f} <-> gamma = {gamma:.3f}; critical damping 2 sqrt(mu) = {2 * np.sqrt(mu):.3f}")
    hb = heavy_ball(q.grad, theta0, eta, beta_hb, steps)
    hb_small = heavy_ball(q.grad, theta0, eta, 0.5, steps)

    ax = axes[1]
    g = np.linspace(-2.5, 2.5, 220)
    A, B = np.meshgrid(g, g)
    P = np.stack([A, B], axis=-1)
    Z = 0.5 * np.einsum("...i,ij,...j->...", P, q.A, P)
    ax.contour(A, B, Z, levels=np.geomspace(0.005, 30, 14), cmap="viridis", linewidths=0.8)
    ax.plot(*gd[:60].T, "o-", ms=2, lw=1, color=COLORS["orange"], label="gradient descent")
    ax.plot(*hb[:60].T, "o-", ms=2, lw=1, color=COLORS["purple"], label=f"heavy ball, $\\beta$ = {beta_hb:.2f}")
    ax.set_aspect("equal")
    ax.set_title(f"(b) First 60 steps, $\\kappa$ = {kappa:.0f}, $\\eta = 1/\\lambda_{{max}}$")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[2]
    loss_gd, loss_hb = losses_along(q, gd), losses_along(q, hb)
    ax.semilogy(loss_gd, color=COLORS["orange"], lw=2, label="gradient descent")
    ax.semilogy(losses_along(q, hb_small), color=COLORS["gray"], lw=2, label="heavy ball, $\\beta$ = 0.5")
    ax.semilogy(loss_hb, color=COLORS["purple"], lw=2, label=f"heavy ball, $\\beta$ = {beta_hb:.2f}")
    k = np.arange(steps + 1)
    rate_gd = (1 - 1 / kappa) ** 2  # loss ~ (slowest error component)^2
    rate_hb = beta_hb  # repeated root of modulus sqrt(beta), squared
    ax.semilogy(k, 3 * loss_gd[-1] * rate_gd ** (k - steps), "--", color=COLORS["orange"], alpha=0.5,
                label="$(1-1/\\kappa)^{2k}$")
    ax.semilogy(k, 3 * loss_hb[-1] * rate_hb ** (k - steps), "--", color=COLORS["purple"], alpha=0.5,
                label="$\\beta^{k} = (1-1/\\sqrt{\\kappa})^{2k}$")
    ax.set_ylim(1e-14, 1e2)
    ax.set_xlabel("step $k$")
    ax.set_ylabel("loss")
    ax.set_title("(c) Rate $1-1/\\kappa$ becomes $1-1/\\sqrt{\\kappa}$")
    ax.legend(fontsize=7.5)

    save(fig, "08_momentum.png")


if __name__ == "__main__":
    main()
