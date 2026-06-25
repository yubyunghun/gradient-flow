"""A saddle, a valley of minima, and a conserved quantity.

The smallest "deep" network: one input, one hidden unit, one output, no
nonlinearity, target 1. Its loss L(w1, w2) = 1/2 (w1 w2 - 1)^2 has

* a critical point at the origin whose Hessian [[0, -1], [-1, 0]] has
  eigenvalues +1 and -1: the second derivative test says saddle;
* a whole hyperbola of minima w1 w2 = 1, where the Hessian has eigenvalues
  0 and w1^2 + w2^2. The zero eigenvalue points along the valley, so the
  second derivative test is inconclusive there (degenerate).

Gradient flow also conserves a quantity. With r = w1 w2 - 1,
    d/dt (w1^2 - w2^2) = 2 w1 (-r w2) - 2 w2 (-r w1) = 0,
so every trajectory stays on its own hyperbola w1^2 - w2^2 = const. This
"balancedness" is a known invariant of linear networks. Gradient descent
only approximately conserves it: each step changes it by
eta^2 r^2 (w2^2 - w1^2), so it drifts over time.
"""

import matplotlib.pyplot as plt
import numpy as np

from _common import COLORS, save, setup_style
from gradient_flow.hessian import classify_critical_point, hessian, spectrum
from gradient_flow.objectives import scalar_linear_net
from gradient_flow.ode import gradient_flow_field, rk4
from gradient_flow.optim import gradient_descent


def main():
    setup_style()
    net = scalar_linear_net()
    balance = lambda p: p[..., 0] ** 2 - p[..., 1] ** 2

    for point in [np.zeros(2), np.array([2.0, 0.5])]:
        vals, _ = spectrum(hessian(net.grad, point))
        print(f"Hessian eigenvalues at {point}: {np.round(vals, 6)} -> {classify_critical_point(vals, 1e-6)}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))

    ax = axes[0]
    g = np.linspace(-2.2, 2.2, 300)
    A, B = np.meshgrid(g, g)
    Z = 0.5 * (A * B - 1) ** 2
    ax.contourf(A, B, np.log10(Z + 1e-3), levels=30, cmap="viridis", alpha=0.85)
    U, W = -(A * B - 1) * B, -(A * B - 1) * A
    ax.streamplot(A, B, U, W, color="white", density=1.1, linewidth=0.6, arrowsize=0.8)
    for c in [-2, -1, -0.3, 0.3, 1, 2]:  # invariant hyperbolas w1^2 - w2^2 = c
        ax.contour(A, B, A**2 - B**2, levels=[c], colors=COLORS["orange"], linewidths=0.8, linestyles="--")
    pos = g[g > 0.4]
    ax.plot(pos, 1 / pos, color=COLORS["red"], lw=2.5, label="minima: $w_1 w_2 = 1$")
    ax.plot(-pos, -1 / pos, color=COLORS["red"], lw=2.5)
    ax.plot(0, 0, "X", color="white", mec="k", ms=11, label="saddle (eigenvalues $\\pm 1$)")

    starts = [np.array([0.05, -0.04]), np.array([-1.8, 0.4]), np.array([1.6, -1.2]), np.array([0.3, 2.0])]
    h, T = 0.01, 12.0
    for s in starts:
        flow = rk4(gradient_flow_field(net.grad), s, h, int(T / h))
        ax.plot(*flow.T, color="k", lw=2)
        ax.plot(*s, "o", color="white", mec="k", ms=6)
    ax.plot([], [], color="k", lw=2, label="gradient flow (RK4)")
    ax.plot([], [], "--", color=COLORS["orange"], label="$w_1^2 - w_2^2$ = const")
    ax.set_xlim(g[0], g[-1])
    ax.set_ylim(g[0], g[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("$w_1$")
    ax.set_ylabel("$w_2$")
    ax.set_title("$L = \\frac{1}{2}(w_1 w_2 - 1)^2$: trajectories ride the hyperbolas")
    ax.legend(fontsize=8, loc="lower left", frameon=True, framealpha=0.9)

    ax = axes[1]
    s = np.array([1.6, -1.2])
    for eta, color in [(0.2, COLORS["red"]), (0.1, COLORS["orange"]), (0.05, COLORS["purple"])]:
        path = gradient_descent(net.grad, s, eta, int(T / eta))
        t = eta * np.arange(len(path))
        ax.plot(t, balance(path) - balance(s), color=color, lw=2, label=f"gradient descent, $\\eta$ = {eta}")
    flow = rk4(gradient_flow_field(net.grad), s, h, int(T / h))
    ax.plot(h * np.arange(len(flow)), balance(flow) - balance(s), color="k", lw=2,
            label=f"gradient flow, RK4 $h$ = {h} (drift {abs(balance(flow[-1]) - balance(s)):.0e})")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("time $t$")
    ax.set_ylabel("change in $w_1^2 - w_2^2$")
    ax.set_title("Conserved by the flow; GD drifts $O(\\eta^2)$ per step, $O(\\eta)$ in total")
    ax.legend(fontsize=8, loc="center right")

    save(fig, "10_saddle.png")


if __name__ == "__main__":
    main()
