"""Gradient descent is forward Euler: compare it with RK4 on the network itself.

Solve the gradient flow ODE theta' = -grad L(theta) for the 218-parameter
network up to time T with a very accurate RK4 run, then measure how far
gradient descent (Euler with h = eta) and coarser RK4 runs land from it.
Euler's global error shrinks like O(eta) and RK4's like O(h^4), and
gradient descent with a small learning rate follows the continuous flow.
"""

import matplotlib.pyplot as plt
import numpy as np

from _common import COLORS, SEED, reference_problem, save, setup_style
from gradient_flow.landscape import pca_directions, project
from gradient_flow.ode import gradient_flow_field, rk4
from gradient_flow.optim import gradient_descent

T = 40.0


def main():
    setup_style()
    model, obj, X, y = reference_problem()
    theta0 = model.init(SEED)
    field = gradient_flow_field(obj.grad)

    h_ref = 0.005
    reference = rk4(field, theta0, h_ref, int(round(T / h_ref)))
    end = reference[-1]

    etas = np.array([0.4, 0.2, 0.1, 0.05, 0.025])
    gd_paths = {eta: gradient_descent(obj.grad, theta0, eta, int(round(T / eta))) for eta in etas}
    gd_err = np.array([np.linalg.norm(gd_paths[eta][-1] - end) for eta in etas])

    hs = np.array([0.4, 0.2, 0.1, 0.05])
    rk_err = np.array([np.linalg.norm(rk4(field, theta0, h, int(round(T / h)))[-1] - end) for h in hs])

    slope_gd = np.polyfit(np.log(etas), np.log(gd_err), 1)[0]
    slope_rk = np.polyfit(np.log(hs), np.log(rk_err), 1)[0]
    print(f"observed order: gradient descent {slope_gd:.2f} (Euler, expect 1), RK4 {slope_rk:.2f} (expect 4)")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    d1, d2, _ = pca_directions(reference, center=end)
    coords, _ = project(reference, end, d1, d2)
    ax.plot(*coords.T, color="k", lw=3, alpha=0.8, label="gradient flow (RK4, $h$ = 0.005)", zorder=1)
    colors = [COLORS["red"], COLORS["orange"], COLORS["purple"], COLORS["green"], COLORS["blue"]]
    for eta, color in zip(etas[:3], colors):
        c, _ = project(gd_paths[eta], end, d1, d2)
        ax.plot(*c.T, "o-", ms=2.5, lw=1, color=color, label=f"gradient descent, $\\eta$ = {eta}")
    ax.plot(*coords[0], "o", color="white", mec="k", ms=8, zorder=5)
    ax.set_xlabel("PC1 of the flow")
    ax.set_ylabel("PC2")
    ax.set_title(f"GD paths lie on the gradient flow (time $t \\leq$ {T:.0f}, $k = t/\\eta$ steps)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.loglog(etas, gd_err, "o-", color=COLORS["orange"], lw=2,
              label=f"gradient descent = Euler (slope {slope_gd:.2f})")
    ax.loglog(hs, rk_err, "s-", color=COLORS["blue"], lw=2, label=f"RK4 (slope {slope_rk:.2f})")
    ax.loglog(etas, gd_err[-1] * etas / etas[-1] * 1.8, "--", color=COLORS["orange"], alpha=0.5,
              label="$O(h)$")
    ax.loglog(hs, rk_err[-1] * (hs / hs[-1]) ** 4 * 1.8, "--", color=COLORS["blue"], alpha=0.5,
              label="$O(h^4)$")
    ticks = np.union1d(etas, hs)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("step size $h$ (= learning rate $\\eta$ for GD)")
    ax.set_ylabel(f"$\\|\\theta_h(T) - \\theta(T)\\|$ at $T$ = {T:.0f}")
    ax.set_title("Global error vs step size on the 218-parameter network")
    ax.legend(fontsize=8)

    save(fig, "07_euler_vs_rk4.png")


if __name__ == "__main__":
    main()
