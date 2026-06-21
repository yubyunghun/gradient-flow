"""An exact solution: gradient flow on least squares is a matrix exponential.

For L(w) = 1/(2n) ||X w - y||^2 the gradient is H (w - w*) with
H = X^T X / n, so the gradient flow is the linear ODE
    w'(t) = -H (w - w*)    =>    w(t) = w* + exp(-H t) (w0 - w*).
Diagonalizing H = V Lambda V^T turns exp(-H t) into V exp(-Lambda t) V^T:
each eigen-direction relaxes independently with time constant 1/lambda_i.
Gradient descent replaces exp(-lambda eta) with (1 - eta lambda) per step.
"""

import matplotlib.pyplot as plt
import numpy as np

from _common import COLORS, save, setup_style
from gradient_flow.data import linear_regression
from gradient_flow.objectives import LeastSquares
from gradient_flow.ode import gradient_flow_field, linear_flow_solution, linear_gd_solution, rk4
from gradient_flow.optim import gradient_descent


def main():
    setup_style()
    X, y, _ = linear_regression(n=200, d=2, condition=8.0, noise=0.3, seed=3)
    ls = LeastSquares(X, y)
    lam, V = np.linalg.eigh(ls.A)
    w_star = ls.minimizer
    w0 = w_star + 2.2 * V[:, 0] + 0.6 * V[:, 1]
    print(f"H eigenvalues {lam}, condition number {lam[1] / lam[0]:.1f}")

    T = 3.0
    t = np.linspace(0, T, 301)
    exact = linear_flow_solution(ls.A, w_star, w0, t)
    h = 0.05
    numeric = rk4(gradient_flow_field(ls.grad), w0, h, int(round(T / h)))
    eta = 0.1
    gd = gradient_descent(ls.grad, w0, eta, int(round(T / eta)))
    gd_closed = linear_gd_solution(ls.A, w_star, w0, eta, int(round(T / eta)))
    print(f"max |GD iterates - closed form (I - eta H)^k| = {np.max(np.abs(gd - gd_closed)):.1e}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    r = 3.0
    g1 = np.linspace(w_star[0] - r, w_star[0] + r, 200)
    g2 = np.linspace(w_star[1] - r, w_star[1] + r, 200)
    A, B = np.meshgrid(g1, g2)
    Z = np.array([[ls.loss(np.array([a, b])) for a in g1] for b in g2])
    ax.contour(A, B, Z, levels=np.quantile(Z, np.linspace(0.01, 0.9, 14)), cmap="viridis", linewidths=0.8)
    ax.plot(*exact.T, color="k", lw=3, alpha=0.75, label="exact: $w^* + e^{-Ht}(w_0 - w^*)$")
    ax.plot(*numeric.T, "o", ms=3.5, mfc="white", color=COLORS["blue"], label=f"RK4, $h$ = {h}")
    ax.plot(*gd.T, "s-", ms=3, lw=1, color=COLORS["orange"], label=f"gradient descent, $\\eta$ = {eta}")
    for i, name in enumerate(["$v_{min}$", "$v_{max}$"]):
        ax.annotate("", xy=w_star + 1.6 * V[:, i], xytext=w_star,
                    arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=1.4))
        ax.text(*(w_star + 1.8 * V[:, i]), name, color=COLORS["red"])
    ax.plot(*w_star, "*", color=COLORS["red"], mec="k", ms=13)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("$w_1$")
    ax.set_ylabel("$w_2$")
    ax.set_title("Least squares: the flow curves toward $v_{min}$")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    C = (exact - w_star) @ V
    for i, color in [(1, COLORS["red"]), (0, COLORS["blue"])]:
        keep = np.abs(C[:, i]) > 1e-14  # stop before the coordinate reaches roundoff
        ax.semilogy(t[keep], np.abs(C[keep, i]), color=color, lw=2, label=f"$|c_{i + 1}(t)|$, $\\lambda$ = {lam[i]:.2f}")
        ax.semilogy(t, np.abs(C[0, i]) * np.exp(-lam[i] * t), "--", color="k", lw=0.8)
    ax.plot([], [], "--", color="k", lw=0.8, label="$|c_i(0)|\\,e^{-\\lambda_i t}$")
    ax.set_ylim(1e-14, 10)
    ax.set_xlabel("time $t$")
    ax.set_title("Eigen-coordinates decay independently")
    ax.legend(fontsize=8)

    ax = axes[2]
    err_rk = np.linalg.norm(numeric - linear_flow_solution(ls.A, w_star, w0, h * np.arange(len(numeric))), axis=1)
    err_gd = np.linalg.norm(gd - linear_flow_solution(ls.A, w_star, w0, eta * np.arange(len(gd))), axis=1)
    ax.semilogy(eta * np.arange(len(gd)), err_gd + 1e-18, color=COLORS["orange"], lw=2,
                label=f"gradient descent, $\\eta$ = {eta}")
    ax.semilogy(h * np.arange(len(numeric)), err_rk + 1e-18, color=COLORS["blue"], lw=2, label=f"RK4, $h$ = {h}")
    ax.set_ylim(1e-12, 1)
    ax.set_xlabel("time $t$")
    ax.set_ylabel("distance from the exact solution")
    ax.set_title("Checking the solvers against $e^{-Ht}$")
    ax.legend(fontsize=8)

    save(fig, "09_linear_closed_form.png")


if __name__ == "__main__":
    main()
