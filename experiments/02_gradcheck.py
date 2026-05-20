"""Verify backprop against finite differences, and show the error-vs-step tradeoff.

Truncation error from Taylor's theorem shrinks with eps (O(eps) one-sided,
O(eps^2) central), while floating-point roundoff grows like machine_eps / eps.
On a log-log plot this produces the characteristic V shape.
"""

import matplotlib.pyplot as plt
import numpy as np

from _common import COLORS, SEED, reference_problem, save, setup_style
from gradient_flow.gradcheck import check_gradient, directional_derivative_error


def main():
    setup_style()
    model, obj, X, y = reference_problem()
    theta = model.init(SEED)

    rel = check_gradient(obj, theta, eps=1e-6)
    print(f"relative error, backprop vs central differences over all {model.n_params} coords: {rel:.2e}")

    v = np.random.default_rng(1).standard_normal(model.n_params)
    eps = np.logspace(-1, -12, 45)
    central = np.array([directional_derivative_error(obj, theta, v, e, "central") for e in eps])
    forward = np.array([directional_derivative_error(obj, theta, v, e, "forward") for e in eps])

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.loglog(eps, forward, "o-", ms=3, color=COLORS["orange"], label="forward difference")
    ax.loglog(eps, central, "o-", ms=3, color=COLORS["blue"], label="central difference")
    ref = eps[eps > 1e-4]
    ax.loglog(ref, 3 * forward[0] * ref / eps[0], "--", color=COLORS["orange"], alpha=0.6, label="$\\propto\\varepsilon$")
    ax.loglog(ref, 3 * central[0] * (ref / eps[0]) ** 2, "--", color=COLORS["blue"], alpha=0.6, label="$\\propto\\varepsilon^2$")
    roundoff = eps[eps < 1e-6]
    ax.loglog(roundoff, 1e-16 / roundoff, ":", color=COLORS["gray"], label="roundoff $\\propto 1/\\varepsilon$")
    ax.invert_xaxis()
    ax.set_xlabel("step size $\\varepsilon$")
    ax.set_ylabel("|finite difference $-\\ \\nabla L\\cdot v$|")
    ax.set_title(f"Gradient check: backprop agrees to {rel:.0e} (relative)")
    ax.legend(fontsize=9)
    save(fig, "02_gradcheck.png")


if __name__ == "__main__":
    main()
