"""Shared setup for the experiment scripts: the reference problem and plot style."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gradient_flow.data import two_moons  # noqa: E402
from gradient_flow.mlp import MLP  # noqa: E402
from gradient_flow.optim import gradient_descent  # noqa: E402

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# The reference problem used throughout: a 2-12-12-2 tanh network (218 parameters)
# classifying two moons with full-batch gradient descent.
SIZES = [2, 12, 12, 2]
WEIGHT_DECAY = 1e-3
LR = 0.3
STEPS = 4000
SEED = 0

COLORS = {
    "blue": "#2f6fdf",
    "orange": "#e8833a",
    "green": "#2a9d6f",
    "red": "#d1495b",
    "purple": "#7a5cc7",
    "gray": "#6b7280",
}


def setup_style():
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
            "image.cmap": "viridis",
        }
    )


def reference_problem(n=200):
    X, y = two_moons(n=n, noise=0.15, seed=SEED)
    model = MLP(SIZES, activation="tanh", loss="cross_entropy", weight_decay=WEIGHT_DECAY)
    return model, model.objective(X, y), X, y


def train_reference(lr=LR, steps=STEPS):
    model, obj, X, y = reference_problem()
    path = gradient_descent(obj.grad, model.init(SEED), lr, steps)
    return model, obj, X, y, path


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / name
    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out.relative_to(FIGURES.parent)}")


def log_levels(Z, n=25):
    lo, hi = np.log10(Z.min()), np.log10(np.percentile(Z, 99))
    return np.logspace(lo, hi, n)
