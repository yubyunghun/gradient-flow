"""Animate gradient descent moving across the PCA slice of the loss landscape.

Frames are spaced logarithmically in the step count, because the path covers
most of its distance early and then creeps along the valley floor.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm

from _common import COLORS, FIGURES, log_levels, setup_style, train_reference
from gradient_flow.landscape import loss_grid, pca_directions, project
from gradient_flow.optim import losses_along


def main():
    setup_style()
    model, obj, X, y, path = train_reference()
    center = path[-1]
    d1, d2, explained = pca_directions(path, center)
    coords, _ = project(path, center, d1, d2)
    losses = losses_along(obj, path)

    lo, hi = coords.min(axis=0), coords.max(axis=0)
    span = hi - lo
    a = np.linspace(lo[0] - 0.2 * span[0], hi[0] + 0.2 * span[0], 51)
    b = np.linspace(lo[1] - 0.2 * span[1], hi[1] + 0.2 * span[1], 51)
    Z = loss_grid(obj.loss, center, d1, d2, a, b)

    frames = np.unique(np.r_[0, np.geomspace(1, len(path) - 1, 90).astype(int)])
    frames = np.r_[frames, [frames[-1]] * 15]  # hold the last frame

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.98, bottom=0.14, top=0.88)
    A, B = np.meshgrid(a, b)
    ax.contourf(A, B, Z, levels=log_levels(Z), norm=LogNorm(), cmap="viridis", extend="max")
    ax.contour(A, B, Z, levels=log_levels(Z), colors="white", linewidths=0.3, alpha=0.5)
    ax.plot(*coords[-1], "*", color=COLORS["red"], mec="k", ms=12)
    line, = ax.plot([], [], color=COLORS["orange"], lw=2)
    dot, = ax.plot([], [], "o", color="white", mec="k", ms=7)
    ax.set_xlabel(f"PC1 ({explained[0]:.0%})")
    ax.set_ylabel(f"PC2 ({explained[1]:.0%})")
    ax.grid(False)

    ax2.semilogy(np.arange(1, len(path) + 1), losses, color=COLORS["gray"], lw=1, alpha=0.4)
    ax2.set_xscale("log")
    trail, = ax2.plot([], [], color=COLORS["blue"], lw=2)
    marker, = ax2.plot([], [], "o", color=COLORS["blue"], mec="k", ms=6)
    ax2.set_xlabel("step $k$ + 1")
    ax2.set_ylabel("loss")
    title = fig.suptitle("")

    def update(i):
        k = frames[i]
        line.set_data(coords[:k + 1, 0], coords[:k + 1, 1])
        dot.set_data([coords[k, 0]], [coords[k, 1]])
        steps = np.arange(1, k + 2)
        trail.set_data(steps, losses[:k + 1])
        marker.set_data([k + 1], [losses[k]])
        title.set_text(f"Gradient descent on a 218-parameter network, step {k}, loss {losses[k]:.3f}")
        return line, dot, trail, marker, title

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    out = FIGURES / "training.gif"
    anim.save(out, writer=PillowWriter(fps=15), dpi=80)
    plt.close(fig)
    print(f"saved {out.relative_to(FIGURES.parent)} ({out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
