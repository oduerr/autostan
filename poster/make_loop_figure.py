#!/usr/bin/env python3
"""The NLPD sparkline that sits inside the agent box of the Panel 1 figure.

The rest of that figure used to live here too, drawn box-by-box in matplotlib.
It is now `figures/loop_overview.tex` (TikZ, \\input from poster.tex): matplotlib
has no text metrics at draw time, so every label was hand-placed and four of
them ended up outside their boxes. TikZ nodes wrap instead.

What stays here is the only part of that figure that is *data*: the NLPD
trajectory of a real run — gemma4:31b on regression_1d, run
20260511_205920 — so "the agent iterates" is shown, not asserted.

    .venv/bin/python paper_v2/poster/make_loop_figure.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")

INK, MUTED, LINE = "#14181f", "#5b6572", "#d5dce4"
ACCENT, GREEN = "#0353a4", "#12795a"

# results_agent_laptop/benchmarks/regression_1d/20260511_205920_gemma4:31b
TRAJ = [2.2426, 2.2687, 1.5555, 1.1747, 1.1727, 2.5257, 1.1951, 1.1852]
BEST_I = 4          # index of the best iteration (iteration 5)


def main():
    fig, ax = plt.subplots(figsize=(4.5, 1.85))
    xs = list(range(1, len(TRAJ) + 1))

    ax.plot(xs, TRAJ, "-", color=ACCENT, lw=2.0, alpha=0.75, zorder=2)
    ax.plot(xs, TRAJ, "o", color=ACCENT, ms=6.0, zorder=3,
            markeredgecolor="white", markeredgewidth=1.0)
    ax.plot([xs[BEST_I]], [TRAJ[BEST_I]], "o", color=GREEN, ms=9.5, zorder=4,
            markeredgecolor="white", markeredgewidth=1.4)

    ax.annotate(f"{TRAJ[0]:.2f}", (xs[0], TRAJ[0]), xytext=(2, 7),
                textcoords="offset points", fontsize=11, color=ACCENT,
                fontweight="bold")
    ax.annotate(f"best {TRAJ[BEST_I]:.2f}", (xs[BEST_I], TRAJ[BEST_I]),
                xytext=(-6, -15), textcoords="offset points", fontsize=11,
                color=GREEN, fontweight="bold")

    ax.set_xlim(0.5, len(TRAJ) + 0.5)
    ax.set_ylim(0.95, 2.75)
    ax.set_xticks([1, 4, 8])
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10, length=3, color=MUTED,
                   labelcolor=MUTED)
    ax.set_xlabel("iteration  ·  lower = better", fontsize=10.5, color=MUTED,
                  labelpad=2)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(LINE)

    fig.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"loop_sparkline.{ext}"), dpi=220,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote figures/loop_sparkline.{pdf,png}")


if __name__ == "__main__":
    main()
