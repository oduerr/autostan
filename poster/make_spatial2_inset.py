#!/usr/bin/env python3
"""The spatial_2 dataset in one small panel, for use as an inset.

All 600 locations at once: the 150 the agent is *trained* on are drawn as
circles sized by their count, the 450 it is *scored* on as pale grey dots. That
is the whole point of the panel — the agent never sees the grey ones, and it is
never told they lie on a grid.

Inputs (both public, no protected read at run time):
    datasets/spatial_2/train.csv                     x_coord, y_coord, count
    paper_v2/poster/figures/spatial2_locations.csv   x_coord, y_coord  (test)

`spatial2_locations.csv` holds the 450 *coordinates only* — no counts, no
response of any kind — extracted once from `protected/test.csv` with Oliver's
explicit go-ahead, after which `setup_permissions.sh` re-locked the directory.
Keeping the coordinates here means this figure regenerates with the protections
in place.

    .venv/bin/python paper_v2/poster/make_spatial2_inset.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
FIGDIR = os.path.join(HERE, "figures")

INK, MUTED = "#14181f", "#5b6572"
BLUE = "#0353a4"          # train — the poster's "what the agent sees" colour
GREY = "#c9ced6"          # test — held out


def read(path, cols):
    with open(path) as fh:
        return [tuple(float(r[c]) for c in cols) for r in csv.DictReader(fh)]


def main():
    train = read(os.path.join(REPO, "datasets", "spatial_2", "train.csv"),
                 ("x_coord", "y_coord", "count"))
    test = read(os.path.join(FIGDIR, "spatial2_locations.csv"),
                ("x_coord", "y_coord"))

    fig, ax = plt.subplots(figsize=(4.6, 4.6))

    ax.scatter([p[0] for p in test], [p[1] for p in test], s=13, c=GREY,
               linewidths=0, zorder=1)
    # area ∝ count, with a floor so the 19 % zeros stay visible as open rings
    sizes = [22 + 5.2 * c for (_, _, c) in train]
    ax.scatter([p[0] for p in train], [p[1] for p in train], s=sizes,
               facecolors="none", edgecolors=BLUE, linewidths=1.5, zorder=3)

    ax.set_xlim(-0.4, 12.4)
    ax.set_ylim(-0.4, 13.9)          # headroom for the two labels
    ax.set_aspect("equal")
    ax.set_xticks([0, 4, 8, 12])
    ax.set_yticks([0, 4, 8, 12])
    ax.tick_params(labelsize=11, length=3, color=MUTED, labelcolor=MUTED)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#d5dce4")

    ax.text(0.0, 13.25, "train — 150 counts, circle size = count",
            fontsize=12.5, color=BLUE, fontweight="bold", va="center")
    ax.text(0.0, 12.35, "test — 450 locations, never shown to the agent",
            fontsize=12.5, color=MUTED, va="center")

    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        # opaque: this is layered over the leaderboard's grid and its dashed
        # reference lines, which must not show through
        fig.savefig(os.path.join(FIGDIR, f"spatial2_dataset.{ext}"),
                    dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote figures/spatial2_dataset.{{pdf,png}}  "
          f"({len(train)} train, {len(test)} test locations)")


if __name__ == "__main__":
    main()
