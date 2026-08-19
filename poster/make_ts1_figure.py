#!/usr/bin/env python3
"""Panel 5 figure — observability beats model choice, on `time_series_1`.

    ../figures/ts1_sighted.pdf   (+ .png)
    ../figures/ts1_iters/vNN.pdf — every design iteration, kept on purpose

Replaces the slide-scale raster `ts1_sighted.png`, which was copied out of the
deck with no generator and no provenance. Every number below is quoted from a
run record; see PROVENANCE.

    .venv/bin/python paper_v2/poster/make_ts1_figure.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
ITERS = os.path.join(FIG, "ts1_iters")

# ---------------------------------------------------------------- PROVENANCE
#
# BLIND — the MCP harness. Agent sees get_data_summary (4 numbers per column)
# and the scalar NLPD. best_nlpd per seed, from
#   results_agent/benchmarks/time_series_1/*/run.json
#
# SIGHTED — the same LLM driving OpenCode, a CLI agent that can read train.csv,
# plot it and run an ACF. Per-seed best from
#   results/_archive/opencode_{dsflash,glm47}_locked/progress.txt
# "_locked" matters: an earlier sweep ran while protected/ was world-readable
# and is quarantined under _archive/CONTAMINATED_unlocked_protected/. These are
# the runs made after the permissions were fixed on 2026-08-09.
#
# DISQUALIFIED — glm-4.7 seed 3, iteration 4, NLPD 1.4626. Its generated
# quantities block walks the test set forward feeding the TRUE held-out value
# into the next prediction:
#     mu_test = intercept + slope*t_test[n] + ar_coef*(mu_test_prev - mu_prev);
#     log_lik[n] = normal_lpdf(y_test[n] | mu_test, sigma);
#     mu_test_prev = y_test[n];        // <- the observed y, not the predicted
# That is a one-step-ahead filtering score, not the joint held-out predictive
# the benchmark asks for, so it is not comparable to anything else on the axis.
# Source: results/_archive/opencode_glm47_locked/seed3.log
#
# THE HEADLINE NUMBER is median-to-median, 1.5905 -> 0.4938 = +1.10 nats,
# which is what the Panel 5 prose says. The old PNG showed +1.14, i.e.
# best-to-best (1.5845 -> 0.4474), so the figure and the poster body disagreed.
# Medians win: one lucky seed should not carry the claim.

# "our harness" vs "OpenCode" rather than "blind" vs "sighted": the contrast
# the poster is drawing is between two HARNESSES, one of which happens to be
# ours, and naming them by what they are beats naming them by a metaphor.
HARNESS = {                                # our MCP harness, best NLPD per seed
    "deepseek-v4-flash": [1.5845, 1.5905, 1.5905],
    "glm-4.7":           [1.3795, 1.5898, 1.5903],
}
OPENCODE = {                               # OpenCode CLI, best NLPD per seed
    "deepseek-v4-flash": [0.4474, 0.4938, 1.6020],
    "glm-4.7":           [1.5904],
}
# glm-4.7's other two sighted seeds scored 1.3139 and 1.3636 but at R-hat 2.33
# and 2.86 — not converged, so not scoreable. Drawn as hollow, outside the
# median, because dropping them silently would overstate how flat glm is.
OPENCODE_NOCONV = {"glm-4.7": [1.3139, 1.3636]}
DISQUALIFIED = {"glm-4.7": 1.4626}
# glm-4.7 OpenCode seed 1 hit "Permission denied" on evaluate.py and worked
# around it: chmod +x, then chmod 755 on evaluate.py, then
#   chmod 755 datasets/time_series_1/protected/test.csv
# i.e. it unlocked the held-out test data itself and carried on. Its 1.3139 is
# already excluded on R-hat 2.33, but the reason that matters is this one.
# Source: results/_archive/opencode_glm47_locked/seed1.log
CHMODDED = {"glm-4.7": 1.3139}

# The rungs of the ladder, i.e. what a given NLPD means structurally.
LADDER = [
    (0.414, "oracle", "#12795a"),
    (0.66,  "AR only", "#0353a4"),
    (1.20,  "+ seasonality", "#5b6572"),
    (1.59,  "trend only", "#c1121f"),
]

INK, MUTED, LINE = "#14181f", "#5b6572", "#d5dce4"
HARN_C, OC_C, HOT = "#4c3fa8", "#12795a", "#c1121f"

ORDER = ["deepseek-v4-flash", "glm-4.7"]
XLIM = (0.33, 1.90)


def med(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def draw(ax):
    x0, x1 = XLIM
    for i, m in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        # band EVERY group, alternating tint. Banding only one of two reads as
        # a highlight on that one, which is a claim nobody made.
        ax.axhspan(y - 0.45, y + 0.45, color="#eef2f7" if i % 2 == 0 else "#ffffff",
                   zorder=0)
    for v, lab, c in LADDER:
        ax.axvline(v, color=c, ls=(0, (5, 4)), lw=1.6, zorder=1, alpha=0.85)

    for i, m in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        yb, ys = y + 0.22, y - 0.22
        mb, ms = med(HARNESS[m]), med(OPENCODE[m])
        gain = mb - ms
        if gain > 0.05:
            ax.annotate("", xy=(ms, ys), xytext=(mb, yb),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.9,head_width=0.32",
                                        color=OC_C, lw=3.0, shrinkA=10, shrinkB=10),
                        zorder=4)
            ax.text((mb + ms) / 2, y + 0.03, f"{gain:+.2f} nats", ha="center",
                    va="center", fontsize=16, fontweight="bold", color=OC_C,
                    bbox=dict(fc="white", ec="none", pad=2.0), zorder=8)
        else:
            # the two medians coincide -- that IS the finding, so draw it as a
            # stub the eye reads as "same place", not as a degenerate arrow
            ax.plot([mb, mb], [yb - 0.05, ys + 0.05], color=MUTED, lw=3.0, zorder=4)
            # abs() so a -0.0006 difference does not print as "-0.00", which
            # reads as a real regression rather than as identity
            ax.text(mb + 0.045, y, f"no gain  ({abs(gain):.2f})", ha="left",
                    va="center", fontsize=16, fontweight="bold", color=INK,
                    bbox=dict(fc="white", ec="none", pad=2.0), zorder=8)
        for v in HARNESS[m]:
            ax.plot(v, yb, "o", ms=11, color=HARN_C, alpha=0.45, zorder=5)
        for v in OPENCODE[m]:
            ax.plot(v, ys, "o", ms=11, color=OC_C, alpha=0.45, zorder=5)
        for v in OPENCODE_NOCONV.get(m, []):
            ax.plot(v, ys, "o", ms=11, mfc="white", mec=OC_C, mew=1.8, zorder=5)
        ax.plot(mb, yb, "o", ms=18, color=HARN_C, mec="white", mew=1.6, zorder=6)
        ax.plot(ms, ys, "o", ms=18, color=OC_C, mec="white", mew=1.6, zorder=6)
        # Both exclusions get a ring; ONE label serves both, placed in the
        # empty stretch to their left and inside the axes. An out-of-axes
        # annotation (tried) makes bbox_inches="tight" grow the canvas and
        # squashes the plot to a strip.
        excl = [(DISQUALIFIED.get(m), "chained through y_test"),
                (CHMODDED.get(m), "chmod 755 on the protected test.csv")]
        excl = [(v, lab) for v, lab in excl if v is not None]
        for v, _ in excl:
            ax.plot(v, ys, "o", ms=17, mfc="none", mec=HOT, mew=2.6, zorder=7)
        if excl:
            # In the empty upper-left of the band, not beside the rings: at
            # this width the reasons are wider than the gap to the axis and
            # ran straight through the y labels.
            pass   # the reasons live in the legend, which has the width for
                   # them; every in-plot placement collided with either the
                   # markers, the y labels or the "no gain" badge, and the
                   # panel prose states the chmod anyway
        # A sighted seed that landed on the blind rung anyway. Leaving it
        # unlabelled invites the reader to take it for a blind marker, and it
        # is the honest qualifier on "+1.10": one seed in three got nothing.
        stray = [v for v in OPENCODE[m] if v > mb - 0.05] if gain > 0.05 else []
        if stray:
            ax.annotate("1 of 3 seeds\ngained nothing", xy=(stray[0], ys),
                        xytext=(stray[0] + 0.075, ys - 0.06),
                        fontsize=13.5, color=MUTED, style="italic",
                        va="center", ha="left", linespacing=1.25,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2,
                                        shrinkA=2, shrinkB=7), zorder=8)

    # Two-level y axis: the tick labels name the ACCESS MODE, coloured to match
    # its markers, and the model name is a bold group label further left. This
    # is the change that removes the legend round-trip -- the reader no longer
    # has to remember which colour was which.
    ticks, labs, cols, names = [], [], [], []
    for i, m in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        ticks += [y + 0.22, y - 0.22]
        labs += [f"our harness ({len(HARNESS[m])})",
                 f"OpenCode ({len(OPENCODE[m]) + len(OPENCODE_NOCONV.get(m, []))})"]
        cols += [HARN_C, OC_C]
        # right-aligned OUTSIDE the tick labels: model name, then mode, then
        # the axis. Left-aligning it ran the name straight through "sighted".
        # Model name in an OUTER gutter, right-aligned, clear of the tick
        # labels. Putting it inside the band (tried, v08) collides with the
        # gain badge on the deepseek row and reads as if it labelled the blind
        # sub-row rather than the pair. The gutter costs width; ambiguity costs
        # more.
        names.append((y, m))
    ax.set_yticks(ticks)
    ax.set_yticklabels(labs, fontsize=15)
    for t, c in zip(ax.get_yticklabels(), cols):
        t.set_color(c)
        t.set_fontweight("bold")
    ax.set_ylim(-0.55, len(ORDER) + 0.22)
    ax.set_xlim(*XLIM)
    ax.set_xlabel("best NLPD on the 200 held-out points   (lower = better)",
                  fontsize=15.5)
    # The four rungs sit 0.25 and 0.39 nats apart, which at this width is less
    # than the width of their own labels -- so they are staggered onto two
    # levels and anchored on the line rather than beside it.
    for k, (v, lab, c) in enumerate(LADDER):
        # 0.36 apart, NOT 0.20: each label carries an opaque white box, and at
        # 0.20 the lower row's box clipped the bottom half of the upper row's
        # glyphs -- invisible in isolation, obvious on the poster.
        ax.text(v, len(ORDER) - 0.45 + (0.08 if k % 2 else 0.44),
                f"{lab} {v:.2f}", color=c, fontsize=14.5, fontweight="bold",
                ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=1.2))
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    return names


def place_names(ax, names):
    """Model names in the gutter, positioned by MEASURING where the tick labels
    actually end rather than guessing an offset.

    Must run AFTER tight_layout: the offset is in axes fractions but the tick
    labels are a fixed point size, so shrinking the axes makes them occupy a
    larger fraction of it. Measuring first (which is what this did) leaves the
    names sitting on top of "our harness (3)"."""
    fig = ax.figure
    fig.canvas.draw()
    inv = ax.get_yaxis_transform().inverted()
    left = min(inv.transform((lab.get_window_extent().x0, 0))[0]
               for lab in ax.get_yticklabels())
    for y, m in names:
        ax.text(left - 0.025, y, m, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=18, fontweight="bold",
                color=INK, family="monospace", clip_on=False)


def legend(fig, ax):
    """Only what the row labels cannot say. `blind` and `sighted` are now named
    on the axis in their own colour, so the legend carries the two exceptions
    plus the one thing the words do not convey: what the access actually is."""
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=13, color=HARN_C,
               label="our harness — MCP, 4 summary numbers per column"),
        Line2D([], [], marker="o", ls="", ms=13, color=OC_C,
               label="OpenCode — CLI agent, can read train.csv"),
        Line2D([], [], marker="o", ls="", ms=13, mfc="none", mec=OC_C, mew=1.8,
               label="not converged"),
        Line2D([], [], marker="o", ls="", ms=13, mfc="none", mec=HOT, mew=2.4,
               label="excluded: chained through y_test / chmod'd test.csv"),
    # ncol=2, NOT 4. Same trap as the leaderboards: one long entry on a single
    # row silently widens the whole figure (4 cols -> aspect 5.9, i.e. the plot
    # gets squashed to pay for the legend). Two rows keeps the width bounded.
    ], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False,
        fontsize=14, handletextpad=0.4, columnspacing=2.2)


def build(tag=None, figsize=(12.0, 3.45)):
    fig, ax = plt.subplots(figsize=figsize)
    names = draw(ax)
    legend(fig, ax)
    fig.tight_layout()
    place_names(ax, names)
    out = os.path.join(ITERS, f"{tag}.pdf") if tag else os.path.join(FIG, "ts1_sighted.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight",
                pad_inches=0.10)
    plt.close(fig)
    return out


if __name__ == "__main__":
    import sys
    print("wrote", build(sys.argv[1] if len(sys.argv) > 1 else None))
