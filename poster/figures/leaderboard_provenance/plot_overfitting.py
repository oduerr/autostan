#!/usr/bin/env python3
"""No overfitting to the n=30 feedback test set (regression_1d) — single panel.

For each model:
  blue circle  = feedback NLPD (the score the agent optimised against, n=30)
  red segment  = the ORACLE GAP between the two test sets (+0.240 nats):
                 where the fresh score SHOULD land if the model generalises
                 exactly as well as it scored
  grey segment = the residual, from the end of the red segment to the actual
                 fresh score. Overfitting would push it RIGHT; it is ~zero and
                 usually points slightly left.
  red diamond  = fresh NLPD (n=1200 unseen points, same design, new seed)

Reads only unseen.tsv + unseen_meta.json in this folder.
    .venv/bin/python paper_v2/poster/figures/leaderboard_provenance/plot_overfitting.py
"""
import csv, json, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "overfitting_check.pdf"))

FEEDBACK, FRESH = "#0353a4", "#c1121f"
MUTED, INK = "#5b6572", "#14181f"
RHAT_LIM = 1.05


def main():
    meta = json.load(open(os.path.join(HERE, "unseen_meta.json")))
    O_FB, O_FR = meta["oracle_original"], meta["oracle_fresh"]
    DGAP = O_FR - O_FB                                    # +0.2397
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "unseen.tsv")),
                                      delimiter="\t") if r["nlpd_fresh"]]
    for r in rows:
        for k in ("nlpd_feedback", "nlpd_fresh", "selection_bias", "r_hat_max"):
            r[k] = float(r[k]) if r[k] not in ("", "None", None) else None
    rows.sort(key=lambda r: -r["nlpd_feedback"])          # best at the bottom

    fig, ax = plt.subplots(figsize=(11.8, 10.2))

    ax.axvline(O_FB, color=FEEDBACK, ls="--", lw=2.0, zorder=1)
    ax.axvline(O_FR, color=FRESH, ls="--", lw=2.0, zorder=1)

    for i, r in enumerate(rows):
        fb, fr = r["nlpd_feedback"], r["nlpd_fresh"]
        expect = fb + DGAP                                # zero-overfitting point
        # red: the oracle gap — the shift explained by the harder test set
        ax.plot([fb, expect], [i, i], color=FRESH, lw=3.2, alpha=0.85,
                zorder=2, solid_capstyle="butt")
        # end-cap tick at the expected landing point
        ax.plot([expect, expect], [i - 0.26, i + 0.26], color=FRESH, lw=1.6,
                alpha=0.9, zorder=3)
        # grey: the residual — what overfitting would have to explain
        ax.plot([expect, fr], [i, i], color="#9ca3af", lw=3.2, alpha=0.9,
                zorder=4, solid_capstyle="butt")
        ax.plot(fb, i, "o", ms=10.5, color=FEEDBACK, markeredgecolor="white",
                markeredgewidth=1.3, zorder=6)
        bad = r["r_hat_max"] is not None and r["r_hat_max"] > RHAT_LIM
        ax.plot(fr, i, "D", ms=8.5, color="white" if bad else FRESH,
                markeredgecolor=FRESH, markeredgewidth=1.8, zorder=6)

    med = st.median([r["selection_bias"] for r in rows])
    ax.text(O_FB, len(rows) - 0.35, f"oracle, feedback set (n=30)  {O_FB}  ",
            color=FEEDBACK, fontsize=11.5, fontweight="bold",
            ha="right", va="bottom")
    ax.text(O_FR, len(rows) + 0.75, f"  oracle, novel set (n=1200)  {O_FR}",
            color=FRESH, fontsize=11.5, fontweight="bold",
            ha="left", va="bottom")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["model"] for r in rows], fontsize=11)
    ax.set_ylim(-0.8, len(rows) - 1 + 2.6)
    ax.set_xlim(0.85, 2.42)
    ax.set_xlabel("best NLPD   (lower = better)", fontsize=13.5)
    ax.grid(axis="x", alpha=0.25, ls=":")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.text(0.02, 0.03,
            f"median residual  {med:+.3f} nats\n"
            "overfitting would push the grey\nsegment ▶ beyond the red",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5,
            color=INK, linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=MUTED, alpha=0.92))

    handles = [
        Line2D([], [], marker="o", ls="", ms=10.5, color=FEEDBACK,
               markeredgecolor="white",
               label="feedback NLPD — optimised against (n=30)"),
        Line2D([], [], color=FRESH, lw=3.2,
               label=f"oracle gap between the sets (+{DGAP:.2f})"),
        Line2D([], [], color="#9ca3af", lw=3.2,
               label="residual — what overfitting must explain"),
        Line2D([], [], marker="D", ls="", ms=8.5, color=FRESH,
               markeredgecolor=FRESH,
               label="NLPD on the novel set (n=1200)"),
        Line2D([], [], marker="D", ls="", ms=8.5, color="white",
               markeredgecolor=FRESH, markeredgewidth=1.8,
               label=f"hollow: refit R-hat > {RHAT_LIM}"),
    ]
    ax.legend(handles=handles, loc="center right", frameon=False,
              fontsize=11, bbox_to_anchor=(1.0, 0.62))

    ax.set_title("No overfitting to the n=30 feedback test set",
                 fontsize=17, fontweight="bold", pad=14, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT.replace(".pdf", f".{ext}"), dpi=200, bbox_inches="tight")
    print("wrote", OUT)
    print(f"median residual {med:+.4f}")


if __name__ == "__main__":
    main()
