#!/usr/bin/env python3
"""Poster centrepiece: discovery ability does not transfer across datasets.

Slopegraph of per-model discovery rate on spatial_2 vs time_series_1.
A "discovery" = a seed that got below the plateau rung:
  spatial_2      < 2.60  (off the NegBin plateau, into the spatial band)
  time_series_1  < 1.55  (below the trend-only rung at 1.5904)

Crossing lines are the point: the two abilities are uncorrelated.
"""
import json, glob, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "results_agent/benchmarks"
TH = {"spatial_2": 2.60, "time_series_1": 1.55}
# total-B, active-B  (None = undisclosed)
SIZE = {
    "meta-llama-3.1-8b-instruct": (8, 8), "qwen3.6-27b": (27, 27),
    "qwen3.5-27b": (27, 27), "gemma-4-31b-it": (31, 31),
    "qwen3-30b-a3b-instruct-2507": (30, 3), "qwen3.6-35b-a3b": (35, 3),
    "openai-gpt-oss-120b": (120, 5), "qwen3.5-122b-a10b": (122, 10),
    "devstral-2-123b-instruct-2512": (123, 123),
    "mistral-medium-3.5-128b": (128, 128), "qwen3.5-397b-a17b": (397, 17),
    "glm-4.7": (355, 32), "qwen3-coder-next": (None, None),
    "deepseek-v4-flash": (None, None), "deepseek-v4-pro": (None, None),
}
MIN_N = 2          # cells thinner than this are drawn greyed and unlabelled


def discovery():
    out = collections.defaultdict(dict)
    for ds, th in TH.items():
        rows = collections.defaultdict(list)
        for f in glob.glob(f"{ROOT}/{ds}/*/run.json"):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            m = (d.get("model") or "?").split("/")[-1]
            if d.get("best_nlpd") is not None:
                rows[m].append(d["best_nlpd"])
        for m, v in rows.items():
            out[m][ds] = (sum(1 for x in v if x < th), len(v))
    return out


# short display names — full names do not fit at poster type sizes
SHORT = {
    "qwen3.5-122b-a10b": "qwen3.5-122b", "qwen3.5-397b-a17b": "qwen3.5-397b",
    "devstral-2-123b-instruct-2512": "devstral-2-123b",
    "qwen3-30b-a3b-instruct-2507": "qwen3-30b-a3b",
    "meta-llama-3.1-8b-instruct": "llama-3.1-8b", "gemma-4-31b-it": "gemma-4-31b",
    "openai-gpt-oss-120b": "gpt-oss-120b",
    "mistral-medium-3.5-128b": "mistral-med-128b",
    "qwen3.6-35b-a3b": "qwen3.6-35b-a3b", "qwen3-coder-next": "qwen3-coder-next",
}


def label(m):
    n = SHORT.get(m, m)
    s = SIZE.get(m, (None, None))
    if s[0] is None:
        return n
    return f"{n} ({s[0]}B)" if s[0] == s[1] else f"{n} ({s[0]}/{s[1]}B)"


def main():
    D = discovery()
    both = {m: v for m, v in D.items() if len(v) == 2}
    fig, ax = plt.subplots(figsize=(10.2, 7.6))

    x0, x1 = 0.0, 1.0
    rate = lambda c: c[0] / c[1]

    # highlight the two mirror-image models and the one all-rounder
    HL = {"deepseek-v4-flash": "#c1121f", "qwen3.6-27b": "#0353a4",
          "qwen3.5-122b-a10b": "#12795a", "qwen3.5-397b-a17b": "#b07d00"}

    # de-overlap: models tied at the same rate get a small vertical offset so
    # both the lines and their labels stay readable
    STEP = 0.060
    def jitter(ds):
        groups = collections.defaultdict(list)
        for m, v in both.items():
            groups[round(rate(v[ds]), 4)].append(m)
        pos = {}
        for r, ms in groups.items():
            # highlighted models sit closest to the true value
            ms = sorted(ms, key=lambda m: (m not in HL, m))
            for i, m in enumerate(ms):
                pos[m] = r + (i - (len(ms) - 1) / 2) * STEP
        return pos

    ja, jb = jitter("spatial_2"), jitter("time_series_1")

    for m, v in sorted(both.items(), key=lambda kv: -rate(kv[1]["spatial_2"])):
        a, b = v["spatial_2"], v["time_series_1"]
        thin = a[1] < MIN_N or b[1] < MIN_N
        col = HL.get(m, "#adb5bd" if thin else "#6c757d")
        lw = 3.6 if m in HL else (1.0 if thin else 1.6)
        al = 1.0 if m in HL else (0.30 if thin else 0.55)
        ya, yb = ja[m], jb[m]
        ax.plot([x0, x1], [ya, yb], "-o", color=col, lw=lw,
                alpha=al, ms=9 if m in HL else 4.5,
                zorder=4 if m in HL else 2)
        fs = 15.5 if m in HL else 11.5
        fw = "bold" if m in HL else "normal"
        ax.annotate(f"{label(m)}  {a[0]}/{a[1]}", (x0, ya),
                    xytext=(-12, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=fs, color=col,
                    fontweight=fw, alpha=1.0 if not thin or m in HL else 0.65)
        ax.annotate(f"{b[0]}/{b[1]}  {label(m)}", (x1, yb),
                    xytext=(12, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=fs, color=col,
                    fontweight=fw, alpha=1.0 if not thin or m in HL else 0.65)

    ax.set_xlim(-1.02, 2.02)
    ax.set_ylim(-0.22, 1.22)
    ax.set_xticks([x0, x1])
    # label the axes by what was actually measured (escaping the plateau rung),
    # not by the structure we hope the run found — one run sits between rungs
    ax.set_xticklabels(["spatial_2\nbeat the NegBin plateau",
                        "time_series_1\nbeat the trend rung"],
                       fontsize=16, fontweight="bold")
    ax.set_yticks([0, .33, .67, 1])
    ax.set_yticklabels(["0", "⅓", "⅔", "1"], fontsize=14)
    ax.tick_params(axis="x", length=0, pad=12)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.text(0.5, 1.075, "y = fraction of seeds that got below the plateau",
            ha="center", fontsize=14, color="#333", transform=ax.transAxes)
    ax.text(0.5, 1.028, "faint = n<2 seeds, shown but not evidence · "
            "tied models offset vertically for legibility",
            ha="center", fontsize=11.5, color="#777", transform=ax.transAxes)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"paper_v2/poster/figures/inversion.{ext}", dpi=200,
                    bbox_inches="tight")
    print("wrote paper_v2/poster/figures/inversion.{png,pdf}")

    # print the underlying table so the poster numbers are auditable
    print(f"\n{'model':32s} {'spatial_2':>10s} {'time_series_1':>14s}")
    for m, v in sorted(both.items(), key=lambda kv: -rate(kv[1]["time_series_1"])):
        a, b = v["spatial_2"], v["time_series_1"]
        print(f"{m:32s} {a[0]:>4d}/{a[1]:<5d} {b[0]:>7d}/{b[1]:<5d}")


if __name__ == "__main__":
    main()
