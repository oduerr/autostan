#!/usr/bin/env python3
"""Poster figure: does capability track model size?

x = parameters (log). For MoE models "size" is not one number, so each model is
drawn as a segment from ACTIVE params (the compute/cost proxy) to TOTAL params
(the memory proxy), with the marker on active.

y = NLPD, per-dataset panels. Deliberately NOT pooled and NOT normalised:
NLPD on spatial_2 (~2.4) and time_series_1 (~0.55) are different scales, and
pooling would erase the finding that the model ordering inverts between them.

Point = MEDIAN across seeds (best-of-N rewards luck); vertical bar = seed range.
Models whose parameter count the vendor does not disclose are shown in a
right-hand strip rather than dropped — several are top performers, so silently
excluding them would bias the picture.

Run from the repo root:
    .venv/bin/python paper_v2/poster/make_size_figure.py
"""
import json, glob, re, collections, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, ACCENT, GREEN, HOT = "#14181f", "#0353a4", "#12795a", "#c1121f"
MUTED, LINE, WASH = "#5b6572", "#d5dce4", "#f2f6fb"

ROOTS = ["results_agent/benchmarks", "results_agent_laptop/benchmarks"]

# panels: dataset -> (title, oracle/reference NLPD, reference label)
PANELS = [
    ("regression_1d", "regression_1d\nrobust regression, n=68", 0.9443, "oracle 0.944"),
    ("spatial_2",     "spatial_2\nspatial counts, n_test=450", 2.4228, "achievable ceiling 2.423"),
    ("time_series_1", "time_series_1\ntrend + season + AR, n_test=200", 0.4139, "oracle 0.414"),
]

# vendor-disclosed sizes that are NOT in the model name (total_B, active_B)
OVERRIDE = {
    "glm-4.7": (355, 32), "openai-gpt-oss-120b": (120, 5),
    "gemma4:e2b": (2, 2), "gemma4:e4b": (4, 4),
    "llama-4-scout": (109, 17), "qwen3-coder-next": None,
}
UNDISCLOSED_HINT = ("deepseek", "claude", "gemini", "gpt-4", "gpt-5", "grok",
                    "minimax", "mimo", "coder-next", "chat")


def parse_size(name):
    """-> (total_B, active_B) or None if the vendor does not disclose it."""
    if name in OVERRIDE:
        return OVERRIDE[name]
    if any(h in name.lower() for h in UNDISCLOSED_HINT):
        return None
    act = re.search(r"a(\d+(?:\.\d+)?)b", name, re.I)
    tot = re.search(r"[-:](\d+(?:\.\d+)?)b", name, re.I)
    if not tot:
        return None
    t = float(tot.group(1))
    a = float(act.group(1)) if act else t
    return (t, a)


def load():
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in ROOTS:
        for f in glob.glob(f"{r}/*/*/run.json"):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            ds = f.split("/")[2]
            m = (d.get("model") or "?").split("/")[-1]
            if d.get("best_nlpd") is not None:
                per[ds][m].append(d["best_nlpd"])
    return per


def main():
    per = load()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2))

    for ax, (ds, title, ref, reflab) in zip(axes, PANELS):
        models = per.get(ds, {})
        known, unknown = [], []
        for m, v in models.items():
            s = parse_size(m)
            (known if s else unknown).append((m, v, s))

        ys = [st.median(v) for _, v, _ in known + unknown] or [0, 1]
        lo, hi = min(ys + [ref]), max(ys)
        pad = 0.12 * (hi - lo + 1e-9)
        ax.set_ylim(lo - pad, hi + pad * 1.6)

        # reference line
        ax.axhline(ref, color=GREEN, ls="--", lw=2.0, zorder=1)
        ax.text(0.985, ref, f" {reflab}", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=11, color=GREEN,
                fontweight="bold")

        for m, v, s in known:
            tot, act = s
            med, mn, mx = st.median(v), min(v), max(v)
            if tot != act:                      # MoE: active -> total
                ax.plot([act, tot], [med, med], color=MUTED, lw=1.6,
                        alpha=0.5, zorder=2, solid_capstyle="round")
                ax.plot([tot], [med], "o", ms=4, color=MUTED, alpha=0.6, zorder=2)
            if len(v) > 1:
                ax.plot([act, act], [mn, mx], color=ACCENT, lw=1.4,
                        alpha=0.35, zorder=2)
            ax.plot([act], [med], "o", ms=11, color=ACCENT,
                    markeredgecolor="white", markeredgewidth=1.4, zorder=4)

        ax.set_xscale("log")
        ax.set_xlim(1.4, 900)
        ax.set_xticks([2, 5, 10, 30, 100, 400])
        ax.set_xticklabels(["2B", "5B", "10B", "30B", "100B", "400B"],
                           fontsize=12)
        ax.set_xlabel("parameters  (log scale)", fontsize=13)
        ax.set_title(title, fontsize=14, fontweight="bold", linespacing=1.35)
        ax.grid(axis="y", alpha=0.25, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        # undisclosed-size models: a strip on the right, not dropped
        if unknown:
            xs = 620
            ax.axvspan(430, 900, color=WASH, zorder=0)
            for i, (m, v, _) in enumerate(unknown):
                ax.plot([xs], [st.median(v)], "s", ms=8, color=HOT,
                        markeredgecolor="white", markeredgewidth=1.2, zorder=4)
            ax.text(620, ax.get_ylim()[1], "size not\ndisclosed", ha="center",
                    va="top", fontsize=10.5, color=HOT, linespacing=1.3)

        n_k, n_u = len(known), len(unknown)
        ax.text(0.02, 0.02, f"{n_k + n_u} models  ({n_u} undisclosed)",
                transform=ax.transAxes, fontsize=11, color=MUTED)

    axes[0].set_ylabel("best NLPD  (median over seeds, lower better)",
                       fontsize=13)

    # one shared legend, spelled out
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", ls="", ms=11, color=ACCENT,
               markeredgecolor="white", label="model (median of seeds)"),
        Line2D([], [], color=ACCENT, lw=1.4, alpha=0.5, label="seed range"),
        Line2D([], [], color=MUTED, lw=1.6, marker="o", ms=4, alpha=0.6,
               label="MoE: active → total params"),
        Line2D([], [], marker="s", ls="", ms=8, color=HOT,
               markeredgecolor="white", label="parameter count undisclosed"),
        Line2D([], [], color=GREEN, ls="--", lw=2.0, label="oracle / achievable ceiling"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=12, bbox_to_anchor=(0.5, -0.035))

    fig.suptitle("Capability does not track parameter count",
                 fontsize=19, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    for ext in ("pdf", "png"):
        fig.savefig(f"paper_v2/poster/figures/size_vs_performance.{ext}",
                    dpi=200, bbox_inches="tight")
    print("wrote paper_v2/poster/figures/size_vs_performance.{pdf,png}")

    # audit table
    for ds, *_ in PANELS:
        print(f"\n=== {ds} ===")
        for m, v in sorted(per[ds].items(), key=lambda kv: st.median(kv[1])):
            s = parse_size(m)
            sz = "undisclosed" if not s else (
                f"{s[0]:g}B" if s[0] == s[1] else f"{s[0]:g}B/{s[1]:g}B act")
            print(f"  {m:34s} {sz:18s} med={st.median(v):.4f}  n={len(v)}")


if __name__ == "__main__":
    main()
