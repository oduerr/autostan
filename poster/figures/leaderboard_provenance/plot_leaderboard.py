#!/usr/bin/env python3
"""Poster leaderboards — TWO independent figures, placed separately on the poster.

  ../leaderboard_regression.pdf   regression_1d: models sorted + overfitting check
  ../leaderboard_spatial.pdf      spatial_2: models sorted, bimodal

Style follows analysis/plot_benchmark_results.py (the benchmark PDF): median
circle + min-max range + individual run ticks, size and n in the label, X for
models that never scored. Colour is the ACCESS class (see ACCESS below), not
the model family: the question a reader has is "can I run this myself?"

Reads ONLY runs.tsv / unseen.tsv / unseen_meta.json in this folder — no corpus
scan, no network. Regenerates in well under a second.

    .venv/bin/python paper_v2/poster/figures/leaderboard_provenance/plot_leaderboard.py
"""
import csv, os, json, collections, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.abspath(os.path.join(HERE, ".."))

INK, MUTED, LINE, HOT, GREEN = "#14181f", "#5b6572", "#d5dce4", "#c1121f", "#12795a"
BLUE = "#0353a4"
ACCESS_COLOUR = {"local": "#3b82f6", "server": "#f97316", "closed": "#6b7280"}
ACCESS_LABEL = {
    "local":  "open weights · runs locally  (≤128B)",
    "server": "open weights · server scale  (>128B)",
    "closed": "closed weights · API only",
}

# TOTAL parameter counts — NOT active, and never a mix of the two. For an MoE
# model the total is what decides whether it fits in your memory, which is the
# question the colour axis asks.
#
# EVERY entry below is a published vendor figure, checked against the model
# card / technical report / vendor page in Aug 2026. A model that is NOT in
# this dict prints no size at all — see the label line in draw_leaderboard.
# That is deliberate and it is the rule for this table:
#
#     no published total  ->  no number.  Never an estimate, never the active
#     count, never a family figure borrowed from a sibling model.
#
# The previous version broke that rule and carried six wrong numbers, four of
# them badly: mimo-v2-pro "~7B" (it is over 1T), mistral-large-2512 "~123B"
# (675B), minimax-m2.5 "~456B" (that is MiniMax-Text-01, not m2.5 -- 230B),
# and "~8B"/"~200B"/"~300B" invented for closed models whose vendors publish
# nothing. Two of those errors put a model in the wrong colour class.
PARAM_B = {
    # -- open weights, total stated in the name -----------------------------
    # Qwen/Gemma convention: "<total>B-A<active>B", so 122b-a10b = 122B total.
    "gemma4:26b": "26B", "gemma4:31b": "31B",
    "qwen3:4b": "4B", "qwen3:8b": "8B", "qwen3:14b": "14B", "qwen3:30b": "30B",
    "qwen3:32b": "32B",
    "gemma-4-26b-a4b-it": "26B", "gemma-4-31b-it": "31B", "medgemma-27b-it": "27B",
    "qwen3.5-9b": "9B", "qwen3.5-27b": "27B",
    "qwen3.5-35b-a3b": "35B", "qwen3.5-122b-a10b": "122B",
    "qwen3.5-397b-a17b": "397B", "qwen3.6-27b": "27B", "qwen3.6-35b-a3b": "35B",
    "qwen3-30b-a3b-instruct-2507": "30B", "qwen3-omni-30b-a3b-instruct": "30B",
    "qwen3-235b-a22b": "235B",
    "meta-llama-3.1-8b-instruct": "8B", "llama-3.3-70b-instruct": "70B",
    "apertus-70b-instruct-2509": "70B",
    "devstral-2-123b-instruct-2512": "123B",   # dense, Mistral model card
    "mistral-medium-3.5-128b": "128B",         # dense, Mistral model card
    # gemma4 E-variants: the E is EFFECTIVE parameters (Per-Layer Embeddings),
    # not the checkpoint. 2.3B effective sits in a 5.1B file, 4.5B in an 8B
    # one. This column is totals, so the totals go in.
    "gemma4:e2b": "5B", "gemma4:e4b": "8B",
    # -- open weights, total from the vendor rather than the name ------------
    "llama-4-scout": "109B",          # 109B total / 17B active
    # 117B total / 5.1B active. NOT 120B: the "120b" in the name is a round
    # number, and OpenAI's own card says "(117B parameters with 5.1B active
    # parameters)". This column is published vendor totals, so 117B it is.
    "openai-gpt-oss-120b": "117B",
    "glm-4.7": "355B",                # 355B total / 32B active
    "qwen3-coder-next": "80B",        # 80B total / 3B active -- so it is LOCAL
    "deepseek-v3.2": "671B",          # 671B main model / 37B active (685B w/ MTP)
    "deepseek-v4-flash": "284B",      # 284B total / 13B active
    "deepseek-v4-pro": "1.6T",        # 1.6T total / 49B active
    "mistral-large-2512": "675B",     # Mistral Large 3: 675B total / 41B active
    "minimax-m2.5": "230B",           # 230B total / 10B active
    "mimo-v2-pro": ">1T",             # Xiaomi states "surpass 1T" / 42B active
    # -- deliberately absent, and why ---------------------------------------
    # deepseek-chat  an ALIAS, not a model. It routed to V3.2 (671B) for the
    #                Apr-2026 seeds and to V4-Flash (284B) for the May one, so
    #                there is no single right number. The access class is the
    #                same either way, so only the size is dropped.
    # closed models  claude-sonnet-4.6, gemini-3-flash-preview, gpt-4.1-mini,
    #                gpt-5.4-mini, o4-mini, grok-4.1-fast. Anthropic, Google,
    #                OpenAI and xAI publish no parameter counts for any of
    #                these. Checked; the "7B GPT-4.1-mini" figures in
    #                circulation are third-party guesses with no vendor source.
    #                A blank here is itself a finding: you cannot size what you
    #                cannot download.
}

# Where each model can actually be run.
#   local  — open weights AND <=128B total: it fits on a workstation
#   server — open weights but >128B total: you need a machine for it, or an API
#   closed — weights not published: API only, no local option at any size
#
# Evidence, strongest first. `ollama` and `selfhost` are read off the corpus,
# not asserted: a model served from http://localhost:11434 provably runs
# locally, and one served from the university's chat-ai.academiccloud.de is
# provably open-weight, because you cannot self-host weights you do not have.
#   ollama   run on localhost in this corpus
#   selfhost served from academiccloud in this corpus
#   family   open-weight family, size taken from the model name
#   judged   my call — see leaderboard_regression.md §"access classes"
ACCESS = {
    "gemma4:e2b": ("local", "ollama"), "gemma4:e4b": ("local", "ollama"),
    "gemma4:26b": ("local", "ollama"), "gemma4:31b": ("local", "ollama"),
    "qwen3:4b": ("local", "ollama"), "qwen3:8b": ("local", "ollama"),
    "qwen3:14b": ("local", "ollama"), "qwen3:30b": ("local", "ollama"),
    "qwen3:32b": ("local", "ollama"),
    "gemma-4-31b-it": ("local", "selfhost"),
    "meta-llama-3.1-8b-instruct": ("local", "selfhost"),
    "qwen3-30b-a3b-instruct-2507": ("local", "selfhost"),
    "qwen3-omni-30b-a3b-instruct": ("local", "selfhost"),
    "qwen3.6-27b": ("local", "selfhost"), "qwen3.6-35b-a3b": ("local", "selfhost"),
    "apertus-70b-instruct-2509": ("local", "selfhost"),
    "openai-gpt-oss-120b": ("local", "selfhost"),
    "devstral-2-123b-instruct-2512": ("local", "selfhost"),
    "mistral-medium-3.5-128b": ("local", "selfhost"),
    "qwen3.5-122b-a10b": ("local", "selfhost"),
    "gemma-4-26b-a4b-it": ("local", "family"), "medgemma-27b-it": ("local", "family"),
    "qwen3.5-9b": ("local", "family"), "qwen3.5-27b": ("local", "family"),
    "qwen3.5-35b-a3b": ("local", "family"),
    "llama-3.3-70b-instruct": ("local", "family"), "llama-4-scout": ("local", "family"),
    # 80B total, 3B active: open, and it fits on a workstation. It was in the
    # server class only because its size was recorded as unknown.
    "qwen3-coder-next": ("local", "selfhost"),
    "glm-4.7": ("server", "selfhost"),           # 355B total
    "deepseek-v4-flash": ("server", "selfhost"), # 284B; self-hosted => open weights
    "qwen3.5-397b-a17b": ("server", "selfhost"),
    "qwen3-235b-a22b": ("server", "family"),
    # both were in the local class on numbers that turned out to be wrong
    "mistral-large-2512": ("server", "judged"),  # open weights, 675B total
    "mimo-v2-pro": ("server", "judged"),         # open weights, >1T total
    "deepseek-v3.2": ("server", "judged"),       # 671B
    "deepseek-v4-pro": ("server", "judged"),     # 1.6T
    "minimax-m2.5": ("server", "judged"),        # open weights, 230B total
    # alias: routed to V3.2 (671B) or V4-Flash (284B) depending on the seed's
    # date. Both are >128B, so the class is well defined even though the size
    # is not.
    "deepseek-chat": ("server", "judged"),
    "claude-sonnet-4.6": ("closed", "judged"),
    "gemini-3-flash-preview": ("closed", "judged"),
    "gpt-4.1-mini": ("closed", "judged"), "gpt-5.4-mini": ("closed", "judged"),
    "o4-mini": ("closed", "judged"), "grok-4.1-fast": ("closed", "judged"),
}

# No top-N cut: every model with >=2 seeds, winners and losers.
MIN_SEEDS = 2

# Models withheld from the plots by hand. Keep this EMPTY unless there is a
# stated reason, and put the reason here — a leaderboard that quietly drops
# entries is not a leaderboard. Every exclusion is announced in the figure's
# own footnote, so a reader can see that something was withheld and ask why.
EXCLUDE = {
    "qwen3.5-9b": "removed on request (2026-08-12)",
}
# `note` defines the reference line in the figure itself. A poster reader meets
# "oracle" here before they meet it in any caption, and it is the one term on
# the plot that cannot be guessed from context.
P_REG = dict(ds="regression_1d", title="1-D Regression (small)   ·   n_train=68",
             refs=[(0.9443, "oracle, feedback set (n=30)  0.944", BLUE)],
             xlim=(0.88, 2.42), fail_side="left",
             note="oracle = the true generating model scored with its true\n"
                  "parameters — the lowest NLPD attainable in expectation")
P_SPA = dict(ds="spatial_2", title="Spatial counts   ·   12×12 grid, n_test=450",
             refs=[(2.4228, "achievable ceiling 2.423", GREEN),
                   (2.8378, "naive NegBin 2.838", MUTED)], xlim=(2.34, 3.05),
             # right, not left: the dataset inset occupies the left strip on
             # this panel, and a label placed there is drawn under it (the
             # inset has the higher zorder) and comes out clipped mid-word.
             fail_side="right",
             # NOT the oracle: on spatial_2 the oracle (true parameters, 2.122)
             # is lower still. The ceiling is what a correct model can be
             # *fitted* to, which is the fair target for an agent.
             note="achievable ceiling = the true model class (Matérn-3/2 GP +\n"
                  "NegBin2) fitted to the data. The oracle — true parameters,\n"
                  "not fitted — is lower still, at 2.122")


def short(m):
    return m.split("/")[-1]


def access(m):
    """-> 'local' | 'server' | 'closed'.  Loud on an unknown model rather than
    silently colouring it as closed, which would be a claim about the vendor."""
    if m not in ACCESS:
        raise KeyError(f"{m!r} has no ACCESS entry — classify it before plotting")
    return ACCESS[m][0]


def load():
    rows = []
    with open(os.path.join(HERE, "runs.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r["nlpd_used"] = float(r["nlpd_used"]) if r["nlpd_used"] else None
            rows.append(r)
    return rows


def draw_leaderboard(ax, P, rows, label_fs=12.0):
    sub = [r for r in rows if r["dataset"] == P["ds"]]
    by = collections.defaultdict(list)
    for r in sub:
        by[short(r["model"])].append(r)

    agg, dropped, withheld = [], 0, 0
    for m, rs in by.items():
        # counted separately from `dropped`: folding a hand-removed model into
        # "single-seed omitted" would make the footnote say something false.
        if m in EXCLUDE:
            withheld += 1
            continue
        if len(rs) < MIN_SEEDS:
            dropped += 1
            continue
        vals = [r["nlpd_used"] for r in rs if r["nlpd_used"] is not None]
        agg.append(dict(model=m, vals=vals, n=len(rs),
                        med=st.median(vals) if vals else None,
                        fail=sum(1 for r in rs if r["nlpd_used"] is None) / len(rs),
                        defect=any(r["defect"] for r in rs)))
    # index 0 is at the BOTTOM: sort ascending so the best model sits lowest;
    # models that never scored have no median and float to the top as X.
    agg.sort(key=lambda a: (a["med"] is None, a["med"] if a["med"] else 0))

    x0, x1 = P["xlim"]
    for i, a in enumerate(agg):
        col = ACCESS_COLOUR[access(a["model"])]
        if a["med"] is None:
            ax.plot([x1 - 0.03 * (x1 - x0)], [i], "x", ms=13, mew=3.0,
                    color="#9ca3af", zorder=5)
            ax.text(x1 - 0.06 * (x1 - x0), i, "all runs failed ", fontsize=10.5,
                    color="#9ca3af", ha="right", va="center")
            continue
        lo, hi = min(a["vals"]), max(a["vals"])
        hi_c = min(hi, x1)
        if hi_c > lo:
            ax.plot([lo, hi_c], [i, i], color=col, lw=3.0, alpha=0.30,
                    zorder=2, solid_capstyle="round")
        if hi > x1:
            ax.annotate("", xy=(x1 - 0.002 * (x1 - x0), i),
                        xytext=(x1 - 0.045 * (x1 - x0), i),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0), zorder=6)
            ax.text(x1, i + 0.30, f"max {hi:.2f} ", fontsize=10, color=col,
                    ha="right", va="bottom")
        for v in a["vals"]:
            if x0 <= v <= x1:
                ax.plot([v, v], [i - 0.22, i + 0.22], color=col, lw=1.2,
                        alpha=0.75, zorder=3)
        ax.plot([a["med"]], [i], "o", ms=13 if a["n"] >= 3 else 9, color=col,
                markeredgecolor="white", markeredgewidth=1.3, zorder=5)
        if a["fail"] > 0:
            # On the row's own baseline, not below it: at i-0.30 with va="top"
            # the label sat in the gap between two rows and read as belonging
            # to the model underneath.
            # Placed immediately LEFT of the bar, right-aligned. That strip is
            # empty on every row (no bar starts below ~1.10 here, and the
            # spatial panel's rows start further right still), so the label
            # can never land on a marker — which it did when it followed the
            # bar's right end, where the ticks and the median dot live.
            # white ground: on the rows whose best run is closest to the oracle
            # the label reaches back to the dashed reference line, and a red
            # word sitting on a dashed rule is hard to read at 1.5 m.
            left = P.get("fail_side", "left") == "left"
            ax.annotate(f"{a['fail']*100:.0f}% fail",
                        xy=(lo if left else min(hi_c, x1), i),
                        xytext=(-7 if left else 7, 0),
                        textcoords="offset points",
                        fontsize=10.5, color=HOT, va="center",
                        ha="right" if left else "left", zorder=7,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  alpha=0.85, pad=1.2))
        if a["defect"]:
            # anchored AT the marker and running right, so it reads as a label
            # on this row; centred on the median it drifted between two rows
            # and looked like it belonged to the one above.
            # 0.025 of the span clears the 13 pt marker, whose radius is worth
            # about 0.011 here; 0.008 put the first letter on top of it.
            ax.text(a["med"] + 0.025 * (x1 - x0), i + 0.32, "audit-corrected",
                    fontsize=10.5, color=HOT, va="bottom", ha="left",
                    style="italic", zorder=6)

    ax.set_yticks(range(len(agg)))
    # No published total -> no number, not a "?" and certainly not a guess.
    # See the PARAM_B header for why that is the rule.
    ax.set_yticklabels(
        [f"{a['model']}  [{PARAM_B[a['model']] + ', ' if a['model'] in PARAM_B else ''}"
         f"n={a['n']}]" for a in agg], fontsize=label_fs)
    ax.set_xlim(x0, x1)
    ax.set_ylim(-0.8, len(agg) - 1 + 1.9)
    for k, (x, lab, c) in enumerate(P["refs"]):
        ax.axvline(x, color=c, ls="--", lw=2.0, zorder=1)
        ax.text(x, len(agg) - 1 + (0.55 + 0.62 * k), " " + lab, color=c,
                fontsize=10.5, fontweight="bold", ha="left", va="bottom")
    ax.set_xlabel("best NLPD per run   (lower = better)", fontsize=14.5)
    ax.set_title(P["title"], fontsize=16.5, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.25, ls=":")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    # (The model-count footnote used to live here; dropped on request. The
    #  definition of the reference line is drawn by note_below(), outside the
    #  axes — inside them there is no rectangle that is empty on both panels.)
    return [a["model"] for a in agg]


def draw_overfitting(ax, order):
    """Linked to the leaderboard: SAME rows, same order. blue ● feedback —
    red segment = oracle gap — grey residual — ◆ novel-set score."""
    meta = json.load(open(os.path.join(HERE, "unseen_meta.json")))
    O_FB, O_FR = meta["oracle_original"], meta["oracle_fresh"]
    DGAP = O_FR - O_FB
    data = {}
    for r in csv.DictReader(open(os.path.join(HERE, "unseen.tsv")),
                            delimiter="\t"):
        if r["nlpd_fresh"]:
            data[r["model"]] = (float(r["nlpd_feedback"]), float(r["nlpd_fresh"]),
                                float(r["selection_bias"]),
                                float(r["r_hat_max"]) if r["r_hat_max"] else None)

    n = len(order)
    # the oracle gap as a REGION, not just two lines
    ax.axvspan(O_FB, O_FR, color=HOT, alpha=0.05, zorder=0)
    ax.axvline(O_FB, color=BLUE, ls="--", lw=2.0, zorder=1)
    ax.axvline(O_FR, color=HOT, ls="--", lw=2.0, zorder=1)
    ax.annotate("", xy=(O_FR, n + 0.15), xytext=(O_FB, n + 0.15),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.8), zorder=3,
                annotation_clip=False)
    ax.text((O_FB + O_FR) / 2, n + 0.42, f"oracle gap +{DGAP:.2f}",
            ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=INK)
    ax.text(O_FR, n - 0.55, f"  oracle, novel set (n=1200)  {O_FR:.3f}",
            color=HOT, fontsize=10.5, fontweight="bold", ha="left", va="bottom")

    biases = []
    for i, m in enumerate(order):
        if m not in data:
            ax.text(1.22, i, "refit failed  ✕", fontsize=10.5, color="#9ca3af",
                    ha="left", va="center")
            continue
        fb, fr, bias, rhat = data[m]
        biases.append(bias)
        expect = fb + DGAP
        # Per-model oracle gap drawn as the SAME black <-> as the header
        # annotation, because it is the same quantity: the shift a perfectly
        # generalising model would show. As a red bar it read as a magnitude
        # belonging to the model; as an arrow it reads as a distance between
        # two points, which is what it is.
        ax.annotate("", xy=(expect, i), xytext=(fb, i),
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=1.5,
                                    shrinkA=0, shrinkB=0), zorder=5)
        ax.plot([expect, expect], [i - 0.26, i + 0.26], color=INK, lw=1.2,
                alpha=0.55, zorder=3)
        ax.plot([expect, fr], [i, i], color="#9ca3af", lw=3.0, alpha=0.9,
                zorder=4, solid_capstyle="butt")
        ax.plot(fb, i, "o", ms=9.5, color=BLUE, markeredgecolor="white",
                markeredgewidth=1.2, zorder=6)
        bad = rhat is not None and rhat > 1.05
        ax.plot(fr, i, "D", ms=7.5, color="white" if bad else HOT,
                markeredgecolor=HOT, markeredgewidth=1.7, zorder=6)

    med = st.median(biases)
    ax.set_ylim(-0.8, n - 1 + 1.9)
    ax.set_xlim(0.88, 2.42)
    ax.set_xlabel("best NLPD   (lower = better)", fontsize=14.5)
    ax.set_title("Same models on a novel test set\n— no overfitting", fontsize=15,
                 fontweight="bold", pad=12, linespacing=1.25)
    ax.grid(axis="x", alpha=0.25, ls=":")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=9.5, color=BLUE,
               markeredgecolor="white",
               label="feedback NLPD — best of all seeds (n=30)"),
        Line2D([], [], color=INK, lw=1.5, marker="|", ms=7,
               label=f"oracle gap (+{DGAP:.2f}) — expected shift"),
        Line2D([], [], color="#9ca3af", lw=3.0,
               label="residual — overfitting\nwould push it ▶ right"),
        Line2D([], [], marker="D", ls="", ms=7.5, color=HOT,
               markeredgecolor=HOT, label="novel-set NLPD (n=1200)"),
        Line2D([], [], marker="D", ls="", ms=7.5, color="white",
               markeredgecolor=HOT, markeredgewidth=1.7,
               label="hollow: refit R-hat > 1.05"),
    ], loc="lower right", frameon=False, fontsize=9.6, bbox_to_anchor=(1.0, 0.30))
    # The "median residual" line was dropped on request. `med` is still computed
    # and printed to stdout, because the number is quoted in the poster caption
    # and in leaderboard_regression.md and has to stay checkable.
    print(f"    median residual {med:+.3f} nats  (n={len(biases)})")


def note_below(fig, text, y):
    """Definition of the reference line, as a footnote under the figure.

    Deliberately outside the axes: the left panel's only free rectangle is at
    top-left, the spatial panel's is taken by the dataset inset, and a note
    that moves between figures is a note a reader has to hunt for.
    """
    fig.text(0.5, y, text.replace("\n", " "), ha="center", va="top",
             fontsize=11.5, color=MUTED, style="italic")


def family_legend(fig, ncol, y=-0.045):
    """Access class first, then the plot grammar. Keep ncol low enough that it
    wraps — a single long row silently widens the whole figure."""
    h = [mpatches.Patch(color=ACCESS_COLOUR[k], label=ACCESS_LABEL[k])
         for k in ("local", "server", "closed")] + [
        Line2D([], [], marker="o", ls="", ms=12, color="#888",
               markeredgecolor="white", label="median over seeds"),
        Line2D([], [], color="#888", lw=3, alpha=0.35, label="min–max range"),
        Line2D([], [], marker="|", ls="", ms=12, color="#888", label="individual run"),
        Line2D([], [], marker="x", ls="", ms=11, mew=3, color="#9ca3af",
               label="all runs failed"),
    ]
    fig.legend(handles=h, loc="lower center", ncol=ncol, frameon=False,
               fontsize=12.5, bbox_to_anchor=(0.5, y))


def main():
    rows = load()

    # ---- figure 1: regression_1d — leaderboard + overfitting check ----
    # sharey + one row per model in BOTH panels: the panels are linked
    fig, axes = plt.subplots(1, 2, figsize=(17.4, 10.4), sharey=True,
                             gridspec_kw={"wspace": 0.06,
                                          "width_ratios": [1.0, 1.0]})
    order = draw_leaderboard(axes[0], P_REG, rows)
    draw_overfitting(axes[1], order)
    family_legend(fig, 4)
    note_below(fig, P_REG["note"], y=-0.062)
    fig.tight_layout(rect=[0, 0.075, 1, 1.0])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"leaderboard_regression.{ext}"),
                    dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: spatial_2, with the dataset as an inset upper-left ----
    # The inset rectangle is computed, not eyeballed. Over the rows it spans
    # (y-fraction 0.33..0.88 = rows 5..13) the leftmost ink is qwen3-coder-next's
    # whisker at x-fraction 0.584, and the achievable-ceiling line stands at
    # 0.117; the two dashed reference labels sit above y-fraction 0.90. So the
    # free box is x in (0.13, 0.58) and the inset takes 0.135..0.555 of it.
    #
    # It MUST clear the ceiling line. The previous version started at x=0.02 and,
    # being opaque, painted over the line — cutting the poster's one reference
    # mark in two. Opaque is right (see the facecolor note below); starting left
    # of the line is not.
    fig, ax = plt.subplots(figsize=(11.6, 7.4))
    draw_leaderboard(ax, P_SPA, rows, label_fs=11.5)
    import matplotlib.image as mpimg
    img = mpimg.imread(os.path.join(FIGDIR, "spatial2_dataset.png"))
    axi = ax.inset_axes([0.135, 0.33, 0.42, 0.55], zorder=8)
    axi.imshow(img)
    # opaque, with a hairline frame — NOT axis("off"), which would drop the
    # patch and let the ceiling line show straight through the panel
    axi.set_facecolor("white")
    axi.set_xticks([])
    axi.set_yticks([])
    for sp in axi.spines.values():
        sp.set_color(LINE)
        sp.set_linewidth(1.0)
    # single panel: the axes title carries the heading, no suptitle needed.
    # It also names the dataset, which the poster otherwise never does in
    # Panel 4 — "spatial counts data" is the panel heading, not an identifier.
    ax.set_title("spatial_2  ·  12×12 grid  ·  150 train / 450 held-out",
                 fontsize=14, color=MUTED, pad=10)
    family_legend(fig, 4, y=0.005)
    note_below(fig, P_SPA["note"], y=-0.012)
    fig.tight_layout(rect=[0, 0.075, 1, 1.0])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"leaderboard_spatial.{ext}"),
                    dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("wrote ../leaderboard_regression.{pdf,png}  and  ../leaderboard_spatial.{pdf,png}")


if __name__ == "__main__":
    main()
