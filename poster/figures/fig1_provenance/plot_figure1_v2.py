#!/usr/bin/env python3
"""Generate Figure 1 for AutoStan paper v2.

Given a run directory (containing iterations.json and iter_*.stan files),
plots the NLPD trajectory plus posterior-predictive fit panels for selected
iterations (and optionally a TabPFN panel).

Stan models are run on a fine x-grid with an augmented generated-quantities
block that emits mu_grid and sigma_grid vectors.  Results are cached as .npz
files so re-running rebuilds only the figure.

Layout (2 rows × 6 cols via GridSpec):
  (a) NLPD trajectory         row 0, col 0:3
  (b) First selected iter      row 0, col 3:6
  (c) Second selected iter     row 1, col 0:2
  (d) Third selected iter      row 1, col 2:4
  (e) TabPFN (optional)        row 1, col 4:6

Usage
-----
python paper/plot_figure1_v2.py <run_dir> [options]

Examples
--------
python paper/plot_figure1_v2.py \\
    results_agent/benchmarks/regression_1d_large/20260512_193138_gemma4:31b/ \\
    --iters 1 5 --tabpfn_nlpd 1.2501 --oracle_nlpd 1.1442

python paper/plot_figure1_v2.py \\
    results_agent/benchmarks/regression_1d/20260512_my_run/ \\
    --iters 1 3 8 --show
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# This file lives at <repo>/paper_v2/poster/figures/fig1_provenance/, so the
# repo root is four levels up. It used to be `parent.parent`, which pointed at
# paper_v2/poster/ and made the script look for paper_v2/poster/datasets/... —
# it could not find train.csv at all from its frozen location.
REPO    = Path(__file__).resolve().parents[4]
# Default output = this folder, so the posterior-draw cache in
# _cache_<run>/ is found and a restyle needs neither CmdStan nor torch.
FIG_DIR = Path(__file__).resolve().parent

# ── Poster style ──────────────────────────────────────────────────────────────
# Sizes follow ../poster.mplstyle: the figure is placed ~387 mm wide on an A0
# next to 23 pt body text, and at figsize 13.5 in the on-poster scale is ~1.13,
# so a 15 pt label here lands at ~17 pt there. Nothing may fall below ~13 pt.

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.linewidth":    1.1,
    "axes.labelsize":    16,
    "axes.titlesize":    18,
    "xtick.labelsize":   15,
    "ytick.labelsize":   15,
    "xtick.direction":   "out",
    "ytick.direction":   "out",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.22,
    "grid.linestyle":    ":",
    "legend.fontsize":   15,
    "legend.framealpha": 0.92,
    "legend.edgecolor":  "0.75",
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.04,
})

# ── Known dataset true functions ──────────────────────────────────────────────

DATASET_INFO: dict[str, dict] = {
    "regression_1d": {
        "f":     lambda x: 2 * np.sin(1.2 * x) + 0.3 * x,
        "sigma": lambda x: 0.3 + 0.8 * np.exp(-0.5 * ((x - 3) / 1.5) ** 2),
        "xlim":  (-0.2, 5.2),
        "ylim":  (-5.0, 7.0),
    },
    "regression_1d_large": {
        "f":     lambda x: 2 * np.sin(1.2 * x) + 0.3 * x,
        "sigma": lambda x: 0.3 + 0.8 * np.exp(-0.5 * ((x - 3) / 1.5) ** 2),
        "xlim":  (-2.0, 7.0),
        "ylim":  (-4.0, 9.0),
    },
}

# ── Colours ───────────────────────────────────────────────────────────────────

PANEL_COLORS  = ["#D32F2F", "#F57C00", "#2E7D32", "#1565C0"]
TABPFN_COLOR  = "#7B1FA2"
TRUE_COLOR    = "#555555"
# The fitted mean and its band now take the PANEL's accent colour, so red means
# "iteration 1" everywhere and nothing else. They used to be a fixed red, which
# collided with (b)'s accent: in panel (c) the title was orange but the fit was
# red, and in (a) the red marker meant something different again.
TRAIN_KW = dict(s=26, color="#6c757d", alpha=0.60, linewidths=0, zorder=4,
                rasterized=True, label="train")
TEST_KW  = dict(s=62, color="#0353a4", alpha=0.95, linewidths=2.0, zorder=5,
                marker="x", rasterized=True, label="test (held out)")


# ── Data loading ──────────────────────────────────────────────────────────────

def _read_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import csv, os, stat
    # The protected/ test CSVs have no read bit; temporarily add it
    orig_mode = None
    try:
        st = os.stat(path)
        if not (st.st_mode & stat.S_IRUSR):
            orig_mode = st.st_mode
            os.chmod(path, orig_mode | stat.S_IRUSR)
    except PermissionError:
        pass  # can't chmod either; will fail on open below
    try:
        with open(path) as fh:
            rows = list(csv.DictReader(fh))
    finally:
        if orig_mode is not None:
            try:
                os.chmod(path, orig_mode)
            except PermissionError:
                pass
    x = np.array([float(r["predictor"]) for r in rows])
    y = np.array([float(r["response"])  for r in rows])
    return x, y


def _find_csvs(run_dir: Path) -> tuple[str, Path, Path | None]:
    rj = run_dir / "run.json"
    ds = ""
    if rj.exists():
        ds = json.loads(rj.read_text()).get("dataset", "").removeprefix("benchmarks/")
    for name in ([ds] if ds else []) + list(DATASET_INFO):
        train = REPO / "datasets" / name / "train.csv"
        test  = REPO / "datasets" / name / "protected" / "test.csv"
        if train.exists():
            return name, train, test if test.exists() else None
    raise FileNotFoundError(f"Dataset train CSV not found for {run_dir}")


# ── Stan augmentation ─────────────────────────────────────────────────────────

def _split_args(args_str: str) -> list[str]:
    """Split a comma-separated Stan argument string, respecting nested parens."""
    parts, depth, cur = [], 0, []
    for ch in args_str:
        if ch == '(':
            depth += 1
            cur.append(ch)
        elif ch == ')':
            if depth == 0:
                break
            depth -= 1
            cur.append(ch)
        elif ch == ',' and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _parse_gq_mu_sigma(stan_code: str) -> tuple[str | None, str, str]:
    """
    Extract (mu_local_var_or_None, mu_expr, sigma_expr) from generated quantities.

    Handles:
      normal_lpdf(response_test[n] | mu_expr, sigma_expr)
      student_t_lpdf(response_test[n] | nu_expr, mu_expr, sigma_expr)
      real mu_xxx = <formula>;  ...  normal/student_t_lpdf(... | mu_xxx, ...)
    """
    gq = re.search(r'generated quantities\s*\{(.*)\}', stan_code, re.DOTALL)
    if not gq:
        raise ValueError("No generated quantities block found")
    block = gq.group(1)

    # Pattern B: local variable declaration followed by lpdf referencing it
    for dist in ("normal", "student_t"):
        m = re.search(
            r'real\s+(\w+)\s*=\s*([^\n;]+);\s*\n[^\n]*'
            r'log_lik\[n\]\s*=\s*' + dist + r'_lpdf\s*\([^|]+\|\s*(.*)',
            block, re.DOTALL,
        )
        if m:
            mu_var    = m.group(1)
            mu_formula = m.group(2).strip()
            rest      = m.group(3)   # everything after '|'
            args      = _split_args(rest)
            # normal: args = [mu, sigma];  student_t: args = [nu, mu, sigma]
            if dist == "normal" and len(args) >= 2 and args[0].strip() == mu_var:
                return mu_var, mu_formula, args[-1]
            if dist == "student_t" and len(args) >= 3 and args[1].strip() == mu_var:
                return mu_var, mu_formula, args[-1]

    # Pattern A: inline lpdf — parse args after '|' with paren-aware splitter
    m = re.search(
        r'log_lik\[n\]\s*=\s*(normal|student_t)_lpdf\s*\([^|]+\|\s*(.*)',
        block, re.DOTALL,
    )
    if m:
        dist = m.group(1)
        rest = m.group(2)
        args = _split_args(rest)
        # normal: [mu, sigma];  student_t: [nu, mu, sigma]
        if dist == "normal" and len(args) >= 2:
            return None, args[0], args[-1]
        if dist == "student_t" and len(args) >= 3:
            return None, args[1], args[-1]

    raise ValueError(
        "Could not extract mu/sigma from generated quantities:\n" + block[:500]
    )


def augment_stan(stan_code: str) -> str:
    """Add mu_grid and sigma_grid vector outputs to generated quantities."""
    mu_var, mu_expr, sigma_expr = _parse_gq_mu_sigma(stan_code)

    # 1. Insert vector declarations right after 'generated quantities {'
    stan_code = re.sub(
        r'(generated quantities\s*\{)',
        r'\1\n  vector[N_test] mu_grid;\n  vector[N_test] sigma_grid;',
        stan_code,
    )

    if mu_var:
        # Local variable already exists; add after log_lik[n] = ...;
        stan_code = re.sub(
            r'(log_lik\[n\]\s*=[^;]+;)',
            r'\1\n        mu_grid[n] = ' + mu_var + ';\n        sigma_grid[n] = ' + sigma_expr + ';',
            stan_code, count=1,
        )
    else:
        # Inline mu: add before log_lik[n] = ...;
        stan_code = re.sub(
            r'(\n(\s*))(log_lik\[n\]\s*=[^;]+;)',
            lambda m: (
                m.group(1) + m.group(2) + 'mu_grid[n] = ' + mu_expr + ';\n'
                + m.group(2) + 'sigma_grid[n] = ' + sigma_expr + ';\n'
                + m.group(2) + m.group(3)
            ),
            stan_code, count=1,
        )

    return stan_code


# ── Stan sampling with caching ────────────────────────────────────────────────

def _tmp_stan(stem: str) -> Path:
    return REPO / f"_fig1v2_{stem}_aug.stan"


def sample_on_grid(
    stan_file: Path,
    x_grid:    np.ndarray,
    x_train:   np.ndarray,
    y_train:   np.ndarray,
    cache:     Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mu_mean, q05_pp, q95_pp) on x_grid from the posterior predictive.

    For each MCMC draw (μᵢ, σᵢ), samples y ~ Normal(μᵢ, σᵢ) and takes the
    5th/95th percentile across draws — the true posterior predictive interval.
    Old caches that stored only posterior means are detected and recomputed.
    """
    if cache.exists():
        d = dict(np.load(cache))
        if "q05" in d:
            print(f"    loaded from cache: {cache.name}")
            return d["mu_mean"], d["q05"], d["q95"]
        else:
            print(f"    stale cache (old format) — recomputing: {cache.name}")
            cache.unlink()

    from cmdstanpy import CmdStanModel

    aug = augment_stan(stan_file.read_text())
    tmp = _tmp_stan(stan_file.stem)
    tmp.write_text(aug)
    try:
        model = CmdStanModel(stan_file=str(tmp))
        fit = model.sample(
            data={
                "N_train":        len(x_train),
                "N_test":         len(x_grid),
                "predictor_train": x_train.tolist(),
                "predictor_test":  x_grid.tolist(),
                "response_train":  y_train.tolist(),
                "response_test":   np.zeros_like(x_grid).tolist(),
            },
            chains=4, iter_warmup=500, iter_sampling=1000, seed=42,
            show_console=False, show_progress=False,
        )
        mu_draws  = fit.stan_variable("mu_grid")    # (n_draws, N_grid)
        sig_draws = fit.stan_variable("sigma_grid") # (n_draws, N_grid)
    finally:
        tmp.unlink(missing_ok=True)
        for p in REPO.glob(f"_fig1v2_{stan_file.stem}_aug*"):
            p.unlink(missing_ok=True)

    # Posterior predictive: sample y ~ Normal(μᵢ, σᵢ) for each draw
    rng = np.random.default_rng(42)
    pp  = rng.normal(mu_draws, sig_draws)  # (n_draws, N_grid)

    mu_mean = mu_draws.mean(axis=0)
    q05     = np.percentile(pp, 5,  axis=0)
    q95     = np.percentile(pp, 95, axis=0)

    np.savez_compressed(cache, mu_mean=mu_mean, q05=q05, q95=q95)
    return mu_mean, q05, q95


# ── TabPFN ────────────────────────────────────────────────────────────────────

def tabpfn_predict(x_train, y_train, x_eval, cache: Path):
    """Fit TabPFN and return (mu, q_lo, q_hi, nlpd_or_None) on x_eval.

    nlpd is computed via CDF finite differences in original space, which is
    the only reliable method for TabPFN v2 (bd.pdf is not normalized).
    x_eval should include x_test as the LAST len(x_test) rows so that NLPD
    is evaluated there.
    """
    if cache.exists():
        d = dict(np.load(cache))
        print(f"    loaded from cache: {cache.name}")
        return d["mu"], d["q_lo"], d["q_hi"], float(d.get("nlpd", np.nan))

    import torch
    from tabpfn import TabPFNRegressor

    reg = TabPFNRegressor(n_estimators=8, ignore_pretraining_limits=True)
    reg.fit(x_train.reshape(-1, 1), y_train)
    X = x_eval.reshape(-1, 1).astype(np.float32)
    mu   = reg.predict(X, output_type="mean")
    qs   = reg.predict(X, output_type="quantiles", quantiles=[0.05, 0.95])
    q_lo = np.array(qs)[0]
    q_hi = np.array(qs)[1]
    np.savez_compressed(cache, mu=mu, q_lo=q_lo, q_hi=q_hi, nlpd=np.nan)
    return mu, q_lo, q_hi, float("nan")


def tabpfn_nlpd_cdf(x_train, y_train, x_test, y_test) -> float:
    """Compute TabPFN NLPD on (x_test, y_test) via CDF finite differences.

    Uses the CDF-based approach because bd.pdf() in TabPFN v2 is not a
    properly normalised density (it integrates to ~3000 over a [-5,5] znorm
    range rather than 1).  Finite differences of the CDF give the correct
    probability density at each test point.
    """
    import torch
    from tabpfn import TabPFNRegressor

    reg = TabPFNRegressor(n_estimators=8, ignore_pretraining_limits=True)
    reg.fit(x_train.reshape(-1, 1), y_train)
    result = reg.predict(x_test.reshape(-1, 1).astype(np.float32),
                         output_type="full")
    logits = torch.tensor(result["logits"], dtype=torch.float32)
    bd     = reg.znorm_space_bardist_
    device = bd.borders.device
    logits = logits.to(device)

    mu_z  = float(reg.y_train_mean_)
    std_z = float(reg.y_train_std_)

    eps  = 0.005   # in original-space units
    y_t  = torch.tensor(y_test, dtype=torch.float32).to(device)
    cdf_lo = bd.cdf(logits, ((y_t - eps) - mu_z) / std_z)
    cdf_hi = bd.cdf(logits, ((y_t + eps) - mu_z) / std_z)

    density = (cdf_hi - cdf_lo) / (2 * eps)
    log_prob = torch.log(density.clamp(min=1e-40))
    return -log_prob.mean().item()


def tabpfn_on_grid(x_train, y_train, x_grid, cache: Path):
    mu, q_lo, q_hi, _ = tabpfn_predict(x_train, y_train, x_grid, cache)
    return mu, q_lo, q_hi


# ── Drawing ───────────────────────────────────────────────────────────────────

def _scatter_clamped(ax, x, y, ylim, **kw):
    lo, hi = ylim
    x, y = np.asarray(x), np.asarray(y)
    mask_in = (y >= lo) & (y <= hi)
    if mask_in.any():
        ax.scatter(x[mask_in], y[mask_in], **kw)
    kw.pop("label", None)   # clamp markers must not duplicate the legend entry
    # The off-scale points are the four training outliers (11-26 sigma), and the
    # caption leans on them. At the old size they were invisible grey specks;
    # they are now drawn dark, larger and outlined so you can count them.
    out_kw = {**kw, "s": 90, "color": "#333333", "alpha": 0.95,
              "linewidths": 1.2, "edgecolors": "white", "zorder": 7}
    for mask, marker, offset in [(y > hi, "^", -0.28), (y < lo, "v", 0.28)]:
        if mask.any():
            ax.scatter(x[mask], np.full(mask.sum(), (hi if offset < 0 else lo) + offset),
                       **{**out_kw, "marker": marker})


def _panel_title(ax, headline, subtitle, color):
    """Two-line heading: bold accent headline over a light grey description.

    matplotlib gives a title a single style, so the description goes in as the
    title (nearest the axes) and the headline is drawn above it.
    """
    ax.set_title(subtitle, fontsize=15.5, fontweight="normal", color="#4A4A4A",
                 pad=8)
    ax.text(0.5, 1.085, headline, transform=ax.transAxes, ha="center",
            va="bottom", fontsize=18.5, fontweight="bold", color=color)


def band_sd(q05, q95) -> float:
    """Effective predictive sd implied by the drawn 5–95% band.

    Reported instead of the Stan `sigma` parameter because the panels do not
    share a likelihood — iteration 1 is Gaussian, 3 and 5 are Student-t, and
    (e) is not a parametric model at all. The band is what the reader sees, so
    describing the band is the one statement true of every panel.
    """
    return float(np.median(np.asarray(q95) - np.asarray(q05)) / (2 * 1.6449))


def _panel_note(ax, text, color):
    # bottom-left: the only corner free in all four panels (the off-scale
    # outlier markers sit at x ~ 3.8, and the training points at x < 1.5 are
    # all above y = -1).
    ax.text(0.035, 0.045, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=14.5, color=color, fontweight="bold", zorder=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82,
                      boxstyle="round,pad=0.28"))


def draw_model_fit(ax, x_grid, mu, q05, q95, x_train, y_train, x_test, y_test,
                   headline, subtitle, color, ds_info, note=None):
    ylim = ds_info["ylim"]
    f, sf = ds_info.get("f"), ds_info.get("sigma")
    if f is not None:
        ax.fill_between(x_grid, f(x_grid) - 2*sf(x_grid), f(x_grid) + 2*sf(x_grid),
                        alpha=0.10, color=TRUE_COLOR, zorder=1)
        ax.plot(x_grid, f(x_grid), color=TRUE_COLOR, lw=1.6, alpha=0.60,
                zorder=2, label="true $f(x)\\pm2\\sigma$")

    # Clipped to the panel, with drawn edges. Iteration 1's Gaussian band is so
    # wide it runs off both ends of the axis — unclipped it read as a pink page
    # background rather than as an interval with boundaries, which is precisely
    # the thing the panel is meant to show.
    q05_c, q95_c = np.clip(q05, *ylim), np.clip(q95, *ylim)
    ax.fill_between(x_grid, q05_c, q95_c, alpha=0.13, color=color, zorder=3,
                    label="5–95% predictive")
    # Draw an edge only where the band is actually inside the panel. Iteration
    # 1's band is wider than the axis, and a "clipped" edge is just a line
    # hugging the spine, which looks like a data series that is not there.
    eps = 1e-9
    ax.plot(x_grid, np.where(q05 > ylim[0] + eps, q05, np.nan),
            color=color, lw=1.2, alpha=0.55, zorder=3)
    ax.plot(x_grid, np.where(q95 < ylim[1] - eps, q95, np.nan),
            color=color, lw=1.2, alpha=0.55, zorder=3)
    ax.plot(x_grid, mu, color=color, lw=3.4, zorder=6, label="posterior mean")

    _scatter_clamped(ax, x_train, y_train, ylim, **TRAIN_KW)
    _scatter_clamped(ax, x_test,  y_test,  ylim, **TEST_KW)

    ax.set_ylim(*ylim)
    ax.set_yticks([-4, -2, 0, 2, 4, 6])
    _panel_title(ax, headline, subtitle, color)
    if note:
        _panel_note(ax, note, color)


def draw_tabpfn_fit(ax, x_grid, mu, q_lo, q_hi, x_train, y_train, x_test, y_test,
                    nlpd, ds_info, label="(e)"):
    ylim = ds_info["ylim"]
    f, sf = ds_info.get("f"), ds_info.get("sigma")
    if f is not None:
        ax.fill_between(x_grid, f(x_grid) - 2*sf(x_grid), f(x_grid) + 2*sf(x_grid),
                        alpha=0.07, color=TRUE_COLOR, zorder=1)
        ax.plot(x_grid, f(x_grid), color=TRUE_COLOR, lw=1.4, alpha=0.55, zorder=2)

    q_lo_c = np.clip(q_lo, ylim[0], ylim[1])
    q_hi_c = np.clip(q_hi, ylim[0], ylim[1])
    ax.fill_between(x_grid, q_lo_c, q_hi_c, alpha=0.16, color=TABPFN_COLOR,
                    zorder=3, label="90% interval")
    ax.plot(x_grid, q_lo_c, color=TABPFN_COLOR, lw=1.1, alpha=0.55, zorder=3)
    ax.plot(x_grid, q_hi_c, color=TABPFN_COLOR, lw=1.1, alpha=0.55, zorder=3)
    mu_c = np.clip(mu, ylim[0], ylim[1])
    ax.plot(x_grid, mu_c, color=TABPFN_COLOR, lw=3.4, zorder=6)

    _scatter_clamped(ax, x_train, y_train, ylim, **TRAIN_KW)
    _scatter_clamped(ax, x_test,  y_test,  ylim, **TEST_KW)

    ax.set_ylim(*ylim)
    ax.set_yticks([-4, -2, 0, 2, 4, 6])
    nlpd_str = f"{nlpd:.4f}" if nlpd is not None else "?"
    _panel_title(ax, f"{label} TabPFN — NLPD {nlpd_str}",
                 "no Stan, no model to read", TABPFN_COLOR)
    _panel_note(ax, f"predictive sd ≈ {band_sd(q_lo, q_hi):.1f}", TABPFN_COLOR)


def draw_trajectory(ax, iterations, highlighted, tabpfn_nlpd, oracle_nlpd, panel_labels):
    def _nlpd(it):
        v = it.get("nlpd")
        if v is None:
            return float("nan")
        try:
            f = float(v)
            return f if math.isfinite(f) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    valid = [(it["iter"], _nlpd(it)) for it in iterations if math.isfinite(_nlpd(it))]
    if valid:
        xs, ys = zip(*valid)
        ax.plot(xs, ys, "-", color="#4A90D9", lw=2.4, alpha=0.5, zorder=3)

    for it in iterations:
        i  = it["iter"]
        nl = _nlpd(it)
        if not math.isfinite(nl):
            continue
        if i in highlighted:
            idx = highlighted.index(i)
            c   = PANEL_COLORS[idx % len(PANEL_COLORS)]
            ax.plot(i, nl, "o", color=c, ms=10, zorder=7,
                    markeredgecolor="white", mew=1.3)
        elif it.get("improved") is True:
            ax.plot(i, nl, "o", color="#2E7D32", ms=5, zorder=6)
        elif it.get("improved") is False:
            ax.plot(i, nl, "o", color="#C62828", ms=4, zorder=6, alpha=0.30)

    # Annotations for panel markers
    for idx, (iter_num, label) in enumerate(zip(highlighted, panel_labels)):
        nl = next((_nlpd(it) for it in iterations if it["iter"] == iter_num), float("nan"))
        if not math.isfinite(nl):
            continue
        c    = PANEL_COLORS[idx % len(PANEL_COLORS)]
        sign = 1 if idx % 2 == 0 else -1
        ax.annotate(
            label, xy=(iter_num, nl),
            xytext=(iter_num + 0.5, nl + sign * 0.12),
            fontsize=16, fontweight="bold", color=c, ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color=c, lw=2.0, shrinkB=3),
        )

    # Reference lines are labelled inline at the right, past the last iteration.
    # A boxed legend in the upper right used to sit on top of the iteration-6
    # spike — the one iteration that got worse, which is worth seeing.
    all_iters = [it["iter"] for it in iterations]
    x_last    = max(all_iters)
    x_first   = min(all_iters) - 0.45
    ax.set_xlim(x_first, x_last + 2.15)
    for value, colour, style, name in (
        (oracle_nlpd, "0.40",       (0, (6, 4)), "oracle"),
        (tabpfn_nlpd, TABPFN_COLOR, (0, (1, 2.2)), "TabPFN"),
    ):
        if value is None:
            continue
        # ax.plot, not axhline: the line has to STOP before the label, or it is
        # drawn straight through the text and reads as a strikethrough.
        ax.plot([x_first, x_last + 0.20], [value, value], color=colour, ls=style,
                lw=2.0, zorder=2, solid_capstyle="butt")
        ax.text(x_last + 0.34, value, f"{name} {value:.3f}", color=colour,
                fontsize=15, fontweight="bold", va="center", ha="left")

    ax.set_xticks(all_iters)
    ax.set_xlabel("iteration")
    ax.set_ylabel("NLPD   (lower = better)")
    _panel_title(ax, "(a) NLPD trajectory", "one run, 8 iterations, stops after 3 non-improving",
                 "#111111")


# ── Layout ────────────────────────────────────────────────────────────────────

def build_figure(n_model: int, with_tabpfn: bool):
    """Return (fig, ax_traj, [ax_model...], ax_tabpfn_or_None)."""
    fig = plt.figure(figsize=(13.5, 8.2))
    gs  = gridspec.GridSpec(2, 6, hspace=0.62, wspace=0.38,
                            left=0.06, right=0.98, top=0.92, bottom=0.08)
    ax_traj = fig.add_subplot(gs[0, 0:3])

    # Slot positions for up to 4 model panels
    slots = [
        (0, slice(3, 6)),
        (1, slice(0, 2)),
        (1, slice(2, 4)),
        (1, slice(4, 6)),
    ]
    ax_models = [fig.add_subplot(gs[r, c]) for r, c in slots[:n_model]]

    ax_tabpfn = None
    if with_tabpfn and n_model < len(slots):
        r, c = slots[n_model]
        ax_tabpfn = fig.add_subplot(gs[r, c])

    return fig, ax_traj, ax_models, ax_tabpfn


# ── Iteration selection ───────────────────────────────────────────────────────

def auto_select_iters(iterations: list[dict]) -> list[int]:
    """Pick first valid, biggest-jump-to, and best iterations."""
    def nlpd(it):
        v = it.get("nlpd")
        try:
            f = float(v)
            return f if math.isfinite(f) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    valid = [(it["iter"], nlpd(it)) for it in iterations if math.isfinite(nlpd(it))]
    if not valid:
        return []
    if len(valid) == 1:
        return [valid[0][0]]

    first = valid[0][0]
    best  = min(valid, key=lambda x: x[1])[0]

    # Iteration at which the biggest single-step improvement landed
    max_drop, drop_target = 0.0, None
    for i in range(1, len(valid)):
        drop = valid[i-1][1] - valid[i][1]
        if drop > max_drop:
            max_drop, drop_target = drop, valid[i][0]

    selected = [first]
    if drop_target and drop_target != first and drop_target != best:
        selected.append(drop_target)
    if best not in selected:
        selected.append(best)
    return selected


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir",
                    help="Path to run directory containing iter_*.stan + iterations.json")
    ap.add_argument("--iters", nargs="+", type=int, default=None,
                    help="Iteration numbers to show as model fit panels (default: auto)")
    ap.add_argument("--tabpfn_nlpd",  type=float, default=None,
                    help="TabPFN NLPD value (draws reference line; requires --tabpfn_preds for panel)")
    ap.add_argument("--oracle_nlpd",  type=float, default=None,
                    help="Oracle NLPD for reference line")
    ap.add_argument("--tabpfn_preds", action="store_true",
                    help="Run TabPFN and show it as an extra panel")
    ap.add_argument("--out",  default=str(FIG_DIR), help="Output directory")
    ap.add_argument("--show", action="store_true",  help="Display figure interactively")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load iteration log
    iterations = json.loads((run_dir / "iterations.json").read_text())

    # Choose which iterations to show
    show_iters = args.iters or auto_select_iters(iterations)
    show_iters = show_iters[:4]   # cap at 4 panels
    print(f"Panel iterations: {show_iters}")

    # Dataset
    ds_name, train_csv, test_csv = _find_csvs(run_dir)
    x_train, y_train = _read_csv(train_csv)
    if test_csv is not None:
        try:
            x_test, y_test = _read_csv(test_csv)
        except PermissionError:
            print(f"  WARNING: cannot read {test_csv} — test points will not be shown")
            x_test = y_test = np.array([])
    else:
        x_test = y_test = np.array([])
    ds_info = DATASET_INFO.get(ds_name) or {
        "f": None, "sigma": None,
        "xlim": (float(x_train.min()) - 0.2, float(x_train.max()) + 0.2),
        "ylim": (float(np.percentile(y_train, 1)) - 1,
                 float(np.percentile(y_train, 99)) + 1),
    }
    x_grid = np.linspace(*ds_info["xlim"], 300)

    # Per-run cache directory (inside out_dir)
    cache_dir = out_dir / f"_cache_{run_dir.name}"
    cache_dir.mkdir(exist_ok=True)

    # Run Stan models on grid
    model_preds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for iter_num in show_iters:
        # Find the Stan file; skip INVALID variants
        candidates = sorted(run_dir.glob(f"iter_{iter_num:03d}.stan"))
        if not candidates:
            candidates = sorted(run_dir.glob(f"iter_{iter_num}.stan"))
        if not candidates:
            print(f"  WARNING: no Stan file for iter {iter_num} — skipping")
            continue
        stan_file = candidates[0]
        cache = cache_dir / f"iter_{iter_num:03d}.npz"
        print(f"  iter {iter_num}: {stan_file.name}")
        try:
            mu, q05, q95 = sample_on_grid(stan_file, x_grid, x_train, y_train, cache)
            model_preds[iter_num] = (mu, q05, q95)
        except Exception as exc:
            print(f"  ERROR: {exc}")

    show_iters = [i for i in show_iters if i in model_preds]

    # TabPFN
    tabpfn_data = None
    if args.tabpfn_preds:
        print("  TabPFN")
        tabpfn_data = tabpfn_on_grid(x_train, y_train, x_grid,
                                     cache_dir / "tabpfn.npz")

    # Panel letters (b), (c), (d), (e) — TabPFN gets the next slot
    letters = list("bcde")
    panel_labels = [f"({letters[i]})" for i in range(len(show_iters))]

    # Build figure
    fig, ax_traj, ax_models, ax_tabpfn = build_figure(
        len(show_iters), tabpfn_data is not None
    )

    # (a) Trajectory
    draw_trajectory(ax_traj, iterations, show_iters, args.tabpfn_nlpd,
                    args.oracle_nlpd, panel_labels)

    # (b)–(d/e) Model fit panels
    for i, (iter_num, ax) in enumerate(zip(show_iters, ax_models)):
        mu, q05, q95 = model_preds[iter_num]
        it_dict = next((x for x in iterations if x["iter"] == iter_num), {})
        nlpd    = it_dict.get("nlpd", float("nan"))
        notes   = it_dict.get("notes", "")
        notes_s = (notes[:38] + "…") if len(notes) > 39 else notes
        nlpd_s  = f"{nlpd:.4f}" if nlpd is not None and math.isfinite(float(nlpd or "nan")) else "INVALID"
        color   = PANEL_COLORS[i % len(PANEL_COLORS)]
        notes_s = (notes_s.replace("Robust linear regression (Student-t)",
                                   "robust linear · Student-t")
                       .replace("Robust quartic regression (Student-t)",
                                "robust quartic · Student-t")
                       .replace("Linear regression baseline",
                                "linear · Gaussian (baseline)"))
        # The arc this figure is about is 3.6 -> 0.7: the Gaussian's scale is
        # set by four outliers, the Student-t ignores them. Both numbers come
        # from the band actually drawn, so they cannot drift from the picture.
        sd = band_sd(q05, q95)
        note = f"predictive sd ≈ {sd:.1f}"
        if i == 0:
            note += "  — the 4 outliers set it"
        draw_model_fit(ax, x_grid, mu, q05, q95, x_train, y_train, x_test, y_test,
                       headline=f"{panel_labels[i]} Iteration {iter_num} — NLPD {nlpd_s}",
                       subtitle=notes_s, color=color, ds_info=ds_info, note=note)

    # Share y-axis among model panels
    if len(ax_models) > 1:
        for ax in ax_models[1:]:
            ax.sharey(ax_models[0])

    # (e) TabPFN panel
    if ax_tabpfn is not None and tabpfn_data is not None:
        tabpfn_label = f"({letters[len(show_iters)]})"
        draw_tabpfn_fit(ax_tabpfn, x_grid, *tabpfn_data,
                        x_train, y_train, x_test, y_test,
                        nlpd=args.tabpfn_nlpd, ds_info=ds_info, label=tabpfn_label)

    # Axis labels: "response" only on the leftmost panel of each row; the rest
    # share the scale, so repeating the tick numbers is noise.
    fit_axes = ax_models + ([ax_tabpfn] if ax_tabpfn is not None else [])
    for ax in fit_axes:
        ax.set_xlabel("predictor")
    row_leaders = {id(ax_models[0])} if ax_models else set()
    if len(ax_models) > 1:
        row_leaders.add(id(ax_models[1]))          # first panel of the second row
    for ax in fit_axes:
        if id(ax) in row_leaders:
            ax.set_ylabel("response")
        else:
            ax.tick_params(labelleft=False)

    # One shared key instead of a legend box inside panel (b), where it used to
    # cover a dozen training points. The mean and band take each panel's own
    # colour, so their swatches here are neutral.
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Line2D([], [], marker="o", ls="none", color="#6c757d", ms=9, alpha=0.6,
               label="train  (n=68)"),
        Line2D([], [], marker="x", ls="none", color="#0353a4", ms=11, mew=2.2,
               label="test — held out  (n=30)"),
        Line2D([], [], marker="^", ls="none", color="#333333", ms=10,
               markeredgecolor="white", label="training outlier, off-scale"),
        Line2D([], [], color=TRUE_COLOR, lw=1.8, alpha=0.6,
               label="true $f(x)\\pm2\\sigma$"),
        Line2D([], [], color="#555555", lw=3.4, label="posterior mean"),
        Patch(facecolor="#555555", alpha=0.20, label="5–95% predictive"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.035), handlelength=1.6,
               columnspacing=1.8, handletextpad=0.6)

    # Suptitle
    rj = run_dir / "run.json"
    model_id = json.loads(rj.read_text()).get("model", run_dir.name) if rj.exists() else run_dir.name

    # Save
    stem = f"figure1_{run_dir.name}"
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p)
        print(f"Saved {p}")

    if args.show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()
