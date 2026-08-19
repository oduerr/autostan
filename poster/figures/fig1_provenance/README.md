# Figure 1 provenance — a single AutoStan run

Everything needed to rebuild the poster's central figure. Collected 2026-08-10.
Not polished — this bundle exists so a later run can regenerate and restyle
without re-doing the detective work.

## The run — identified, not guessed

**`results_agent_laptop/benchmarks/regression_1d/20260511_205920_gemma4:31b`**

`paper_v2.tex` names only "`gemma4:31b` on `regression_1d`, n=68". The laptop
corpus holds **21 gemma runs**, of which three are `gemma4:31b`. This one is
identified by matching the caption's three NLPDs *and* its structure claim:

| caption | required | this run |
|---|---|---|
| baseline (b) NLPD 2.24 | iter 1 | **2.2426** ✓ |
| iter 3, Student-t, "largest single gain" (c) | iter 3 | **1.5555** ✓ |
| iter 5 **(best)**, quartic + Student-t (d) | iter 5 = min | **1.1727, and it is the minimum** ✓ |

The discriminator is "iter 5 (best)". The two other `gemma4:31b` runs reach
their minimum at iter 6, not 5:

- `20260511_203219`: `[2.2454, 2.2701, 1.5557, 1.492, None, 1.1763, 1.1724, ...]`
- `20260511_204632`: `[2.2426, 2.2687, 1.5555, 1.4926, 1.1747, 1.1727, ...]`
- **`20260511_205920`: `[2.2426, 2.2687, 1.5555, 1.1747, 1.1727, 2.5257, 1.1951, 1.1852]`** ← min at iter 5

Model blocks confirm the caption independently:

| iter | model block | NLPD |
|---|---|---|
| 1 | `response_train ~ normal(alpha + beta*x, sigma)` | 2.2426 |
| 3 | `~ student_t(nu, alpha + beta*x, sigma)` | 1.5555 |
| 5 | `beta1..beta4` (quartic) + `student_t` | **1.1727** |

`run.json`: `model=gemma4:31b` (Ollama, local), `n_evals=8`,
`stop_reason=non_improving (3)`, `best_nlpd=1.1727`.
Note `best_iter` is `null` in `run.json` — the minimum is at index 4 (iter 5).

## ⚠ The caption's TabPFN number is superseded — do not reprint 2.07

`findings/tabpfn_resolution.md` (2026-07-10) established:

| method | small (n=68) |
|---|---|
| A) CDF finite-diff on the bar distribution — **TabPFN's actual predictive** | **1.11** |
| C) Gaussian(mean, outlier-inflated train std) — **what produced 2.07** | 2.19 |

2.07 is an artefact of approximating TabPFN by a Gaussian whose sd came from
the outlier-inflated training std (3.48 vs true clean ≈0.6). That doc already
lists *"paper_v2.tex must be corrected: Figure 1 caption (says 2.07)"*.

**The corrected story is stronger.** TabPFN at **1.11** essentially *ties the
agent's 1.17* — and does it without ever querying the test set. (The agent's
score survives its own honesty check: re-scored on a novel n=1200 set, the
residual after the oracle shift is ≈ 0 — see `../leaderboard_regression.md`.) So
panel (e) should not say "overconfident and wide, unable to isolate outliers".
It should say: *a foundation model matches the agent's in-range accuracy for
free; what the agent buys you is explicit, inspectable structure.*

Decide before drawing panel (e): keep TabPFN with the corrected 1.11 and the
new message, or drop the panel.

## Outliers — training only (state this in the caption)

The **4 outliers exist only in the training data** (y ≈ ±12–16, i.e. 11–26 σ;
the ▲/▼ clamp markers at the panel edges). Every scoring set is outlier-free:

| set | outliers | evidence |
|---|---|---|
| train (n=68) | **4** | measured, max \|z\| = 26.3 |
| feedback test (n=30) | 0 | `generate.py`: "Test set was generated without outliers, so oracle evaluates cleanly" |
| unseen/extended (n=200) | 0 | `generate_test_unseen.py` docstring: "no outliers" |
| novel matched set (n=1200) | 0 | measured, max \|z\| = 2.98 |

Caption line: *"The 4 outliers (▲) occur only in the training data; all test
sets are outlier-free, so NLPD rewards a likelihood that resists them during
fitting."* The challenge is **robust estimation, not robust scoring** — a
Gaussian likelihood lets the outliers inflate σ̂ (the 2.24 baseline); Student-t
ignores them (the 1.56 drop at iter 3). Because the test data really is
Normal(f, σ), the stated oracle is the true generative density of everything it
scores — which is what makes it a fair target.

## Reference numbers

| quantity | value | source |
|---|---|---|
| oracle NLPD | **0.9443** | `findings/regression_1d.md` |
| n_train / n_test | 68 / 30 | `datasets/regression_1d/` |
| TabPFN (corrected) | **1.11** | `findings/tabpfn_resolution.md` |
| TabPFN (as printed, wrong) | 2.07 | `paper_v2.tex` caption |
| agent novel-set NLPD (n=1200) | ≈1.34–1.40, residual over oracle ≈ 0 | `leaderboard_provenance/unseen.tsv` |

## Contents

```
run/         iterations.json, run.json, iter_001..008.stan   (verbatim copy)
data/        train.csv  (68 rows + header, public)
plot_figure1_v2.py                                (frozen copy of the builder)
```

**`protected/test.csv` is deliberately NOT included** — this folder is bound for
a public repo. The builder treats the test set as optional
(`if test_csv is not None`); it is used only to draw held-out points. To include
them, run from the repo root with the dataset unlocked, don't copy it here.

## Rebuild

```bash
python paper/plot_figure1_v2.py \
  "results_agent_laptop/benchmarks/regression_1d/20260511_205920_gemma4:31b" \
  --iters 1 3 5 --oracle_nlpd 0.9443 --tabpfn_nlpd 1.11
```

Requires CmdStan: the builder re-runs each selected model on a fine x-grid with
an augmented `generated quantities` emitting `mu_grid`/`sigma_grid`, then caches
posterior draws as `.npz`. Cache those `.npz` files into this folder once built
— then the figure can be restyled with no CmdStan and no refitting.

## Built 2026-08-10 ✅

`figure1_20260511_205920_gemma4:31b.{pdf,png}` — 5 panels, TabPFN at the
corrected **1.11**. Posterior draws cached in
`_cache_20260511_205920_gemma4:31b/` (`iter_001/003/005.npz`) and TabPFN grid
predictions alongside, so **every later restyle is free** — no CmdStan, no
refitting, no torch.

Environment note: `tabpfn==2.2.1` lives in the `analysis` extra, so plain
`uv sync` does **not** install it. Use `uv sync --extra analysis`
(pulls torch 2.11).

### What the corrected panel (e) shows — and it is better than the old story

With TabPFN at 1.11 the reference line in panel (a) now sits **below the
agent's best (1.1727)**. The figure states the honest result directly: *a
foundation model beats the agent's in-range NLPD, without ever querying the
test set*. (Both numbers are honest: the agent's 1.17 shows no test-set
selection bias on a novel n=1200 set — residual ≈ 0 after the oracle shift.)

But panel (e) also shows *why the agent is still worth having*: TabPFN's
predictive mean is visibly **jagged**, wobbling point-to-point, with ragged
intervals that blow up at the domain edges. The agent's panel (d) is a smooth
quartic with an explicit Student-t likelihood — four interpretable
coefficients and a fitted ν you can read off, criticise, and extrapolate with.

**Caption to write for the poster:** not "the agent beats TabPFN" (it does
not, in-range), but *"comparable accuracy — one of them hands you a model."*
That is the abstract's own landing (readable, inspectable Stan, not a black
box) shown rather than asserted.

## Polish pass — done 2026-08-12

- [x] **restyled for the poster.** Type raised to `../poster.mplstyle` levels
      (labels 16, ticks 15, headline 18.5), spines/grid to house style.
- [x] the paper caption calls iter 3 "the largest single gain": 2.2687→1.5555
      = 0.713 nats, vs iter 4's 1.5555→1.1747 = 0.381. Correct as stated.

The arrangement is unchanged — Oliver chose restyle-only over re-laying-out, so
(b) is still wider than (c)/(d)/(e). What changed:

- **Colour now means one thing.** The fitted mean and its band take each
  *panel's* accent, so red = iteration 1 everywhere. They used to be a fixed
  red for every panel, which collided with (b)'s accent: panel (c) had an
  orange title over a red fit, and (a)'s red marker meant a third thing.
- **No legend on top of the data.** The five-entry box inside (b) sat over a
  dozen training points; there is now one shared key under the figure, with the
  mean/band swatches drawn neutral because their colour varies by panel.
- **(a)'s reference lines are labelled inline** and stop before their labels.
  The old boxed legend sat exactly on the iteration-6 spike — the one iteration
  that got *worse*, which is worth seeing. `ax.plot`, not `axhline`, or the
  line runs through the text as a strikethrough.
- **Bands are clipped to the panel with drawn edges**, and an edge is omitted
  where it is clipped (a clipped edge is just a line hugging the spine).
- **Effective predictive sd on every panel**, computed from the band that is
  actually drawn (`band_sd()`), so it cannot drift from the picture:
  **3.7 → 1.2 → 0.7**, TabPFN 1.2. Iteration 1's 3.7 is essentially the raw
  training sd (3.51) — the four outliers set it, which is why the Gaussian
  scores 2.24 and why the band is wider than the panel. Reported as a band
  statistic, not as Stan's `sigma`, because the panels do not share a
  likelihood (Gaussian, Student-t, and a non-parametric predictor).
- **The four outliers are countable now** — drawn dark, larger and outlined at
  the clamp edge instead of as grey specks, with a key entry.

### Two bugs fixed while in there

- `REPO` was `parent.parent`, i.e. `paper_v2/poster/`, so the frozen copy
  looked for `paper_v2/poster/datasets/...` and could not find `train.csv` at
  all. It is now `parents[4]`. `FIG_DIR` defaults to this folder so the
  posterior cache is found.
- `_read_csv` **chmods `protected/test.csv` to add the read bit, reads it, and
  restores** — it silently defeats `setup_permissions.sh`. Left as is, but note
  it: running this script touches a protected file. The 2026-08-12 rebuild was
  run with Oliver's explicit go-ahead and `setup_permissions.sh` was re-run
  immediately after ("64 locked, 12 execute-only, 6 readable — no protected
  file is readable").

### Rebuild (no CmdStan, no torch — everything comes from the cache)

```bash
.venv/bin/python paper_v2/poster/figures/fig1_provenance/plot_figure1_v2.py \
  "results_agent_laptop/benchmarks/regression_1d/20260511_205920_gemma4:31b" \
  --iters 1 3 5 --oracle_nlpd 0.9443 --tabpfn_nlpd 1.11 --tabpfn_preds \
  --out paper_v2/poster/figures/fig1_provenance
bash setup_permissions.sh      # always, right after
```
