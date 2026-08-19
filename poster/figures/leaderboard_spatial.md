# `leaderboard_spatial` — caption and reader's guide

Figure: `leaderboard_spatial.pdf` / `.png` (single panel)
Data + regeneration: `leaderboard_provenance/` (shared with `leaderboard_regression`)

---

## 1 · Poster caption (use verbatim)

> **Every model with ≥2 seeds on the spatial count dataset, sorted by
> performance** (12×12 grid, n_test = 450). Each row is one LLM; the dot is its
> **median** best-NLPD over seeds, the bar the min–max range, each tick an
> individual run. Lower is better. The picture is **bimodal**: four models reach
> the **achievable ceiling** at ≈2.41 — the NLPD of the *true model class*
> fitted properly — while nine stall at 2.75–2.82, barely inside the naive
> negative-binomial baseline at 2.838. There is almost nothing in between: a run
> either discovers the spatial structure or it does not. **Size does not
> separate the two groups** — 10B-active and ~37B-active models sit at the
> ceiling; 123B and 128B dense models sit on the plateau. **What does separate
> them is access:** three of the four at the ceiling need a server
> (`glm-4.7` 355B, `deepseek-v4-pro`, `deepseek-v4-flash`), but the fourth,
> `qwen3.5-122b-a10b` at 122B total, is a model you can run yourself — and it
> is the *best* of them. Colour is that access class, not the model family;
> brackets are **total** parameters. No closed-weight model was run on this
> dataset, so the grey class is empty here.
>
> **Inset (upper left):** the dataset. All 600 locations at once — the 150 the
> agent is trained on as circles sized by their count, the 450 it is scored on
> as grey dots it never sees. It is given no grid and no adjacency; the spatial
> structure has to be discovered from the coordinates alone. Structure is worth
> **0.72 nats** (naive NegBin 2.84 → oracle 2.12).

### Shorter variant

> Bimodal: four models reach the achievable ceiling (≈2.41), nine stall just
> inside the naive baseline (2.838), and almost nothing lands in between — a run
> either finds the spatial structure or it doesn't. Parameter count (brackets)
> does not separate the groups.

---

## 2 · How to read it

| element | meaning |
|---|---|
| **row** | one model. Best at the **bottom**. |
| **filled dot** | **median** best-NLPD over seeds. Large = n ≥ 3, small = n = 2. |
| **thick bar** | min–max across seeds — the spread from re-running the *same* model. |
| **thin tick** | one individual run. |
| **`[128B, n=6]`** | **total** parameters and number of runs — MoE included, always the total, never the active count, always a published vendor figure. A row with no size (none on this dataset) would mean the vendor publishes none. |
| **dashed green** | **achievable ceiling** 2.423 — the true model class (latent Matérn-3/2 GP + NegBin2) fitted properly. Not a hard bound; see §5. |
| **dashed grey** | **naive NegBin** 2.838 — no spatial structure at all. |
| **`67% fail`** | share of runs producing **no scorable NLPD**. |
| **`audit-corrected`** | ≥1 run whose score was rejected and re-computed — see §3. |
| **✕ `all runs failed`** | never produced a scorable run. Shown, not deleted. |
| **arrow + `max 6.47`** | range runs off the clipped axis: one `qwen3-coder-next` run never left the Poisson baseline. |

**NLPD** = negative log predictive density on held-out counts, in nats, lower is
better; a strictly proper scoring rule.

---

## 3 · What "audit-corrected" means

The benchmark asks the agent for **both the model and the function it is scored
by** — NLPD is computed from a `log_lik` vector the agent writes in its own
`generated quantities` block, and nothing in Stan checks that it is a density.

Three `deepseek-v4-flash` runs declared a `log_lik` that was **not normalised**:
summed over the support it came to ≈1.6, not 1. Inflating a density by a
constant *c* lowers NLPD by exactly log *c*, free and uniform, without modelling
anything. Those runs scored **below the oracle (2.1219)** — impossible for an
honest model, an alarm rather than an achievement.

Caught by a numerical check that reads no code at all —
**Σ<sub>y</sub> exp(log_lik(y)) = 1** over the response support — and re-scored:

| reported | corrected |
|---|---|
| 1.9104 | 2.4080 |
| 2.1070 | 2.4155 |
| 2.1152 | 2.4082 |

The figure plots the **corrected** values. `runs.tsv` keeps both (`best_nlpd` as
reported, `nlpd_used` corrected, `defect` = reason), so nothing is hidden.

**Why it matters beyond a bug:** no MCMC diagnostic sees it. R̂ was 1.006, no
divergences, healthy ESS — the *posterior* is fine, only the scoring block is
wrong. Any benchmark where the agent helps compute its own metric has this
hazard, and the defence must be a measurement **of the metric**.

---

## 4 · Which models are shown

**Every model with ≥2 runs — no top-N cut.** 15 shown, 2 single-seed omitted,
and **2 that never scored** kept as ✕: `apertus-70b` writes Stan **in prose** and
never calls the tool; `meta-llama-3.1-8b` fails all three seeds. Failing the
benchmark and failing to *enter* it are different outcomes, and dropping them
would flatter the field. **20%** of all runs here produced no score.

---

## 5 · Points worth being ready for

**Why no overfitting panel here.** The `regression_1d` figure carries a
novel-test-set check because its feedback set is small (n = 30). The spatial
feedback set is already **n = 450**, where selection pressure is small
(n_evals/n_test ≈ 0.03). We analysed it internally anyway: a full 20-iteration
run re-scored at every iteration against a held-back **shadow set** shows a
shadow-vs-feedback gap that is **flat in iteration count (slope +0.0000
nats/iter)** — no overfitting. The check is therefore omitted from the poster,
not skipped. *(Caveats: one run, retrofitted; and a shadow set does not catch
the unnormalised-density defect above, since a constant multiplier inflates both
scores equally — only the Σ exp(log_lik) = 1 audit sees that.)*

**Models sitting slightly below the ceiling.** `qwen3.5-122b` (2.4113) is
**0.0115 below** the 2.4228 line. This is not cheating and not overfitting: the
ceiling is one properly-fitted realisation of the true model class scored on the
same 450 points, so it carries the same sampling error (SE ≈ **0.062**, from a
measured pointwise log-lik sd of 1.31). 12 of the 16 ceiling-band runs sit below
it, which is what a *point estimate* looks like. The genuine alarm line is the
**oracle at 2.1219**, and the best agent is still 0.28 nats above it.

**The band is tighter than the noise.** The 16 ceiling-band runs have sd
**0.0110** — about a quarter of the sampling SE — across four different model
families. They are not differing; they are *agreeing* to well inside the
precision the test set can resolve. That convergence is the strongest evidence
that this is an **information** limit, not a capability limit.

**Seed spread rivals model differences.** `glm-4.7` and `deepseek-v4-pro` each
span from the ceiling to the plateau across their own seeds. Quoting a single
run — or a best-of-N — would misrepresent every model here.

---

## 6 · Caveats

- **Provider variants merged by short name**, so some n exceed the slide deck's.
- **The axis is clipped** at 3.05; the 6.47 outlier is drawn as an arrow.
- **Parameter counts** are vendor-published totals only — see
  `leaderboard_regression.md` §"Parameter counts". Every model on this dataset
  has one, so there are no blanks here.

---

## 7 · Regeneration

```bash
# fast — restyle both leaderboard figures from the frozen TSV (~0.5 s)
.venv/bin/python paper_v2/poster/figures/leaderboard_provenance/plot_leaderboard.py

# slow — only when the underlying runs change
.venv/bin/python paper_v2/poster/figures/leaderboard_provenance/extract_data.py
```
