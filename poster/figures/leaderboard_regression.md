# `leaderboard_regression` — caption and reader's guide

Figure: `leaderboard_regression.pdf` / `.png` (two panels, **rows linked** —
one row per model in both, same order, best at the bottom)
Data + regeneration: `leaderboard_provenance/` (shared with `leaderboard_spatial`)

---

## 1 · Poster caption (use verbatim)

> **Left — every model with ≥2 seeds, sorted by performance.** Each row is one
> LLM; the dot is its **median** best-NLPD over seeds, the bar the min–max
> range, each tick an individual run. Lower is better. 29 models span
> **1.10 nats**, from `o4-mini` (1.149) to `qwen3:8b` (2.248), and *none*
> reaches the oracle at **0.944**. Brackets are **total** parameters — for an
> MoE model the total, not the active count, is what decides whether it fits in
> your memory. Every one is a published vendor figure; **a model with no
> bracketed size has no published total**, which is true of every closed model
> here. Size does not order the field. **Colour is the access class:**
> open weights that run on a workstation (≤128B), open weights at server scale
> (>128B), and closed weights behind an API.
>
> **Right — the same models on a novel test set: no overfitting.** Rows are
> aligned with the left panel. The loop optimises
> against a small feedback set (n = 30, oracle 0.944), so its NLPD is a
> *selection* statistic. Re-scoring each model's **single best** Stan file — the
> lowest feedback NLPD over all seeds *and* all iterations, i.e. the most
> selection-biased artifact it ever produced, which is why the blue ● here is
> the model's *minimum* and not the *median* ● on the left — on a **novel
> test set** from the same design (n = 1200, oracle 1.184) shifts raw NLPD by
> almost exactly the **oracle gap between the two sets (red, +0.24 nats)** —
> the shift a perfectly-generalising model would show, because the original
> 30-point draw happens to be an easy one. The **residual (grey, median
> −0.04 nats)** is what overfitting would have to explain; it is ≈ zero.

### Shorter variant

> Left: 29 models span 1.10 nats; none reaches the oracle (0.944); size does not
> order them. Right: re-scoring the best Stan files on a novel n=1200 set shows
> **no overfitting** to the n=30 feedback set — the raw shift is just the oracle
> gap between the two sets (red); the residual (grey) is ≈ zero (median −0.04).

---

## 2 · How to read it

| element | meaning |
|---|---|
| **row** | one model. Best at the **bottom**. |
| **filled dot** | **median** best-NLPD over seeds. Large = n ≥ 3, small = n = 2. |
| **thick bar** | min–max across seeds — the spread from re-running the *same* model. |
| **thin tick** | one individual run. |
| **`[31B, n=5]`** | **total** parameters and number of runs — MoE included, always the total, never the active count. |
| **`[n=5]`**, no size | the vendor publishes no parameter count. All six closed models are in this state. |
| **dashed blue** | the **oracle of the feedback set** — best achievable on those points, knowing the true `f(x)` and `σ(x)`. Blue matches the feedback markers; the novel-set oracle is dashed red, matching the novel-set markers. |
| **`25% fail`** | share of runs producing **no scorable NLPD** (invalid Stan, timeout, tool never called). |
| **blue ● / red ◆** (right) | feedback NLPD of the **best run over all seeds** (n=30) / NLPD of that same Stan file on the novel n=1200 set. Note this is a *minimum*, whereas the left panel's ● is a *median* — deliberate, because the minimum is the artifact most exposed to selection. Source: `analysis/run_unseen_eval_all.py:71` (`best_stan_per_model`). |
| **black ↔** (right) | oracle gap between the two sets (+0.24) — from the model's feedback score to where a perfectly-generalising model would land. The same arrow, and the same quantity, as the black ↔ in the header. Also shown as the shaded band between the two oracle lines. |
| **grey segment** (right) | residual after the oracle gap — what overfitting must explain. Median **−0.043** (printed by the build script; no longer drawn on the figure). |
| **hollow ◆** (right) | refit R̂ > 1.05 — do not trust that novel-set score. |

**NLPD** = negative log predictive density on held-out data, in nats, lower is
better. A *strictly proper* scoring rule: minimised in expectation only by the
true predictive distribution, so you cannot improve it by being merely
confident. 1 nat = the held-out data is **e ≈ 2.7× more likely per observation**.

**Feedback vs novel.** *Feedback* is the number the server returned after every
iteration — the agent saw it and kept its best, so it is a selection statistic.
*Novel* is the same winning Stan file refit and scored on data nobody optimised
against.

---

## 3 · Which models are shown

**Every model with ≥2 runs — winners and losers, no top-N cut.** The standing
exclusion is single-run models (a median of one is not a median): **29 shown,
4 omitted, 0 that never scored.** Across those runs, **23%** produced no score
at all.

One further row is **withheld by hand**: `qwen3.5-9b`, removed on request on
2026-08-12. It sat mid-table (medians 1.5329 / 1.5637 over 4 runs, 2 of which
failed) and was the row marked *refit failed* on the right — its winning Stan
file no longer compiles. Removing it changes none of the headline numbers: the
span is still 1.10 nats, from `o4-mini` (1.149) to `qwen3:8b` (2.248).

**The figure no longer says so.** The footnote that announced it (*"all 29
models with ≥2 seeds — 4 single-seed omitted, 1 withheld"*) was removed on
request on the same day, along with the *median residual* line, to buy space
for the oracle definition. So the withholding is now recorded only here, in
`EXCLUDE` in `plot_leaderboard.py`, and in
[`../model_sizes.md`](../model_sizes.md) — **not** in anything a poster reader
sees. Worth knowing if the figure is reused somewhere these notes do not
travel with it.

The right panel shares all **29 rows** with the left.

---

## 4 · What it says

**A wide field, and nobody reaches the oracle.** The leaders cluster tightly at
1.15–1.18 and span nearly four orders of magnitude in size: `o4-mini` (closed,
size unpublished), `qwen3.5-122b-a10b` (122B), `qwen3-235b-a22b` (235B),
`deepseek-v3.2` (671B), `deepseek-v4-pro` (1.6T). A *local* 31B model
(`gemma4:31b`) sits inside the cloud-model pack. High failure rates (25–40%)
are common even among the leaders.

**The leaderboard survives contact with fresh data.** For the top ~16 models
the blue dot and red diamond are essentially coincident once the oracle gap is
accounted for — the leaderboard number *is* a fair generalisation estimate for
the models anyone cares about.

**Why the original 30-point set is easy.** Its realized oracle is 0.9443 against
a population oracle of **1.1515** for the same design — a ≈1.3-SE favourable
draw. That, not overfitting, is what the +0.24 shift measures.

---

## 5 · Caveats to state if asked

- **The novel set is a reconstruction**, generated from the same DGP with a
  documented seed (20260810), n = 1200, matching the original 25:5 covariate
  design (25 pts ~U(0,3) : 5 pts ~U(3,5)) — not a stored CSV.
  `analysis/run_unseen_eval_all.py` reproduces it exactly.
- **All test sets are outlier-free** (novel set measured: max |z| = 2.98 over
  1200 points). The dataset's 4 outliers live in the *training* data only — the
  benchmark tests robust estimation, not robust scoring.
- **Two refits did not converge** (`minimax-m2.5` R̂ 1.73, `deepseek-chat`) and
  are drawn hollow. `minimax-m2.5` is a top-3 model, so this is not a trivial
  exclusion.
- **The residual is not uniform.** It is ≈0 for the leaders but ≈ −0.22 for the
  weakest (`qwen3:4b`, `qwen3:8b`, `gemma4:e4b`). Selection bias cannot be
  negative or largest for the least-iterated models, so it is not overfitting;
  our working hypothesis is an interaction between the unusually easy 30-point
  draw and models with over-wide error bars — **not proven**.
- **Provider variants are merged by short name** (`qwen/qwen3.5-27b` +
  `qwen3.5-27b` → one row, n=7).
- **This supersedes** `findings/overfitting_regression_1d.md`, which reported
  +0.226 / +0.322 nats of selection bias by differencing raw NLPD across test
  sets with **different oracles** (0.944 vs 1.157) and different covariate
  designs. Corrected, the effect disappears.

---

## 6 · Regeneration

```bash
# fast — restyle both leaderboard figures from the frozen TSVs (~0.5 s)
.venv/bin/python paper_v2/poster/figures/leaderboard_provenance/plot_leaderboard.py

# slow — only when runs change
.venv/bin/python paper_v2/poster/figures/leaderboard_provenance/extract_data.py   # runs.tsv
.venv/bin/python analysis/run_unseen_eval_all.py                                  # unseen.tsv, needs CmdStan, ~7 min
```


## Access classes — how each model was assigned

Colour answers the question a reader actually has: *can I run this myself?*
Three classes, in `plot_leaderboard.py:ACCESS`, each with its evidence recorded:

| evidence | meaning | strength |
|---|---|---|
| `ollama` | actually served from `http://localhost:11434` in this corpus | **proof** it runs locally |
| `selfhost` | actually served from `chat-ai.academiccloud.de` | **proof** the weights are open — you cannot self-host weights you do not have |
| `family` | open-weight family, total size read off the model name | strong |
| `judged` | my call — **check these** | weakest |

The `selfhost` evidence settles three models that would otherwise have been
guesses: `mistral-medium-3.5-128b`, `qwen3-coder-next` and `deepseek-v4-flash`
were all served from the university's own GPUs, so they are open-weight.

### The `judged` entries, i.e. what to correct if I got it wrong

Only the size class is judged now — every size in `PARAM_B` is a published
vendor figure (see the next section).

- `mistral-large-2512`, `mimo-v2-pro`, `minimax-m2.5`, `deepseek-v3.2`,
  `deepseek-v4-pro` → **server**. Open weights, and every one is well over
  128B on the vendor's own number, so the class follows from the size.
- `deepseek-chat` → **server**. An alias, not a model (below), but both of its
  possible targets are >128B, so the class holds either way.
- The six closed entries (Claude, Gemini, GPT ×3, Grok) are not judgement
  calls; nobody publishes weights for them at any size.

## Parameter counts — every number is sourced, blanks are real

**The rule: a model with no published total prints no number.** Not a `?`, not
an estimate, not the active count, not a figure borrowed from a sibling model.
A blank means *the vendor does not say*, which for the closed models is itself
part of the result — you cannot size what you cannot download.

Checked against vendor model cards, technical reports and vendor pages in
August 2026, after Oliver flagged the table as not believable. He was right:

| model | was | is | why it was wrong |
|---|---|---|---|
| `mimo-v2-pro` | ~7B | **>1T** (42B active) | pure invention; Xiaomi states "total parameters surpass 1T" |
| `mistral-large-2512` | ~123B | **675B** (41B active) | Mistral Large 3 is a 675B MoE, not a 123B dense model |
| `minimax-m2.5` | ~456B | **230B** (10B active) | 456B is MiniMax-Text-01, a different model |
| `deepseek-v4-flash` | ? | **284B** (13B active) | published on the model card all along |
| `deepseek-v4-pro` | ? | **1.6T** (49B active) | ditto |
| `qwen3-coder-next` | ? | **80B** (3B active) | ditto |
| `gemma4:e2b` / `e4b` | 2B / 4B | **5B / 8B** | the `E` is *effective* params (Per-Layer Embeddings); the checkpoint is bigger |
| `gpt-4.1-mini` etc. | ~8B, ~200B, ~300B | **(blank)** | no vendor publishes these; the numbers were guesses |

**Two of these were in the wrong colour class**, which is the part that
mattered: `mistral-large-2512` (675B) and `mimo-v2-pro` (>1T) were being shown
as *runs locally*, and `qwen3-coder-next` (80B) as *server scale* when it fits
on a workstation. All three are fixed.

Verified as already correct and left alone: `glm-4.7` 355B, `deepseek-v3.2`
671B (685B on HF including the 14B MTP module; 671B is the main model),
`llama-4-scout` 109B, `mistral-medium-3.5-128b` 128B dense, `devstral-2-123b`
123B dense, the whole Qwen3.5 / Qwen3.6 / Gemma-4 naming convention
(`<total>B-A<active>B`).

**Corrected 2026-08-12:** `openai-gpt-oss-120b` was listed here as 120B and is
**117B** — OpenAI's card says *"(117B parameters with 5.1B active
parameters)"*; the `120b` in the name is a round number, not a vendor total.
Label only: 117B is still ≤128B, so the colour did not move. See
[`model_sizes.md`](model_sizes.md) for the full three-way check.

`deepseek-chat` is an **alias**, not a model: it routed to V3.2 (671B) for the
2026-04-23 seeds and to V4-Flash (284B) for the 2026-05-13 one. There is no
single correct number, so it gets none.

An earlier pass had printed the active count with an `a` prefix (`a~21B`) where
no total was published. That is still a mixed unit sitting next to `355B`, and
a one-letter marker is not readable at 1.5 m — hence the blank instead.
