# Model sizes on the poster — checked three times (2026-08-12)

Oliver: *"Look at the model sizes in the figures — are they correct? Make an md
file with the sizes. Check 3 times."*

**Verdict: one error found and fixed.** `openai-gpt-oss-120b` printed **120B**;
OpenAI's model card says **117B**. Everything else checks out.

The number printed next to each model on Panels 3 and 4 is the **total**
parameter count — MoE included, not the active count — and the rule from
[iteration 16](../iterations/16-parameter-count-audit.md) still holds:

> **No published vendor total → no number.** Not a `?`, not an estimate, not
> the active count, not a figure borrowed from a sibling model.

Source of truth is `PARAM_B` in
[`leaderboard_provenance/plot_leaderboard.py`](leaderboard_provenance/plot_leaderboard.py).
This file is a readable mirror of it; the tables below were generated from that
dict, not typed by hand.

---

## The three checks

### 1 · Does the printed number match the name's own convention?

Qwen, Gemma and Mistral encode the size in the model name, usually as
`<total>B-A<active>B`. Every one of the **23 plotted models whose name carries a
size** agrees with `PARAM_B`. 0 mismatches.

This pass is necessary but *not* sufficient, and check 3 is why: it verifies the
table against the name, so it cannot catch a model whose **name disagrees with
its vendor**. That is exactly the bug that was there.

### 2 · Coverage, and does the size agree with the colour?

For all **40 models that reach the plots** (before the hand-withholding below):
every one has an access class, every size ≤128 B is coloured *runs locally*,
every size >128 B is *server scale*, and every model without a size is closed.
0 problems.

### 3 · Against the vendor, for every model whose name does not settle it

Fetched model cards and vendor pages. **One error:**

| model | printed | vendor says | consequence |
|---|---|---|---|
| `openai-gpt-oss-120b` | ~~120B~~ | **117B** (5.1B active) | label only — 117 B is still ≤128 B, so it stays *runs locally* and no colour moved |

The `120b` in the name is a round number. OpenAI's card reads *"(117B parameters
with 5.1B active parameters)"*. Panel 3's caption promises "each one a published
vendor figure", so the name is not an acceptable source. Fixed.

Confirmed correct against vendor sources, unchanged:

| model | total | active | source |
|---|---|---|---|
| `deepseek-v4-pro` | 1.6T | 49B | DeepSeek V4 model card |
| `deepseek-v4-flash` | 284B | 13B | DeepSeek V4-Flash model card |
| `deepseek-v3.2` | 671B | 37B | DeepSeek V3.2 card (685B on HF counts the 14B MTP module; 671B is the main model) |
| `mistral-large-2512` | 675B | 41B | Mistral Large 3 card |
| `glm-4.7` | 355B | 32B | Z.ai / Zhipu docs |
| `minimax-m2.5` | 230B | 10B | MiniMax card (229B exactly; 230B is the vendor's own rounding) |
| `mimo-v2-pro` | >1T | 42B | Xiaomi: *"total parameters surpass 1T"* |
| `qwen3.5-397b-a17b` | 397B | 17B | Qwen3.5 lineup |
| `qwen3-coder-next` | 80B | 3B | Qwen3-Coder-Next card — 80 B ≤128 B, so it is genuinely local |
| `llama-4-scout` | 109B | 17B | Meta Llama 4 blog |
| `mistral-medium-3.5-128b` | 128B | dense | Mistral card |
| `devstral-2-123b-instruct-2512` | 123B | dense | Mistral card |
| `apertus-70b-instruct-2509` | 70B | dense | Swiss AI (EPFL/ETH/CSCS) card |
| `gemma4:e2b` / `gemma4:e4b` | 5B / 8B | 2.3B / 4.5B *effective* | Gemma 4 technical report — the `E` is effective params (Per-Layer Embeddings); this column is totals, so the checkpoint size goes in |
| `gemma-4-26b-a4b-it` | 26B | 3.8B | Gemma 4 technical report |

---

## The sizes

### Open weights · runs on a workstation (≤128 B total)

| model | total params | on a leaderboard | evidence for the class |
|---|---|---|---|
| `apertus-70b-instruct-2509` | 70B | yes | selfhost |
| `devstral-2-123b-instruct-2512` | 123B | yes | selfhost |
| `gemma-4-26b-a4b-it` | 26B | yes | family |
| `gemma-4-31b-it` | 31B | yes | selfhost |
| `gemma4:26b` | 26B | yes | ollama |
| `gemma4:31b` | 31B | yes | ollama |
| `gemma4:e2b` | 5B | yes | ollama |
| `gemma4:e4b` | 8B | yes | ollama |
| `llama-3.3-70b-instruct` | 70B | — | family |
| `llama-4-scout` | 109B | — | family |
| `medgemma-27b-it` | 27B | — | family |
| `meta-llama-3.1-8b-instruct` | 8B | yes | selfhost |
| `mistral-medium-3.5-128b` | 128B | yes | selfhost |
| `openai-gpt-oss-120b` | 117B | yes | selfhost |
| `qwen3-30b-a3b-instruct-2507` | 30B | yes | selfhost |
| `qwen3-coder-next` | 80B | yes | selfhost |
| `qwen3-omni-30b-a3b-instruct` | 30B | — | selfhost |
| `qwen3.5-122b-a10b` | 122B | yes | selfhost |
| `qwen3.5-27b` | 27B | yes | family |
| `qwen3.5-35b-a3b` | 35B | yes | family |
| `qwen3.5-9b` | 9B | withheld | family |
| `qwen3.6-27b` | 27B | yes | selfhost |
| `qwen3.6-35b-a3b` | 35B | yes | selfhost |
| `qwen3:14b` | 14B | yes | ollama |
| `qwen3:30b` | 30B | yes | ollama |
| `qwen3:32b` | 32B | yes | ollama |
| `qwen3:4b` | 4B | yes | ollama |
| `qwen3:8b` | 8B | yes | ollama |

### Open weights · server scale (>128 B total)

| model | total params | on a leaderboard | evidence for the class |
|---|---|---|---|
| `deepseek-chat` | — | yes | judged |
| `deepseek-v3.2` | 671B | yes | judged |
| `deepseek-v4-flash` | 284B | yes | selfhost |
| `deepseek-v4-pro` | 1.6T | yes | judged |
| `glm-4.7` | 355B | yes | selfhost |
| `mimo-v2-pro` | >1T | yes | judged |
| `minimax-m2.5` | 230B | yes | judged |
| `mistral-large-2512` | 675B | yes | judged |
| `qwen3-235b-a22b` | 235B | yes | family |
| `qwen3.5-397b-a17b` | 397B | yes | selfhost |

### Closed weights · API only

| model | total params | on a leaderboard | evidence for the class |
|---|---|---|---|
| `claude-sonnet-4.6` | — | yes | judged |
| `gemini-3-flash-preview` | — | yes | judged |
| `gpt-4.1-mini` | — | yes | judged |
| `gpt-5.4-mini` | — | yes | judged |
| `grok-4.1-fast` | — | yes | judged |
| `o4-mini` | — | yes | judged |

---

## Withheld from the plots by hand

`qwen3.5-9b` — **removed on request, 2026-08-12.** It is the only entry in
`EXCLUDE` in `plot_leaderboard.py`. It had 4 `regression_1d` runs, 2 of which
scored (1.5329, 1.5637) and 2 of which failed, so it plotted as a mid-table row
with 50 % fail; it never appeared on `spatial_2`.

The row is not deleted from the data — `EXCLUDE` skips it at plot time and the
entry carries its reason, so it is one line to put back.

The figure briefly announced the withholding in its footnote (*"…4 single-seed
omitted, 1 withheld"*); that footnote was removed on request the same day to
make room for the oracle definition. **So nothing a poster reader sees records
that a row was held back** — only this file, `EXCLUDE`, and
`leaderboard_regression.md`. `draw_leaderboard` still counts withheld models
separately from single-seed ones, so the footnote can be restored in one line
if it is ever wanted back.

## Why six models have no number

`claude-sonnet-4.6`, `gemini-3-flash-preview`, `gpt-4.1-mini`, `gpt-5.4-mini`,
`o4-mini`, `grok-4.1-fast`. Anthropic, Google, OpenAI and xAI publish no
parameter count for any of these. The `~8B GPT-4.1-mini` figures in circulation
are third-party guesses with no vendor source.

The blank is the finding, not a gap: **every model without a size is a closed
one — you cannot size what you cannot download.**

`deepseek-chat` is blank for a different reason: it is an *alias*, not a model.
It routed to V3.2 (671B) for the April 2026 seeds and to V4-Flash (284B) for the
May one, so there is no single right number. Both are >128 B, so its *colour* is
well defined even though its size is not.

## One loose end, harmless today

`qwen3.5-72b` appears once in `runs.tsv` and has no `PARAM_B` and no `ACCESS`
entry. It is not plotted (1 seed, below the 2-seed threshold), and `access()`
raises rather than guessing, so the figures cannot silently mis-colour it. Worth
knowing: **there is no 72B in the published Qwen3.5 lineup** (0.8B / 2B / 4B /
9B / 27B / 35B-A3B / 122B-A10B / 397B-A17B), so that run is probably mislabelled
at the source. If it ever gains a second seed the plot will stop with a
`KeyError` naming the model — by design.

## Reproducing this

```bash
.venv/bin/python paper_v2/poster/figures/leaderboard_provenance/plot_leaderboard.py
bash paper_v2/poster/build.sh
```
