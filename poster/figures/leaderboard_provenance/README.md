# Leaderboard figure — frozen data + provenance

Self-contained. `plot_leaderboard.py` reads **only `runs.tsv` in this folder** —
no corpus scan, no network. Regenerates in **~0.5 s**.

```
runs.tsv            176 runs, one row each          ← the frozen data
runs_meta.json      extraction timestamp, sources, sha256
extract_data.py     rebuilds runs.tsv from the run corpora  (slow, rarely needed)
plot_leaderboard.py builds ../leaderboard.{pdf,png}          (fast, iterate here)
```

## Regenerate

```bash
# fast path — restyle the figure (this is what you want 99% of the time)
.venv/bin/python paper_v2/poster/figures/leaderboard_provenance/plot_leaderboard.py

# slow path — only when the underlying runs change; needs both corpora present
.venv/bin/python paper_v2/poster/figures/leaderboard_provenance/extract_data.py
```

## Provenance

| | |
|---|---|
| extracted | 2026-08-10 (see `runs_meta.json`) |
| sources | `results_agent/benchmarks` (v2, MCP harness) · `results_agent_laptop/benchmarks` (v1 corpus) |
| datasets | `regression_1d`, `spatial_2` |
| runs | **176** (132 with a scored NLPD) |
| models | 50 raw model strings |

## Decisions baked into the data

**Defective runs are corrected, not hidden.** Three `spatial_2` runs declared a
`log_lik` that was not a normalised density (Σ exp(log_lik) ≠ 1) and scored
*below the oracle* — an alarm, not an achievement. `runs.tsv` carries both
`best_nlpd` (as reported) and `nlpd_used` (audit-corrected), plus a `defect`
column, and the figure marks them **audit-corrected**:

| reported | corrected |
|---|---|
| 1.9104 | 2.4080 |
| 2.1070 | 2.4155 |
| 2.1152 | 2.4082 |

**Medians, not best-of-N.** Best-of-N rewards whichever seed got lucky; seed
spread rivals between-model differences. The dot is the median, the bar the
min–max, and every individual run is a tick.

**Models with a single seed are excluded** — a median of one is not a median.
Each panel states how many of the total it shows (`top 14 of 34`, `top 11 of 17`).

**Provider variants are merged by short name.** `qwen/qwen3.5-27b` (OpenRouter)
and `qwen3.5-27b` (Academic Cloud) become one row, which is why some n are
larger than in the deck (e.g. `qwen3.5-27b` n=7). Defensible because the
apparent provider "quality gap" was traced to the scoring defect, not the
provider — but it *is* a merge, and worth stating if asked.

**Parameter counts**: dense = total, MoE = **active**, marked `*`. Cloud
estimates marked `~`. Taken from `analysis/plot_benchmark_results.py` so the
poster and the benchmark PDF agree. `qwen3-coder-next` is `?` — undisclosed.

**The `spatial_2` axis is clipped** at 3.02; `qwen3-coder-next` has a run at
6.47 (never left the Poisson baseline), drawn as an arrow labelled `max 6.47`
rather than allowed to compress the panel.

## What the two panels show

- **`regression_1d`**: a dense cluster at 1.15–1.18 spanning 122B to 1.6T (plus
  closed models of unpublished size), with
  the oracle at 0.944 still clear of everyone. Local `gemma4:31b` sits inside
  the cloud-model cluster. High failure rates (25–40%) are common even among
  the leaders.
- **`spatial_2`**: **bimodal**, and this is the point. A ceiling club at
  2.41–2.42 (`qwen3.5-122b`, `deepseek-v4-flash/pro`, `glm-4.7`) and a plateau
  at 2.75–2.82 barely better than the naive NegBin — with **no size ordering
  between the two groups**.
