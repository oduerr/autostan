# Poster figures — manifest

One row per figure. **Fill in the claim before making the figure**, not after:
a figure that cannot name the sentence it carries is a figure that will be cut.
Storyline reference: `../iterations/10-consolidated-storyline.md`.

## Conventions

- **Generated vs hand-made.** Anything produced by a script is listed under
  `source`. ⚠ `inversion.*` is overwritten by `make_inversion_figure.py` —
  do not hand-place a file with that name.
- **Naming.** `NN_shortname.ext`, NN = storyline section. Keeps sort order = reading order.
- **Format.** PDF (vector) for anything with text or lines; PNG only for
  rasters/heatmaps. At A0 a 200 dpi PNG scaled to 300 mm is ~2400 px — fine,
  but vector is sharper and smaller.
- **Style.** `plt.style.use('paper_v2/poster/figures/poster.mplstyle')`,
  figures ~10 in wide. Poster body text is 23 pt; figure text should not
  drop far below 14 pt.

## Manifest

| # | file | §  | claim it carries | source | status |
|---|------|----|------------------|--------|--------|
| 1 | `loop_overview.pdf` ⚠gen | 2 | the approach: any LLM plugs in → agent loop → MCP server → held-out data behind a wall | `make_loop_figure.py` | ✅ **built 2026-08-10** (option A) |
| 2 | `fig1_provenance/figure1_*.pdf` | 3 | **CENTRAL FIGURE.** One AutoStan run (`gemma4:31b`, `regression_1d`, n=68): baseline 2.24 → Student-t 1.56 → quartic+Student-t 1.17, oracle 0.944 | run identified + bundled; see `fig1_provenance/README.md` | ✅ **built 2026-08-10**, caches committed |
| 3 | — | 4 | overfitting: gap +0.23–0.32 at n_test=30, −0.002 at n_test=200 | `findings/overfitting_regression_1d.md` | **todo** |
| 4 | `discovery_spatial2_honest.png` | 5 | the discovery arc, honestly re-scored end to end | copied from slides | ✅ usable, could regen at poster scale |
| 5 | — | 5 | `spatial_2` measured ceiling: agent 2.4046 vs true-class 2.4228 vs oracle 2.1219 | `scratchpad/bayes_ceiling/` | **todo** |
| 6 | `inversion.pdf` ⚠gen | 6 | discovery ability does not transfer between datasets | `make_inversion_figure.py` | ✅ done |
| 6b | `leaderboard_regression.pdf` ⚠gen | 3,4 | regression_1d leaderboard + the no-overfitting check | `leaderboard_provenance/` · caption in `leaderboard_regression.md` | ✅ **built 2026-08-10** |
| 6c | `leaderboard_spatial.pdf` ⚠gen | 5 | spatial_2 leaderboard — bimodal, ceiling vs plateau | `leaderboard_provenance/` · caption in `leaderboard_spatial.md` | ✅ **built 2026-08-10** |
| 6d | `size_vs_performance.pdf` ⚠gen | 6 | capability does not track parameter count | `make_size_figure.py` | ✅ built — alternative view |
| 7 | — | 7 | failure taxonomy: loud (64/18/10%) vs silent (the expensive ones) | derived, script in `../iterations/` | **todo** |
| 8 | — | 7 | the hardcoded `log_lik` — code excerpt with the incriminating comment | 4 gemini runs, files intact | **todo (code, not plot)** |
| 9 | — | 8 | Σ exp(log_lik) = 1 catches it; declared mass 1.61 median | v2 audit | **todo** |
| 10 | `ts1_sighted.pdf` | 9 | blind vs sighted: +1.10 nats, and 0.00 for glm-4.7 | `../make_ts1_figure.py` | ✅ rebuilt as vector, iteration 17 |

## Notes

- Figure 4 was made at slide scale. It is legible at slide size; check it at
  poster size before committing to it. **Figure 10 had the same problem and was
  rebuilt** (`make_ts1_figure.py`, iteration 17): vector, aspect 2.35 -> 4.88,
  nothing below ~17 pt on the poster. Its numbers are now median-to-median,
  which is what the Panel 5 prose says; the slide raster was best-to-best and
  read +1.14 where the poster read +1.10.
- Figure 8 is a **code excerpt**, not a plot. Posters benefit from one or two
  of these — a real Stan snippet with the model's own comment is more
  convincing than any chart.
- Redundancy check before arranging: figures 4 and 5 both concern `spatial_2`.
  They carry different claims (discovery arc vs measured ceiling) but if space
  is tight, 5 is the one that turns a leaderboard into a scientific statement.
