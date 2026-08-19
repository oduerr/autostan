# AutoStan — StanCon 2026 poster

`poster.pdf` is the A0 poster as printed (2026-08-13). Everything needed to
rebuild it is in this directory.

## Build

```bash
bash build.sh          # needs XeLaTeX (TeX Live) + Python 3
```

`build.sh` copies the figure assets into `build/`, runs `xelatex` twice, and
writes `poster_A0.pdf`. Only `build/poster.tex` is source; the rest of `build/`
is generated.

Two caveats:

- **Fonts.** `poster.tex` sets Helvetica Neue via `fontspec`. On systems without
  it, substitute in the `\setsansfont` line — the layout is tuned for a
  Helvetica-metric face.
- **Verified.** Rebuilding from this directory reproduces `poster.pdf`
  text-for-text (`pdftotext` diff: 0 lines), 1 page, A0, no overfull boxes.

## Figures

Every figure rebuilds from **frozen inputs** committed here — no MCMC, no
results corpus, no dataset access. The plot scripts read only the TSV/NPZ files
next to them and finish in about a second.

| directory | what it holds |
|---|---|
| `figures/fig1_provenance/` | the illustrated run: 8 `.stan` iterations, `run.json`, `iterations.json`, its training data, and cached fits (`.npz`) so the figure redraws without CmdStan or torch |
| `figures/leaderboard_provenance/` | `runs.tsv` and `unseen.tsv` — the per-run scores behind both leaderboard panels and the overfitting check |
| `figures/*.md` | one caption file per figure, written to be quoted verbatim |
| `make_*.py`, `figures/render_loop.sh` | the generators for the remaining panels |

## Stan files

`stan_examples/` holds agent-written models verbatim, including the
defective/correct pair behind the "how it fails" panel. See its README.

## Numbers

Figures and captions are the record. Where a number here disagrees with an
earlier draft elsewhere in this repository, this directory is correct.
