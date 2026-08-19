#!/usr/bin/env python3
"""Freeze the leaderboard data for the poster.

Walks the run corpora ONCE and writes a small self-contained TSV so the figure
can be regenerated in milliseconds without rescanning 500+ run directories or
needing either corpus present.

Run from the repo root (only when the underlying runs change):
    .venv/bin/python paper_v2/poster/figures/leaderboard_provenance/extract_data.py
"""
import json, glob, os, csv, hashlib, datetime

OUT = "paper_v2/poster/figures/leaderboard_provenance"
ROOTS = [
    ("v2_mcp", "results_agent/benchmarks"),           # mac-mini, MCP harness
    ("v1_cli", "results_agent_laptop/benchmarks"),    # laptop, v1 corpus
]
DATASETS = ["regression_1d", "spatial_2"]

# Runs whose declared log_lik was NOT a normalised density (Sum_y exp(log_lik) != 1).
# Caught by the mass audit; the corrected value is the honest re-score.
# Without this the leaderboard shows models BELOW the oracle, which is an alarm,
# not an achievement. Keyed by (dataset, reported best_nlpd) -> corrected.
CORRECTIONS = {
    ("spatial_2", 1.9104): 2.4080,
    ("spatial_2", 2.1070): 2.4155,
    ("spatial_2", 2.1152): 2.4082,
}


def main():
    rows, seen_dirs = [], set()
    for corpus, root in ROOTS:
        for ds in DATASETS:
            for f in sorted(glob.glob(f"{root}/{ds}/*/run.json")):
                d = os.path.dirname(f)
                key = (ds, os.path.basename(d))
                if key in seen_dirs:          # same run present in both corpora
                    continue
                seen_dirs.add(key)
                try:
                    j = json.load(open(f))
                except Exception:
                    continue
                its = []
                itf = os.path.join(d, "iterations.json")
                if os.path.exists(itf):
                    try:
                        its = json.load(open(itf))
                    except Exception:
                        its = []
                n_iter = len(its)
                n_invalid = sum(1 for i in its if i.get("nlpd") is None)
                raw = j.get("best_nlpd")
                corr = CORRECTIONS.get((ds, round(raw, 4))) if raw is not None else None
                rows.append({
                    "dataset":    ds,
                    "corpus":     corpus,
                    "run_dir":    os.path.basename(d),
                    "model":      j.get("model") or "?",
                    "best_nlpd":  raw,
                    "nlpd_used":  corr if corr is not None else raw,
                    "defect":     "unnormalised_density" if corr is not None else "",
                    "n_iter":     n_iter,
                    "n_invalid":  n_invalid,
                    "stop_reason": j.get("stop_reason") or "",
                })

    path = os.path.join(OUT, "runs.tsv")
    cols = ["dataset", "corpus", "run_dir", "model", "best_nlpd", "nlpd_used",
            "defect", "n_iter", "n_invalid", "stop_reason"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["dataset"], r["model"], r["run_dir"])):
            w.writerow(r)

    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    scored = sum(1 for r in rows if r["best_nlpd"] is not None)
    meta = {
        "extracted_utc": datetime.datetime.now(datetime.timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {c: r for c, r in ROOTS},
        "datasets": DATASETS,
        "n_runs": len(rows),
        "n_runs_scored": scored,
        "n_defective_corrected": sum(1 for r in rows if r["defect"]),
        "n_models": len({r["model"] for r in rows}),
        "runs_tsv_sha256_16": digest,
    }
    with open(os.path.join(OUT, "runs_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
