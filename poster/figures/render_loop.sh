#!/usr/bin/env bash
# Render the Panel 1 figure on its own, snapshot it, and report its aspect.
#
#   bash paper_v2/poster/figures/render_loop.sh
#
# The poster puts this figure at \linewidth in the left column (391 mm), so the
# only number that matters for layout is the ASPECT: height on the poster is
# 391/aspect mm. The baseline (loop_v01) was 2.06 — anything wider than that
# gives the left column height back.
#
# Every run leaves a numbered pdf in loop_iters/ next to the tex that produced
# it, so the visual history of the figure stays on disk.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

xelatex -interaction=nonstopmode -halt-on-error loop_standalone.tex >/dev/null || {
  echo "xelatex FAILED — last errors:" >&2
  grep -n -A4 -m5 '^!' loop_standalone.log >&2 || true
  exit 1
}

n=1
while [ -e "$(printf 'loop_iters/loop_v%02d.pdf' "$n")" ]; do n=$((n + 1)); done
tag="$(printf 'v%02d' "$n")"
cp loop_standalone.pdf "loop_iters/loop_$tag.pdf"
cp loop_overview.tex   "loop_iters/loop_$tag.tex"

# the figure as the poster ships it
cp loop_standalone.pdf loop_overview.pdf
pdftoppm -r 150 -png -singlefile loop_standalone.pdf loop_overview

python3 -c "
import re, subprocess
out = subprocess.run(['pdfinfo','loop_standalone.pdf'],capture_output=True,text=True).stdout
w, h = (float(x) for x in re.search(r'Page size:\s+([0-9.]+) x ([0-9.]+)', out).groups())
print('$tag: %.0f x %.0f pt   aspect %.2f   -> %.0f mm tall at \\\\linewidth (391 mm)'
      % (w, h, w/h, 391*h/w))
"
