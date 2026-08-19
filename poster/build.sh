#!/usr/bin/env bash
# Build the A0 poster.
#
#   bash paper_v2/poster/build.sh
#
# Copies the current figures into build/, runs xelatex twice, and snapshots the
# result as the next build/poster_vNN.pdf. Intermediate versions are kept on
# purpose — they are the visual history of the poster.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIG="$HERE/figures"
BUILD="$HERE/build"

# figures poster.tex includes, by the name it includes them under
cp "$FIG/loop_overview.tex"          "$BUILD/"
cp "$FIG/leaderboard_regression.pdf" "$BUILD/"
cp "$FIG/leaderboard_spatial.pdf"    "$BUILD/"
cp "$FIG/ts1_sighted.pdf"            "$BUILD/"
cp "$FIG/logo_tidit.png"             "$BUILD/"
cp "$FIG/logo_stan.png"              "$BUILD/"
cp "$FIG/fig1_provenance/figure1_20260511_205920_gemma4:31b.pdf" "$BUILD/fig1.pdf"

cd "$BUILD"
for _ in 1 2; do
  xelatex -interaction=nonstopmode -halt-on-error poster.tex >/dev/null || {
    echo "xelatex FAILED — last errors:" >&2
    grep -n -A3 -m5 '^!' poster.log >&2 || true
    exit 1
  }
done

n=1
while [ -e "$(printf 'poster_v%02d.pdf' "$n")" ]; do n=$((n + 1)); done
out="$(printf 'poster_v%02d.pdf' "$n")"
cp poster.pdf "$out"
cp poster.pdf "$HERE/poster_A0.pdf"

echo "built $out"
python3 -c "
import re
log = open('poster.log', errors='ignore').read()
over = re.findall(r'Overfull \\\\[vh]box \(([0-9.]+)pt', log)
print('overfull boxes:', len(over), ('worst %.1fpt' % max(map(float, over))) if over else '')
"
if command -v pdfinfo >/dev/null 2>&1; then
  pdfinfo "$out" | grep -E 'Pages|Page size'
else
  python3 -c "
import re, sys
d = open('$out','rb').read()
m = re.search(rb'/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)', d)
w, h = (float(x) for x in m.groups())
print('Page size: %.0f x %.0f mm' % (w*25.4/72, h*25.4/72))
print('Pages:    ', d.count(b'/Type /Page') - d.count(b'/Type /Pages'))
"
fi
