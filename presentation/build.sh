#!/usr/bin/env bash
# =============================================================================
#  build.sh -- compile the presentation documents to PDF with Tectonic.
#
#  Usage:   ./build.sh                # slides, briefing and speech
#           ./build.sh slides         # only the given document(s)
#
#  Each <name>.tex is compiled to <name>.pdf in this folder. slides.pdf is
#  also copied to ../submission/ (the slides uploaded to E3).
#  Requires: tectonic (https://tectonic-typesetting.github.io); set TECTONIC to
#  override its path. On Overleaf, upload this folder and compile with pdfLaTeX.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

TECTONIC="${TECTONIC:-$(command -v tectonic || echo "$HOME/bin/tectonic")}"
docs=("$@")
[ "${#docs[@]}" -eq 0 ] && docs=(slides briefing speech)

status=0
for d in "${docs[@]}"; do
  d="${d%.tex}"
  if ! "$TECTONIC" --keep-logs --chatter minimal "$d.tex"; then
    echo "$d: BUILD FAILED (see $d.log)"; status=1; continue
  fi
  pages=$(grep -ao 'Output written on [^ ]* ([0-9]* page' "$d.log" | grep -o '([0-9]*' | tr -d '(' || true)
  over=$(grep -c 'Overfull' "$d.log" || true)
  echo "$d.pdf: ${pages:-?} pages, ${over} overfull boxes"
  if [ "$d" = "slides" ]; then
    cp slides.pdf ../submission/AAML2026_Team3_slides.pdf
    echo "  copied to ../submission/AAML2026_Team3_slides.pdf"
  fi
done
exit $status
