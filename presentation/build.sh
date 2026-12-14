#!/usr/bin/env bash
# =============================================================================
#  build.sh -- compile the presentation documents to PDF.
#
#  Usage:   ./build.sh                # slides, briefing and speech
#           ./build.sh slides         # only the given document(s)
#
#  Each <name>.tex is compiled to <name>.pdf in this folder. slides.pdf is
#  also copied to ../submission/ (the slides uploaded to E3).
#
#  Engine: Tectonic (https://tectonic-typesetting.github.io) if it is found
#  (set TECTONIC to its path to force it); otherwise pdfLaTeX from TeX Live or
#  MiKTeX, run twice so that the slide numbers and the outline are right.
#  Both give the same documents (checked on 14 Dec 2026). On Overleaf, upload
#  this folder and compile each .tex with pdfLaTeX (the default compiler).
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

# Pick the engine: an explicit $TECTONIC, then tectonic on the PATH, then
# ~/bin/tectonic, then pdflatex. Stop with a message if none is installed.
TECTONIC="${TECTONIC:-$(command -v tectonic || true)}"
[ -z "$TECTONIC" ] && [ -x "$HOME/bin/tectonic" ] && TECTONIC="$HOME/bin/tectonic"
if [ -z "$TECTONIC" ] && ! command -v pdflatex >/dev/null; then
  echo "Neither tectonic nor pdflatex was found: install one of them, or use Overleaf."
  exit 1
fi

# compile NAME -> NAME.pdf, leaving NAME.log for the checks below.
compile() {
  if [ -n "$TECTONIC" ]; then
    "$TECTONIC" --keep-logs --chatter minimal "$1.tex"
  else
    # Two passes: the first writes the .aux/.nav files the second reads.
    pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" >/dev/null &&
    pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" >/dev/null
  fi
}

docs=("$@")
[ "${#docs[@]}" -eq 0 ] && docs=(slides briefing speech)

status=0
for d in "${docs[@]}"; do
  d="${d%.tex}"
  if ! compile "$d"; then
    echo "$d: BUILD FAILED (see $d.log)"; status=1; continue
  fi
  # Report the page count and any overfull box (text running into a margin).
  pages=$(grep -ao 'Output written on [^ ]* ([0-9]* page' "$d.log" | grep -o '([0-9]*' | tr -d '(' || true)
  over=$(grep -c 'Overfull' "$d.log" || true)
  echo "$d.pdf: ${pages:-?} pages, ${over} overfull boxes"
  if [ "$d" = "slides" ]; then
    cp slides.pdf ../submission/AAML2026_Team3_slides.pdf
    echo "  copied to ../submission/AAML2026_Team3_slides.pdf"
  fi
done
exit $status
