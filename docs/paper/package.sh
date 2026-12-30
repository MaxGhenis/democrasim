#!/usr/bin/env bash
# Build the submission package: arXiv source tarball, PDF, abstract, metadata.
# Run after scripts/swing_experiments.py and scripts/paper_numbers.py.
set -euo pipefail
cd "$(dirname "$0")"

latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet democrasim.tex >/dev/null

OUT=submission
rm -rf "$OUT" && mkdir -p "$OUT"
tar czf "$OUT/arxiv-democrasim.tar.gz" democrasim.tex numbers.tex figures/swing_error.png
cp democrasim.pdf "$OUT/democrasim.pdf"
python3 ../../scripts/paper_abstract.py > "$OUT/abstract.txt"

cat > "$OUT/metadata.md" <<'META'
# Submission metadata

- Title: Private errors make elections easier to swing: a simulation on US
  households
- Author: Max Ghenis (max@maxghenis.com)
- arXiv primary category: econ.GN (General Economics)
- SSRN classifications: Political Economy; Public Economics
- Keywords: voting, misperception, probabilistic voting, tax reform,
  microsimulation
- Code and data: https://github.com/MaxGhenis/democrasim
- arXiv may ask a first-time econ.GN author for an endorsement; SSRN doesn't.
META
echo "wrote $OUT/"
