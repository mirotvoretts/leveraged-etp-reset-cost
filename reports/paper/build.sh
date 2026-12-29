#!/bin/sh
# The SIAM macros may not be redistributed alone, so they are fetched here.
set -eu
cd "$(dirname "$0")"
source_url=https://epubs.siam.org/pb-assets/macros/standard
for name in siamart251216.cls siamplain.bst; do
    [ -f "$name" ] || curl -fsS -o "$name" "$source_url/$name"
done
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass1.log
bibtex main > bibtex.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass2.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass3.log
grep -E 'Warning|Overfull|Underfull' pass3.log || :
