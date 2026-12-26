#!/bin/sh
set -eu
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass1.log
bibtex main > bibtex.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass2.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass3.log
grep -E 'Warning|Overfull|Underfull' pass3.log || :
