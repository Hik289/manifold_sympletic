#!/usr/bin/env bash
# Figures (figures/*.pdf, *.png) and LaTeX table bodies (results/tables/*.tex) of the paper from the run records in
# results/ (or from runs/<family>/ after a reproduction), and Markdown versions of the main tables on stdout.
set -euo pipefail
cd "$(dirname "$0")/../analysis"
mkdir -p ../figures
python main_figure.py              # Figure 1: one step of WISP as matrix tiles (no data; uses LaTeX)
python fig_theory.py               # Figure 2: numerical checks of the theory (results/theory_checks.json)
python fig_teacher.py              # Figure 3: mass-spring chains, squeezed coordinates, noisy rollouts
python fig_nonlinear.py            # Figure 4: SympNets on nonlinear lattices in squeezed coordinates
python fig_appendix.py             # appendix: training curves of every chain setting
python fig_noisy.py                # appendix: energy error of rollouts with noisy data
python fig_curves.py               # training curves on noisy data at r = 1e2 and 1e4, tau = 0.1 (not in the paper)
python make_tables.py > /dev/null  # results/tables/teacher0_rows.tex (main table of the chains)
python make_appendix_tables.py     # results/tables/app_*_rows.tex, ablation_*rows.tex
python make_nonlinear_tables.py > /dev/null  # results/tables/app_latsq_*rows.tex, app_classic_rows.tex
python make_macros.py > /dev/null  # results/tables/results_macros.tex (numbers quoted in the text)
python numerical_checks.py         # results/tables/checks_rows.tex and a Markdown table
python summarize.py                # Markdown tables of the chains, coordinates and SympNet experiments
