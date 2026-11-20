#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${AIRPORT_PYTHON:-/home/stevenpark00/miniconda3/envs/airport/bin/python}"
"$PYTHON" scripts/build_all_economic_sensitivities.py
"$PYTHON" scripts/verify_all_model_economics.py
"$PYTHON" scripts/build_full_metric_report.py
"$PYTHON" scripts/verify_full_metrics.py
"$PYTHON" scripts/build_three_path_comparison.py
"$PYTHON" scripts/restore_complete_results.py
"$PYTHON" scripts/build_family_results.py
"$PYTHON" scripts/update_front_family_results.py
"$PYTHON" scripts/rewrite_compact_model_methods.py
"$PYTHON" scripts/finalize_all_models_paper.py
"$PYTHON" scripts/refocus_economic_information.py
"$PYTHON" scripts/revise_economic_manuscript.py
"$PYTHON" scripts/revise_results_presentation.py
"$PYTHON" scripts/revise_metric_literature.py
"$PYTHON" scripts/align_economic_manuscript.py
"$PYTHON" scripts/strengthen_reconciliation_introduction.py
"$PYTHON" scripts/structure_related_research.py
"$PYTHON" scripts/complete_economic_method_chapter.py
"$PYTHON" scripts/rewrite_experimental_design.py
"$PYTHON" scripts/update_compact_path_figure.py
"$PYTHON" scripts/rebuild_results_chapter.py
"$PYTHON" scripts/finalize_daily_scope_and_notation.py
"$PYTHON" scripts/harmonize_result_display.py
"$PYTHON" scripts/finalize_plain_labels.py
"$PYTHON" scripts/clarify_before_after_notation.py
"$PYTHON" scripts/build_economic_latex.py
for main in elsarticle-template-harv manuscript_en supplementary_results; do
  "${TECTONIC_BIN:-tectonic}" --keep-logs --keep-intermediates "docs/paper_economic_latex_2026-11-02/$main.tex"
done
"$PYTHON" scripts/verify_economic_latex.py
"$PYTHON" scripts/verify_complete_results_layout.py
"$PYTHON" scripts/verify_family_results.py

"$PYTHON" scripts/verify_results_chapter.py

"$PYTHON" scripts/verify_daily_scope_and_notation.py
