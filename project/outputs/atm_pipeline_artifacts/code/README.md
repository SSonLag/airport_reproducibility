Latest entry point: scripts/layout_atm_main_figures.py (also supplied here). Use the airport Python environment. It consumes verified saved statistics, regenerates four main figures and updates Results order and figure/table inputs. It performs no training or TeX compilation. The earlier feedback3 generator is a prior-stage reference; running it alone restores the prior layout.

Final table-display step: run scripts/standardize_atm_table_precision.py after any earlier generation/layout step. It applies the column precision policy without changing unrounded statistics.

Final level-change plot display: scripts/focus_atm_level_change_axis.py. This regenerates only F01, retaining all stored statistics.
