# Airport movement forecast reconciliation

The current manuscript evaluates 153 weekly origins in 2023–2025 and 35 in January–September 2026. Its LaTeX source is in [the manuscript folder](supplementary_results_20261207/manuscript). See [REPRODUCE.md](REPRODUCE.md) for the current saved-forecast replay and historical procedures. The current replay checks 176 MinT-S WAPE values across 11 models, four compositions, two levels, and two periods.

| Manuscript table | Display values |
|---|---|
| Table 2 | [minimal.csv](paper_tables/minimal.csv) |
| Table 3 | [expansion.csv](paper_tables/expansion.csv) |
| Table 4 | [subsequent_period_changes.csv](paper_tables/subsequent_period_changes.csv) |
| Table E.1 | [a_subsequent_period.csv](paper_tables/a_subsequent_period.csv) |

[CURRENT_PAPER_ASSETS.csv](CURRENT_PAPER_ASSETS.csv) maps all active tables and figures to their manuscript source paths and lists the dedicated CSVs where available. The [evaluation supplement](supplementary_results_20261130) provides evaluation masks, result files, random mappings, model configuration sources, and seed recovery provenance. The [additional analyses](supplementary_results_20261207) include the LSTM diagnostic and exploratory planning results. Original ensembles supply the primary manuscript results. Recovered predictions supply seed diagnostics.

The matching snapshot is identified by the tag `submission-candidate-20261214`. Resolve its exact commit with `git rev-list -n 1 submission-candidate-20261214`.
