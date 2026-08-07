# Released multi-target analysis outputs

These files are curated outputs from the retrospective multi-target candidate-
prioritization analysis described in `docs/MULTITARGET_CASE_STUDY.md`.

Important summary files:

- `01_all_target_groups.csv`: all target groups before final eligibility filtering.
- `02_eligible_homogeneous_target_groups.csv`: 22 groups retained for the main analysis.
- `04_per_target_prioritization_metrics.csv`: target-level metrics.
- `05_candidate_level_prioritization.csv`: candidate-level ranks and Top-2 status.
- `06_pairwise_ranking_audit.csv`: pairwise ordering audit.
- `07_aggregate_performance_vs_random.csv`: observed metrics, confidence intervals, random baseline, and empirical P values.
- `08_target_bootstrap_iterations.csv`: target-level bootstrap draws.
- `09_random_baseline_iterations.csv`: random-ranking simulation draws.
- `10_aggregate_metrics.json`: compact aggregate summary.
- `11_multitarget_performance_vs_random.*`: aggregate comparison figure.
- `12_topk_recovery_distribution.*`: target-level recovery distribution.
- `13_representative_target_candidates.csv`: PDE10A representative case.
- `14_representative_rank_comparison.png`: representative rank comparison.

Local absolute file paths present in the original analysis workspace have been
converted to repository-relative paths in the released CSV tables.
