# Paper-to-repository map

| Manuscript evidence | Repository source |
|---|---|
| Frozen primary configuration | `configs/final_five_seed_manifest.json`, `notebooks/runnable/01_final_frozen_benchmark.ipynb` |
| Table II: full and non-Scanning performance | `paper_artifacts/tables/table2_future_performance.csv`; sources: `results/final_five_seed/future_global_all_attacks_summary.csv`, `future_global_without_scanning_summary.csv` |
| Fig. 2: attack-family recall | `paper_artifacts/figures/fig2_attack_family_recall.*`; source: `results/final_five_seed/future_family_recall_summary.csv` |
| RQ1: pseudo-label reliability | `results/final_five_seed/pseudolabel_contamination_summary.csv`, `candidate_update_summary.csv` |
| Table III: primary poisoning exposure | `paper_artifacts/tables/table3_poison_exposure.csv`; source: `results/final_five_seed/candidate_update_summary.csv` |
| Candidate activity | `results/final_five_seed/gate_activity_per_seed.csv` |
| Table IV: three-seed poisoning-budget sweep | `paper_artifacts/tables/table4_budget_sweep.csv`; source: `results/exposure_harm_sweep/exposure_harm_sweep_summary.csv` |
| Sweep injected-family result | `results/exposure_harm_sweep/injected_family_summary.csv`, `injected_family_by_update.csv` |
| Replay-policy retention evidence | `paper_artifacts/tables/replay_retention_audit.csv`; sources: `results/replay_ablation/family_forgetting_summary.csv`, `future_global_summary.csv`, `trusted_attack_replay_composition.csv` |
| Fig. 3: temporal benign FPR | `paper_artifacts/figures/fig3_temporal_fpr.*`; source: `results/final_five_seed/false_positive_temporal_blocks.csv` |
| FPR/contamination association | `results/final_five_seed/fp_contamination_association.csv` |
| Exact model-feature-vector overlap controls | `results/final_five_seed/validation_group_purge.csv`, `safety_group_purge.csv`, `future_group_purge.csv` |
| Reporting-only non-Scanning correction | `results/final_five_seed/reporting_correction.json` |
