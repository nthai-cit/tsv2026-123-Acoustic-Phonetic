# Experiment-to-Table Mapping Manifest — MTAP-D-26-05283

Every quantitative table in the restructured manuscript (Main Tables 1–16, Main Figures 1–8) and in `SUPPLEMENTARY_TABLES_AND_FIGURES.md` (Appendices S-A through S-F: Supplementary Tables S1–S23 and Supplementary Figures S1–S4) is mapped below to its script in `code/` and archived CSV/JSON outputs inside `ESM_1.zip`.

## Main Manuscript Tables (Tables 1–16)

| New Table | Previous FINAL(4) Table | Content Summary | Reproduction Script (`code/`) | Archived Output File(s) (`supplementary_tables/` or `evidence/`) |
| --- | --- | --- | --- | --- |
| Table 1 | Table 1 | Conceptual comparison with prior CAPT/MDD studies | Conceptual synthesis | — |
| Table 2 | Table 3 (Panel A + protocols) | L2-ARCTIC v5.0 corpus & cross-L1 protocols (Viet-4 split rows in Table S13) | `run_revision_diagnostics.py`, `run_p0_final_checks.py` | `lolo24_split_manifest.json`, `speaker_overlap_verification.csv`, `malformed_textgrid_labels_audit.csv` |
| Table 3 | Table 4 | Incremental and factorial feature configurations (`C0`–`C3`, `C1+SA`) | `run_revision_experiments.py` | `provenance_manifest.json` |
| Table 4 | Table 5 (condensed) | Core model settings, alignment regimes, and Stage 1 gates (full details in Table S14) | `run_full_final_verification.py`, `run_p0_final_checks.py` | `provenance_manifest.json`, `logistic_regression_configurations.csv`, `speaker_overlap_verification.csv` |
| Table 5 | Table 10 | Primary LOLO-24 (24 speakers, 6 L1s) Stage 1 & Stage 2 results with 95% CIs | `audit_lolo24_aggregate_counts.py`, `run_revision_experiments.py` | `lolo24_all_configs_stage1_by_speaker.csv`, `lolo24_all_configs_stage2_mlp_by_speaker.csv`, `lolo24_stage2_logreg_by_speaker.csv`, `lolo24_stage1_recomputed.csv`, `lolo24_stage2_recomputed.csv` |
| Table 6 | Table 13 | Confidence-CTC, canonical-only, and target-identity-free acoustic controls | `run_p0_p1_experiments.py`, `run_p1_final_polishes.py` | `confidence_ctc_baselines_summary.csv`, `lolo24_special_baselines_s1_by_speaker.csv`, `lolo24_special_baselines_s2_by_speaker.csv` |
| Table 7 | Table 11 | Selected LOLO-24 paired contrasts from Families 1–2 with Holm adjustment (full families in Table S15) | `run_p0_p1_experiments.py` | `statistical_hypothesis_families.csv` |
| Table 8 | Table 12 | Frozen encoder computational profile (RTX 4050, FP32, batch size 1, CUDA-synced) | `run_p0_final_checks.py` | `encoder_computational_profile.csv`, `provenance_manifest.json` |
| Table 9 | Table 14 | Two-stage (`2S`) vs. 41-class single-stage (`SS`) architecture comparison on LOLO-24 | `run_unweighted_stage2_check.py`, `run_full_final_verification.py` | `symmetric_grid_operating_points_summary.csv`, `symmetric_grid_operating_points_by_speaker.csv` |
| Table 10 | Table 15 | Inverse-frequency class-weighted (`Bal`) vs. unweighted (`Unw`) Stage 2 conditional diagnosis and deletion/rare-class trade-offs | `run_p0_p2_final_audit.py`, `run_full_final_verification.py` | `stage2_bal_vs_unw_confusion_and_rare.csv`, `e2e_deletion_metrics.csv`, `e2e_deletion_paired_uncertainty.csv` |
| Table 11 | Tables 8 & 9 (merged) | Matched-denominator Vietnamese Stage 2 cohorts and pre-routing E2E diagnostic P/R/F1 (full tables in Table S18) | `run_experiments.py audit` | `evidence/stage2/matched_results/matched_cohorts.csv`, `evidence/stage2/matched_results/operational_diagnosis.csv`, `evidence/stage2/matched_results/target_prior_baseline.csv`, `evidence/stage2/matched_results/operation_and_mapping_sensitivity.csv`, `evidence/revision_experiments/p0_e2e_diagnostic_prf.csv` |
| Table 12 | Table 16 | Vietnamese targeted phonological slices and interval duration/anchor stratification | `run_revision_diagnostics.py`, `run_final_routing_and_profiling.py` | `evidence/revision_experiments/vietnamese_linguistic_breakdown.csv`, `evidence/revision_experiments/vietnamese_interval_stratified_performance.csv` |
| Table 13 | Table 17 (Panels A & C) | Decision-threshold optimization (Protocols A/B, per-phone MCC) and Platt probability calibration (Panel B in Table S19) | `run_revision_upgrades.py`, `run_p0_p1_experiments.py` | `per_l1_and_speaker_ece_calibration.csv`, `lolo24_stage1_calibration_by_speaker.csv`, `protocol_b_nested_oof_thresholds.csv`, `protocol_b_strict_zeroshot_by_speaker.csv` |
| Table 14 | Table 19 | Exploratory 7-speaker automatic-MFA train-and-test LOSO audit (924 exact-sequence utterances) | `run_raw_mfa_train_test_audit.py`, `run_final_routing_and_profiling.py` | `raw_mfa_7spk_loso_summary.csv`, `raw_mfa_7spk_duration_audit.csv`, `raw_mfa_7spk_selection_bias_audit.csv`, `raw_mfa_7spk_paired_stats.csv` |
| Table 15 | Table 20 | Multi-policy guarded routing audit (`P0`–`P4b`) across all 122,311 LOLO-24 records | `audit_lolo24_aggregate_counts.py`, `run_final_routing_and_profiling.py` | `routing_policy_audit_lolo24.csv`, `lolo24_routing_recomputed.csv`, `stage2_same_symbol_predictions_audit.csv`, `all_selected_thresholds_complete.csv` |
| Table 16 | Table 23 | Selected genuine archived `F-STR` output failure excerpts (unrated verbatim cases) | `evaluate_option_b_automated_audit.py` | `failure_case_examples.json`, `option_b_v2_120_outputs.jsonl`, `fdet_120_deterministic_outputs.jsonl` |

## Supplementary Appendices, Tables & Figures (`SUPPLEMENTARY_TABLES_AND_FIGURES.md`)

| Appendix | Supplementary Item | Content Summary (and Relocated Source if Applicable) | Machine-Readable Source File(s) |
| --- | --- | --- | --- |
| Figures | Figures S1–S4 | Input preprocessing, feature dimensions, Vietnamese boxplots, selected paired contrasts | `supplementary_figures/SFig1_input_preprocessing.jpg`, `figures_redesigned/SFig2–SFig4` |
| S-A | Table S9 | Complete 42-symbol phone inventory, normalization rules, malformed strings & 30 SA channels | `provenance_manifest.json`, `schema_invariance_and_oov_audit.csv`, `malformed_textgrid_labels_audit.csv` |
| S-A | Table S12 | Two-stage cascade and guarded routing interface (relocated from previous Main Table 2) | Framework specification / `routing_policy_audit_lolo24.csv` |
| S-A | Table S13 | Complementary Vietnamese 4-fold speaker split assignments (relocated from previous Main Table 3B) | `lolo24_split_manifest.json`, `speaker_overlap_verification.csv` |
| S-A | Table S14 & S14B | Full hyperparameters, numerical guards, per-phone MCC & validation grids, checkpoints, runtime MFA DP costs, and mathematical metric definitions & zero-denominator rules | `supplementary_tables/provenance_manifest.json`, `supplementary_tables/logistic_regression_configurations.csv`, `supplementary_tables/all_selected_thresholds_complete.csv` |
| S-B | Table S1 | Archived Vietnamese 4-fold per-speaker F1 and validation thresholds | `evidence/stage1/fold_metrics.csv`, `data/models/*/threshold_sweep.validation.csv` |
| S-B | Table S2 | Nested CPU-refitted Vietnamese Stage 2 ablation on $G_{\mathrm{Viet,arch}}$ | `evidence/stage2/matched_results/stage2_ablation_shared_c3_gate.csv` |
| S-B | Table S4 | Vietnamese top-10 target phones (complete 38-phone LOLO-24 in CSV) | `evidence/stage1/per_target_phone.csv`, `stage1_per_phone_metrics_lolo24.csv` |
| S-B | Table S5 | Ten frequent Vietnamese substitution pairs & illustrative articulatory cues | `evidence/stage1/reference_error_pairs.csv` |
| S-B | Table S16 | Archived Vietnamese 4-fold Stage 1 speaker-mean & pooled confusion counts (relocated from previous Main Table 6) | `evidence/stage1/fold_metrics.csv`, `evidence/stage1/pooled_metrics.csv` |
| S-B | Table S17 | Unified Vietnamese 4-fold extended ablation & SA binarization $\tau\in\{0.3,0.5,0.7\}$ (relocated from previous Main Table 7) | `supplementary_tables/viet4_extended_stage1_by_speaker.csv`, `evidence/revision_experiments/viet_stage1_extended_summary.csv`, `evidence/revision_experiments/viet_stage2_extended_summary.csv` |
| S-B | Table S18 | Full verbatim Vietnamese E2E diagnostic coverage & matched cohorts (previous Main Tables 8 & 9) | `evidence/stage2/matched_results/matched_cohorts.csv`, `evidence/stage2/matched_results/operational_diagnosis.csv`, `evidence/stage2/matched_results/target_prior_baseline.csv`, `evidence/revision_experiments/p0_e2e_diagnostic_prf.csv` |
| S-C | Table S3 | Per-L1 LOLO-24 Stage 1 & Stage 2 breakdown (visualized in Main Figure 3) | `lolo24_all_configs_stage1_by_speaker.csv`, `lolo24_stage2_logreg_by_speaker.csv` |
| S-C | Table S8 | Complete 24-speaker LOLO-24 per-fold breakdown | `lolo24_all_configs_stage1_by_speaker.csv`, `lolo24_stage2_logreg_by_speaker.csv` |
| S-C | Table S10 | Top-12 Stage 2 per-class Precision/Recall/F1 (all 40 classes & 40×40 matrices in CSVs) | `stage2_per_class_40classes_all_models.csv`, `confusion_matrix_40x40_*.csv` |
| S-C | Table S15 | Complete LOLO-24 Family 1 (6 contrasts) & Family 2 (9 contrasts) with Holm adjustment | `statistical_hypothesis_families.csv` |
| S-D | Table S6 | Exploratory 7-speaker automatic-MFA LOSO per-speaker splits & `C3` results | `raw_mfa_7spk_loso_by_speaker.csv` |
| S-D | Table S19 | Six low-specificity Vietnamese phones before vs. after per-phone MCC optimization (relocated from previous Main Table 17B; Fig. 6a) | `evidence/revision_experiments/viet_archived_c3_calibration_by_phone.csv` |
| S-D | Table S20 | Interval-boundary perturbation on unaltered recordings ($\pm 10/20/40$ ms) & 528-utt raw MFA vs. human (relocated from previous Main Table 18; Fig. 6b) | `supplementary_tables/boundary_perturbation_overall.csv`, `supplementary_tables/boundary_perturbation_by_op.csv` |
| S-E | Table S7 | Five purposively selected offline Vietnamese traces with author-written illustrative renderings (incorporates previous Main Table 21) | `evidence/revision_experiments/real_trace_examples.json`, `supplementary_tables/provenance_manifest.json` |
| S-E | Table S21 | Six malformed TextGrid canonical records + canonical guard impact, and Raw CTC broad-symbol normalization sensitivity | `supplementary_tables/malformed_labels_routing_audit.csv`, `supplementary_tables/raw_ctc_normalization_sensitivity.csv` |
| S-E | Table S22 | Historical benchmark vs. fresh 24-fold primary refit and 3-fold validation replay provenance | `lolo24_primary_refit/primary_refit_summary.json`, `lolo24_primary_refit/validation_replay/validation_replay_manifest.json`, `lolo24_primary_refit/validation_replay/validation_threshold_objectives.csv` |
| S-F | Table S11 | Detailed 120-record automated rendering audit (headline counts from previous Main Table 22 + full M1–M12, CIs, McNemar/Holm) | `supplementary_tables/automated_audit_specific_prf1.csv`, `supplementary_tables/automated_audit_12metrics_summary.csv`, `supplementary_tables/automated_audit_conditional_m11_m12.csv`, `supplementary_tables/automated_audit_pairwise_stats.csv` |
| S-F | Table S23 | Post-hoc 40-case masked-candidate ablation & historical-vs.-refit 120-record manifest comparison | `supplementary_tables/masked_candidate_summary.csv`, `supplementary_tables/masked_candidate_pairs.csv`, `lolo24_primary_refit/historical_feedback_refit_comparison.csv`, `supplementary_tables/masked_candidate_40_provenance.json` |

## Main Figure Sources

- **Figure 1:** `code/draw_method_figure.py` (architecture and guarded routing flow).
- **Figure 2:** `code/generate_revision_figures.py --waveform-only` (requires separately obtained L2-ARCTIC `TLV/wav/arctic_a0108.wav` and `TLV/annotation/arctic_a0108.TextGrid`; source image preserved at native 350-dpi metadata).
- **Figures 3–8 & Supplementary Figures S2–S4:** `code/generate_publication_figures.py` reading archived plot tables under `evidence/` and `supplementary_tables/` (detailed per-panel columns, denominators, and uncertainty documented in `FIGURE_REDESIGN_REPORT.md`).
