# Figure provenance and regeneration

MTAP-D-26-05283, supplementary archive. Figure paths below are relative to the ESM extraction root unless stated otherwise. The submission plots have a white background and use Times New Roman. Figures 1 and 3–8 and Supplementary Figures S2–S4 are included as vector PDFs and 600 dpi PNGs in `figures_redesigned/`. The editable manuscript source bundle uses the 600 dpi PNG versions of Figures 1 and 3–8 alongside `zfig_mfa_alignment.JPG` (350 dpi source metadata) so that zero `.pdf` or `.ps` files appear in the LaTeX source upload, while matching vector PDFs remain archived in `figures_redesigned/`.

| Figure | Source and display |
| --- | --- |
| 1 | `code/draw_method_figure.py` implements the timeline, feature vector, score tiers, guarded Stage 2 routes, and optional renderer described in the manuscript. The no-error-flagged and borderline branches bypass Stage 2. The three final boxes use matching dimensions and outlines. The solid gold arrow connects the payload to the renderer. |
| 2 | `code/generate_revision_figures.py --waveform-only` reads the original WAV and human-corrected TextGrid for `TLV/arctic_a0108` from L2-ARCTIC v5.0. The waveform uses normalized amplitude. Word and phone spans, substitutions `/V/` to `/B/` and `/DH/` to `/D/`, and the 50 ms deletion interval come from the TextGrid. The source WAV and TextGrid are obtained from the corpus maintainers. The resulting `zfig_mfa_alignment.JPG` is in the editable-source ZIP. |
| 3 | `evidence/revision_experiments/lolo24_stage1_{by_l1,overall}.csv` supplies `micro_f1`. `lolo24_stage2_{by_l1,overall}.csv` and `lolo24_stage2_logreg_{by_l1,overall}.csv` supply `c3_gate_accuracy`. The script selects `all_target_phones`, joins by model and L1, multiplies proportions by 100, and separates the pooled LOLO-24 column from the six L1 columns. Stage 2 uses 11,189 flagged reference errors on the fixed gate. |
| 4 | `evidence/revision_experiments/p0_canonical_ctc_baselines.csv` supplies `s1_f1_pct` and `s2_c3gate_pct`. `p0_single_stage_vs_cascade.csv` and `p0_two_stage_unweighted_control.csv` supply `c3_gate_acc_pct` and `f1_diag_pct`. Uses `LOLO-24` and `all_target_phones`. Native decoding uses argmax. Thresholded variants in panel (b) use detection F1 on validation data. Tables 6 and 9 give the evaluation populations. |
| 5 | `evidence/stage1/reference_error_pairs.csv` supplies reference operation, canonical/observed phones, `configuration`, `n_errors` and `missed`. The figure shows the 14 most frequent distinct-symbol substitution pairs with both Raw CTC and C3 rates, calculated as 100 times missed divided by reference errors for the pair in Viet-4. |
| 6 | `evidence/revision_experiments/viet_archived_c3_calibration_by_phone.csv` supplies specificity, MCC and AUC for six target phones. MCC and AUC are scaled by 100. `boundary_perturbation_overall.csv` supplies `s1_f1_pct`, `sub_s2_gated_pct`, `del_s2_gated_pct` and `s1_fpr_pct`. Human versus MFA uses 528 matched utterances. Jitter and uniform shift use 600 utterances. Whiskers show one across-seed SD for F1 and false positive rate where five seeds were run. The 0 ms condition is a single run. |
| 7 | `evidence/revision_experiments/l1_linguistic_error_profile.csv` supplies the overall, dental-fricative, and cluster-deletion reference rates by L1. `uncertainty_routing_tradeoff.csv` supplies margin delta, review reach, missed-error recovery, and excess cautious hints. The respective Viet-4 denominators for the three curves are 5,061 reference errors, 1,488 missed errors, and 15,585 reference matches. |
| 8 | `supplementary_tables/automated_audit_12metrics_summary.csv` supplies rule counts and rates, `automated_audit_specific_prf1.csv` supplies specific F1, and `automated_audit_stratified_6strata.csv` supplies specific-claim rates. Reference diagnosis and false-match measures use 80 errors. False specific claims use 40 matches. There are 120 cases and 20 per stratum. The color intensity indicates the percentage, and arrows mark the favorable direction in panel (a). |
| S1 | `code/generate_revision_figures.py --cached-only` draws `supplementary_figures/SFig1_input_preprocessing.jpg` from specified workflow steps. It shows mono mixing, 16 kHz resampling, prompt tokenization and lexicon/G2P conversion to canonical phones before MFA and encoder processing. It contains no recordings or measured results. |
| S2 | Feature dimensions in manuscript Table 3. The four stacked components add 90, 8, 1 and 31 dimensions where applicable and yield 90, 98, 99, 129 and 130 dimensions for C0, C1, C2, C1+SA and C3. |
| S3 | `evidence/stage1/fold_metrics.csv` supplies precision, recall and F1 by configuration and scope. Each box contains observations from four Vietnamese test speakers. The median, quartiles and 1.5 IQR whiskers summarize those four values. Points show the observed values. |
| S4 | `supplementary_tables/statistical_hypothesis_families.csv` supplies the LOLO-24 contrasts and 24-speaker bootstrap intervals. `supplementary_tables/automated_audit_pairwise_stats.csv` supplies the audit contrasts and seven-speaker bootstrap intervals. Values are paired percentage-point differences. Negative false-match differences indicate fewer false matches. Negative F1 differences indicate lower F1 for the first system. |

Heatmap colors use the unrounded proportions. Cell labels round these values for display. Lines connect only the sampled conditions. The source tables give sample sizes, percentages and the stored uncertainty measures.

## Regeneration

```text
python -B code/draw_method_figure.py --output-dir runs/figures_redesigned
python -B code/generate_publication_figures.py --output-dir runs/figures_redesigned
python -B code/generate_revision_figures.py --cached-only --output-dir runs/legacy_figures
```

Figure 1 selects Times New Roman, Liberation Serif or DejaVu Serif in that order, subject to availability. For statistical plots without Times New Roman, pass `--font-family "DejaVu Serif"` to `generate_publication_figures.py`. See the ESM README for Figure 2 corpus setup. Font alternatives use the same plotted data with different font metrics.

Figure 1 checks measured panel heading widths as well as box labels. The generator reserves a five-point horizontal clearance from the vertical connectors and adjusts a fallback heading only if it exceeds that limit.
