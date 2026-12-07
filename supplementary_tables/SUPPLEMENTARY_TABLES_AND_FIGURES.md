# Electronic Supplementary Compendium (Online Resource 1) — MTAP-D-26-05283

**Manuscript:** *Structured Acoustic–Phonetic Evidence for Target-Phone Substitution and Deletion Diagnosis in Prompted L2 English*  
**Journal:** *Multimedia Tools and Applications* (Springer Nature; manuscript under review)

This structured scientific supplement preserves all detailed methodological parameters, speaker-level and L1-level breakdowns, relocated historical/baseline tables, statistical hypothesis families, alignment perturbations, normalization and refit/replay provenance, and full exploratory rendering-audit tables alongside their machine-readable CSV/JSON counterparts inside `ESM_1.zip` and the public reproducibility repository (`https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic`, release `v1.0.3`). All original supplementary identifiers (`Table S1`–`Table S11` and `Figure S1`–`Figure S4`) are preserved unchanged; tables and appendices relocated or added during editorial restructuring are numbered `Table S12`–`Table S23` and `Table S14B` across six thematic appendices (`Appendix S-A` through `Appendix S-F`).

---

## Supplementary Figures (`Figures S1–S4`)

- **Figure S1** (`supplementary_figures/SFig1_input_preprocessing.jpg`): Mono mixing, 16 kHz resampling, prompt tokenization, and CMUdict/G2P canonical phone extraction.
- **Figure S2** (`figures_redesigned/SFig2.pdf` and `.png`): Feature block dimensions matching Main Table 3 (`C0` 90d, `C1` 98d, `C2` 99d, `C1+SA` 129d, `C3` 130d).
- **Figure S3** (`figures_redesigned/SFig3.pdf` and `.png`): Precision, recall, and F1 across the four archived Vietnamese speaker folds (`strict_all` and `consonants_only`). Each point is one held-out speaker ($n=4$ per configuration); boxes summarize only these four observations (Q1, median, Q3; whiskers within 1.5 IQR).
- **Figure S4** (`figures_redesigned/SFig4.pdf` and `.png`): Selected paired differences in percentage points. Whiskers are 95% cluster-bootstrap intervals resampling the 24 LOLO-24 speakers in panel (a) and the seven rendering-audit speakers in panel (b).

---

## Appendix S-A: Dataset, Splits, Gates, and Full Methodological Specifications

### Table S9. Complete 42-Symbol Phone Inventory, Normalization Rules, Malformed Strings, and 30 Speech Attributes (`provenance_manifest.json`)

- **Consonants (25):** Stops `/P, B, T, D, K, G/`; Fricatives `/F, V, TH, DH, S, Z, SH, ZH, HH/` (`U+03B8`, `U+00F0`, `U+0283`, `U+0292`); Affricates `/CH, JH/`; Nasals `/M, N, NG/` (`U+014B`); Liquids/Glides/Flap `/L, R, DX, W, Y/` (`DX` `U+027E` preserves CTC flap mass only).
- **Vowels & Diphthongs (14):** Monophthongs `/AA, AE, AH-AX, AO, EH, IH, IY, UH, UW/` (`AH`/`ax` folded to schwa `U+0259`); Diphthongs `/AY, AW, EY, OW, OY/`.
- **Auxiliary & generic error tokens (3):** Zero-count residual schema slots `AX`, `ERR`, plus L2-ARCTIC annotator generic error label `err` (291 LOLO-24 errors; 1 of the 40 Stage 2 classes alongside 38 phones and `<delete>`).
- **ER expansion & malformed strings:** `ER0/1/2` expands **3,160 parent intervals** (2,251 match, 887 substitution, and 22 deletion parent intervals) into **6,320 shared-anchor `/AX/+/R/` target rows** (4,502 match, 1,774 substitution, and 44 deletion rows). Six single-occurrence malformed raw TextGrid strings (`d_`, `er)`, `v\`\``, `w\``, `y_`, `z_`; 0.005%) occur strictly on non-Vietnamese `match` rows (all-zero canonical one-hot, zero reference errors; audited in Table S21 and `supplementary_tables/malformed_textgrid_labels_audit.csv`).
- **30 Speech Attributes (`SA_US_Adult`):** `affricates, alveolar, approximant, back, bilabial, central, consonant, dental, diphthong, fricative, front, glotal [sic], high, labial, labiodental, long, low, mid, monophthong, nasal, palatal, plosive, postalveolar, rhotic, round, semivowel, short, velar, voiced, vowel`.

### Table S12. Two-Stage Diagnostic Cascade and Guarded Two-Step Routing Interface (Relocated from Previous Main Table 2)

| Component | Diagnostic question | Output | Downstream routing role |
| --- | --- | --- | --- |
| Stage 1 detector + Step 1 gate | Does target phone $p_i$ warrant review? | Uncalibrated score $s_i$, binary flag $\hat{y}_i$, score tier | Routes $s_i \ge t_f$ to Stage 2; $[t_f-\delta, t_f)$ to `cautious_hint` and $<t_f-\delta$ to `none` (both bypass Stage 2 with $\hat{o}_i=\emptyset, c_i^{(2)}=\emptyset$). |
| Stage 2 classifier + Step 2 route | If flagged, what normalized label occurred? | 40-class label $\hat{o}_i$, uncalibrated max score $c_i^{(2)}$, route $r_i$ | Routes distinct substitutions above cutoff to `articulatory`, deletions above cutoff to `basic_deletion`, and same-symbol/`err`/low-$c_i^{(2)}$ flags to `cautious_hint`, completing $E_i^{(*)}$. |
| Downstream renderer (`F-DET` / LLM) | How should $E_i^{(*)}$ be rendered? | Structured five-key JSON status, diagnosis, and steps $F_i$ | Consumes route-specific payload $Z_i$ (withholding $\hat{o}_i$ on `none` and `cautious_hint`). Evaluated in exploratory 120-record audit (Main Section 5.7, Table S11). |

### Table S13. Complementary Vietnamese 4-Fold Speaker Split Assignments (Relocated from Previous Main Table 3, Panel B)

Each fold trains on the identical 20 non-Vietnamese L2-ARCTIC speakers (101,665 target records), validates on one opposite-sex Vietnamese speaker, and tests on one held-out Vietnamese speaker (`lolo24_split_manifest.json`, `speaker_overlap_verification.csv`).

| Test speaker | Validation speaker | Unused Viet. speakers | `strict_all` rows | Reference errors | Consonant rows |
| --- | --- | --- | ---: | ---: | ---: |
| `TLV` (M) | `THV` (F) | `HQTV`, `PNV` | 5,161 | 1,278 | 3,200 |
| `HQTV` (M) | `PNV` (F) | `TLV`, `THV` | 5,162 | 1,365 | 3,206 |
| `THV` (F) | `TLV` (M) | `HQTV`, `PNV` | 5,164 | 1,439 | 3,199 |
| `PNV` (F) | `HQTV` (M) | `TLV`, `THV` | 5,159 | 979 | 3,198 |
| **Total** | — | — | **20,646** | **5,061** | **12,803** |

### Table S14. Complete Hyperparameters, Numerical Guards, Validation Grids, Checkpoints, and Separate Runtime Prototype Parameters (`provenance_manifest.json`, `logistic_regression_configurations.csv`, `all_selected_thresholds_complete.csv`)

| Category | Exact Verified Specification |
| --- | --- |
| Convolutional front end (all 3 frozen encoders) | 7-layer CNN with strides `[5, 2, 2, 2, 2, 2, 2]` (product 320 samples = 20.0 ms nominal frame spacing at 16 kHz mono); kernel widths `[10, 3, 3, 3, 3, 2, 2]`. |
| Numerical guards in feature formulas (Sec. 3.2) | CTC top-1/top-2 ratio denominator floor `1e-6`; duration `log max(d_i, 1e-6)` and `log max(d_i / mu_d(p_i), 1e-6)` with training means floored at `1e-6` (`min d_i = 4.56 ms` across 122,311 records); RMS energy `sqrt(mean(x^2) + 1e-12)` (`0` if empty), utterance RMS floor `1e-8`; WavLM denominator `+1e-8`; SA continuous ratio defaults to `0.5` if `p+ + p- <= 1e-12`. |
| Stage 1 MLP & LR | MLP: `D -> 96 -> 48 -> 2`, ReLU, dropout `0.15`, full-batch inverse-frequency weighted CE, AdamW (`lr=1e-3`, `weight_decay=1e-3`), fixed `80` epochs, `seed=13`. Primary validation grid: `[0.20, 0.80]` step `0.05` (`[0.10, 0.80]` for unweighted LOLO-24 Stage 1 MLP); maximizes validation error-class F1 rounded to 4 decimals, lowest threshold wins ties. LR: L2 `C=1.0`, LBFGS, experiment-specific `max_iter` (`500`, `1,000`, or `2,000`; documented per run in `logistic_regression_configurations.csv`). |
| Stage 2 MLP, LR & 41-class SS | Stage 2 MLP: `D -> min(256, max(64, 2D)) -> 96 -> 40`, ReLU, dropout `0.20 / 0.10`, AdamW (`1e-3`), `120` epochs, `seed=17`; best validation epoch selected by macro-F1 (inverse-frequency class-weighted) or accuracy (unweighted). Single-stage 41-class (`<correct>` + 40 classes): `120` epochs, `seed=17`, symmetric validation grid `[0.05, 0.95]` step `0.05` for both Detection-F1 and Diagnostic-F1 objectives. |
| Per-phone validation-MCC threshold optimization (`code/run_revision_upgrades.py`, `code/run_p0_p1_experiments.py`) | Grid `[0.20, 0.95]` in increments of `0.05` (`16` points). Minimum validation support required per target phone: `min_pos = 5` validation errors AND `min_neg = 5` validation matches on single-speaker validation folds (Viet-4 and LOLO-24 Protocol A); `min_pos = 20` AND `min_neg = 20` on pooled 20-speaker source-OOF validation under Protocol B. Phones below minimum support—or absent from validation—fall back to the fold's global validation-F1 threshold $t_f$. Maximizes per-phone validation MCC rounded to four decimal places; strict `>` over the ascending grid retains the lowest threshold on ties. |
| P4b validation cutoff selection & total operating points | Grid `{0.30, 0.40, 0.50, 0.60, 0.70}` (step `0.10`), maximizing validation selective specific-diagnosis F1 rounded to 6 decimals, lowest threshold wins ties, no minimum-coverage constraint (`LR-Unw` median `0.50`, range `0.30–0.70`; `MLP-Bal` median `0.40`, range `0.30–0.60`). Archive stores all `1,116` operating-point entries (`1,020` numeric thresholds + `96` native argmax). |
| Separate interactive runtime prototype (outside L2-ARCTIC benchmark) | MFA v3.3.9 (`english_mfa` v3.1.0 + prompt-derived `custom_mfa.dict`); heuristic DP span alignment costs (untested via cost sweep): `C_del = 0.95`, `C_ins = 0.75`, `C_sub = 0.65` (predefined L2 confusion pairs) / `1.00` (other), temporal mismatch penalty `0.35 * min(0.8, outside_fraction)`; display-only attribute descriptor cutoff `tau = 0.5`. |
| Rendering audit model & decoding | `Qwen/Qwen2.5-3B-Instruct`, commit `aa8e72537993ba99e69dfaafa59ed015b17504d1`, `bitsandbytes` NF4 4-bit / `bfloat16` compute, `do_sample=False`, `max_new_tokens=260`. |
| Hardware & software (profiling / refit / replay) | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), Python 3.11, PyTorch `2.14.1+cu130`, NumPy `2.2.6`, scikit-learn `1.8.0`. Full SHA-256 weight digests in `supplementary_tables/provenance_manifest.json`. |

### Table S14B. Complete Mathematical Metric Definitions and Source-Verified Zero-Denominator Conventions (`code/run_revision_experiments.py`, `code/run_revision_diagnostics.py`, `code/audit_lolo24_aggregate_counts.py`, `code/evaluate_option_b_automated_audit.py`)

With reference errors as the positive class ($TP = TR = CD + DE$, where $CD$ counts flagged reference errors assigned an exact normalized diagnostic label and $DE$ counts flagged reference errors assigned an incorrect label; $FP = FR$, $FN = FA$, $TN = TA$, $N_{\mathrm{err}} = TP + FN$):

| Metric | Mathematical Definition | Zero-Denominator Convention in Code / Tables |
| --- | --- | --- |
| Precision / Recall / F1 | $\mathrm{Precision} = \frac{TP}{TP+FP}$, $\mathrm{Recall} = \frac{TP}{TP+FN}$, $\mathrm{F1} = \frac{2TP}{2TP+FP+FN}$ | Numerical fallback `0.0` in `binary_counts` / `binary_metrics` when denominator $= 0$ (not a mathematically defined rate) |
| Specificity / FPR / Balanced Accuracy | $\mathrm{Specificity} = \frac{TN}{TN+FP}$; $\mathrm{FPR} = \frac{FP}{FP+TN} = 1 - \mathrm{Specificity}$ (defined when $FP+TN > 0$); $\mathrm{Bal.Acc} = \frac{1}{2}(\mathrm{Recall} + \mathrm{Specificity})$ | Mathematically undefined when $FP+TN = 0$ (no reference negatives). In code, `binary_counts` (`run_revision_experiments.py`) assigns numerical fallback `0.0` to `specificity`, while `binary_metrics` (`run_revision_diagnostics.py`) independently assigns numerical fallback `0.0` to `fpr` (fallbacks are not defined rates and do not satisfy $\mathrm{FPR}=1-\mathrm{Specificity}$). Error-only slices ($FP+TN=0$) are reported as `---` (unavailable) in Main Table 12 |
| Matthews Correlation Coefficient (MCC) | $\mathrm{MCC} = \frac{TP\cdot TN - FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$ | Numerical fallback `0.000` (`0.0`) when any factor in denominator $= 0$ |
| Phonological MDD rates (FAR, FRR, DER, Cov.) | $\mathrm{FAR} = \frac{FA}{FA+TR}$, $\mathrm{FRR} = \frac{FR}{FR+TA}$, $\mathrm{DER} = \frac{DE}{CD+DE}$, $\mathrm{Cov.} = \frac{CD}{N_{\mathrm{err}}}$ | Numerical fallback `0.0` when denominator $= 0$ |
| Pre-routing End-to-End Diagnosis ($P_{\mathrm{diag}}, R_{\mathrm{diag}}, F1_{\mathrm{diag}}$) | $P_{\mathrm{diag}} = \frac{CD}{TP+FP}$, $R_{\mathrm{diag}} = \frac{CD}{TP+FN}$, $F1_{\mathrm{diag}} = \frac{2 P_{\mathrm{diag}} R_{\mathrm{diag}}}{P_{\mathrm{diag}} + R_{\mathrm{diag}}}$ | Numerical fallback `0.0` when denominator $= 0$ |
| Post-routing Selective Metrics ($P_{\mathrm{sel}}, R_{\mathrm{sel}}, F1_{\mathrm{sel}}$) | $P_{\mathrm{sel}} = \frac{CD_{\mathrm{valid}}}{N_{\mathrm{specific}}}$, $R_{\mathrm{sel}} = \frac{CD_{\mathrm{valid}}}{N_{\mathrm{err}}}$, $F1_{\mathrm{sel}} = \frac{2 CD_{\mathrm{valid}}}{N_{\mathrm{specific}} + N_{\mathrm{err}}}$ ($CD_{\mathrm{valid}}$ requires $y_i=1, \hat{o}_i=o_i, \hat{o}_i \notin \{p_i, \texttt{err}\}$) | Numerical fallback `0.0` when denominator $= 0$ |
| Rendering-Audit Specific P/R/F1 & Conditional M11–M12 | $\mathrm{Specific\ P} = \frac{\text{exact diagnoses}}{\text{specific claims}}$; $\mathrm{Specific\ R} = \frac{\text{exact diagnoses}}{\text{reference errors}}$ ($80$); $\mathrm{Specific\ F1} = \frac{2 \times \text{exact diagnoses}}{\text{specific claims} + \text{reference errors}}$ (equivalent to $\frac{2PR}{P+R}$ where $P$ and $R$ are defined) | When `specific_claims = 0`, Specific Precision is undefined (`NaN`, serialized empty / reported `N/A`); `F-TXT` has `0` exact diagnoses, `0` specific claims, and `80` ref. errors, so $\mathrm{Specific\ F1} = \frac{2\times 0}{0+80} = 0.00\%$. `evaluate_option_b_automated_audit.py` falls back to `0.0` only if the complete F1 denominator `specific_claims + reference_errors == 0`. Conditional `M11`/`M12` with `0/0` eligible items (e.g., `F-CTC` `M12`) are reported as `N/A` |

---

## Appendix S-B: Complementary Vietnamese 4-Fold & Historical Evaluation

### Table S1. Archived Vietnamese 4-Fold Stage 1 Error-Class F1 (%) and Validation Thresholds by Speaker (`evidence/stage1/fold_metrics.csv`)

| Scope | Speaker | Raw CTC | C0 | C1 | C2 | C3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All target phones | TLV | 49.25 | 65.36 (0.55) | 63.96 (0.50) | 64.21 (0.50) | **65.98** (0.55) |
| All target phones | HQTV | 50.54 | 63.58 (0.55) | 62.55 (0.45) | 64.01 (0.50) | **64.54** (0.50) |
| All target phones | THV | 51.09 | **65.25** (0.55) | 64.47 (0.60) | 64.70 (0.60) | 64.89 (0.65) |
| All target phones | PNV | 38.00 | **51.57** (0.55) | 50.39 (0.55) | 50.33 (0.55) | 50.16 (0.60) |
| Consonants | TLV | 60.29 | 74.30 (0.55) | 73.67 (0.50) | 73.58 (0.50) | **74.45** (0.55) |
| Consonants | HQTV | 59.26 | 71.58 (0.55) | 71.59 (0.45) | 72.76 (0.50) | **72.88** (0.50) |
| Consonants | THV | 56.83 | 72.98 (0.55) | 72.22 (0.60) | **73.16** (0.60) | 72.31 (0.65) |
| Consonants | PNV | 44.54 | **57.46** (0.55) | 56.25 (0.55) | 56.82 (0.55) | 56.03 (0.60) |

### Table S2. Nested CPU-Refitted Stage 2 Ablation on Archived Vietnamese Folds (`evidence/stage2/matched_results/stage2_ablation_shared_c3_gate.csv`)

Evaluated on all 5,061 Vietnamese reference errors (Oracle) and the fixed 3,573 $G_{\mathrm{Viet,arch}}$-flagged errors. Reproduces the available original `TLV` checkpoint (535 correct labels on 1,023 flagged errors; 49.06% oracle).

| Label Predictor | Oracle Acc. (%) | Fixed-Gate Acc. (%) | Cons. Fixed-Gate Acc. (%) |
| --- | ---: | ---: | ---: |
| `C0` | 43.07 | 43.18 | 39.62 |
| `C1` | 50.29 | 53.20 | **51.53** |
| `C2` | 50.37 | 52.81 | 50.82 |
| `C3` | **51.14** | **53.34** | 51.32 |

### Table S4. Vietnamese Top-10 Target Phones (Archived `C3` Stage 1; Complete 38-Phone LOLO-24 Metrics in `stage1_per_phone_metrics_lolo24.csv`)

| Target Phone | Seg. | Human Err. | TP | FP | FN | TN | F1 (%) | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Schwa `/AX/` | 2,363 | 675 | 401 | 272 | 274 | 1,416 | 59.5 | 0.433 |
| `/R/` | 1,381 | 649 | 546 | 241 | 103 | 491 | 76.0 | 0.516 |
| `/D/` | 968 | 431 | 287 | 157 | 144 | 380 | 65.6 | 0.373 |
| `/DH/*` | 599 | 427 | 427 | 172 | 0 | 0 | 83.2 | 0.000 |
| `/Z/*` | 666 | 353 | 353 | 313 | 0 | 0 | 69.3 | 0.000 |
| `/T/` | 1,213 | 339 | 258 | 139 | 81 | 735 | 70.1 | 0.576 |
| `/L/` | 837 | 339 | 201 | 56 | 138 | 442 | 67.4 | 0.511 |
| `/IH/` | 1,242 | 223 | 120 | 289 | 103 | 730 | 38.0 | 0.208 |
| `/V/` | 452 | 163 | 134 | 154 | 29 | 135 | 59.4 | 0.289 |
| `/S/` | 830 | 156 | 95 | 39 | 61 | 635 | 65.5 | 0.585 |

`*` Zero true negatives (`TN=0`) under global threshold; resolved by per-phone validation-MCC threshold optimization in Main Table 13, Main Figure 6a, and Table S19.

### Table S5. Ten Frequent Vietnamese Substitution Pairs and Illustrative Articulatory Contrast Cues (`evidence/stage1/reference_error_pairs.csv`)

| Target | Observed | Count | Main Contrast | Illustrative Articulatory Contrast Cue |
| --- | --- | ---: | --- | --- |
| `/DH/` | `/D/` | 388 | Fricative vs. stop | Continuous dental airflow rather than full stop closure. |
| `/R/` | `/AX/` | 316 | Rhotic vs. schwa | Maintain rhotic constriction instead of central vowelization. |
| `/IH/` | `/IY/` | 181 | Lax vs. tense vowel | Lower, more centralized tongue posture and shorter duration for lax `/IH/`. |
| `/Z/` | `/S/` | 158 | Voiced vs. voiceless fricative | Maintain vocal-fold vibration during alveolar frication. |
| `/L/` | `/W/` | 121 | Lateral vs. glide | Alveolar tongue-tip contact instead of labial glide rounding. |
| `/D/` | `/T/` | 99 | Voiced vs. voiceless stop | Maintain voiced alveolar stop contrast (voicing cue and longer preceding vowel). |
| `/AE/` | `/EH/` | 88 | Vowel height | Lower front tongue position with wider jaw opening for `/AE/` than `/EH/`. |
| `/P/` | `/B/` | 75 | Voiceless vs. voiced stop | Maintain voiceless bilabial contrast (onset aspiration / shorter preceding vowel). |
| `/T/` | `/S/` | 60 | Stop vs. fricative | Complete stop closure before release rather than frication. |
| `/SH/` | `/S/` | 48 | Place of articulation | Retract constriction to postalveolar region. |

### Table S16. Archived Stage 1 Results Across the Four Held-Out Vietnamese Folds (Relocated from Previous Main Table 6; `evidence/stage1/pooled_metrics.csv`)

Speaker-mean error-class precision, recall, and F1 alongside pooled confusion counts, pooled F1, and MCC (archived CPU protocol, $G_{\mathrm{Viet,arch}}$; rates in %).

| Mode | Config | Spk. P | Spk. R | Spk. F1 | TP | FP | FN | TN | Pool F1 | MCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `strict_all` (20,646 rec.) | Raw CTC | 42.55 | 53.23 | 47.22 | 2,724 | 3,609 | 2,337 | 11,976 | 47.81 | 0.2861 |
| `strict_all` (20,646 rec.) | `C0` | **56.21** | 67.90 | **61.44** | 3,466 | 2,637 | 1,595 | 12,948 | 62.09 | 0.4861 |
| `strict_all` (20,646 rec.) | `C1` | 52.03 | **73.51** | 60.34 | 3,750 | 3,486 | 1,311 | 12,099 | 60.99 | 0.4664 |
| `strict_all` (20,646 rec.) | `C2` | 53.09 | 72.34 | 60.81 | 3,686 | 3,248 | 1,375 | 12,337 | 61.46 | 0.4735 |
| `strict_all` (20,646 rec.) | `C3` | 55.84 | 69.84 | 61.39 | 3,573 | 2,841 | 1,488 | 12,744 | **62.27** | **0.4868** |
| `cons._only` (12,803 rec.) | Raw CTC | **65.91** | 47.64 | 55.23 | 1,748 | 865 | 1,856 | 8,334 | 56.23 | 0.4363 |
| `cons._only` (12,803 rec.) | `C0` | 62.57 | 77.28 | **69.08** | 2,811 | 1,635 | 793 | 7,564 | 69.84 | 0.5689 |
| `cons._only` (12,803 rec.) | `C1` | 60.00 | **80.40** | 68.43 | 2,926 | 1,923 | 678 | 7,276 | 69.23 | 0.5589 |
| `cons._only` (12,803 rec.) | `C2` | 61.08 | 80.10 | **69.08** | 2,913 | 1,824 | 691 | 7,375 | 69.85 | 0.5682 |
| `cons._only` (12,803 rec.) | `C3` | 62.86 | 77.06 | 68.92 | 2,812 | 1,631 | 792 | 7,568 | **69.89** | **0.5696** |

### Table S17. Unified Vietnamese 4-Fold Extended Ablation, Linear/Unweighted Baselines, and Speech-Attribute Binarization Sensitivity (Relocated from Previous Main Table 7; `viet4_extended_stage1_by_speaker.csv`)

All rows share the CUDA Viet-4 execution setup (small 0.09–0.24 pp differences vs. archived CPU runs in Table S16). Stage 2 rows use inverse-frequency class-weighted classifiers evaluated on the fixed 3,573 $G_{\mathrm{Viet,arch}}$-flagged errors (`E2E Cov. = CD / 5,061`; rates in %).

| Model / Feature Variant | Stage 1 All F1 | Stage 1 Cons. F1 | Stage 1 MCC | Stage 2 Oracle | Stage 2 Gate Acc. | E2E Cov. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0` MLP (weighted) | 61.85 | 69.54 | 0.4805 | 42.60 | 43.02 | 30.37 |
| `C1` MLP (weighted) | 61.08 | 69.18 | 0.4677 | 49.75 | 52.87 | 37.32 |
| `C2` (`C1+WavLM`) MLP | 61.37 | 69.77 | 0.4722 | 49.79 | 52.25 | 36.89 |
| `C1+SA` MLP (no WavLM) | 62.24 | **70.04** | 0.4848 | 52.64 | 55.25 | 39.00 |
| `C3` MLP (continuous SA) | 62.15 | 69.87 | 0.4852 | 51.51 | 53.62 | 37.86 |
| `C0` LR (class-weighted) | 58.86 | 66.50 | 0.4369 | — | — | — |
| `C3` LR (class-weighted) | 59.78 | 67.84 | 0.4506 | **54.59** | **57.01** | **40.25** |
| `C3` MLP (unweighted S1) | 58.79 | 65.95 | 0.4388 | — | — | — |
| `C3` LR (unweighted S1) | 59.41 | 67.38 | 0.4451 | — | — | — |
| `C3` MLP, SA bin. at $\tau = 0.3$ | **62.52** | 69.81 | **0.4890** | 51.47 | 53.43 | 37.72 |
| `C3` MLP, SA bin. at $\tau = 0.5$ | 61.89 | 69.96 | 0.4800 | 51.35 | 53.37 | 37.68 |
| `C3` MLP, SA bin. at $\tau = 0.7$ | 61.81 | 69.84 | 0.4788 | 51.25 | 53.32 | 37.64 |

### Table S18. Complete Vietnamese End-to-End Diagnostic Coverage and Matched-Denominator Cohorts (Full Verbatim Companion to Main Table 11; Previous Main Tables 8 & 9)

#### Panel A: Pre-routing end-to-end diagnostic precision, recall, and F1 over all 5,061 Vietnamese errors (rates in %)

| Gate and label predictor | Pred. | $TR$ | $CD$ | $P_{\mathrm{diag}}$ | $R_{\mathrm{diag}}$ | $F1_{\mathrm{diag}}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw CTC gate + raw CTC label | 6,333 | 2,724 | 662 | 10.45 | 13.08 | 11.62 |
| `C3` gate ($G_{\mathrm{Viet,arch}}$) + raw CTC label | 6,414 | 3,573 | 584 | 9.11 | 11.54 | 10.18 |
| `C3` gate + training-only target prior | 6,414 | 3,573 | 1,605 | 25.02 | 31.71 | 27.97 |
| `C3` gate + `C3` MLP (CPU refit, class-wt.) | 6,414 | 3,573 | 1,906 | 29.72 | 37.66 | 33.22 |
| `C3` gate + `LR-C3` (class-wt.) | 6,414 | 3,573 | 2,037 | 31.76 | 40.25 | 35.50 |
| `C3` gate + `LR-C3` (unweighted) | 6,414 | 3,573 | 2,476 | 38.60 | 48.92 | 43.15 |
| `C3` gate + `C3` MLP (unweighted) | 6,414 | 3,573 | **2,505** | **39.06** | **49.50** | **43.66** |

#### Panel B: Normalized diagnostic-label accuracy on identical reference-error cohorts and sensitivity subsets

| Reference-error cohort | Rows | Raw CTC | Target prior | Refitted `C3` (class-wt.) |
| --- | ---: | ---: | ---: | ---: |
| All annotated errors (oracle) | 5,061 | 760 (15.02%) | 2,203 (43.53%) | **2,588 (51.14%)** |
| Flagged by `C3` Stage 1 ($G_{\mathrm{Viet,arch}}$) | 3,573 | 584 (16.34%) | 1,605 (44.92%) | **1,906 (53.34%)** |
| Flagged by raw CTC | 2,724 | 662 (24.30%) | 967 (35.50%) | **1,335 (49.01%)** |
| Flagged by both gates | 2,213 | 539 (24.36%) | 772 (34.88%) | **1,081 (48.85%)** |
| Distinct-symbol substitutions ($G_{\mathrm{Viet,arch}}$) | 2,123 | 538 (25.34%) | — | **1,287 (60.62%)** |
| Excl. same-symbol errors (184 flagged of 329 overall, $G_{\mathrm{Viet,arch}}$) | 3,389 | 538 (15.87%) | — | **1,771 (52.26%)** |

---

## Appendix S-C: Full Cross-L1 (LOLO-24) Breakdowns, Statistical Families, and Per-Class Metrics

### Table S3. Per-L1 Breakdown in LOLO-24 (Protocol A; 4 Speakers per L1; Visualized in Main Figure 3)

#### Panel A: Stage 1 Pooled Error-Class F1 (%)
| Held-out L1 | Ref. Err. | Err. (%) | Raw CTC | C0 | C1+SA | C3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arabic | 2,043 | 10.08 | 26.53 | 35.55 | 37.47 | **37.89** |
| Chinese | 3,148 | 15.50 | 28.31 | 51.65 | 53.21 | **53.85** |
| Hindi | 3,021 | 14.90 | 25.85 | 42.73 | 43.93 | **44.52** |
| Korean | 1,900 | 9.39 | 17.54 | 47.03 | 47.24 | **48.03** |
| Spanish | 3,254 | 15.80 | 28.63 | 45.56 | 45.14 | **46.27** |
| Vietnamese | 5,061 | 24.51 | 47.81 | 61.85 | **62.24** | 62.15 |
| **All 24 speakers** | **18,427** | **15.07** | **30.66** | **49.08** | **49.66** | **50.05** |

#### Panel B: Stage 2 Fixed $G_{\mathrm{LOLO,primary}}$ Gate Accuracy (%) (Class-Weighted Classifiers)
| Held-out L1 | Raw CTC | Target Prior | C1 | C1+SA | C3 | LogReg-C3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arabic | 30.10 | 43.94 | 63.73 | 64.56 | **65.61** | 65.24 |
| Chinese | 15.77 | 58.05 | 65.23 | 67.44 | 67.33 | **68.90** |
| Hindi | 19.59 | 60.20 | 61.40 | 62.78 | **63.87** | 63.47 |
| Korean | 12.70 | 72.57 | 73.03 | 74.88 | 74.98 | **76.92** |
| Spanish | 15.83 | 70.66 | 74.39 | 75.73 | 75.31 | **76.22** |
| Vietnamese | 16.36 | 44.90 | 52.96 | 55.32 | 53.66 | **57.07** |
| **All 24 speakers** | **17.96** | **55.78** | **62.65** | **64.46** | **64.15** | **65.71** |

### Table S8. Complete 24-Speaker LOLO-24 Breakdown (`lolo24_all_configs_stage1_by_speaker.csv` & `lolo24_stage2_logreg_by_speaker.csv`)

| L1 | Test | Val | Err. | Rate (%) | $t_f$ | Raw F1 | C3 F1 | MCC | S2 MLP / LR (Class-Wt.) | $F1_{\mathrm{diag}}$ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Arabic | ABA | SKA | 482 | 9.52 | 0.60 | 26.89 | 31.05 | 0.230 | 56.38 / 55.56 | 17.25 |
| Arabic | SKA | ABA | 647 | 12.76 | 0.55 | 33.10 | 43.68 | 0.369 | 66.34 / 68.70 | 30.01 |
| Arabic | YBAA | ZHAA | 396 | 7.83 | 0.60 | 23.35 | 30.15 | 0.246 | 61.93 / 51.83 | 15.63 |
| Arabic | ZHAA | YBAA | 518 | 10.22 | 0.55 | 20.75 | 42.91 | 0.374 | 73.06 / 75.00 | 32.18 |
| Chinese | BWC | LXC | 914 | 18.00 | 0.60 | 27.41 | 53.95 | 0.427 | 70.39 / 70.22 | 37.88 |
| Chinese | LXC | BWC | 1,006 | 19.83 | 0.70 | 38.51 | 60.77 | 0.507 | 59.69 / 63.62 | 38.66 |
| Chinese | TXHC | NCC | 632 | 12.45 | 0.75 | 22.31 | 45.32 | 0.377 | 64.77 / 63.35 | 28.71 |
| Chinese | NCC | TXHC | 596 | 11.74 | 0.70 | 22.08 | 50.81 | 0.438 | 78.26 / 80.87 | 41.09 |
| Hindi | ASI | SVBI | 960 | 18.95 | 0.50 | 29.23 | 47.79 | 0.337 | 64.71 / 62.75 | 29.98 |
| Hindi | SVBI | ASI | 886 | 17.50 | 0.50 | 26.16 | 48.84 | 0.364 | 62.50 / 62.50 | 30.53 |
| Hindi | RRBI | TNI | 570 | 11.22 | 0.70 | 25.58 | 39.43 | 0.309 | 64.50 / 68.32 | 26.94 |
| Hindi | TNI | RRBI | 605 | 11.94 | 0.55 | 21.76 | 38.68 | 0.296 | 64.25 / 62.57 | 24.20 |
| Korean | HKK | HJK | 423 | 8.36 | 0.75 | 19.90 | 37.94 | 0.318 | 69.27 / 75.00 | 28.46 |
| Korean | HJK | HKK | 336 | 6.63 | 0.70 | 9.17 | 50.31 | 0.484 | 88.11 / 86.48 | 43.51 |
| Korean | YKWK | YDCK | 626 | 12.40 | 0.75 | 22.38 | 49.18 | 0.428 | 64.91 / 65.61 | 32.27 |
| Korean | YDCK | YKWK | 515 | 10.18 | 0.65 | 18.45 | 52.96 | 0.480 | 77.09 / 80.45 | 42.60 |
| Spanish | EBVS | MBMPS | 1,079 | 20.99 | 0.70 | 34.99 | 49.62 | 0.357 | 69.08 / 69.80 | 34.63 |
| Spanish | MBMPS | EBVS | 601 | 11.68 | 0.65 | 24.42 | 44.81 | 0.368 | 74.92 / 76.21 | 34.15 |
| Spanish | ERMS | NJS | 926 | 17.98 | 0.70 | 28.58 | 44.40 | 0.319 | 78.10 / 80.95 | 35.94 |
| Spanish | NJS | ERMS | 648 | 12.58 | 0.65 | 23.75 | 45.07 | 0.363 | 82.10 / 80.68 | 36.36 |
| Vietnamese | TLV | THV | 1,278 | 24.76 | 0.55 | 49.25 | 65.78 | 0.534 | 52.95 / 55.81 | 36.71 |
| Vietnamese | THV | TLV | 1,439 | 27.87 | 0.65 | 51.09 | 64.88 | 0.525 | 58.32 / 59.23 | 38.43 |
| Vietnamese | HQTV | PNV | 1,365 | 26.44 | 0.50 | 50.54 | 64.38 | 0.501 | 49.77 / 55.64 | 35.82 |
| Vietnamese | PNV | HQTV | 979 | 18.98 | 0.60 | 38.00 | 50.02 | 0.371 | 55.33 / 58.82 | 29.43 |

### Table S10. Top-12 Observed Stage 2 Error Classes on Unified $G_{\mathrm{LOLO,primary}}$ (`stage2_per_class_40classes_all_models.csv`, 9,255 / 11,189 = 82.7%)

| Observed Class | Support | LogReg-Bal P (%) | LogReg-Bal R (%) | LogReg-Bal F1 (%) | LogReg-Unw P (%) | LogReg-Unw R (%) | LogReg-Unw F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `<delete>` | 2,432 | 81.78 | 45.97 | 58.86 | 70.65 | **79.48** | **74.81** |
| `/S/` | 1,868 | 97.10 | 91.43 | **94.18** | 93.37 | 94.27 | 93.82 |
| `/D/` | 1,757 | 92.91 | 88.05 | 90.41 | 89.80 | 94.25 | **91.97** |
| `/AX/` (schwa) | 1,016 | 70.83 | 59.74 | 64.82 | 65.74 | 76.48 | **70.70** |
| `/T/` | 401 | 56.95 | 62.34 | 59.52 | 65.38 | 55.11 | **59.81** |
| `/AO/` | 398 | 70.30 | 58.29 | 63.74 | 67.06 | 70.60 | **68.79** |
| `/R/` | 391 | 35.53 | 59.34 | **44.44** | 43.56 | 40.66 | 42.06 |
| `/B/` | 233 | 72.33 | 78.54 | 75.31 | 73.39 | 78.11 | **75.68** |
| `/EH/` | 223 | 54.75 | 43.95 | 48.76 | 57.51 | 49.78 | **53.37** |
| `/IY/` | 208 | 82.84 | 67.31 | **74.27** | 72.64 | 74.04 | 73.33 |
| `/F/` | 172 | 72.08 | 82.56 | **76.96** | 71.28 | 80.81 | 75.75 |
| `/AA/` | 156 | 46.81 | 56.41 | **51.16** | 47.19 | 53.85 | 50.30 |

### Table S15. Complete LOLO-24 Primary Statistical Families (Companion to Main Table 7; `statistical_hypothesis_families.csv`)

Complete Family 1 (6 Stage 1 contrasts) and Family 2 (all 9 fixed-gate accuracy contrasts for class-weighted Stage 2 classifiers; Main Table 7 shows 7 selected rows of Family 2). All 40 tests including Exploratory Families 3–4 are archived in `statistical_hypothesis_families.csv`.

| Family | Contrast | Diff. (pp) | 24-Spk. 95% CI | 6-L1 95% CI | Spk. wins | L1 wins | Nominal $p$ | Holm $p$ |
| --- | --- | ---: | --- | --- | :---: | :---: | ---: | ---: |
| Family 1 (S1 F1) | `C3 - Raw CTC` | +19.39 | [+16.6, +22.3] | [+15.1, +24.4] | 24/24 | 6/6 | <.0001 | <.0001 |
| Family 1 (S1 F1) | `C3 - C0` | +0.97 | [+0.09, +1.84] | [+0.39, +1.86] | 17/24 | 6/6 | .0126 | .0144 |
| Family 1 (S1 F1) | `C3 - C1` | +0.74 | [+0.28, +1.25] | [+0.43, +1.16] | 19/24 | 6/6 | .0011 | .0044 |
| Family 1 (S1 F1) | `C3 - C2` | +0.62 | [+0.13, +1.15] | [+0.38, +0.96] | 19/24 | 6/6 | .0025 | .0075 |
| Family 1 (S1 F1) | `C3 - C1+SA` | +0.39 | [-0.13, +0.89] | [+0.05, +0.85] | 16/24 | 5/6 | .0072 | .0144 |
| Family 1 (S1 F1) | `C3 - LR-C3` | +2.96 | [+2.06, +3.91] | [+2.22, +3.80] | 22/24 | 6/6 | <.0001 | <.0001 |
| Family 2 (S2 Wt.) | `LR-C3 - Raw CTC` | +47.74 | [+43.0, +53.4] | [+41.5, +56.7] | 24/24 | 6/6 | <.0001 | <.0001 |
| Family 2 (S2 Wt.) | `LR-C3 - Prior` | +9.93 | [+6.81, +13.2] | [+5.48, +14.2] | 21/24 | 6/6 | <.0001 | .0001 |
| Family 2 (S2 Wt.) | `LR-C3 - C3` | +1.56 | [+0.33, +2.71] | [+0.14, +2.73] | 15/24 | 4/6 | .0516 | .1032 |
| Family 2 (S2 Wt.) | `LR-C3 - C1+SA` | +1.25 | [+0.39, +2.14] | [+0.74, +1.65] | 17/24 | 6/6 | .0309 | .0926 |
| Family 2 (S2 Wt.) | `C3 - C0` | +7.62 | [+5.89, +9.08] | [+5.41, +9.44] | 21/24 | 6/6 | <.0001 | <.0001 |
| Family 2 (S2 Wt.) | `C1+SA - C1` | +1.81 | [+1.26, +2.33] | [+1.26, +2.20] | 21/24 | 6/6 | .0004 | .0017 |
| Family 2 (S2 Wt.) | `C3 - C1+SA` | -0.30 | [-1.06, +0.52] | [-1.12, +0.70] | 11/24 | 3/6 | .7380 | .7380 |
| Family 2 (S2 Wt.) | `C3 - Raw CTC` | +46.19 | [+41.22, +52.21] | [+39.78, +55.59] | 24/24 | 6/6 | <.0001 | <.0001 |
| Family 2 (S2 Wt.) | `C3 - Target-Prior` | +8.37 | [+5.42, +11.64] | [+4.69, +12.90] | 20/24 | 6/6 | .0002 | .0008 |

---

## Appendix S-D: Threshold Optimization, Calibration, and Alignment Robustness

### Table S6. Exploratory 7-Speaker Automatic-MFA LOSO Per-Speaker Splits, Stage 2 Vocabulary Audit, & `C3` Results (`supplementary_tables/raw_mfa_7spk_loso_by_speaker.csv`, `supplementary_tables/raw_mfa_7spk_paired_stats.csv`, `supplementary_tables/provenance_manifest.json`)

**Split & Stage 2 Vocabulary Audit (`raw_mfa_7spk_stage2_vocab_audit`):** Each of the seven LOSO folds uses **5 training speakers, 1 validation speaker, and 1 test speaker** (disjoint speakers verified in `supplementary_tables/speaker_overlap_verification.csv`; distinct from the 20-speaker primary LOLO-24 training pools, which cover all 40 classes with zero OOV test errors). Each Stage 2 fold trains on its fold-specific training-error vocabulary (`id2l = sorted(train_error_labels)`, zero zero-support class weights): **5/7 folds** (`HQTV`, `PNV`, `TXHC`, `YDCK`, `YKWK`) cover all 40 diagnostic classes, while **2/7 folds** (`TLV` with `val=THV`, and `THV` with `val=TLV`) cover 39 training classes (missing `/OY/`). In test evaluation, the single unseen reference error (`1/5,922 = 0.017%`, `/OY/` in test speaker `TLV`) is retained in the test accuracy denominator and scored as incorrect (never dropped). In validation checkpoint selection (`THV` fold, `val=TLV`), the single unseen validation `/OY/` token is mapped to an extra out-of-vocabulary index (`n_classes + i`) and retained inside validation macro-F1 as a zero-F1 class (never dropped). Under uncorrected MFA v1.0.0 (`MFA->MFA`), adding duration and energy (`C0 -> C1`) gave a pooled oracle diagnostic-accuracy gain of `+6.13 pp` for the class-weighted Stage 2 MLP (speaker-mean `+5.41 pp`, `7/7` speakers, exact nominal Wilcoxon $p = 0.0156$, within-family 7-contrast Holm-adjusted $p = 0.1092$).

Slash values show `RawMFA / Human` (rounded to 0.1 pp; $TN_{\mathrm{M}}$ sums to 21,897 across 31,047 records from 924 exact-sequence utterances; 126 longer utterances with pronunciation variants excluded):

| Test (L1) | Val | Utt (Err) | $t_f$ (M/H) | TP/FP/FN$_{\mathrm{M}}$ | S1 F1 | Or. LR | $G_{\mathrm{H}}$ LR | $F1_{\mathrm{diag}}$ |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `HQTV` (Vi) | `PNV` | 129 (1,162) | .50/.50 | 930/670/232 | 67.3/67.9 | 71.1/72.2 | 73.0/74.2 | 49.4/50.4 |
| `PNV` (Vi) | `HQTV` | 136 (886) | .65/.55 | 468/416/418 | 52.9/55.4 | 73.1/72.9 | 75.5/75.5 | 39.2/41.8 |
| `THV` (Vi) | `TLV` | 126 (1,165) | .65/.65 | 767/323/398 | 68.0/68.8 | 70.9/71.2 | 72.5/72.4 | 49.8/49.8 |
| `TLV` (Vi) | `THV` | 137 (1,144) | .55/.50 | 926/609/218 | 69.1/67.0 | 66.5/67.4 | 69.4/70.5 | 47.8/47.2 |
| `TXHC` (Zh) | `YKWK` | 136 (559) | .65/.65 | 292/517/267 | 42.7/42.2 | 59.2/61.5 | 60.6/64.1 | 25.2/27.1 |
| `YDCK` (Ko) | `YKWK` | 134 (452) | .65/.65 | 267/444/185 | 45.9/46.4 | 79.4/80.1 | 80.7/82.2 | 37.5/38.1 |
| `YKWK` (Ko) | `YDCK` | 126 (554) | .75/.80 | 247/249/307 | 47.1/46.4 | 72.6/73.7 | 73.9/76.6 | 34.7/35.5 |

### Table S19. Six Low-Specificity Vietnamese Phones Before (0) vs. After (1) Per-Phone Validation-MCC Threshold Optimization (Relocated from Previous Main Table 17, Panel B; Visualized in Main Figure 6a)

| Phone ($n$ / err.) | ROC-AUC | Spec.$_0$ (%) | Spec.$_1$ (%) | TN$_0$ | TN$_1$ | MCC$_0$ | MCC$_1$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `/DH/` (599 / 427) | 0.601 | 0.00 | 86.63 | 0 | 149 | 0.000 | **0.219** |
| `/Z/` (666 / 353) | 0.740 | 0.00 | 58.47 | 0 | 183 | 0.000 | **0.407** |
| `/TH/` (148 / 68) | 0.821 | 6.25 | 67.50 | 5 | 54 | 0.172 | **0.484** |
| `/JH/` (124 / 84) | 0.755 | 5.00 | 77.50 | 2 | 31 | 0.186 | **0.293** |
| `/OW/` (332 / 48) | 0.820 | 12.32 | 86.62 | 35 | 246 | 0.141 | **0.347** |
| `/ZH/` (24 / 15) | 0.859 | 0.00 | 0.00 | 0 | 0 | 0.000 | 0.000 |

### Table S20. Interval-Boundary Perturbation Sensitivity on Unaltered Recordings and Matched 528-Utterance Raw MFA vs. Human Evaluation (Relocated from Previous Main Table 18; Visualized in Main Figure 6b; `supplementary_tables/boundary_perturbation_overall.csv`, `supplementary_tables/boundary_perturbation_by_op.csv`)

Five-seed mean $\pm$ SD with fresh three-encoder inference on 600 unaltered Vietnamese recordings and matched 528 exact-sequence utterances on frozen archived `C3` checkpoints (rates in %). Stage 1 is re-evaluated under each perturbed condition, yielding condition-specific `TR` and `Cond. S2`. For the four five-seed perturbation rows (`Jitter ±10/20/40 ms` and `Shift ±20 ms`), `E2E = Cond. S2 × TR / N_err` is computed per seed before averaging across the five seeds, `TR` reports the rounded across-seed mean true-rejection count, and `S1 F1` displays across-seed mean $\pm$ SD; `0 ms` and the two `528 utt.` rows are single runs. `Orac. S2` holds all `5,061` (600-utt.) or `4,357` (528-utt.) reference errors fixed.

| Condition | S1 F1 | FPR | $TR$ | Orac. S2 | Cond. S2 | E2E | Sub. S2 | Del. S2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 ms (reprod., 600 utt.) | 62.27 | 18.23 | 3,573 | 51.14 | 53.34 | 37.66 | 61.64 | 38.23 |
| Jitter $\pm 10$ ms | 61.80 $\pm$ 0.12 | 18.84 | 3,577 | 51.06 | 53.21 | 37.61 | 60.77 | 39.48 |
| Jitter $\pm 20$ ms | 60.77 $\pm$ 0.14 | 20.47 | 3,601 | 49.93 | 51.81 | 36.87 | 58.07 | 40.35 |
| Shift $\pm 20$ ms | 61.17 $\pm$ 0.13 | 19.81 | 3,590 | 49.65 | 51.41 | 36.47 | 58.71 | 38.16 |
| Jitter $\pm 40$ ms | 57.42 $\pm$ 0.15 | 26.29 | 3,688 | 45.99 | 47.26 | 34.44 | 50.51 | 41.15 |
| 528 utt.: Human `annotation/` | 62.19 | 18.27 | 3,076 | 50.98 | 53.09 | 37.48 | 61.47 | 38.06 |
| 528 utt.: Raw MFA `textgrid/` | 62.03 | 18.55 | 3,082 | 50.24 | 52.34 | 37.02 | 60.16 | 38.22 |

---

## Appendix S-E: Guarded Routing, Normalization Provenance, and Historical vs. Refit / Replay Audit

### Table S7. Five Purposively Selected Offline Vietnamese Diagnostic Traces and Author-Written Illustrative Renderings (Expanded with Relocated Previous Main Table 21)

*Note:* All five traces come from offline held-out test predictions (not live audio capture). Renderings are **author-written illustrations** showing intended route behavior, **not evaluated LLM outputs**.

1. **Correct substitution (`TLV a0108 #17`, 40 ms, ref `DH->D` sub):** CTC=`/DH/` (miss); $s=0.857 \ge 0.55$; `C3 MLP-Bal`=`/D/` (0.75). `P0–P3`, `P4a` (0.50), `P4b` ($\tau_f^*=0.30$) $\to$ `articulatory`. *Author illustration:* "Target /DH/ may have been realized as a stop-like [d]; place the tongue tip lightly between the teeth, maintain continuous airflow, and keep the vocal folds vibrating."
2. **Correct cluster deletion (`TLV a0271 #21`, 30 ms, ref `T->del`):** CTC=`/T/` (miss); $s=0.765 \ge 0.55$; `C3 MLP-Bal`=`<delete>` (0.70) $\to$ `basic_deletion`.
3. **Wrong S2 / low score (`THV b0422 #4`, 80 ms, ref `AH1->OW` sub):** CTC=`/W/`; $s=0.703 \ge 0.65$; `C3 MLP-Bal`=`/UH/` (0.16, **wrong**). `P0–P3`: `articulatory` (wrong vowel). Both `P4a` (0.50) and `P4b` ($\tau_f^*=0.30$) divert ($0.16 < \tau_{\mathrm{S2}}$) to `cautious_hint` (defer specific vowel claim).
4. **Uncertain S1 miss (`HQTV a0105 #8`, 161 ms, ref `S->SH` sub):** CTC=`/SH/`; $s=0.496 < 0.50$ (miss); offline S2=`/SH/` (0.999, bypassed). `P0`: `none`; `P1–P4` ($\delta=0.05$): `cautious_hint`.
5. **Zero-specificity FP with offline S2 (`PNV a0006 #23`, 60 ms, ref `DH` match):** CTC=`/N/`; $s=0.951 \ge 0.60$ (**FP**); offline S2: `MLP-Bal=/N/ (0.51)`, `LR-Bal=/N/ (0.61)`, `MLP-Unw=/D/ (0.42)`, `LR-Unw=/D/ (0.31)`. `P0–P3` emits a false substitution; `P4a` (0.50) and `P4b` ($\tau_f^*=0.50$ for `LR-Unw`) divert `LR-Unw` (0.31) to `cautious_hint` (`P4a` also diverts `MLP-Unw`, 0.42), while per-phone threshold optimization prevents the Stage 1 false flag itself.

### Table S21. Provenance Audits: Six Malformed TextGrid Canonical Targets and Raw CTC Normalization Sensitivity (`malformed_labels_routing_audit.csv`, `raw_ctc_normalization_sensitivity.csv`)

#### Panel A: Six single-occurrence malformed raw TextGrid canonical strings (0.005% of 122,311 records; all `match` rows, 0 reference errors)

| Speaker (L1) | Utterance `#idx` | Raw target | Ref. op | $s_i$ / $t_f$ | S1 flagged | Offline `LR-Unw` ($c_i^{(2)}$) | `P4b` route (baseline) | With canonical guard |
| --- | --- | --- | --- | --- | :---: | --- | --- | --- |
| `ABA` (Ar) | `arctic_a0025 #21` | `er)` | match | 0.5852 / 0.60 | 0 | `r` (0.5252) | `cautious_hint` | `cautious_hint` |
| `BWC` (Zh) | `arctic_a0434 #29` | `d_` | match | 0.8919 / 0.60 | 1 | `<delete>` (0.9438) | `basic_deletion` | `cautious_hint` |
| `TXHC` (Zh) | `arctic_b0418 #37` | `w\`` | match | 0.6700 / 0.75 | 0 | `<delete>` (0.6030) | `none` | `none` |
| `TXHC` (Zh) | `arctic_b0488 #38` | `v\`\`` | match | 0.7774 / 0.75 | 1 | `<delete>` (0.8686) | `basic_deletion` | `cautious_hint` |
| `HJK` (Ko) | `arctic_a0104 #4` | `z_` | match | 0.8460 / 0.70 | 1 | `<delete>` (0.4689) | `cautious_hint` | `cautious_hint` |
| `ERMS` (Es) | `arctic_a0097 #3` | `y_` | match | 0.8149 / 0.70 | 1 | `dʒ` (0.9998) | `articulatory` | `cautious_hint` |

Adding a canonical-inventory guard ($p_i \notin \mathcal{P} \to \mathrm{cautious\_hint}$) removes all three malformed specific routes (`20,361 -> 20,358`), shifting `P4b` valid specific precision by `+0.005 pp` (`35.72% -> 35.73%`) with unchanged coverage (`39.47%`) and review reach (`66.36%`). Zero malformed records appear in the 120-record rendering audit.

#### Panel B: Raw CTC broad-symbol normalization sensitivity (distinct from malformed records above)

| Population ($N$) | Mismatch Flag Rule | TP | FP | FN | TN | Error F1 (%) | FAR (%) | FRR (%) | Flags removed (Err / Match) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| LOLO-24 (122,311) | Historical archived flag | 7,805 | 24,679 | 10,622 | 79,205 | 30.66 | 57.64 | 23.76 | — |
| LOLO-24 (122,311) | Post-mapping comparison | 7,619 | 24,505 | 10,808 | 79,379 | 30.14 | 58.65 | 23.59 | 360 (186 / 174) |
| Viet-4 (20,646) | Historical archived flag | 2,724 | 3,609 | 2,337 | 11,976 | 47.81 | 46.18 | 23.16 | — |
| Viet-4 (20,646) | Post-mapping comparison | 2,664 | 3,593 | 2,397 | 11,992 | 47.08 | 47.36 | 23.05 | 76 (60 / 16) |

### Table S22. Historical Benchmark vs. Fresh 24-Fold Primary Refit and Three-Fold Validation Replay (`lolo24_primary_refit/primary_refit_summary.json`, `lolo24_primary_refit/validation_replay/validation_replay_manifest.json`, `lolo24_primary_refit/validation_replay/validation_threshold_objectives.csv`)

#### Panel A: Full-corpus (122,311 records) aggregate comparison (`C3` Stage 1 MLP + `LR-Unw` Stage 2, policy `P4b`)

*Distinction:* The fresh refit reproduced the archived Stage 1 confusion counts and numerical thresholds across all 24 folds. In the separate historical 120-record feedback sample, all 120 Stage 1 scores agreed to four decimal places, all 120 Stage 1 flags matched exactly, and all 80 historically flagged Stage 2 labels agreed (`117/120` routing outcomes; `120/120` with archived cutoffs). The number of exact Stage 2 labels among flagged reference errors was `8,238` in the fresh refit versus `8,234` historically (with `11,189` flagged reference errors in each run), independent of `P4b` cutoffs; however, full record-level identity of the historical and refit detection gates cannot be established across the corpus because the original historical per-record predictions are unavailable. Separately, the larger shift in `P4b` specific routing (`7,335/20,707` vs. `7,273/20,361`) reflects lower fresh refit cutoffs on three speakers (`ABA`, `HQTV`, `PNV`). Applying the archived cutoffs to unchanged refit scores moves routing closely toward historical totals (`7,270/20,357`, `11,175` match FPs) without eliminating the small pre-routing Stage 2 label difference or resolving the underlying Stage 2 reproducibility differences.

| Quantity | Historical Benchmark (Main Tables 5 & 15) | Fresh 24-Fold Refit (refit cutoffs) | Fresh Refit + Archived Cutoffs (sensitivity) |
| --- | ---: | ---: | ---: |
| Stage 1 confusion (`TP / FP / FN / TN`) | `11,189 / 15,094 / 7,238 / 88,790` | `11,189 / 15,094 / 7,238 / 88,790` (exact aggregate counts; 24/24 thresholds match) | `11,189 / 15,094 / 7,238 / 88,790` |
| Fixed-gate exact Stage 2 labels (of 11,189) | 8,234 | 8,238 | 8,238 |
| `P4b` total specific routes | 20,361 | 20,707 | 20,357 |
| `P4b` valid specific diagnoses | 7,273 (35.72% P / 39.47% Cov) | 7,335 (35.42% P / 39.81% Cov) | 7,270 (35.71% P / 39.45% Cov) |
| `P4b` false specific alarms on matches | 11,176 | 11,373 | 11,175 |

#### Panel B: Three-fold validation replay on speakers with differing `P4b` cutoffs (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, RTX 4050)

| Test speaker (Val speaker) | Historical $\tau_f^*$ | Fresh refit $\tau_f^*$ | Replay $\tau_f^*$ | Replay top-2 val $F1_{\mathrm{sel}}$ gap (pp) | Max held-out S1 diff | Max held-out S2 diff | Fresh test verified? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `ABA` (`SKA`, 5,069 val rows) | 0.60 | 0.50 | 0.60 | 0.0934 | 0.0 | 0.0944 | False (0/3 folds) |
| `HQTV` (`PNV`, 5,159 val rows) | 0.40 | 0.30 | 0.30 | 0.0608 | 0.0 | 0.0427 | False (0/3 folds) |
| `PNV` (`HQTV`, 5,162 val rows) | 0.50 | 0.30 | 0.50 | 0.0398 | 0.0 | 0.0309 | False (0/3 folds) |

*Limitation:* Historical learned per-record LOLO-24 predictions, earliest training membership logs, and original validation scores were unavailable; 0/3 replay folds matched the fresh refit's Stage 2 scores within tolerance (whereas Stage 1 held-out scores matched identically at `0.0`). The underlying cause of the historical Stage 2 cutoff differences therefore remains unresolved.

---

## Appendix S-F: Exploratory Automated Rendering Audit, Masking Follow-Up, and Artifact Provenance

### Table S11. Detailed Metrics for the Exploratory 120-Record Automated Rendering Audit (Full Companion to Main Section 5.7 & Figure 8; Incorporates Previous Main Table 22)

The audit evaluates the same outcome-balanced sample of 120 historical `P4b` targets (80 reference errors, 40 reference matches; 6 strata of 20 across 7 speakers) for all four pipelines (`F-TXT`, `F-CTC`, `F-STR`, `F-DET`). These counts describe selected automated rules on this constructed sample and do not measure independent human-rated phonetic accuracy or pedagogical effectiveness.

#### A. Headline counts (previous Main Table 22) and specific diagnosis P/R/F1

*Metric definitions and denominators:* **Specific claims** count outputs with `claimed_status` in `{substitution, deletion}` (`0` for `F-TXT`, `51` for `F-CTC`, `60` for `F-STR` and `F-DET`); **abstentions** count `claimed_status == uncertain` (`120`, `0`, `40`, `40`); **match statuses** count `claimed_status == match` (`0`, `69`, `20`, `20`). **Specific precision** divides exact diagnoses by each pipeline's emitted specific claims (`N/A` for `F-TXT` with `0/0` claims; `9/51 = 17.65%` for `F-CTC`; `40/60 = 66.67%` for `F-STR` and `F-DET`), **specific recall** divides exact diagnoses by all **80 reference errors** (`0/80 = 0.00%`, `9/80 = 11.25%`, `40/80 = 50.00%`, `40/80 = 50.00%`), and **specific F1** is computed directly from counts as $\frac{2 \times \text{exact diagnoses}}{\text{specific claims} + 80\text{ ref. errors}}$ (giving `0.00%` for `F-TXT`, `13.74%` for `F-CTC`, and `57.14%` for `F-STR` and `F-DET`, matching the harmonic mean wherever precision and recall are both defined; Table S14B). Across the 40 upstream-failure errors in `S3` and `S5`, both `F-STR` and `F-DET` recovered `0/40` exact diagnoses.

| Outcome / Metric | Denominator / Eligible | F-TXT | F-CTC | F-STR | F-DET |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact diagnoses on reference errors | 80 ref. errors | 0 (0.00%) | 9 (11.25%) | 40 (50.00%) | 40 (50.00%) |
| Specific claims / abstentions / match statuses | 120 records | 0 / 120 / 0 | 51 / 0 / 69 | 60 / 40 / 20 | 60 / 40 / 20 |
| Specific precision (denom.: emitted specific claims) | 0 / 51 / 60 / 60 claims | N/A | 17.65% (9/51) | 66.67% (40/60) | 66.67% (40/60) |
| Specific recall / F1 (recall denom.: 80 ref. errors) | 80 ref. errors | 0.00% / 0.00% | 11.25% / 13.74% | 50.00% / 57.14% | 50.00% / 57.14% |
| False specific claims on reference matches | 40 ref. matches | 0 (0.00%) | 16 (40.00%) | 10 (25.00%) | 10 (25.00%) |
| Any intervention on reference matches | 40 ref. matches | 1 (2.50%) | 16 (40.00%) | 30 (75.00%) | 30 (75.00%) |
| Review reach in `S5` (missed/borderline errors) | 20 `S5` errors | 3 (15.00%) | 6 (30.00%) | 10 (50.00%) | 10 (50.00%) |
| False matches on reference errors (`M9b`) | 80 ref. errors | 0 (0.00%) | 45 (56.25%) | 10 (12.50%) | 10 (12.50%) |
| False matches in `S5` (`M9c`) | 20 `S5` errors | 0 (0.00%) | 14 (70.00%) | 10 (50.00%) | 10 (50.00%) |
| Routing and targeted lexical rules passed (`M10b`) | 120 records | 114 (95.00%) | 119 (99.17%) | 116 (96.67%) | 120 (100.00%) |

#### B. Complete fixed-denominator metrics and `F-STR` minus `F-CTC` paired contrasts

Paired item-bootstrap 95% CIs (10,000 draws) and exact two-sided McNemar $p$-values with Holm adjustment across the three LLM contrasts per metric; seven-speaker cluster intervals and Clopper–Pearson marginal intervals are provided in the CSVs.

| Metric | $N$ | F-TXT | F-CTC | F-STR | F-DET | STR $-$ CTC, pp [95% CI] | Holm $p$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Strict JSON validity | 120 | 120 (100.00%) | 120 (100.00%) | 120 (100.00%) | 120 (100.00%) | +0.00 [+0.00, +0.00] | 1 |
| 2. Schema compliance (5 keys) | 120 | 120 (100.00%) | 120 (100.00%) | 120 (100.00%) | 120 (100.00%) | +0.00 [+0.00, +0.00] | 1 |
| 3. Target-phone correctness | 120 | 120 (100.00%) | 119 (99.17%) | 119 (99.17%) | 120 (100.00%) | +0.00 [+0.00, +0.00] | 1 |
| 4. Exact target, operation and observed label (errors) | 80 | 0 (0.00%) | 9 (11.25%) | 40 (50.00%) | 40 (50.00%) | +38.75 [+26.25, +51.25] | 6.706e-07 |
| 4a. S1: upstream-correct substitution | 20 | 0 (0.00%) | 5 (25.00%) | 20 (100.00%) | 20 (100.00%) | +75.00 [+55.00, +90.00] | 0.0001221 |
| 4b. S2: upstream-correct deletion | 20 | 0 (0.00%) | 0 (0.00%) | 20 (100.00%) | 20 (100.00%) | +100.00 [+100.00, +100.00] | 5.722e-06 |
| 5. 3-way error-type alignment (all) | 120 | 0 (0.00%) | 42 (35.00%) | 57 (47.50%) | 57 (47.50%) | +12.50 [-0.83, +25.83] | 0.08644 |
| 6. Structured-field evidence consistency | 120 | 120 (100.00%) | 119 (99.17%) | 119 (99.17%) | 120 (100.00%) | +0.00 [+0.00, +0.00] | 1 |
| 7a. Rule-detected unsupported phone (JSON) | 120 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | +0.00 [+0.00, +0.00] | 1 |
| 7b. Observed-field or selected lexical flag | 120 | 0 (0.00%) | 0 (0.00%) | 3 (2.50%) | 0 (0.00%) | +2.50 [+0.00, +5.83] | 0.75 |
| 7c. Observed-field or lexical flag (P4b cautious) | 40 | 0 (0.00%) | 0 (0.00%) | 3 (7.50%) | 0 (0.00%) | +7.50 [+0.00, +17.50] | 0.75 |
| 8a. False specific claims on matches (S4+S6) | 40 | 0 (0.00%) | 16 (40.00%) | 10 (25.00%) | 10 (25.00%) | -15.00 [-35.00, +7.50] | 0.2632 |
| 8b. Any intervention on matches (S4+S6) | 40 | 1 (2.50%) | 16 (40.00%) | 30 (75.00%) | 30 (75.00%) | +35.00 [+15.00, +52.50] | 0.002577 |
| 8c. S4: Stage 1 FP matches | 20 | 0 (0.00%) | 8 (40.00%) | 10 (50.00%) | 10 (50.00%) | +10.00 [-25.00, +45.00] | 0.7744 |
| 8d. S6: Stage 1 TN matches | 20 | 0 (0.00%) | 8 (40.00%) | 0 (0.00%) | 0 (0.00%) | -40.00 [-60.00, -20.00] | 0.02344 |
| 9a. S5: Missed/borderline review reach | 20 | 3 (15.00%) | 6 (30.00%) | 10 (50.00%) | 10 (50.00%) | +20.00 [-15.00, +50.00] | 0.75 |
| 9b. False match on reference errors | 80 | 0 (0.00%) | 45 (56.25%) | 10 (12.50%) | 10 (12.50%) | -43.75 [-56.25, -31.25] | 6.216e-08 |
| 9c. S5: False match on missed/borderline errors | 20 | 0 (0.00%) | 14 (70.00%) | 10 (50.00%) | 10 (50.00%) | -20.00 [-50.00, +15.00] | 0.3877 |
| 10a. Structured-field routing compliance | 120 | 114 (95.00%) | 119 (99.17%) | 119 (99.17%) | 120 (100.00%) | +0.00 [+0.00, +0.00] | 1 |
| 10b. Structured routing and selected lexical checks | 120 | 114 (95.00%) | 119 (99.17%) | 116 (96.67%) | 120 (100.00%) | -2.50 [-5.83, +0.00] | 0.5 |

#### C. Conditional metrics (passes / eligible)

| Metric | F-TXT | F-CTC | F-STR | F-DET |
| --- | ---: | ---: | ---: | ---: |
| 11. Expected status and literal JSON `null` observed phone | 120/120 (100.00%) | 69/69 (100.00%) | 60/60 (100.00%) | 60/60 (100.00%) |
| 12. Rule-detected uncertainty-marker compliance | 120/120 (100.00%) | 0/0 (N/A) | 39/40 (97.50%) | 40/40 (100.00%) |

### Table S23. Post-Hoc 40-Case Masked-Candidate Follow-Up and Historical-vs.-Refit Manifest Link (`supplementary_tables/masked_candidate_summary.csv`, `lolo24_primary_refit/historical_feedback_refit_comparison.csv`)

#### Panel A: Paired masking comparison on all 40 cautious-route `F-STR` records (top-3 CTC candidates removed)

| Metric ($n=40$ pairs) | Archived `F-STR` | Masked `F-STR` | Diff. (pp) | Item 95% CI | 7-Spk. 95% CI | Exact nominal $p$ |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Selected route lexical/label flag | 3/40 (7.5%) | 0/40 (0.0%) | -7.5 | [-17.5, 0.0] | [-13.64, -2.27] | 0.250 |
| Joint structured + selected lexical compliance | 37/40 (92.5%) | 40/40 (100.0%) | +7.5 | [0.0, +17.5] | [+2.27, +13.64] | 0.250 |
| Structured-field routing compliance | 40/40 (100.0%) | 40/40 (100.0%) | 0.0 | [0.0, 0.0] | [0.0, 0.0] | 1.000 |
| Rule-detected uncertainty marker | 39/40 (97.5%) | 37/40 (92.5%) | -5.0 | [-15.0, +5.0] | [-11.36, 0.0] | 0.625 |
| Strict JSON validity | 40/40 (100.0%) | 40/40 (100.0%) | 0.0 | [0.0, 0.0] | [0.0, 0.0] | 1.000 |

*Semantic caveat:* In `AUDIT_041` (*history*, `/R/->/AO/`), masked `F-STR` still called target `/R/` a vowel despite passing all narrow routing and lexical checks; payload still contained `vowel=0.56` as its leading model-derived speech attribute, and the exact causal source remains unresolved.

#### Panel B: Historical audit manifest link to fresh primary refit (`lolo24_primary_refit/historical_feedback_refit_comparison.csv`)

- **Agreement:** All 120 Stage 1 scores agreed to four decimal places, all 120 Stage 1 flags and thresholds matched exactly, and all `80/80` historically flagged Stage 2 labels agreed between the historical audit manifest and the fresh Protocol A refit (`lolo24_primary_refit/historical_feedback_refit_comparison.csv`).
- **Route differences:** `117/120` routes agreed; `AUDIT_041`, `AUDIT_042`, and `AUDIT_068` shifted from `cautious_hint` to `articulatory` solely under the lower fresh refit `P4b` cutoffs. All rendering evaluations in Main Section 5.7 and Table S11 remain anchored to the historical manifest and its original routes. Verbatim prompts, JSONL outputs (`360` LLM + `120` deterministic + `40` masked), and provenance hashes are archived in `supplementary_tables/option_b_v2_120_outputs.jsonl`, `fdet_120_deterministic_outputs.jsonl`, `masked_candidate_40_outputs.jsonl`, `option_b_v2_120_run_metadata.json`, `masked_candidate_40_provenance.json`, and `failure_case_examples.json`.
