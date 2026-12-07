<div align="center">

# Structured Acoustic–Phonetic Evidence for Target-Phone Substitution and Deletion Diagnosis in Prompted L2 English

**Public Reproducibility Archive & Electronic Supplementary Material (Online Resource 1)**  
*Multimedia Tools and Applications* (Springer Nature; manuscript under review) · Project `TSV2026-123` · Manuscript `MTAP-D-26-05283`

[![Release](https://img.shields.io/badge/Release-v1.0.3-1f883d?style=flat-square)](https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic/releases/tag/v1.0.3)
[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-0969da?style=flat-square)](LICENSES/MIT.txt)
[![Derived Data: CC BY-NC 4.0](https://img.shields.io/badge/Derived_Data-CC_BY--NC_4.0-d97706?style=flat-square)](LICENSES/CC-BY-NC-4.0.txt)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square)](#quickstart-reproduce-cached-audits--figures)
[![Checksums](https://img.shields.io/badge/SHA--256-Verified-2da44e?style=flat-square)](SHA256SUMS.txt)

**Anh Khoa Le · Tan Pham · Gia Huy Ho · Hai Thanh Nguyen\***  
College of Information and Communication Technology, Can Tho University, Can Tho, Vietnam  
\*Correspondence: `nthai.cit@ctu.edu.vn`

[Overview](#system-overview) · [Key Findings](#key-empirical-findings-lolo-24--122311-target-records) · [Visual Gallery](#visual-results-gallery) · [Quickstart](#quickstart-reproduce-cached-audits--figures) · [Inventory & Exclusions](#complete-inventory-release-v103-assets--explicit-exclusions) · [Limitations](#scope-of-cached-verification--preserved-limitations) · [Citation](#citation)

</div>

---

## System Overview

Prompted read-aloud pronunciation practice provides a known canonical transcript before the learner speaks, enabling two separable diagnostic questions at each aligned target phone: **(1) does the realization warrant review (Stage 1 error detection)?** and **(2) if flagged, which substitution phone or `<delete>` best explains the acoustic evidence (Stage 2 40-class diagnosis)?**

This repository accompanies our controlled empirical study across **all 24 speakers and 6 native-language (L1) groups of L2-ARCTIC** (`122,311` target-phone records, `18,427` human-annotated substitutions/deletions), isolating the marginal value and GPU extraction cost of frozen acoustic–phonetic evidence (`wav2vec 2.0 CTC`, duration/energy, `WavLM`, and 30 continuous speech attributes), two-stage vs. single-stage 41-class trade-offs, calibration and alignment sensitivity, guarded two-step routing (`P4b`), and an exploratory 120-record downstream rendering audit (`Qwen2.5-3B-Instruct` vs. deterministic template `F-DET`).

<p align="center">
  <img src="figures_redesigned/Fig1.png" alt="Figure 1: Two-stage acoustic-phonetic diagnostic cascade and guarded routing interface" width="96%"/>
  <br/>
  <em><strong>Figure 1.</strong> Target-aligned two-stage diagnostic cascade, structured acoustic–phonetic feature vector (<code>x_i</code>), score tiers, guarded two-step routing (<code>P4b</code>), and optional downstream renderer interface. Unflagged and borderline segments bypass Stage 2 completely; flagged low-confidence, same-symbol, and generic-<code>err</code> predictions are diverted to <code>cautious_hint</code> with the Stage 2 label withheld from the renderer payload.</em>
</p>

> **Compendium PDF:** Prefer a single typeset document for reading all 6 supplementary appendices (`Tables S1–S23`, `Table S14B`, and `Figures S1–S4`)? Open [`Supplementary_Compendium_MTAP_D_26_05283.pdf`](Supplementary_Compendium_MTAP_D_26_05283.pdf) or its source [`supplementary_tables/SUPPLEMENTARY_TABLES_AND_FIGURES.md`](supplementary_tables/SUPPLEMENTARY_TABLES_AND_FIGURES.md).

---

## Key Empirical Findings (LOLO-24 · 122,311 Target Records)

Rather than claiming universal superiority for a complex cascade, our benchmark reports both **where acoustic–phonetic features help** and **where simpler designs or guards win**:

| Research Question | Controlled Finding on L2-ARCTIC LOLO-24 (24 Speakers, 6 L1s) | Primary Source |
| --- | --- | --- |
| **RQ1 — Evidence value** | Supervised target-indexed CTC (`C0`) lifts pooled Stage 1 F1 from **`30.66%`** (Raw CTC mismatch) to **`49.08%`**; full `C3` reaches **`50.05%`** (`MCC 0.4023`) under target-L1 validation and **`49.41%`** under zero-shot source-only threshold transfer (Protocol B). Duration, energy, and continuous speech attributes drive most Stage 2 gains; unweighted `LR-C3` reaches **`73.59%`** fixed-gate accuracy on the `11,189` flagged reference errors. | `evidence/revision_experiments/` · Table 5–7 |
| **RQ1 — Cost vs. gain** | Omitting the tested WavLM scalar (`C1+SA` vs. `C3`) cuts CUDA-synchronized GPU encoder latency by **`36.4%`** (`103.38` → `65.74 ms/utt`, `946.79M` → `631.34M` params) with small observed differences in Stage 1 F1 (**`-0.39 pp`**, `49.66%` vs. `50.05%`) and class-weighted Stage 2 accuracy (**`+0.31 pp`**, `64.46%` vs. `64.15%`, `p = 0.7380`). | `supplementary_tables/encoder_computational_profile.csv` · Table 8 |
| **RQ2 — Architecture trade-off** | Before routing, a simpler single-stage 41-class linear model (`SS-LR-Unw`) attains **`37.85%`** end-to-end diagnostic F1 versus **`37.12%`** for the two-stage cascade (`2S C3-MLP + LR-Unw`), whereas class-weighted Stage 2 improves rare-class recall at the expense of overall accuracy. | `evidence/revision_experiments/p0_single_stage_vs_cascade.csv` · Table 9–10 |
| **RQ3 — Calibration & MFA** | Validation-only Platt scaling reduces probability miscalibration across all 6 L1s, while per-phone MCC threshold tuning does not outperform global validation-F1 thresholding. Automatic MFA alignment (`7-speaker` LOSO) preserves relative feature ordering with modest sensitivity to boundary drift. | `supplementary_tables/per_l1_and_speaker_ece_calibration.csv` · Table 13–14 |
| **RQ3 — Guarded routing (`P4b`)** | Across all `122,311` targets, `P4b` eliminates all `2,270` same-symbol and `40` generic-`err` specific claims, raises valid specific precision from **`29.46%` → `35.72%`** and error review reach to **`66.36%`**, at the trade-off of lower specific coverage (`42.02%` → `39.47%`) and higher total interventions on reference matches (`14.53%` → `18.02%`). | `supplementary_tables/routing_policy_audit_lolo24.csv` · Table 15 |
| **RQ4 — Exploratory rendering** | On `120` outcome-balanced `P4b` records, frozen `Qwen2.5-3B-Instruct` (`F-STR`) and deterministic template `F-DET` preserve the exact same **`40/80`** correct upstream diagnoses and propagate upstream errors (`0/40` recovered on `S3`/`S5`), while `F-STR` introduces `3/40` cautious-route phone mentions (`0/40` for `F-DET`; post-hoc candidate masking drops rule flags to `0/40`, `p = 0.25`, while semantic errors like `AUDIT_041` persist). | `supplementary_tables/automated_audit_12metrics_summary.csv` · Table 16 |

---

## Visual Results Gallery

All plots below are generated directly from the bundled archived tables and predictions (`code/generate_publication_figures.py` and `code/draw_method_figure.py`).

### Cross-L1 Performance & Architecture Trade-Offs

<p align="center">
  <img src="figures_redesigned/Fig3.png" alt="Figure 3: Cross-L1 LOLO-24 Stage 1 and Stage 2 heatmaps" width="92%"/>
  <br/>
  <em><strong>Figure 3.</strong> LOLO-24 Stage 1 micro-F1 and fixed-gate Stage 2 diagnostic accuracy across all six held-out L1 groups and the pooled 24-speaker cohort (<code>11,189</code> flagged reference errors on common gate <code>G_LOLO,primary</code>).</em>
</p>

<p align="center">
  <img src="figures_redesigned/Fig4.png" alt="Figure 4: Canonical-only/acoustic controls and two-stage vs single-stage comparison" width="92%"/>
  <br/>
  <em><strong>Figure 4.</strong> Controlled comparisons against canonical-only and target-free acoustic baselines (left) and single-stage 41-class versus two-stage cascade operating points across native and validation-thresholded decoding (right).</em>
</p>

### Calibration, Alignment Sensitivity & Exploratory Rendering Audit

<p align="center">
  <img src="figures_redesigned/Fig6.png" alt="Figure 6: Per-phone calibration and boundary perturbation sensitivity" width="92%"/>
  <br/>
  <em><strong>Figure 6.</strong> Per-phone Stage 1 specificity/MCC/AUC calibration profile (left) and sensitivity to interval-boundary jitter, uniform shift, and raw automatic MFA alignment on unaltered Vietnamese recordings (right).</em>
</p>

<p align="center">
  <img src="figures_redesigned/Fig8.png" alt="Figure 8: Exploratory 120-record automated rendering audit" width="92%"/>
  <br/>
  <em><strong>Figure 8.</strong> Exploratory 120-record automated rendering audit comparing transcript-only (<code>F-TXT</code>), raw CTC (<code>F-CTC</code>), structured <code>P4b</code> LLM (<code>F-STR</code>), and deterministic template (<code>F-DET</code>) pipelines across rule metrics and the six diagnostic strata.</em>
</p>

<details>
<summary><strong>Click to expand additional main &amp; supplementary figures (Figures 5, 7, and S1–S4)</strong></summary>

<br/>

<p align="center">
  <img src="figures_redesigned/Fig5.png" alt="Figure 5: Most frequent distinct-symbol substitution error pairs (Viet-4)" width="88%"/>
  <br/>
  <em><strong>Figure 5.</strong> Missed-error rates for the 14 most frequent distinct-symbol substitution pairs in Viet-4 (Raw CTC vs. <code>C3</code>).</em>
</p>

<p align="center">
  <img src="figures_redesigned/Fig7.png" alt="Figure 7: L1 linguistic error profile and cautious-routing margin trade-off" width="88%"/>
  <br/>
  <em><strong>Figure 7.</strong> Per-L1 linguistic reference error profile (left) and borderline cautious-routing margin trade-off between missed-error recovery and reference-match interventions (right).</em>
</p>

<p align="center">
  <img src="supplementary_figures/SFig1_input_preprocessing.jpg" alt="Supplementary Figure S1: Input preprocessing pipeline" width="84%"/>
  <br/>
  <em><strong>Figure S1.</strong> Audio standardization and prompt-to-canonical-phone preprocessing workflow.</em>
</p>

<p align="center">
  <img src="figures_redesigned/SFig2.png" alt="Supplementary Figure S2: Feature block dimensions" width="84%"/>
  <br/>
  <em><strong>Figure S2.</strong> Dimensionality breakdown across feature configurations <code>C0</code> (90d) through <code>C3</code> (130d).</em>
</p>

<p align="center">
  <img src="figures_redesigned/SFig3.png" alt="Supplementary Figure S3: Vietnamese 4-fold speaker boxplots" width="84%"/>
  <br/>
  <em><strong>Figure S3.</strong> Per-speaker Stage 1 precision, recall, and F1 distributions across the four Vietnamese folds.</em>
</p>

<p align="center">
  <img src="figures_redesigned/SFig4.png" alt="Supplementary Figure S4: Paired cluster-bootstrap effect sizes" width="84%"/>
  <br/>
  <em><strong>Figure S4.</strong> Paired cluster-bootstrap 95% confidence intervals for LOLO-24 (24 speakers) and rendering-audit (7 speakers) contrasts.</em>
</p>

</details>

---

## Quickstart: Reproduce Cached Audits & Figures

Use **Python 3.11** and the pinned CPU audit dependencies in [`code/requirements-audit.txt`](code/requirements-audit.txt). Run these commands from the repository root (verify `SHA256SUMS.txt` **before** creating any `runs/` directory):

```bash
git clone https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic.git
cd tsv2026-123-Acoustic-Phonetic
python -m pip install -r code/requirements-audit.txt

# 1. Verify byte-level integrity of every tracked file
python -B code/verify_release_checksums.py

# 2. Re-run all cached statistical, refit, validation-replay, and rendering audits
python -B code/run_experiments.py audit --output-dir runs/viet4
python -B code/audit_raw_ctc_normalization.py --out runs/raw_ctc_normalization_sensitivity.csv
python -B code/audit_lolo24_aggregate_counts.py --tables supplementary_tables --output-dir runs/lolo24
python -B code/audit_lolo24_primary_refit.py --esm-projection --predictions lolo24_primary_refit --tables supplementary_tables --output-dir runs/lolo24_primary_refit
python -B code/audit_lolo24_validation.py --predictions lolo24_primary_refit --validation-replay lolo24_primary_refit/validation_replay --tables supplementary_tables --output runs/lolo24_primary_refit/validation_threshold_objectives.csv
python -X utf8 -B code/evaluate_option_b_automated_audit.py --jsonl supplementary_tables/option_b_v2_120_outputs.jsonl --manifest supplementary_tables/audit_120_records_manifest.csv --out-dir runs/feedback --fig-out runs/feedback/figure8.png
python -B code/run_masked_candidate_ablation.py --baseline supplementary_tables/option_b_v2_120_outputs.jsonl --masked supplementary_tables/masked_candidate_40_outputs.jsonl --results runs/ablation

# 3. Regenerate publication & supplementary figures from bundled plot sources
python -B code/generate_revision_figures.py --cached-only --output-dir runs/figures
python -B code/draw_method_figure.py --output-dir runs/figures_redesigned
python -B code/generate_publication_figures.py --output-dir runs/figures_redesigned
```

> **Font note:** On Linux/headless machines without *Times New Roman*, pass `--font-family "DejaVu Serif"` to `code/generate_publication_figures.py` and `code/draw_method_figure.py`.  
> **Optional feature-cache verification:** Download `meta_classifier_feature_cache.raw_v1.json.gz` from [Release `v1.0.3`](https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic/releases/tag/v1.0.3), decompress it (`gzip -dk meta_classifier_feature_cache.raw_v1.json.gz`, yielding the 264.12 MB JSON with SHA-256 `0cfcfc4257c1de4dce3f5a6c964eec2b8fdea65661b5a6bb0851fbf02ce1e957`), and pass `--feature-cache /path/to/meta_classifier_feature_cache.raw_v1.json` to `code/audit_lolo24_primary_refit.py` to verify the full numeric feature-cache digest and re-run classifier refits without raw audio.

---

## Complete Inventory, Release `v1.0.3` Assets & Explicit Exclusions

To distinguish materials included directly here, optional binary release assets, materials excluded due to third-party licenses/distribution terms, and historical artifacts that are genuinely unavailable, every study component is accounted for below:

| Category | Materials | Status & Access / Reason | Workflows Requiring This Material |
| --- | --- | --- | --- |
| **1. Included in Git repository (`v1.0.3` source tree)** | Original source code (`code/`), cached audit & plotting evaluators, `requirements-*.txt`, hyperparameter/LR configs, all 71 speaker-disjoint split definitions, provenance & model SHA-256 digests (`provenance_manifest.json`), legally distributable derived annotation projection (`data/`), archived Viet-4 predictions (`evidence/`), fresh LOLO-24 refit records & 3-fold validation replay (`lolo24_primary_refit/`), 120-record rendering audit & 40-case masked-candidate ablation artifacts, all supplementary tables (`supplementary_tables/`), publication & supplementary figures (`figures_redesigned/`, `supplementary_figures/`), `Supplementary_Compendium_MTAP_D_26_05283.pdf`, `CITATION.cff`, `LICENSE`/`LICENSES/`, and `SHA256SUMS.txt`. | Publicly distributed directly in this repository (**MIT** for `code/`; **CC BY-NC 4.0** for L2-ARCTIC-derived artifacts). | Checksum audit, Viet-4 & Raw CTC normalization audits, LOLO-24 aggregate count & primary refit verification, 3-fold validation replay verification, 120-record rendering & 40-case masking evaluations, and regeneration of Figures 1 and 3–8 and Supplementary Figures S2–S4. |
| **2. Included as versioned GitHub Release `v1.0.3` binary assets** | (a) `meta_classifier_feature_cache.raw_v1.json.gz` (55.82 MB, SHA-256 `1ff0ded363307a09160214206c08f65e60016444e12715c10a6c7d0d2d8d6170`); (b) `author_trained_small_checkpoints.zip` (17 author-trained MLP `.pt` files including `stage2_C3_TLV.pt`, 1.18 MB, SHA-256 `c160195e42349f067436749a18c0b219ba2c4001a30211ddc850b96675a48135`). | Publicly downloadable from <https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic/releases/tag/v1.0.3> under **CC BY-NC 4.0** (numeric derived features and author-trained small classifiers only; zero raw audio or raw TextGrids). | Feature-cache hash verification (`--feature-cache`), classifier retraining/refit without raw audio extraction, and offline replay of `stage2_C3_TLV.pt` and author-trained downstream MLPs. |
| **3. Excluded due to third-party licensing or distribution terms** | (a) Raw L2-ARCTIC v5.0 WAV recordings and original TextGrid annotations; (b) Third-party pretrained model weights (`facebook/wav2vec2-lv-60-espeak-cv-ft`, `microsoft/wavlm-large`, `mostafaashahin/SA_US_Adult`, and `Qwen/Qwen2.5-3B-Instruct` commit `aa8e72537993ba99e69dfaafa59ed015b17504d1`). | **Not redistributed by the authors** due to third-party redistribution terms and model size. Obtain L2-ARCTIC v5.0 directly from Texas A&M PSI Lab (<https://psi.engr.tamu.edu/l2-arctic-corpus-docs/>, CC BY-NC 4.0) and model weights from Hugging Face under their respective licenses (including the Qwen Research License for Qwen2.5-3B-Instruct); verify digests against `provenance_manifest.json` and `masked_candidate_40_provenance.json`. | Raw waveform feature extraction, automatic MFA forced alignment, Figure 2 waveform regeneration (`--waveform-only`), GPU encoder latency profiling, and generating new LLM responses. |
| **4. Genuinely unavailable historical artifacts (NOT licensing restrictions)** | (a) Original full-corpus historical learned LOLO-24 per-record scores, labels, and routes; (b) earliest historical training-record membership logs; (c) original historical and fresh Stage 2 validation objective scores for `ABA`/`HQTV`/`PNV`; (d) complete historical control-run environment lock and tokenizer hash for the original 120-record Qwen run. | **Not archived during initial historical runs** (genuinely unavailable; *not* withheld for licensing reasons). Preserved transparently as scientific reproducibility limitations alongside the archived aggregate speaker counts, the fresh LOLO-24 refit (`lolo24_primary_refit/`), the 3-fold validation replay, and `masked_candidate_40_provenance.json`. | Establishing full-corpus record-level identity between the historical and fresh Stage 1 gates, and resolving the root cause of the small 3-fold Stage 2 `P4b` cutoff differences (`ABA`, `HQTV`, `PNV`). |

---

## Dual License & Attribution

This repository separates licensing for original author-written code from L2-ARCTIC-derived artifacts so that **MIT is never misleadingly applied to corpus-derived data**:

- **Original source code (`code/`):** [MIT License](LICENSES/MIT.txt).
- **L2-ARCTIC-derived materials (repository data, archived predictions, refit/replay outputs, tables, figures, and Release `v1.0.3` binary assets):** [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt), attributed to Zhao et al. and the L2-ARCTIC v5.0 corpus maintainers (<https://psi.engr.tamu.edu/l2-arctic-corpus-docs/>). See [`LICENSE`](LICENSE) and [`data/corpus_documentation/LICENSE`](data/corpus_documentation/LICENSE).

---

## Scope of Cached Verification & Preserved Limitations

- **What cached verification checks:** Running the commands above verifies archive integrity (`SHA256SUMS.txt`), archived Viet-4 summaries, Raw CTC normalization sensitivity, historical LOLO-24 aggregate speaker counts and routing contingency tables, the fresh 122,311-record LOLO-24 refit and key-based comparison on the 120-record feedback sample, the 3-fold validation replay, the 120-record automated rendering evaluation, the 40-case masked-candidate ablation, and regeneration of Figures 1, 3–8, and Supplementary Figures S2–S4 from bundled plot sources.
- **What cached verification does NOT establish:** Passing the cached evaluators does **not** constitute full end-to-end reproduction from raw waveforms, forced alignment, pretrained encoder extraction, GPU latency profiling, or live LLM inference; those workflows require separately acquiring the third-party inputs in Category 3 above.
- **Preserved scientific and reproducibility limitations:**
  1. **Historical per-record LOLO-24 predictions:** Original full-corpus historical learned LOLO-24 per-record predictions remain unavailable. Although all 24 fold confusion counts and numerical thresholds match and all 120 Stage 1 scores on the feedback sample agreed to four decimal places with all 120 Stage 1 flags matching exactly, full-corpus record-level gate identity cannot be established.
  2. **Three-fold Stage 2 cutoff replay gap:** Small Stage 2 `P4b` cutoff differences on three folds (`ABA`, `HQTV`, `PNV`) between historical runs, the fresh refit, and the 3-fold validation replay remain unresolved because original validation objective scores were not archived.
  3. **Exploratory rendering scope:** All downstream rendering results (`F-TXT`, `F-CTC`, `F-STR`, `F-DET`, and the 40-case masking follow-up) reflect deterministic automated rule checks on 120 outcome-balanced records (and 40 post-hoc cautious cases), not blinded human evaluation of pedagogical quality or learner gains; semantic errors such as `AUDIT_041` (calling `/ɹ/` a vowel) persist even after structural and lexical route checks pass.
  4. **Encoder cost–benefit and detector false-positive floor:** Omitting the tested WavLM scalar (`C1+SA` vs. `C3`) reduces measured GPU encoder extraction latency by `36.4%` (`103.38` → `65.74 ms/utt`) with small observed differences in pooled Stage 1 F1 (`-0.39 pp`, `49.66%` vs. `50.05%`) and class-weighted Stage 2 fixed-gate accuracy (`+0.31 pp`, `64.46%` vs. `64.15%`, Wilcoxon `p = 0.7380`). Across LOLO-24, Stage 1 retains substantial false-positive volume (`50.05%` F1, `14.53%` reference-match FPR), motivating guarded routing (`P4b`).

---

<details>
<summary><strong>Complete Directory &amp; Artifact Manifest (Sections 1–9 · Full ESM Technical Reference)</strong></summary>

<br/>

## Run from a fresh extraction

Use Python 3.11 and the tested direct CPU dependencies in `code/requirements-audit.txt`.
Run these commands at the archive root. The output paths should be new directories.

```text
python -m pip install -r code/requirements-audit.txt
python -B code/verify_release_checksums.py
python -B code/run_experiments.py audit --output-dir runs/viet4
python -B code/audit_raw_ctc_normalization.py --out runs/raw_ctc_normalization_sensitivity.csv
python -B code/audit_lolo24_aggregate_counts.py --tables supplementary_tables --output-dir runs/lolo24
python -B code/audit_lolo24_primary_refit.py --esm-projection --predictions lolo24_primary_refit --tables supplementary_tables --output-dir runs/lolo24_primary_refit
python -B code/audit_lolo24_validation.py --predictions lolo24_primary_refit --validation-replay lolo24_primary_refit/validation_replay --tables supplementary_tables --output runs/lolo24_primary_refit/validation_threshold_objectives.csv
python -X utf8 -B code/evaluate_option_b_automated_audit.py --jsonl supplementary_tables/option_b_v2_120_outputs.jsonl --manifest supplementary_tables/audit_120_records_manifest.csv --out-dir runs/feedback --fig-out runs/feedback/figure8.png
python -B code/run_masked_candidate_ablation.py --baseline supplementary_tables/option_b_v2_120_outputs.jsonl --masked supplementary_tables/masked_candidate_40_outputs.jsonl --results runs/ablation
python -B code/generate_revision_figures.py --cached-only --output-dir runs/figures
python -B code/draw_method_figure.py --output-dir runs/figures_redesigned
python -B code/generate_publication_figures.py --output-dir runs/figures_redesigned
```

The MDD command reconstructs Viet-4 Stage 1 summaries, matched Stage 2 metrics
and the training-only target-prior comparison from archived records. The figure
command regenerates six main figures and three supplementary figures from the
bundled plot sources and the architecture specifications. The feedback command
regenerates the archived feedback rendering plot and evaluates the 360 archived
LLM responses plus 120 deterministic outputs. The publication figure command
generates the current Figures 3–8 and Supplementary Figures S2–S4 in vector PDF
and PNG. The submission uses Times New Roman. On systems without that font, use
`python -B code/generate_publication_figures.py --font-family "DejaVu Serif" --output-dir runs/figures_fallback`.
DejaVu Serif ships with Matplotlib. The method figure automatically selects Times New Roman, Liberation Serif, or DejaVu Serif in that order, and also accepts `--font-family`. The alternative regenerates the
statistical figures from the same data with different font metrics. The per-panel
source columns, denominators and uncertainty are documented in
`FIGURE_REDESIGN_REPORT.md`. The LOLO-24 check reconstructs the reported Main Table 5
statistics from archived per-speaker counts and Main Table 15 rates from archived
route contingency counts. The full-corpus per-record file contains reference
labels and Raw CTC decisions. Historical learned LOLO-24 per-record scores,
labels and routes were unavailable. The fresh targeted refit supplies new
record-level outputs with a separate comparison to the historical counts.
Automatic-MFA and
profiling tables are supplied as recorded results. Replaying the original TLV
checkpoint requires the full working bundle, including its large feature cache
and checkpoint. Training, waveform feature extraction, Figure 2 regeneration,
GPU profiling and new LLM inference require the separately obtained inputs
described below. The paths in the file catalog are relative to the extraction root. File basenames listed under Supplementary Tables refer to `supplementary_tables/`. The checksum manifest lists the SHA-256 of each payload file. Verify it before creating any new run outputs inside the extraction.

The two GPU profiling scripts (`code/run_p0_final_checks.py` and
`code/run_final_routing_and_profiling.py`) are full-working-bundle workflows.
In that layout they read `supplementary/lolo24_stage1_recomputed.csv` and
`supplementary/lolo24_stage2_recomputed.csv` to calculate the historical
performance columns alongside encoder timing. The same two inputs are under
`supplementary_tables/` in the ESM, where `audit_lolo24_aggregate_counts.py`
also supports regenerating them from the archived speaker counts.

## Directory & File Manifest

### 1. Core Provenance, Splits, Vocabularies, Table Map, and Supplementary Compendium
- `Supplementary_Compendium_MTAP_D_26_05283.pdf` — Searchable, typeset supplementary compendium consolidating all six supplementary appendices (Appendices S-A through S-F), all 23 numbered tables (`Tables S1–S23`, plus mathematical metric definitions and zero-denominator conventions in `Table S14B`), all four embedded supplementary figures (`Figures S1–S4`), methodological parameters, and exact ESM artifact paths.
- `EXPERIMENT_TO_TABLE_MAPPING.md` — Complete 1-to-1 manifest mapping Main Tables 1–16 (and Main Figures 1–8) and Supplementary Tables S1–S23 / Figures S1–S4 across Appendices S-A through S-F to exact scripts in `code/` and CSV/JSON files in `ESM_1.zip`.
- `SUPPLEMENTARY_TABLES_AND_FIGURES.md` — Editable Markdown source of the structured six-appendix compendium (`S1–S23`, `S14B`, `Figures S1–S4`). The input preprocessing schematic is `supplementary_figures/SFig1_input_preprocessing.jpg`; Figures S2–S4 are PDF/PNG pairs in `figures_redesigned/`.
- `provenance_manifest.json` — Complete machine-readable specification: exact software package versions, full 64-character SHA-256 weight digests, exact convolutional strides (`[5,2,2,2,2,2,2] = 20.0 ms` at 16 kHz across all three frozen encoders), RMS energy ratio formula, extracted layer specs, unified `gate_provenance` (`G_Viet_arch` 6,414/3,573 = 62.27% F1; `G_Viet_cuda` 6,370/3,552 = 62.15% F1; `G_LOLO_primary` 26,283/11,189 = 50.05% F1, MCC 0.4023), exact offline Stage 2 FP trace (`PNV arctic_a0006 #23`), `P4b` validation threshold-selection specification, 7-speaker automatic-MFA vocabulary/OOV validation & test audit, malformed-label routing audit summary, RTX 4050 encoder profiling methodology & latency variability, Protocol B zero-shot verification (`max |p_B - p_A| = 0.00e+00`), `71/71` speaker-overlap verification summary, and ordered 42-phone / 30-SA / 40-class vocabularies.
- `lolo24_split_manifest.json` — Explicit speaker assignments (train, validation, test, unused) and record/error counts for all 24 LOLO-24 folds.
- `logistic_regression_configurations.csv` — Source-linked solver, weighting, regularization, iteration caps and seeds for reported LR fits. Caps vary by experiment and differ from actual iteration counts.
- `speaker_overlap_verification.csv` — Programmatic speaker-disjointness check across all `71/71` partition definitions (`24` LOLO-24 Protocol A + `4` Vietnamese + `7` automatic-MFA + `6` Protocol B outer + `30` Protocol B inner leave-one-source-L1-out folds; strictly speaker-disjoint, though not prompt-disjoint due to shared CMU ARCTIC prompts).
- `schema_invariance_and_oov_audit.csv` — Programmatic verification that every 20-speaker training pool shares the identical 42-phone / 30-SA schema and yields `0` Stage 2 OOV test errors across all six held-out L1 groups in LOLO-24.
- `malformed_textgrid_labels_audit.csv` & `malformed_labels_routing_audit.csv` — Exact trace of all 6 malformed TextGrid strings (`d_`, `er)`, `v\`\``, `w\``, `y_`, `z_`), confirming all 6/6 are `match` rows (zero errors; all-zero canonical one-hot sub-vector in Stage 1; excluded from Stage 2 training, which uses error records) and auditing their downstream routing on `G_LOLO_primary` (`4/6` flagged; `3/6` reaching specific routes under `P4a`/`P4b`; adding a canonical-validity guard removes all 3 invalid specific routes while shifting `P4b` valid specific precision by `+0.005 pp` from `35.72%` to `35.73%`).

### 2. Full 24-Speaker Per-Fold Results & Complete Threshold Tables
- `lolo24_all_configs_stage1_by_speaker.csv` — Complete 24-speaker Stage 1 metrics for `Raw CTC`, `C0`, `C1`, `C2`, `C1+SA`, `C3`, `LogReg-C3`, and `MLP-Unw-C3`.
- `lolo24_all_configs_stage2_mlp_by_speaker.csv` & `lolo24_stage2_logreg_by_speaker.csv` — Complete 24-speaker Stage 2 metrics across all feature configurations.
- `lolo24_special_baselines_s1_by_speaker.csv` & `lolo24_special_baselines_s2_by_speaker.csv` — Per-speaker Stage 1 and Stage 2 metrics for `Canonical-only` (42d), `Acoustic-CTC-only` (47d), and `Acoustic-Full-TF` (82d).
- `confidence_ctc_baselines_summary.csv`, `confidence_ctc_baselines_by_speaker.csv`, & `confidence_ctc_baselines_paired_stats.csv` — Validation-tuned confidence-based CTC baselines (`s^(1) = 1 - pi_{i,p_i}` and `s^(2) = max_{q!=p_i} pi_{i,q} - pi_{i,p_i}`) on LOLO-24 Protocol A, strictly zero-shot Protocol B, and Vietnamese 4-fold, plus paired 24-speaker bootstrap comparisons against `Raw CTC`, `C0`, and `C3`.
- `viet4_extended_stage1_by_speaker.csv` — Vietnamese 4-fold extended ablation and SA-binarization per-speaker results.
- `all_selected_thresholds_complete.csv` — All `1,116` operating-point entries (1,020 numeric validation thresholds and 96 native argmax entries) (including `search_range`, `step_size`, and `tie_breaking` metadata: `888` core LOLO-24 + `96` confidence-CTC + `84` automatic-MFA 7-speaker LOSO + `48` `P4b` Stage 2 confidence thresholds $\tau_f^*$ across 24 folds $\times$ `{LR-Unw, MLP-Bal}` optimizing validation selective specific-diagnosis F1 over `{0.30, 0.40, 0.50, 0.60, 0.70}`).
- `stage1_per_phone_metrics_lolo24.csv` — Complete 38-target-phone Stage 1 Precision, Recall, F1, MCC, TP/FP/FN/TN, and support across all 24 LOLO-24 speakers for `C3` and `Raw CTC`.
- `encoder_computational_profile.csv` — Real GPU **encoder extraction** computational profile (explicitly excluding MFA alignment, routing, and LLM generation latency; supersedes an earlier un-synchronized profiling run of `49.74 / 102.54 / 164.53 ms/utt` while preserving the same relative overhead ratios) measured on 100 real Vietnamese recordings (398.0 s total audio, NVIDIA RTX 4050 Laptop GPU 6 GB, PyTorch 2.14.1+cu130, FP32, `batch_size=1`, 3 warm-up utterances excluded, model loading excluded, per-utterance `torch.cuda.synchronize()`, sequential per-encoder peak allocated VRAM; Main Table 8):
  - `C0 / C1` (`wav2vec2-eSpeak` only): `315.84M` params, `32.93 ± 8.86 ms/utt` (median `35.81 ms`, IQR `[26.78, 37.10] ms`, RTF `0.0083`, peak VRAM `1,363.3 MB`).
  - `C1+SA` (no WavLM): `631.34M` params, `65.74 ± 17.78 ms/utt` (median `71.70 ms`, IQR `[53.65, 74.16] ms`, RTF `0.0165`, sequential peak VRAM `1,393.2 MB`).
  - `C3` (full w/ WavLM): `946.79M` params, `103.38 ± 26.60 ms/utt` (median `110.95 ms`, IQR `[84.09, 116.54] ms`, RTF `0.0260`, sequential peak VRAM `1,426.6 MB`).
- `protocol_b_nested_oof_thresholds.csv` & `protocol_b_strict_zeroshot_by_speaker.csv` — Strictly zero-shot Protocol B nested 5-fold source-L1 OOF thresholds and per-speaker Stage 1 + zero-shot Stage 2 LogReg-Unw results.

### 3. Complete 40-Class Stage 2 Metrics, 40×40 Confusion Matrices & End-to-End Deletion Audits
- `stage2_per_class_40classes_all_models.csv` — Full 40-class Precision, Recall, and F1 for all 4 Stage 2 models (`MLP/LogReg × Bal/Unw`) across both LOLO-24 and Viet-4.
- `confusion_matrix_40x40_{LOLO-24|Viet-4_arch_gate}_{MLP-Bal|MLP-Unw|LogReg-Bal|LogReg-Unw}.csv` — Eight complete 40×40 observed-phone confusion matrices.
- `stage2_bal_vs_unw_confusion_and_rare.csv` — 2×2 substitution-vs.-deletion summaries, 40-class Macro-F1, and rare-class (`<50` errors) macro-recall.
- `symmetric_grid_operating_points_summary.csv` & `symmetric_grid_operating_points_by_speaker.csv` — Full `Pred`, `TP`, `FP`, `CD`, `S1 F1`, `P_diag`, `R_diag`, and `F1_diag` across identical `[0.05, 0.95]` grids for both Detection-F1 and Diagnostic-F1 tuning.
- `e2e_deletion_metrics.csv` & `e2e_deletion_paired_uncertainty.csv` — True pre-routing End-to-End `<delete>` Precision, Recall, and F1 across all 122,311 LOLO-24 and 20,646 Viet-4 target records (decomposing `FP` into match-origin vs. substitution-origin false deletion alarms), plus 24-speaker paired cluster bootstrap 95% CIs and Wilcoxon tests comparing `2S C3-MLP + LR-Unw` against `SS-LR-Unw`.
- `stage2_same_symbol_predictions_audit.csv` — Exact count of flagged segments on unified `G_LOLO_primary` (`26,283` flagged / `11,189` true errors) where Stage 2 predicts the same normalized symbol as the canonical target (`o_hat_i == p_i`: `8.64%` LR-Unw, `12.09%` MLP-Bal) or generic `err` (`0.15%` LR-Unw, `0.45%` MLP-Bal), motivating the guarded policy in Eq. (6).
- `routing_policy_audit_lolo24.csv` — Quantitative audit of five policy families across six evaluated operating settings (`P0`, `P1`, `P2`, `P3`, `P4a`, `P4b`, Main Table 15) across all `122,311` LOLO-24 records on unified `G_LOLO_primary`, reporting all 7 mutually exclusive outcomes plus BOTH raw normalized-label correctness (`Norm`) and uniform valid specific diagnostic correctness (`Valid`: requiring `y_i = 1`, `o_hat_i = o_i`, and `o_hat_i not in {p_i, err}` across all policies), review reach, match specific false alarms (`14.53% -> 10.76%`), and total match intervention rate (`14.53% -> 18.02%`) for both `LR-Unw` and `MLP-Bal`.

### 4. Calibration, Statistical Families, Sensitivity & Automatic-MFA Audits
- `per_l1_and_speaker_ece_calibration.csv` & `lolo24_stage1_calibration_by_speaker.csv` — Per-L1 pooled and 24-speaker mean 15-bin ECE & Brier scores before/after validation-only Platt scaling, plus per-phone MCC threshold calibration breakdowns.
- `statistical_hypothesis_families.csv` — All `40` paired Wilcoxon tests grouped explicitly into Primary Comparative Families 1–2 (Holm--Bonferroni adjusted) and Exploratory Revision Families 3–4 with both nominal and adjusted p-values and 95% CIs.
- `lolo24_same_symbol_and_shared_anchor_counts_by_l1.csv` & `lolo24_same_symbol_and_non_shared_anchor_sensitivity.csv` — Exact per-L1 same-normalized-symbol counts (`329/5,061` Vietnamese; `1,807/18,427` LOLO-24) and separate Stage 1 + Stage 2 sensitivity audits on unified `G_LOLO_primary` excluding only same-symbol errors (`N=120,504`, S1 F1 `49.28%`, LR-Unw `74.67%`), only shared-anchor ER rows (`N=115,991`, S1 F1 `49.92%`, LR-Unw `75.17%`), or both (`N=114,916`, S1 F1 `49.93%`, LR-Unw `76.70%`).
- `boundary_perturbation_overall.csv` & `boundary_perturbation_by_op.csv` — 5-seed interval-boundary jitter (`±10/20/40 ms`), shift (`±20 ms`), and raw MFA vs. human evaluation on 528 exact-sequence Vietnamese utterances on unaltered recordings.
- `raw_mfa_7spk_duration_audit.csv`, `raw_mfa_7spk_selection_bias_audit.csv`, `raw_mfa_7spk_loso_summary.csv`, `raw_mfa_7spk_loso_by_speaker.csv`, & `raw_mfa_7spk_paired_stats.csv` — Exploratory 7-speaker (3 L1s, 924 exact-sequence matched vs. 126 excluded utterances selection-bias audit, 31,047 records, 5,922 errors; Main Table 14) speaker-disjoint LOSO audit training and testing strictly on uncorrected automatic MFA v1.0.0 intervals vs. human-corrected intervals across configuration-specific Stage 1 (`Cfg. S1`) and matched-gate Stage 2 / E2E evaluations (Oracle 5,922, Human-C3 gate `G_H`, and regime-specific `C3` gate `Reg.-C3`) with 7-speaker paired bootstrap CIs and both nominal and within-family Holm-adjusted p-values.

### 5. Prototype Runtime Alignment Heuristic Parameters (Outside Core L2-ARCTIC Benchmark)
As noted in Section 3.3 of the manuscript, the interactive deployment prototype uses Montreal Forced Aligner v3.3.9 (`english_mfa` v3.1.0 + prompt-derived `custom_mfa.dict`) and a heuristic dynamic-programming CTC-to-canonical span aligner with the following prototype costs (also tabulated in Supplementary Table S14; these costs do **not** enter any L2-ARCTIC benchmark score reported in Section 5):
- Deletion cost: `C_del = 0.95`
- Insertion cost: `C_ins = 0.75`
- Substitution cost: `0.65` for predefined L2 confusion pairs, `1.00` otherwise
- Temporal mismatch penalty: `0.35 * min(0.8, outside_fraction)`
- Display-only binary speech-attribute descriptor cutoff: `tau = 0.5` (all evaluated `C1+SA` / `C3` classifiers consume the 30 continuous ratios).

### 6. Exploratory 120-Record Automated Feedback Audit (`Sections 4.4 & 5.7`, Main Table 16, Figure 8, Supplementary Tables S11 & S23)
- `audit_120_records_manifest.csv` — Fixed 120-record stratified sample (`seed = 2026`, 120 distinct utterances across 7 speakers / 3 L1s: Vietnamese 80, Korean 26, Chinese 14; `0/120` malformed canonical targets; 6 predefined diagnostic-outcome strata × 20 covering `S1` correct sub, `S2` correct del, `S3` wrong/guarded error, `S4` Stage 1 FP match, `S5` missed/borderline error, and `S6` Stage 1 TN match).
- `option_b_v2_120_outputs.jsonl`, `option_b_v2_120_outputs.csv`, `option_b_v2_120_run_metadata.json`, & `fdet_120_deterministic_outputs.jsonl` — Complete 360 deterministic frozen-LLM outputs (`Qwen/Qwen2.5-3B-Instruct`, commit `aa8e72537993ba99e69dfaafa59ed015b17504d1`, `bitsandbytes` NF4 4-bit / `bfloat16` compute, `do_sample=False`, `max_new_tokens=260`) across `F-TXT` (`C1_Transcript_Only`), `F-CTC` (`C2_Raw_Phone_CTC`), and `F-STR` (`C3_Structured_Evidence_P4b`), verbatim system prompt + SHA-256 hash, zero prompt ground-truth key leaks (`0/360`), plus the 120 deterministic template baseline outputs (`F-DET`, no LLM) over the identical `P4b` records.
- `automated_audit_12metrics_summary.csv`, `automated_audit_specific_prf1.csv`, `automated_audit_conditional_m11_m12.csv`, `automated_audit_pairwise_stats.csv`, `automated_audit_stratified_6strata.csv`, `automated_audit_per_item_flags.csv`, `per_speaker_automated_audit.csv`, & `failure_case_examples.json` — Complete 4-pipeline deterministic evaluation (`F-TXT`, `F-CTC`, `F-STR`, `F-DET`; end-to-end specific diagnostic P/R/F1; structured-field vs. joint structured+lexical compliance; route-inconsistent phone scanning across BOTH `diagnosis` and `correction_steps`; Cochran's Q; exact McNemar tests with within-metric Holm adjustment for the three LLM contrasts and a nominal deterministic-template contrast; 10,000-draw item & 7-speaker cluster bootstrap 95% CIs; per-speaker breakdown; and archived UTF-8 failure excerpts for Main Table 16). The release evaluator also exports `automated_audit_prompt_contract.csv` and `automated_audit_sample_integrity.json`. M4 requires a valid exact diagnostic tuple. M11 checks null observed-phone compliance on eligible expected match/uncertain outputs.

Supplementary Table S11 in `SUPPLEMENTARY_TABLES_AND_FIGURES.md` presents the complete automated rendering-audit metrics (including headline counts, all fixed-denominator and conditional checks, and paired F-STR versus F-CTC comparisons), and Table S23 presents the post-hoc 40-case masking follow-up and historical-vs.-refit manifest link. The source CSVs retain marginal intervals and all planned and exploratory contrasts.

### 7. Reproduction scope and files that require separate access

- The scripts under `code/` also document historical experiments. The fresh-extraction commands above are the supported cached workflows. Historical trainers and GPU experiment scripts require the full working bundle and may write derived results, so run those in a disposable copy.
- `raw_ctc_normalization_sensitivity.csv` gives the matched-record change when the Raw CTC flag is recomputed after diagnostic symbol mapping. Historical flags and benchmark values remain as archived.
- Archived Viet-4 validation sweep CSVs and report JSON files record the selected thresholds. The original and LOLO Stage 1 `choose_threshold` procedures compare validation F1 rounded to four decimals, preferring the earliest value of the ascending grid on ties. The P4b cutoff uses validation selective diagnostic F1 rounded to six decimals and a separate grid. Protocol split tables document speaker assignments and do not establish training-record provenance where historical membership logs are absent.
- For Figure 2, acquire L2-ARCTIC v5.0 and set `L2ARCTIC_ROOT` to the directory containing `TLV/wav/arctic_a0108.wav` and `TLV/annotation/arctic_a0108.TextGrid`. Install `soundfile`, then use `python -B code/generate_revision_figures.py --waveform-only --output-dir runs/figures`. The script extracts the displayed audio slice and intervals from those two files.
- For waveform-dependent research scripts, set `L2ARCTIC_ROOT` and `MTAP_PRETRAINED_ROOT`; the latter should contain the three model folders named in the archived provenance. Obtain model weights from their providers under the respective terms and compare hashes against provenance when replaying archived work. New LLM generation requires the Qwen snapshot, applicable GPU stack and `bitsandbytes` for 4-bit loading. The archived response JSONL and its provenance are retained as evidence.
- **Public archive and versioned release:** This package is published publicly at <https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic> (versioned release `v1.0.3`: <https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic/releases/tag/v1.0.3>), with optional large derived binary assets (`meta_classifier_feature_cache.raw_v1.json.gz` and `author_trained_small_checkpoints.zip`) attached directly to release `v1.0.3` under CC BY-NC 4.0.

### 8. Post-hoc masked-candidate ablation

The separate JSONL `masked_candidate_40_outputs.jsonl` pairs the 40 archived
F-STR cautious-route controls with 40 new outputs. Only the CTC top-three
candidate list field was removed. The archived system prompt, serialized
control prompt token counts, pinned Qwen revision, greedy decoding, 260-token
cap and NF4 double quantization with BF16 compute were checked. The archived
outputs form the control arm. See `masked_candidate_40_provenance.json` for
the actual local software versions, tokenizer hash and data hashes.

GPU replay uses `code/requirements-ablation.txt`, a compatible CUDA PyTorch
installation, and the model files acquired from the pinned Qwen repository
under the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE).
The ESM includes generated responses and reproducibility metadata. Obtain the
weights, configuration and tokenizer files from the model provider for new runs.
The historical metadata lacks effective generation-configuration and tokenizer
hashes and a complete environment lock for the control run. The provenance
file lists the settings that could be cross-checked.

The selected route-violation flag fell from 3/40 to 0/40 (paired change
−7.5 percentage points, item bootstrap 95% interval [−17.5, 0.0], exact
nominal two-sided McNemar p = 0.25). Structured-field routing compliance
was 40/40 in both arms. The selected uncertainty marker count fell from
39/40 to 37/40 (−5 points, interval [−15, 5], p = 0.625). The paired CSVs
include small-cluster bootstrap sensitivity. These post-hoc estimates
describe selected output rules on the 40 cases. They do not measure semantic
faithfulness, pedagogical quality or learning effectiveness.

For `AUDIT_041`, the masked response still calls the target /ɹ/ a vowel after
the selected route and lexical checks pass. The two texts do not identify the
source of this shared semantic error.

### 9. Fresh primary LOLO-24 refit

`lolo24_primary_refit/` contains 24 gzip CSVs with 122,311 held-out targets
and a run manifest. Each record includes the canonical and reference labels,
the Stage 1 score and threshold, the offline Stage 2 top label and score, the
Stage 2 cutoff and the P4b route. The manifest has train, error-only train,
validation and test membership counts and hashes of sorted record IDs. Offline
Stage 2 labels are exported for audit purposes even when Stage 1 suppresses
the diagnosis. `lolo24_primary_refit/primary_refit_by_speaker.csv` and `lolo24_primary_refit/primary_refit_summary.json`
are independently recomputed from those records.

The C3 Stage 1 confusion counts agree with the historical Main Table 5 counts
(TP 11,189, FP 15,094, FN 7,238, TN 88,790). For the fixed gate, exact Stage 2
labels were 8,238 of 11,189 versus 8,234 historically. Fresh P4b valid
diagnoses were 7,335 of 20,707 specific emissions versus 7,273 of 20,361
historically. False specific diagnoses on reference matches were 11,373 versus
11,176. This comparison verifies aggregate agreement or differences as stated.
The historical learned record identities for the full corpus remain unavailable.

The auditor checks the full details-file hash against the fold manifest in the
working bundle. The ESM command uses the checksummed corpus projection. It
verifies the projection hash and independently checks memberships and reference
labels. The full feature-cache hash is checked when the cache is present locally
or supplied with `--feature-cache`.

The release also recomputes a sensitivity check from the very same fresh held-out
scores using the archived P4b cutoff table. The lower fresh cutoffs differ in ABA
(0.60 to 0.50), HQTV (0.40 to 0.30) and PNV (0.50 to 0.30). Restoring the archived
cutoffs yields 20,357 specific emissions, 7,270 valid diagnoses and 11,175 false
specific claims on reference matches. The historical benchmark uses its original
counts. The key-based comparison in `lolo24_primary_refit/historical_feedback_refit_comparison.csv`
confirms that all 120 Stage 1 scores agreed to four decimal places, all 120 Stage 1 flags matched exactly, and all 80 historically flagged Stage 2 labels agreed. The historical
routes agree in 117 cases. AUDIT_041, AUDIT_042 and AUDIT_068 change from cautious
review to articulatory only under the fresh cutoffs. The rendering audit uses the
archived manifest and its original routes.

The separate three-fold validation replay archived 15,390 validation targets
using the same feature cache, recorded fold membership and classifier settings.
On the RTX 4050 Laptop GPU we ran it with `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1`. The CPU auditor recomputes 54 candidate objectives (13 Stage 1
and 5 P4b candidates per fold), checks validation membership and reference
labels, and applies the recorded rounding and ascending-grid tie rules.
For ABA, HQTV and PNV, the replay selected P4b cutoffs 0.60, 0.30 and 0.50.
The best-to-runner-up gaps in rounded selective F1 were 0.0934, 0.0608 and
0.0398 percentage points. All held-out Stage 1 scores matched the saved refit,
while Stage 2 scores, labels and routes differed. These are the replay's
validation values. The original historical and fresh validation scores were
unavailable, so the reason for the original cutoff differences remains open.

</details>

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{le2026structured_repro,
  title        = {Structured Acoustic--Phonetic Evidence for Target-Phone Substitution and Deletion Diagnosis in Prompted L2 English --- Public Reproducibility Archive (v1.0.3)},
  author       = {Le, Anh Khoa and Pham, Tan and Ho, Gia Huy and Nguyen, Hai Thanh},
  year         = {2026},
  howpublished = {\url{https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic/releases/tag/v1.0.3}},
  note         = {Accompanying public reproducibility package (manuscript under review at Multimedia Tools and Applications)}
}
```
