# Structured Acoustic–Phonetic Evidence for Target-Phone Substitution and Deletion Diagnosis in Prompted L2 English

**Public Reproducibility Repository (MTAP-D-26-05283 · `v1.0.4`)**  
*Multimedia Tools and Applications* (Springer Nature; manuscript under review)  
Anh Khoa Le, Tan Pham, Gia Huy Ho, and Hai Thanh Nguyen  
College of Information and Communication Technology, Can Tho University, Vietnam  
Correspondence: `nthai.cit@ctu.edu.vn`

All 32 analytical tables (`Tables 1–32`) and 12 figures (`Figures 1–12`) are integrated directly into the revised manuscript. This public repository provides the complete machine-readable source code, cached verification scripts, configurations, speaker-disjoint split manifests, full 40×40 confusion matrices, all 1,116 operating points, archived predictions, verbatim rendering-audit JSONLs, and figure-generation assets needed to verify every reported calculation.

[Table sources (`Tables 1–32`)](supplementary_tables/EXPERIMENT_TO_TABLE_MAPPING.md) · [Figure sources (`Figures 1–12`)](FIGURE_REDESIGN_REPORT.md) · [Archived label cross-reference](supplementary_tables/SUPPLEMENTARY_TABLES_AND_FIGURES.md) · [Data guide](supplementary_tables/README_SUPPLEMENTARY.md)

---

## Visual Overview of Key Results

<p align="center">
  <img src="figures_redesigned/Fig1.png" alt="Figure 1: Two-stage diagnostic cascade and guarded routing overview" width="90%" />
</p>

<p align="center">
  <img src="figures_redesigned/Fig3.png" alt="Figure 5: LOLO-24 cross-L1 Stage 1 and Stage 2 performance" width="48%" />
  <img src="figures_redesigned/Fig4.png" alt="Figure 6: Feature controls and two-stage vs. single-stage comparison" width="48%" />
</p>

<p align="center">
  <img src="figures_redesigned/Fig8.png" alt="Figure 11: Exploratory 120-record automated rendering audit" width="90%" />
</p>

---

## Run the cached checks

Clone this repository (or extract the `v1.0.4` release archive) into a clean folder and run the commands below using Python 3.11. Run `verify_release_checksums.py` before creating output directories. The listed CPU checks rescore saved predictions, archived rendering outputs, and replay data. Times New Roman reproduces the submission plots; DejaVu Serif is an available plotting fallback.

```bash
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

The checks cover archived Viet-4 results, raw CTC normalization, LOLO-24 aggregate counts and routing, the fresh 24-fold primary refit, the three-fold validation replay, 480 saved rendering outputs (`360` LLM + `120` deterministic), and 40 saved masking pairs. Plotting scripts write archived filenames; the manuscript's editable source numbers its images consecutively from `Fig1` to `Fig12` (exact mapping in [FIGURE_REDESIGN_REPORT.md](FIGURE_REDESIGN_REPORT.md)).

Run the archived-output regression tests (strict JSON parsing, shared phone normalization, and reported counts) from the repository root:

```bash
python -X utf8 -B code/test_automated_audit.py
```

---

## Repository structure and reuse

- `code/` — Original Python scripts for feature extraction, Stage 1/Stage 2 training, routing and calibration audits, automated rendering evaluation, figure generation, checksum verification, and regression tests (`MIT License`).
- `data/` — Derived corpus projection, speaker-disjoint split definitions (verified across all 71 declared partitions in `supplementary_tables/speaker_overlap_verification.csv`), and run configurations (`CC BY-NC 4.0`).
- `evidence/` — Archived Viet-4 and revision-derived CSV/JSON evaluation outputs (`CC BY-NC 4.0`).
- `supplementary_tables/` — Machine-readable sources for the unified manuscript tables (`Tables 1–32`), including all eight complete `40×40` confusion matrices (`confusion_matrix_40x40_*.csv`), all `1,116` operating points (`1,020` numeric thresholds + `96` native argmax entries), all 40 statistical hypothesis tests (`statistical_hypothesis_families.csv`), speaker-level breakdowns, and verbatim rendering artifacts (`CC BY-NC 4.0`).
- `lolo24_primary_refit/` — All 24 held-out primary-refit prediction files (`122,311` targets), the three-fold validation replay (`ABA`, `HQTV`, `PNV`), and the 120-record historical-vs.-refit comparison CSV (`CC BY-NC 4.0`).
- `figures_redesigned/` and `supplementary_figures/` — Archived high-resolution figure assets mapped in [FIGURE_REDESIGN_REPORT.md](FIGURE_REDESIGN_REPORT.md) (`CC BY-NC 4.0`).

The author-written code uses the [MIT License](LICENSES/MIT.txt). L2-ARCTIC-derived materials and release binaries use [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt). The corpus is credited to Zhao et al. and the L2-ARCTIC maintainers. [License and attribution](LICENSE) · [Citation metadata](CITATION.cff)

---

## Separately distributed binary assets and external dependencies

The two large CC BY-NC 4.0 binary assets (numeric feature cache and 17 author-trained checkpoints, including the archived `TLV` checkpoint) remain hosted unchanged on [GitHub Release `v1.0.3`](https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic/releases/tag/v1.0.3):

| Release asset (`v1.0.3`) | Size | SHA-256 |
| --- | ---: | --- |
| `meta_classifier_feature_cache.raw_v1.json.gz` | 58.53 MB | `1ff0ded363307a09160214206c08f65e60016444e12715c10a6c7d0d2d8d6170` |
| `author_trained_small_checkpoints.zip` | 1.23 MB | `c160195e42349f067436749a18c0b219ba2c4001a30211ddc850b96675a48135` |

Decompress `meta_classifier_feature_cache.raw_v1.json.gz` (`gzip -dk`) to obtain the `276.95 MB` JSON cache (SHA-256 `0cfcfc4257c1de4dce3f5a6c964eec2b8fdea65661b5a6bb0851fbf02ce1e957`), then pass `--feature-cache PATH` to `code/audit_lolo24_primary_refit.py` or `code/run_experiments.py verify-tlv` to verify the cache and reproduce the original `TLV` checkpoint (`CD=535/1,023`, `49.06%` oracle). Historical training and GPU scripts can write experiment outputs; run them in a separate working copy with the dependencies configured for the relevant experiment.

Waveform extraction, new forced alignment, and GPU encoder profiling require separately obtained L2-ARCTIC v5.0 recordings and TextGrids and the pinned pretrained encoders (`L2ARCTIC_ROOT` and `MTAP_PRETRAINED_ROOT`). Figure 3 requires `TLV/wav/arctic_a0108.wav`, `TLV/annotation/arctic_a0108.TextGrid`, and `soundfile` (`python -B code/generate_revision_figures.py --waveform-only --output-dir runs/figures`). New LLM inference requires the pinned Qwen snapshot and the GPU environment recorded in [supplementary_tables/provenance_manifest.json](supplementary_tables/provenance_manifest.json). [L2-ARCTIC corpus](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/)

**Unavailable historical artifacts and scope limits:** Original full-corpus learned LOLO-24 predictions, earliest record-level training membership logs, and original historical Stage 2 validation objective scores (`ABA`, `HQTV`, `PNV`) are unavailable. Independent human phonetic ratings and learner outcomes were not collected and remain unassessed.

---

## Post-hoc masked-candidate comparison (`Table 32`)

The separate JSONL `supplementary_tables/masked_candidate_40_outputs.jsonl` pairs the 40 archived `F-STR` cautious-route controls with 40 new outputs where only the CTC top-three candidate list field was removed. The archived system prompt, serialized control prompt token counts, pinned Qwen revision (`aa8e72537993ba99e69dfaafa59ed015b17504d1`), greedy decoding, 260-token cap, and NF4 double quantization with BF16 compute were cross-checked (`supplementary_tables/masked_candidate_40_provenance.json`).

GPU replay uses `code/requirements-ablation.txt`, a compatible CUDA PyTorch installation, and model files acquired from the pinned Qwen repository under the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE). This repository includes the generated responses and reproducibility metadata; obtain the weights, configuration, and tokenizer files from the model provider for new runs. The historical metadata lacks effective generation-configuration and tokenizer hashes and a complete environment lock for the control run.

The selected route-violation flag fell from `3/40` to `0/40` (paired change `−7.5` pp, item bootstrap 95% CI `[−17.5, 0.0]`, exact nominal two-sided McNemar `p = 0.250`). Structured-field routing compliance was `40/40` in both arms. The selected uncertainty-marker count fell from `39/40` to `37/40` (`−5.0` pp, CI `[−15.0, +5.0]`, `p = 0.625`). For `AUDIT_041`, the masked response still calls target `/R/` a vowel after passing all narrow routing and lexical checks; the exact causal source remains unresolved.

---

## Fresh primary LOLO-24 refit and three-fold validation replay (`Table 28`)

`lolo24_primary_refit/` contains 24 gzip CSVs covering all `122,311` held-out targets and a run manifest with train, error-only train, validation, and test membership counts and sorted-ID hashes. `lolo24_primary_refit/primary_refit_by_speaker.csv` and `lolo24_primary_refit/primary_refit_summary.json` are independently recomputed from those records.

The `C3` Stage 1 confusion counts and numerical thresholds match the historical Table 8 aggregates across all 24 folds (`TP 11,189`, `FP 15,094`, `FN 7,238`, `TN 88,790`). On the fixed gate, exact Stage 2 labels were `8,238` of `11,189` versus `8,234` historically. Fresh `P4b` valid specific diagnoses were `7,335` of `20,707` specific emissions (`11,373` match false positives) versus `7,273` of `20,361` (`11,176` match false positives) historically. Full record-level identity of the historical and refit detection gates cannot be established across the corpus because original historical per-record predictions are unavailable.

The cached auditor (`--esm-projection`) verifies the checksummed corpus projection hash, fold memberships, and reference labels (and verifies the full feature-cache hash when `--feature-cache` is supplied). Applying the archived `P4b` cutoffs to the unchanged refit scores restores totals close to the historical benchmark (`20,357` specific routes, `7,270` valid diagnoses, `11,175` match false positives), as lower fresh cutoffs occurred on `ABA` (`0.60 → 0.50`), `HQTV` (`0.40 → 0.30`), and `PNV` (`0.50 → 0.30`). In `lolo24_primary_refit/historical_feedback_refit_comparison.csv`, all `120` Stage 1 scores agreed to four decimal places, all `120` Stage 1 flags matched exactly, all `80` historically flagged Stage 2 labels agreed, and `117/120` routes agreed (`120/120` with archived cutoffs; `AUDIT_041`, `AUDIT_042`, and `AUDIT_068` shifted only under lower fresh cutoffs). All rendering evaluations remain anchored to the historical manifest and its original routes.

The separate three-fold validation replay archived `15,390` validation targets (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, RTX 4050). The CPU auditor recomputes 54 candidate objectives and selects `P4b` cutoffs `0.60`, `0.30`, and `0.50` for `ABA`, `HQTV`, and `PNV`, with top-two rounded selective-F1 gaps of `0.0934`, `0.0608`, and `0.0398` pp. Held-out Stage 1 scores matched identically (`0.0`), while Stage 2 scores differed in `3/3` folds; because original historical validation scores were unavailable, the underlying cause of the historical Stage 2 cutoff differences remains unresolved.

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{le2026structured_mtap,
  title        = {Structured Acoustic--Phonetic Evidence for Target-Phone Substitution and Deletion Diagnosis in Prompted L2 English},
  author       = {Le, Anh Khoa and Pham, Tan and Ho, Gia Huy and Nguyen, Hai Thanh},
  year         = {2026},
  howpublished = {Manuscript under review at Multimedia Tools and Applications (MTAP-D-26-05283)},
  note         = {Public reproducibility repository (v1.0.4): https://github.com/nthai-cit/tsv2026-123-Acoustic-Phonetic}
}
```
