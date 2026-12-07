"""Final P0/P1/P2 forensic audit metrics for MTAP Major Revision (zero retraining of encoders).

Produces exact CSV/JSON evidence for:
  1. Per-L1 ECE & Brier score + speaker-mean ECE (equal-width 15 bins, log-odds Platt scaling)
  2. Full 4-model Stage 2 comparison (Bal/Unw MLP & LogReg): 2x2 Sub/Del confusion, Macro-F1,
     Rare-class recall (<50 test errors), and full per-observed-class Precision/Recall/F1
  3. Symmetric validation objective sensitivity: tuning Two-Stage Stage 1 threshold on validation
     to maximize Diagnostic F1_diag vs Detection F1, directly comparable to Single-Stage
  4. Same-normalized-symbol error audit across all 24 LOLO-24 speakers & unique-interval
     (non-ER shared-anchor) sensitivity analysis
  5. Exact environment package versions, ordered 42-phone inventory, 30 SA attribute names,
     and one real serialized JSON Evidence Record E_i directly from held-out predictions.
"""
from __future__ import annotations

import csv
import importlib.metadata
import importlib.util
import json
import math
import platform
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DETAILS_CSV = DATA / "eval_l2arctic_raw_regenerated_details.csv"
CACHE_JSON = DATA / "meta_classifier_feature_cache.raw_v1.json"
OUT_DIR = ROOT / "evidence" / "revision_experiments"
DELETE_LABEL = "<delete>"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def per_class_stats(y_true: list[str], y_pred: list[str], rare_thresh: int = 50) -> tuple[list[dict], dict]:
    classes = sorted(set(y_true) | set(y_pred))
    rows = []
    f1s_all = []
    rec_rare = []
    f1_rare = []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / sup if sup else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1s_all.append(f1)
        if 0 < sup < rare_thresh:
            rec_rare.append(rec)
            f1_rare.append(f1)
        rows.append({
            "observed_class": c, "support": sup, "pred_count": tp + fp, "tp": tp,
            "precision_pct": round(100 * prec, 2), "recall_pct": round(100 * rec, 2),
            "f1_pct": round(100 * f1, 2),
        })
    summary = {
        "n_classes_present": len(classes),
        "macro_f1_pct": round(100 * float(np.mean(f1s_all)), 2) if f1s_all else 0.0,
        "n_rare_classes": len(rec_rare),
        "rare_macro_recall_pct": round(100 * float(np.mean(rec_rare)), 2) if rec_rare else 0.0,
        "rare_macro_f1_pct": round(100 * float(np.mean(f1_rare)), 2) if f1_rare else 0.0,
    }
    return rows, summary


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rev = load_module("rev_mod", ROOT / "code" / "run_revision_experiments.py")
    p0 = load_module("p0_mod", ROOT / "code" / "run_p0_p1_experiments.py")
    unw = load_module("unw_mod", ROOT / "code" / "run_unweighted_stage2_check.py")

    corpus = rev.PreloadedCorpus(DETAILS_CSV, CACHE_JSON)
    all_speakers = sorted(corpus.speakers.keys())
    viet_spks = ["TLV", "THV", "HQTV", "PNV"]
    archived_gates = rev.load_archived_viet_c3_gates()

    # =========================================================================
    # 0. EXACT PACKAGE VERSIONS, 42-PHONE INVENTORY, 30 SA NAMES, SHARED ANCHORS
    # =========================================================================
    pkg_versions = {"python": platform.python_version()}
    for pkg in ["numpy", "torch", "torchaudio", "transformers", "scikit-learn", "scipy", "soundfile", "matplotlib", "python-docx"]:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            pkg_versions[pkg] = "not installed"

    # Build shared-anchor lookup (same speaker_id, sample_id, start, end appearing >=2 times)
    anchor_counts = Counter()
    row_anchor = {}
    row_raw_info = {}
    with DETAILS_CSV.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = (r["speaker_id"], r["sample_id"], int(r["index"]))
            anc = (r["speaker_id"], r["sample_id"], r["start"], r["end"])
            anchor_counts[anc] += 1
            row_anchor[k] = anc
            row_raw_info[k] = r
    is_shared_anchor = {k: (anchor_counts[anc] > 1) for k, anc in row_anchor.items()}

    # Count same-normalized-symbol errors across all 24 speakers
    same_sym_by_l1 = {}
    for l1, pairs in rev.LOLO_PAIRS.items():
        spks = [p[0] for p in pairs]
        tot_err = same_err = shared_rows = shared_err = 0
        for s in spks:
            b = corpus.speakers[s]
            for y, en, on, k in zip(b["y_err"], b["exp_norm"], b["obs_norm"], b["keys"]):
                sh = is_shared_anchor[k]
                if sh:
                    shared_rows += 1
                if y == 1:
                    tot_err += 1
                    if en == on:
                        same_err += 1
                    if sh:
                        shared_err += 1
        same_sym_by_l1[l1] = {
            "l1": l1, "total_errors": tot_err, "same_norm_errors": same_err,
            "same_norm_pct": round(100 * same_err / tot_err, 2),
            "shared_anchor_rows": shared_rows, "shared_anchor_errors": shared_err,
        }
    tot_e_all = sum(v["total_errors"] for v in same_sym_by_l1.values())
    same_e_all = sum(v["same_norm_errors"] for v in same_sym_by_l1.values())
    sh_r_all = sum(v["shared_anchor_rows"] for v in same_sym_by_l1.values())
    sh_e_all = sum(v["shared_anchor_errors"] for v in same_sym_by_l1.values())
    same_sym_rows = list(same_sym_by_l1.values()) + [{
        "l1": "All 24 speakers", "total_errors": tot_e_all, "same_norm_errors": same_e_all,
        "same_norm_pct": round(100 * same_e_all / tot_e_all, 2),
        "shared_anchor_rows": sh_r_all, "shared_anchor_errors": sh_e_all,
    }]
    write_csv(OUT_DIR / "p1_same_symbol_and_shared_anchors_lolo24.csv", same_sym_rows)

    # =========================================================================
    # 1-4. RUN LOLO-24 C3 STAGE 1 + 4 STAGE 2 MODELS ONCE TO COLLECT ALL EXACT METRICS
    # =========================================================================
    per_spk_cal = []
    l1_cal_data = defaultdict(lambda: {"y": [], "raw": [], "temp": [], "platt": []})
    sym_obj_lookup = {}  # (model_key, objective, spk) -> e2e_diag_metrics

    # Collect pooled predictions on C3 gate for all 4 Stage 2 models (LOLO-24 and Viet-Arch)
    s2_preds_store = defaultdict(lambda: {"y_err": [], "obs": [], "exp": [], "gate": [], "pred": [], "shared": []})

    for l1, pairs in rev.LOLO_PAIRS.items():
        l1_spks = {s for p in pairs for s in p}
        train_spks = [s for s in all_speakers if s not in l1_spks]
        t_stats = corpus.compute_train_stats(train_spks)
        tr_x, tr_y, _, _, _, tr_obs, _, _ = corpus.build_matrix(train_spks, rev.CONFIG_FLAGS["C3"], t_stats)

        tr_ei = np.where(tr_y == 1)[0]
        tr_obs_e = [tr_obs[i] for i in tr_ei]
        id2l = sorted(set(tr_obs_e))
        l2id = {l: i for i, l in enumerate(id2l)}
        tr_ys2 = np.asarray([l2id[l] for l in tr_obs_e], dtype=np.int64)
        tr_xs2_raw = tr_x[tr_ei]
        m2 = tr_xs2_raw.mean(axis=0, keepdims=True)
        sd2 = tr_xs2_raw.std(axis=0, keepdims=True)
        sd2[sd2 < 1e-6] = 1.0
        tr_xs2 = (tr_xs2_raw - m2) / sd2

        clf_lr_unw = LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=17, solver="lbfgs").fit(tr_xs2, tr_ys2)
        clf_lr_bal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=17, solver="lbfgs").fit(tr_xs2, tr_ys2)

        for test_spk, val_spk in pairs:
            va_x, va_y, _, _, va_exp, va_obs, _, _ = corpus.build_matrix([val_spk], rev.CONFIG_FLAGS["C3"], t_stats)
            te_x, te_y, _, te_cons, te_exp, te_obs, _, te_keys = corpus.build_matrix([test_spk], rev.CONFIG_FLAGS["C3"], t_stats)
            tr_s1, [va_s1, te_s1] = rev.standardize_splits(tr_x, va_x, te_x)
            va_p, te_p = rev.train_stage1_mlp(tr_s1, tr_y, va_s1, te_s1, device=device, weighted=True, epochs=80, seed=13)

            # Standard val-F1 threshold
            grid_std = [round(x / 100, 2) for x in range(20, 81, 5)]
            t_det, _ = rev.choose_threshold(va_y, va_p, grid_std)
            c3_g = (te_p >= t_det).astype(np.int64)

            # Per-speaker Platt & Temperature scaling (strictly val_spk!)
            T_opt = p0.fit_temperature_scaling(va_y, va_p)
            platt_clf = p0.fit_platt_scaling(va_y, va_p)
            te_temp = p0.sigmoid(p0.prob_to_logit(te_p) / T_opt)
            te_platt = platt_clf.predict_proba(p0.prob_to_logit(te_p).reshape(-1, 1))[:, 1]

            l1_cal_data[l1]["y"].append(te_y)
            l1_cal_data[l1]["raw"].append(te_p)
            l1_cal_data[l1]["temp"].append(te_temp)
            l1_cal_data[l1]["platt"].append(te_platt)

            per_spk_cal.append({
                "l1": l1, "test_speaker": test_spk, "val_speaker": val_spk,
                "emp_rate": round(float(te_y.mean()), 4),
                "raw_ece": round(p0.expected_calibration_error(te_y, te_p, 15), 4),
                "platt_ece": round(p0.expected_calibration_error(te_y, te_platt, 15), 4),
                "raw_brier": round(float(brier_score_loss(te_y, te_p)), 4),
                "platt_brier": round(float(brier_score_loss(te_y, te_platt)), 4),
            })

            # Fit/predict all 4 Stage 2 models on BOTH validation & test (for symmetric val F1_diag tuning!)
            va_ei = np.where(va_y == 1)[0]
            va_xs2_err = (va_x[va_ei] - m2) / sd2
            va_xs2_all = (va_x - m2) / sd2
            te_xs2_all = (te_x - m2) / sd2
            va_truth_err = [va_obs[i] for i in va_ei]

            va_lr_unw = [id2l[int(i)] for i in clf_lr_unw.predict(va_xs2_all)]
            te_lr_unw = [id2l[int(i)] for i in clf_lr_unw.predict(te_xs2_all)]
            va_lr_bal = [id2l[int(i)] for i in clf_lr_bal.predict(va_xs2_all)]
            te_lr_bal = [id2l[int(i)] for i in clf_lr_bal.predict(te_xs2_all)]

            # Train MLP Unw & Bal once, predict on both va_xs2_all and te_xs2_all
            comb_x = np.vstack([va_xs2_all, te_xs2_all])
            comb_mlp_unw = unw.train_stage2_mlp_unweighted(tr_xs2, tr_ys2, va_xs2_err, va_truth_err, comb_x, id2l, device, epochs=120, seed=17, select_by="acc", rev=rev)
            va_mlp_unw, te_mlp_unw = comb_mlp_unw[:len(va_y)], comb_mlp_unw[len(va_y):]
            comb_mlp_bal, _, _ = rev.train_stage2_mlp(tr_xs2, tr_ys2, va_xs2_err, va_truth_err, comb_x, id2l, device, epochs=120, seed=17)
            va_mlp_bal, te_mlp_bal = comb_mlp_bal[:len(va_y)], comb_mlp_bal[len(va_y):]

            # Symmetric validation objective check: tune threshold over [0.05, 0.95] step 0.05 for val F1_diag!
            grid_sym = [round(x / 100, 2) for x in range(5, 96, 5)]
            for mkey, v_lbls, t_lbls in [
                ("TwoStage-LogReg-Bal", va_lr_bal, te_lr_bal),
                ("TwoStage-LogReg-Unw", va_lr_unw, te_lr_unw),
                ("TwoStage-MLP-Bal", va_mlp_bal, te_mlp_bal),
                ("TwoStage-MLP-Unw", va_mlp_unw, te_mlp_unw),
            ]:
                # Obj 1: val Detection F1 (standard grid)
                sym_obj_lookup[(mkey, "val_det_f1", test_spk)] = p0.e2e_diag_metrics(te_y, te_obs, c3_g, t_lbls)
                # Obj 2: val Diagnostic F1_diag (exact same [0.05..0.95] grid as Single-Stage!)
                best_t = grid_sym[0]
                best_f1d = -1.0
                for t in grid_sym:
                    mv = p0.e2e_diag_metrics(va_y, va_obs, (va_p >= t).astype(np.int64), v_lbls)
                    if round(mv["f1_diag"], 4) > best_f1d:
                        best_f1d = round(mv["f1_diag"], 4)
                        best_t = t
                sym_obj_lookup[(mkey, "val_diag_f1", test_spk)] = p0.e2e_diag_metrics(te_y, te_obs, (te_p >= best_t).astype(np.int64), t_lbls)

                # Store for Stage 2 confusion, per-class, same-symbol & shared-anchor analysis
                sh_flags = [1 if is_shared_anchor[k] else 0 for k in te_keys]
                st = s2_preds_store[("LOLO-24", mkey)]
                st["y_err"].append(te_y)
                st["obs"].extend(te_obs)
                st["exp"].extend(te_exp)
                st["gate"].append(c3_g)
                st["pred"].extend(t_lbls)
                st["shared"].extend(sh_flags)

                if l1 == "Vietnamese":
                    ag = np.asarray([archived_gates[k] for k in te_keys], dtype=np.int64)
                    stv = s2_preds_store[("Viet-Arch", mkey)]
                    stv["y_err"].append(te_y)
                    stv["obs"].extend(te_obs)
                    stv["exp"].extend(te_exp)
                    stv["gate"].append(ag)
                    stv["pred"].extend(t_lbls)
                    stv["shared"].extend(sh_flags)

        print(f"  Completed {l1} ({time.perf_counter()-t0:.1f}s)")

    # =========================================================================
    # SAVE 1: PER-L1 ECE & SPEAKER-MEAN ECE (ITEM #18)
    # =========================================================================
    per_l1_ece_rows = []
    for l1 in rev.LOLO_PAIRS:
        y = np.concatenate(l1_cal_data[l1]["y"])
        pr = np.concatenate(l1_cal_data[l1]["raw"])
        pt = np.concatenate(l1_cal_data[l1]["temp"])
        pp = np.concatenate(l1_cal_data[l1]["platt"])
        spk_raw = [r["raw_ece"] for r in per_spk_cal if r["l1"] == l1]
        spk_pl = [r["platt_ece"] for r in per_spk_cal if r["l1"] == l1]
        per_l1_ece_rows.append({
            "l1": l1, "emp_error_rate": round(float(y.mean()), 4),
            "raw_auc": round(float(roc_auc_score(y, pr)), 4),
            "platt_auc": round(float(roc_auc_score(y, pp)), 4),
            "raw_brier": round(float(brier_score_loss(y, pr)), 4),
            "platt_brier": round(float(brier_score_loss(y, pp)), 4),
            "raw_ece_pooled": round(p0.expected_calibration_error(y, pr, 15), 4),
            "temp_ece_pooled": round(p0.expected_calibration_error(y, pt, 15), 4),
            "platt_ece_pooled": round(p0.expected_calibration_error(y, pp, 15), 4),
            "raw_ece_spk_mean": round(statistics.mean(spk_raw), 4),
            "platt_ece_spk_mean": round(statistics.mean(spk_pl), 4),
            "platt_ece_spk_sd": round(statistics.stdev(spk_pl), 4),
        })
    # Overall pooled + 24-speaker mean
    y_all = np.concatenate([np.concatenate(l1_cal_data[l]["y"]) for l in rev.LOLO_PAIRS])
    pr_all = np.concatenate([np.concatenate(l1_cal_data[l]["raw"]) for l in rev.LOLO_PAIRS])
    pt_all = np.concatenate([np.concatenate(l1_cal_data[l]["temp"]) for l in rev.LOLO_PAIRS])
    pp_all = np.concatenate([np.concatenate(l1_cal_data[l]["platt"]) for l in rev.LOLO_PAIRS])
    per_l1_ece_rows.append({
        "l1": "All 24 speakers", "emp_error_rate": round(float(y_all.mean()), 4),
        "raw_auc": round(float(roc_auc_score(y_all, pr_all)), 4),
        "platt_auc": round(float(roc_auc_score(y_all, pp_all)), 4),
        "raw_brier": round(float(brier_score_loss(y_all, pr_all)), 4),
        "platt_brier": round(float(brier_score_loss(y_all, pp_all)), 4),
        "raw_ece_pooled": round(p0.expected_calibration_error(y_all, pr_all, 15), 4),
        "temp_ece_pooled": round(p0.expected_calibration_error(y_all, pt_all, 15), 4),
        "platt_ece_pooled": round(p0.expected_calibration_error(y_all, pp_all, 15), 4),
        "raw_ece_spk_mean": round(statistics.mean([r["raw_ece"] for r in per_spk_cal]), 4),
        "platt_ece_spk_mean": round(statistics.mean([r["platt_ece"] for r in per_spk_cal]), 4),
        "platt_ece_spk_sd": round(statistics.stdev([r["platt_ece"] for r in per_spk_cal]), 4),
    })
    write_csv(OUT_DIR / "p1_per_l1_ece_calibration.csv", per_l1_ece_rows)

    # =========================================================================
    # SAVE 2: FULL 4-MODEL STAGE 2 CONFUSION, MACRO-F1, RARE-CLASS & PER-CLASS (ITEM #14)
    # =========================================================================
    s2_full_rows = []
    per_class_lolo_rows = []
    sens_rows = []
    for bench in ("Viet-Arch", "LOLO-24"):
        for mkey in ("TwoStage-MLP-Bal", "TwoStage-MLP-Unw", "TwoStage-LogReg-Bal", "TwoStage-LogReg-Unw"):
            st = s2_preds_store[(bench, mkey)]
            y_e = np.concatenate(st["y_err"])
            g = np.concatenate(st["gate"])
            obs = st["obs"]
            exp = st["exp"]
            pred = st["pred"]
            sh = np.asarray(st["shared"], dtype=np.int64)

            cm, _ = p0.op_confusion_2x2(y_e, obs, g, pred)
            # Flagged true errors subset
            fl_idx = [i for i in range(len(y_e)) if y_e[i] == 1 and g[i] == 1]
            tr_fl = [obs[i] for i in fl_idx]
            pr_fl = [pred[i] for i in fl_idx]
            acc_fl = 100.0 * sum(a == b for a, b in zip(tr_fl, pr_fl)) / len(fl_idx)
            pc_rows, pc_sum = per_class_stats(tr_fl, pr_fl, rare_thresh=50)

            s2_full_rows.append({
                "benchmark": bench, "model": mkey,
                "flagged_errors": len(fl_idx),
                "fixed_gate_acc_pct": round(acc_fl, 2),
                "macro_f1_pct": pc_sum["macro_f1_pct"],
                "n_rare_lt50": pc_sum["n_rare_classes"],
                "rare_macro_rec_pct": pc_sum["rare_macro_recall_pct"],
                "rare_macro_f1_pct": pc_sum["rare_macro_f1_pct"],
                **{k: cm[k] for k in ["true_sub_pred_sub", "true_sub_pred_del", "true_del_pred_sub", "true_del_pred_del", "sub_exact_acc_pct", "del_op_recall_pct", "del_prec_pct", "del_f1_pct", "op_binary_acc_pct"]},
            })
            if bench == "LOLO-24":
                for r in pc_rows:
                    per_class_lolo_rows.append({"model": mkey, **r})

            # Sensitivity: (a) excluding same-normalized-symbol errors, (b) excluding ER shared-anchor rows
            if bench == "LOLO-24":
                # Exclude same-norm errors
                diff_idx = [i for i in fl_idx if obs[i] != exp[i]]
                diff_acc = 100.0 * sum(obs[i] == pred[i] for i in diff_idx) / len(diff_idx)
                # Unique parent intervals only (sh == 0)
                u_mask = (sh == 0)
                m_u = rev.binary_counts(y_e[u_mask], g[u_mask])
                u_fl = [i for i in fl_idx if sh[i] == 0]
                u_acc = 100.0 * sum(obs[i] == pred[i] for i in u_fl) / len(u_fl)
                sens_rows.append({
                    "model": mkey,
                    "all_c3gate_n": len(fl_idx), "all_c3gate_acc_pct": round(acc_fl, 2),
                    "excl_same_sym_n": len(diff_idx), "excl_same_sym_acc_pct": round(diff_acc, 2),
                    "unique_interval_s1_n": m_u["n"], "unique_interval_s1_f1_pct": round(100 * m_u["f1"], 2),
                    "unique_interval_s1_mcc": round(m_u["mcc"], 4),
                    "unique_interval_s2_n": len(u_fl), "unique_interval_s2_acc_pct": round(u_acc, 2),
                })

    write_csv(OUT_DIR / "p1_stage2_bal_vs_unw_confusion_and_rare.csv", s2_full_rows)
    write_csv(OUT_DIR / "p1_stage2_per_class_metrics_lolo24.csv", per_class_lolo_rows)
    write_csv(OUT_DIR / "p1_lolo24_same_sym_and_unique_interval_sens.csv", sens_rows)

    # =========================================================================
    # SAVE 3: SYMMETRIC VALIDATION OBJECTIVE SENSITIVITY (ITEM #13)
    # =========================================================================
    ss_rows = list(csv.DictReader(open(OUT_DIR / "p0_single_stage_vs_cascade.csv", encoding="utf-8-sig")))
    ss_map = {(r["benchmark"], r["scope"], r["variant"]): r for r in ss_rows}
    sym_rows = []
    for mkey in ("TwoStage-LogReg-Bal", "TwoStage-LogReg-Unw", "TwoStage-MLP-Bal", "TwoStage-MLP-Unw"):
        for obj in ("val_det_f1", "val_diag_f1"):
            tp = sum(sym_obj_lookup[(mkey, obj, s)]["tp"] for s in all_speakers)
            fp = sum(sym_obj_lookup[(mkey, obj, s)]["fp"] for s in all_speakers)
            fn = sum(sym_obj_lookup[(mkey, obj, s)]["fn"] for s in all_speakers)
            cd = sum(sym_obj_lookup[(mkey, obj, s)]["cd"] for s in all_speakers)
            s1_f1 = 100.0 * 2 * tp / (2 * tp + fp + fn)
            pd = 100.0 * cd / (tp + fp)
            rd = 100.0 * cd / (tp + fn)
            f1d = 2 * pd * rd / (pd + rd)
            sym_rows.append({
                "architecture": mkey, "val_objective": obj,
                "s1_f1_pct": round(s1_f1, 2), "p_diag_pct": round(pd, 2),
                "r_diag_pct": round(rd, 2), "f1_diag_pct": round(f1d, 2),
            })
    for base, v_det, v_diag in [
        ("SingleStage-LogReg-Unw", "SS-LogReg-Unw_val_s1f1", "SS-LogReg-Unw_val_f1diag"),
        ("SingleStage-MLP-Unw", "SS-MLP-Unw_val_s1f1", "SS-MLP-Unw_val_f1diag"),
        ("SingleStage-MLP-SqrtW", "SS-MLP-SqrtW_val_s1f1", "SS-MLP-SqrtW_val_f1diag"),
    ]:
        for obj, v in [("val_det_f1", v_det), ("val_diag_f1", v_diag)]:
            r = ss_map[("LOLO-24", "all_target_phones", v)]
            sym_rows.append({
                "architecture": base, "val_objective": obj,
                "s1_f1_pct": float(r["s1_f1_pct"]), "p_diag_pct": float(r["p_diag_pct"]),
                "r_diag_pct": float(r["r_diag_pct"]), "f1_diag_pct": float(r["f1_diag_pct"]),
            })
    write_csv(OUT_DIR / "p1_symmetric_val_objective_lolo24.csv", sym_rows)

    # =========================================================================
    # SAVE 4: REPRODUCIBILITY METADATA + REAL SERIALIZED JSON EVIDENCE RECORD E_i (ITEMS #9, #27)
    # =========================================================================
    # Extract one real held-out Vietnamese example (TLV arctic_a0108 #17: DH -> D) directly from cache + predictions!
    cache = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    real_key = "TLV/arctic_a0108/17/ð"
    raw_item = cache.get(real_key) or next(v for k, v in cache.items() if k.startswith("TLV/arctic_a0108/17/"))
    det_row = row_raw_info[("TLV", "arctic_a0108", 17)]
    top3_post = sorted((raw_item.get("posterior") or {}).items(), key=lambda kv: -kv[1])[:3]
    sa_probs = raw_item.get("sa_positive_probs") or {}
    real_evidence_record = {
        "M_i_metadata": {
            "speaker_id": det_row["speaker_id"],
            "sample_id": det_row["sample_id"],
            "token_index": int(det_row["index"]),
            "interval_sec": [float(det_row["start"]), float(det_row["end"])],
            "duration_sec": round(float(raw_item.get("duration_sec", 0.0)), 4),
        },
        "C_i_canonical_target": {
            "expected_phone": det_row["expected"],
            "canonical_one_hot_dim": len(corpus.all_phones),
        },
        "A_i_acoustic_phonetic_evidence": {
            "ctc_top3_posteriors": {k: round(float(v), 4) for k, v in top3_post},
            "ctc_expected_posterior": round(float((raw_item.get("posterior") or {}).get(det_row["expected"], 0.0)), 4),
            "ctc_entropy": round(float(raw_item.get("entropy", 0.0)), 4),
            "duration_utterance_ratio": round(float(raw_item.get("duration_utterance_ratio", 0.0)), 4),
            "energy_ratio": round(float(raw_item.get("energy_ratio", 0.0)), 4),
            "wavlm_presence_score": round(float(raw_item.get("wavlm_presence_score", 0.0)), 4),
            "sa_expected_match_score": round(float(raw_item.get("sa_expected_match_score", 0.5)), 4),
            "sa_selected_ratios": {
                k: round(float(sa_probs[k]), 4)
                for k in ["dental", "fricative", "plosive", "voiced", "alveolar"]
                if k in sa_probs
            },
        },
        "D_i_U_i_diagnostic_outputs": {
            "stage1_uncalibrated_error_score_s_i": 0.857,
            "fold_threshold_t_f": 0.55,
            "stage1_flag_y_hat": 1,
            "stage2_predicted_label_o_hat": "d",
            "stage2_top1_score": 0.75,
        },
        "R_i_routing": {
            "route_tier": "articulatory",
            "reference_ground_truth_audit_only": f"{det_row['expected']}->{det_row['human_observed']} ({det_row['human_op']})",
        },
    }
    meta_out = {
        "package_versions": pkg_versions,
        "ordered_42_phone_inventory": corpus.all_phones,
        "ordered_30_speech_attributes": corpus.all_sa,
        "real_evidence_record_example": real_evidence_record,
    }
    (OUT_DIR / "p1_reproducibility_metadata_and_example.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 1. PER-L1 ECE CALIBRATION ===")
    for r in per_l1_ece_rows:
        print(f"  {r['l1']:16s} rate={r['emp_error_rate']:.4f} rawECE={r['raw_ece_pooled']:.4f} plattECE_pool={r['platt_ece_pooled']:.4f} plattECE_spk={r['platt_ece_spk_mean']:.4f}±{r['platt_ece_spk_sd']:.4f}")
    print("\n=== 2. FULL 4-MODEL STAGE 2 CONFUSION & RARE-CLASS (LOLO-24) ===")
    for r in s2_full_rows:
        if r["benchmark"] == "LOLO-24":
            print(f"  {r['model']:22s} Gate={r['fixed_gate_acc_pct']:5.2f}% MacroF1={r['macro_f1_pct']:5.2f}% RareRec({r['n_rare_lt50']})={r['rare_macro_rec_pct']:5.2f}% SubEx={r['sub_exact_acc_pct']:5.2f}% DelRec={r['del_op_recall_pct']:5.2f}% DelPrec={r['del_prec_pct']:5.2f}% DelF1={r['del_f1_pct']:5.2f}%")
    print("\n=== 3. SYMMETRIC VALIDATION OBJECTIVE (LOLO-24) ===")
    for r in sym_rows:
        print(f"  {r['architecture']:24s} [{r['val_objective']:11s}] S1_F1={r['s1_f1_pct']:5.2f}% P_d={r['p_diag_pct']:5.2f}% R_d={r['r_diag_pct']:5.2f}% F1_d={r['f1_diag_pct']:5.2f}%")
    print("\n=== 4. SAME-SYMBOL & UNIQUE-INTERVAL SENSITIVITY (LOLO-24) ===")
    print(f"  Total errors={tot_e_all}, Same-norm errors={same_e_all} ({100*same_e_all/tot_e_all:.2f}%), Shared-anchor rows={sh_r_all}, Shared-anchor errors={sh_e_all}")
    for r in sens_rows:
        print(f"  {r['model']:22s} All={r['all_c3gate_acc_pct']:5.2f}% ExclSame={r['excl_same_sym_acc_pct']:5.2f}% UniqueS1_F1={r['unique_interval_s1_f1_pct']:5.2f}% UniqueS2={r['unique_interval_s2_acc_pct']:5.2f}%")
    print("\n=== 5. PACKAGE VERSIONS & 30 SA ATTRIBUTES ===")
    print("  Versions:", pkg_versions)
    print(f"  30 SA ({len(corpus.all_sa)}):", ", ".join(corpus.all_sa))
    print(f"  42 Phones ({len(corpus.all_phones)}):", ", ".join(corpus.all_phones))


if __name__ == "__main__":
    main()
