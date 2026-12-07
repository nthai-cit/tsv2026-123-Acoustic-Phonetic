"""Run logical & empirical upgrades for the MTAP Major Revision:

  Upgrade 1: Converged Stage 2 L2 Multinomial Logistic Regression (max_iter=2000, zero warnings)
             on BOTH the primary 4 Vietnamese folds (fixed archived C3 gate) AND all 24 LOLO-24
             speakers across 6 unseen L1 groups, with 24-cluster bootstrap 95% CIs & Wilcoxon tests.
  Upgrade 2: Per-phone ROC-AUC audit + strictly leak-free validation-only per-phone MCC threshold
             calibration (comparing Global val-F1 vs Global val-MCC vs Per-Phone val-MCC) on:
               (a) the exact archived 4 Vietnamese Stage 1 C3 checkpoints (zero retraining), and
               (b) all 24 LOLO-24 held-out speakers (122,311 segments, 6 unseen L1s).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DETAILS_CSV = DATA / "eval_l2arctic_raw_regenerated_details.csv"
CACHE_JSON = DATA / "meta_classifier_feature_cache.raw_v1.json"
ARCHIVED_STAGE1_ROOT = DATA / "models"
OUT_DIR = ROOT / "evidence" / "revision_experiments"
C3_NAME = "posterior_canonical_duration_energy_wavlm_sa"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_archived_stage1_ckpt(path: Path) -> dict:
    safe = {
        "numpy.core.multiarray._reconstruct": np._core.multiarray._reconstruct,
        "numpy._core.multiarray._reconstruct": np._core.multiarray._reconstruct,
        "numpy.ndarray": np.ndarray,
        "numpy.dtype": np.dtype,
    }
    declared = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    with torch.serialization.safe_globals(
        [(safe[name], name) for name in declared if name in safe]
        + [type(np.dtype(np.float32)), type(np.dtype(np.float64))]
    ):
        return torch.load(path, map_location="cpu", weights_only=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def choose_threshold_metric(y_true: np.ndarray, probs: np.ndarray, grid: list[float], metric: str, rev) -> float:
    best_t = grid[0]
    best_val = -2.0
    for t in grid:
        m = rev.binary_counts(y_true, (probs >= t).astype(np.int64))
        v = round(m[metric], 4)
        if v > best_val:
            best_val = v
            best_t = t
    return best_t


def fit_per_phone_val_thresholds(
    val_y: np.ndarray,
    val_probs: np.ndarray,
    val_phones: list[str],
    global_t: float,
    rev,
    min_pos: int = 5,
    min_neg: int = 5,
) -> dict[str, float]:
    """Select per-phone thresholds strictly on the validation speaker by maximizing per-phone MCC.

    Phones with fewer than min_pos validation errors or min_neg validation matches fall back to
    the fold's global threshold global_t.
    """
    grid = [round(x / 100, 2) for x in range(20, 96, 5)]
    by_ph = defaultdict(list)
    for i, ph in enumerate(val_phones):
        by_ph[ph].append(i)
    per_phone_t = {}
    for ph, idxs in by_ph.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        y_sub = val_y[idx_arr]
        n_pos = int(y_sub.sum())
        n_neg = int(len(y_sub) - n_pos)
        if n_pos >= min_pos and n_neg >= min_neg:
            t_p = choose_threshold_metric(y_sub, val_probs[idx_arr], grid, "mcc", rev)
            per_phone_t[ph] = t_p
        else:
            per_phone_t[ph] = global_t
    return per_phone_t


def apply_per_phone_thresholds(probs: np.ndarray, phones: list[str], per_phone_t: dict[str, float], fallback_t: float) -> np.ndarray:
    preds = np.zeros(len(probs), dtype=np.int64)
    for i, (p, ph) in enumerate(zip(probs, phones)):
        preds[i] = 1 if p >= per_phone_t.get(ph, fallback_t) else 0
    return preds


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1_mod = load_module("s1_mod", ROOT / "code" / "25_train_meta_mdd_classifier.py")
    rev = load_module("rev_mod", ROOT / "code" / "run_revision_experiments.py")

    corpus = rev.PreloadedCorpus(DETAILS_CSV, CACHE_JSON)
    archived_gates = rev.load_archived_viet_c3_gates()
    all_speakers = sorted(corpus.speakers.keys())

    # =========================================================================
    # UPGRADE 2A: ARCHIVED VIETNAMESE C3 CHECKPOINTS — PER-PHONE AUC & VAL-ONLY CALIBRATION
    # =========================================================================
    print("\n--- UPGRADE 2A: Archived Vietnamese C3 Per-Phone ROC-AUC & Validation-Only Calibration ---")
    all_details = s1_mod.load_details(DETAILS_CSV)
    cache = s1_mod.load_json(CACHE_JSON)
    cidx = s1_mod.build_cache_index(cache)

    viet_cal_preds = defaultdict(lambda: {"y": [], "pred": [], "cons": [], "phones": [], "probs": []})
    viet_cal_fold_rows = []
    for test_spk, val_spk in rev.LOLO_PAIRS["Vietnamese"]:
        fold_dir = ARCHIVED_STAGE1_ROOT / f"test_{test_spk}" / "source_only" / C3_NAME
        ck = load_archived_stage1_ckpt(fold_dir / "meta_mdd_classifier.pt")
        net = s1_mod.MLP(len(ck["feature_names"]))
        net.load_state_dict(ck["model"])
        net.eval()

        val_rows = s1_mod.collect_rows(all_details, [val_spk])
        te_rows = s1_mod.collect_rows(all_details, [test_spk])
        val_x, val_y, val_meta = s1_mod.vectorize(
            val_rows, cache, cidx, ck["phones"], ck["sa_attrs"], C3_NAME, ck["train_feature_stats"]
        )
        te_x, te_y, te_meta = s1_mod.vectorize(
            te_rows, cache, cidx, ck["phones"], ck["sa_attrs"], C3_NAME, ck["train_feature_stats"]
        )
        val_x_std = (val_x - ck["mean"]) / ck["std"]
        te_x_std = (te_x - ck["mean"]) / ck["std"]
        val_probs = s1_mod.predict_probs(net, val_x_std)[:, 1]
        te_probs = s1_mod.predict_probs(net, te_x_std)[:, 1]

        val_phones = [str(r["expected"]) for r in val_meta]
        te_phones = [str(r["expected"]) for r in te_meta]
        te_cons = np.asarray([1 if str(r["expected"]) in s1_mod.CONSONANTS else 0 for r in te_meta], dtype=np.int64)

        # Verify exact match with archived test_predictions.csv
        t_global_f1 = float(ck["threshold"])
        pred_global_f1 = (te_probs >= t_global_f1).astype(np.int64)
        saved_preds = [int(r["classifier_error"]) for r in csv.DictReader(open(fold_dir / "test_predictions.csv", encoding="utf-8-sig"))]
        assert list(pred_global_f1) == saved_preds, f"Mismatch reproducing archived {test_spk}"

        grid_global = [round(x / 100, 2) for x in range(20, 81, 5)]
        t_global_mcc = choose_threshold_metric(val_y, val_probs, grid_global, "mcc", rev)
        pred_global_mcc = (te_probs >= t_global_mcc).astype(np.int64)

        per_ph_t_mcc = fit_per_phone_val_thresholds(val_y, val_probs, val_phones, t_global_f1, rev, min_pos=5, min_neg=5)
        pred_per_ph_mcc = apply_per_phone_thresholds(te_probs, te_phones, per_ph_t_mcc, t_global_f1)

        # Also test hybrid: global val-F1 for normal phones, per-phone val-MCC ONLY for phones whose
        # validation specificity under global t_f is < 0.25 (degenerate/high-FPR phones!)
        per_ph_hybrid = {}
        val_by_ph = defaultdict(list)
        for idx_i, ph in enumerate(val_phones):
            val_by_ph[ph].append(idx_i)
        for ph, idxs in val_by_ph.items():
            ia = np.asarray(idxs, dtype=np.int64)
            yv = val_y[ia]
            pv = val_probs[ia]
            n_neg = int((yv == 0).sum())
            n_pos = int((yv == 1).sum())
            val_spec = float(((yv == 0) & (pv < t_global_f1)).sum()) / n_neg if n_neg > 0 else 1.0
            if n_pos >= 5 and n_neg >= 5 and val_spec < 0.25:
                per_ph_hybrid[ph] = per_ph_t_mcc[ph]
            else:
                per_ph_hybrid[ph] = t_global_f1
        pred_hybrid = apply_per_phone_thresholds(te_probs, te_phones, per_ph_hybrid, t_global_f1)

        for cname, pred in [
            ("Global_ValF1_Archived", pred_global_f1),
            ("Global_ValMCC", pred_global_mcc),
            ("PerPhone_ValMCC_All", pred_per_ph_mcc),
            ("PerPhone_ValMCC_LowSpecOnly", pred_hybrid),
        ]:
            viet_cal_preds[cname]["y"].append(te_y)
            viet_cal_preds[cname]["pred"].append(pred)
            viet_cal_preds[cname]["cons"].append(te_cons)
            viet_cal_preds[cname]["phones"].extend(te_phones)
            viet_cal_preds[cname]["probs"].append(te_probs)
            for sc, mask in [("all_target_phones", np.ones_like(te_y, dtype=bool)), ("consonants", te_cons == 1)]:
                m = rev.binary_counts(te_y[mask], pred[mask])
                viet_cal_fold_rows.append({"calibration": cname, "scope": sc, "test_speaker": test_spk, "val_speaker": val_spk, **m})

    viet_cal_summary = []
    viet_cal_phone_detail = []
    for cname, d in viet_cal_preds.items():
        y_all = np.concatenate(d["y"])
        p_all = np.concatenate(d["pred"])
        c_all = np.concatenate(d["cons"])
        pr_all = np.concatenate(d["probs"])
        phones_all = d["phones"]

        by_ph = defaultdict(list)
        for i, ph in enumerate(phones_all):
            by_ph[ph].append(i)
        tn0_list = []
        for ph, idxs in sorted(by_ph.items()):
            ia = np.asarray(idxs, dtype=np.int64)
            m = rev.binary_counts(y_all[ia], p_all[ia])
            if m["tn"] == 0 and (m["fp"] + m["tn"]) > 0:
                tn0_list.append(ph)
            if ph in {"ð", "z", "θ", "dʒ", "ʒ", "ow", "r", "d", "t"}:
                auc = float(roc_auc_score(y_all[ia], pr_all[ia])) if len(set(y_all[ia])) == 2 else float("nan")
                viet_cal_phone_detail.append({
                    "calibration": cname, "phone": ph, "n": m["n"], "errors": m["tp"] + m["fn"],
                    "auc": round(auc, 4), "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
                    "f1": round(m["f1"], 4), "specificity": round(m["specificity"], 4), "mcc": round(m["mcc"], 4),
                })

        for sc, mask in [("all_target_phones", np.ones_like(y_all, dtype=bool)), ("consonants", c_all == 1)]:
            m = rev.binary_counts(y_all[mask], p_all[mask])
            fold_f1s = [r["f1"] for r in viet_cal_fold_rows if r["calibration"] == cname and r["scope"] == sc]
            viet_cal_summary.append({
                "calibration": cname, "scope": sc, **m,
                "speaker_mean_f1": round(statistics.mean(fold_f1s), 4),
                "speaker_sd_f1": round(statistics.stdev(fold_f1s), 4),
                "num_tn0_phones": len(tn0_list),
                "tn0_phones": ",".join(tn0_list),
            })

    write_csv(OUT_DIR / "viet_archived_c3_calibration_summary.csv", viet_cal_summary)
    write_csv(OUT_DIR / "viet_archived_c3_calibration_by_phone.csv", viet_cal_phone_detail)

    print("Archived Vietnamese C3 Calibration Summary (all_target_phones):")
    for r in viet_cal_summary:
        if r["scope"] == "all_target_phones":
            print(f"  {r['calibration']:28s} F1={r['f1']*100:.2f}% BalAcc={r['balanced_accuracy']*100:.2f}% MCC={r['mcc']:.4f} Spec={r['specificity']*100:.2f}% TN0={r['num_tn0_phones']} ({r['tn0_phones']})")
    print("Key degenerate phones under PerPhone_ValMCC_All vs Archived:")
    for r in viet_cal_phone_detail:
        if r["calibration"] in {"Global_ValF1_Archived", "PerPhone_ValMCC_All", "PerPhone_ValMCC_LowSpecOnly"} and r["phone"] in {"ð", "z", "θ", "dʒ", "ow"}:
            print(f"  {r['calibration']:28s} /{r['phone']:2s}/ AUC={r['auc']:.3f} TP={r['tp']:3d} FP={r['fp']:3d} FN={r['fn']:3d} TN={r['tn']:3d} Spec={r['specificity']*100:5.1f}% MCC={r['mcc']:.3f}")

    # =========================================================================
    # UPGRADE 1 & 2B: LOLO-24 CONVERGED STAGE 2 LOGREG (max_iter=2000) +
    #                 LOLO-24 VALIDATION-ONLY PER-PHONE CALIBRATION
    # =========================================================================
    print("\n--- UPGRADE 1 & 2B: LOLO-24 Stage 2 LogReg-C3 (max_iter=2000) & Per-Phone Calibration ---")
    # Also load existing LOLO-24 Stage 2 MLP C3 & C1+SA & Target-Prior by-speaker results for exact paired tests!
    existing_s2 = list(csv.DictReader(open(OUT_DIR / "lolo24_stage2_by_speaker.csv", encoding="utf-8-sig")))
    s2_existing_lookup = {(r["scope"], r["model"], r["test_speaker"]): r for r in existing_s2}

    lolo_s2_logreg_spk = []
    lolo_s1_cal_spk = []
    lolo_cal_lookup = {}  # (scope, cal_name, spk) -> (tp, fp, fn, tn)
    lolo_s2_lr_lookup = {}  # (scope, spk) -> dict

    # Also save converged Vietnamese Stage 2 LogReg on exact archived C3 gate (3,573 errors)
    viet_s2_lr_archived = []

    for l1, pairs in rev.LOLO_PAIRS.items():
        l1_spks = {s for pair in pairs for s in pair}
        train_spks = [s for s in all_speakers if s not in l1_spks]
        t_stats = corpus.compute_train_stats(train_spks)
        tr_x_raw, tr_y, _, _, _, tr_obs, _, _ = corpus.build_matrix(train_spks, rev.CONFIG_FLAGS["C3"], t_stats)

        # Fit Stage 2 LogisticRegression once per L1 (same 20 training speakers for all 4 test speakers!)
        tr_err_idx = np.where(tr_y == 1)[0]
        tr_x_err_raw = tr_x_raw[tr_err_idx]
        tr_obs_err = [tr_obs[i] for i in tr_err_idx]
        id_to_lbl = sorted(set(tr_obs_err))
        lbl_to_id = {l: i for i, l in enumerate(id_to_lbl)}
        tr_y_s2 = np.asarray([lbl_to_id[l] for l in tr_obs_err], dtype=np.int64)
        tr_x_s2_mean = tr_x_err_raw.mean(axis=0, keepdims=True)
        tr_x_s2_std = tr_x_err_raw.std(axis=0, keepdims=True)
        tr_x_s2_std[tr_x_s2_std < 1e-6] = 1.0
        tr_x_s2 = (tr_x_err_raw - tr_x_s2_mean) / tr_x_s2_std

        clf_s2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=17, solver="lbfgs")
        clf_s2.fit(tr_x_s2, tr_y_s2)
        n_iter_used = int(clf_s2.n_iter_[0])

        # Stage 1 C3 MLP (exact same training as run_revision_experiments.py to match LOLO-24 C3 gates!)
        for test_spk, val_spk in pairs:
            va_x_raw, va_y, _, _, va_exp, _, _, _ = corpus.build_matrix([val_spk], rev.CONFIG_FLAGS["C3"], t_stats)
            te_x_raw, te_y, _, te_cons, te_exp, te_obs, _, te_keys = corpus.build_matrix([test_spk], rev.CONFIG_FLAGS["C3"], t_stats)
            tr_x_s1, [va_x_s1, te_x_s1] = rev.standardize_splits(tr_x_raw, va_x_raw, te_x_raw)
            va_p, te_p = rev.train_stage1_mlp(tr_x_s1, tr_y, va_x_s1, te_x_s1, device=device, weighted=True, epochs=80, seed=13)

            grid_g = [round(x / 100, 2) for x in range(20, 81, 5)]
            t_g_f1 = choose_threshold_metric(va_y, va_p, grid_g, "f1", rev)
            pred_g_f1 = (te_p >= t_g_f1).astype(np.int64)

            t_g_mcc = choose_threshold_metric(va_y, va_p, grid_g, "mcc", rev)
            pred_g_mcc = (te_p >= t_g_mcc).astype(np.int64)

            # Validation-only per-phone MCC calibration
            per_ph_t = fit_per_phone_val_thresholds(va_y, va_p, va_exp, t_g_f1, rev, min_pos=5, min_neg=5)
            pred_pp_mcc = apply_per_phone_thresholds(te_p, te_exp, per_ph_t, t_g_f1)

            # Hybrid low-specificity-only per-phone MCC calibration
            per_ph_hyb = {}
            val_by_ph = defaultdict(list)
            for ii, ph in enumerate(va_exp):
                val_by_ph[ph].append(ii)
            for ph, idxs in val_by_ph.items():
                ia = np.asarray(idxs, dtype=np.int64)
                yv, pv = va_y[ia], va_p[ia]
                n_neg, n_pos = int((yv == 0).sum()), int((yv == 1).sum())
                vspec = float(((yv == 0) & (pv < t_g_f1)).sum()) / n_neg if n_neg else 1.0
                per_ph_hyb[ph] = per_ph_t[ph] if (n_pos >= 5 and n_neg >= 5 and vspec < 0.25) else t_g_f1
            pred_hyb = apply_per_phone_thresholds(te_p, te_exp, per_ph_hyb, t_g_f1)

            for cname, pred in [
                ("Global_ValF1", pred_g_f1),
                ("Global_ValMCC", pred_g_mcc),
                ("PerPhone_ValMCC_All", pred_pp_mcc),
                ("PerPhone_ValMCC_LowSpecOnly", pred_hyb),
            ]:
                for sc, mask in [("all_target_phones", np.ones_like(te_y, dtype=bool)), ("consonants", te_cons == 1)]:
                    m = rev.binary_counts(te_y[mask], pred[mask])
                    lolo_s1_cal_spk.append({"l1": l1, "test_speaker": test_spk, "scope": sc, "calibration": cname, **m})
                    lolo_cal_lookup[(sc, cname, test_spk)] = (m["tp"], m["fp"], m["fn"], m["tn"])

            # Stage 2 LogReg-C3 prediction on this held-out speaker's error rows
            te_err_idx = np.where(te_y == 1)[0]
            te_x_s2 = (te_x_raw[te_err_idx] - tr_x_s2_mean) / tr_x_s2_std
            lr_preds = [id_to_lbl[int(i)] for i in clf_s2.predict(te_x_s2)]
            te_truth = [te_obs[i] for i in te_err_idx]
            err_gate = pred_g_f1[te_err_idx]
            err_cons = te_cons[te_err_idx]

            # Sanity-check exact match with existing LOLO-24 C3 gate count
            assert int(err_gate.sum()) == int(s2_existing_lookup[("all_target_phones", "C3", test_spk)]["c3_gate_flagged"]), (
                f"C3 gate mismatch on {test_spk}"
            )

            for sc, only_cons in [("all_target_phones", False), ("consonants", True)]:
                idxs = [i for i in range(len(te_truth)) if (not only_cons or err_cons[i] == 1)]
                n_gold = len(idxs)
                orc_ok = sum(1 for i in idxs if lr_preds[i] == te_truth[i])
                g_idxs = [i for i in idxs if err_gate[i] == 1]
                g_ok = sum(1 for i in g_idxs if lr_preds[i] == te_truth[i])
                rec = {
                    "l1": l1, "test_speaker": test_spk, "scope": sc, "model": "LogReg-C3",
                    "lbfgs_iters": n_iter_used, "gold_errors": n_gold,
                    "oracle_correct": orc_ok, "oracle_accuracy": orc_ok / n_gold,
                    "c3_gate_flagged": len(g_idxs), "c3_gate_correct": g_ok,
                    "c3_gate_accuracy": g_ok / len(g_idxs),
                    "e2e_coverage": g_ok / n_gold,
                }
                lolo_s2_logreg_spk.append(rec)
                lolo_s2_lr_lookup[(sc, test_spk)] = rec

            if l1 == "Vietnamese":
                arch_g = [archived_gates[te_keys[i]] for i in te_err_idx]
                viet_s2_lr_archived.append((test_spk, te_truth, lr_preds, arch_g, err_cons))

        print(f"  Completed LOLO upgrade for {l1} (Stage 2 LogReg converged in {n_iter_used} iters; {time.perf_counter()-t0:.1f}s)")

    write_csv(OUT_DIR / "lolo24_stage2_logreg_by_speaker.csv", lolo_s2_logreg_spk)
    write_csv(OUT_DIR / "lolo24_stage1_calibration_by_speaker.csv", lolo_s1_cal_spk)

    # Summarize converged Vietnamese Stage 2 LogReg on archived C3 gate
    v_lr_rows = []
    for sc, only_cons in [("strict_all", False), ("consonant_only", True)]:
        n_g = orc_ok = f_n = f_ok = 0
        for _, tr_l, pr_l, ag, ec in viet_s2_lr_archived:
            for t, p, g, c in zip(tr_l, pr_l, ag, ec):
                if only_cons and c != 1:
                    continue
                n_g += 1
                if t == p: orc_ok += 1
                if g == 1:
                    f_n += 1
                    if t == p: f_ok += 1
        v_lr_rows.append({
            "mode": sc, "gold_errors": n_g, "oracle_correct": orc_ok, "oracle_accuracy": round(orc_ok / n_g, 4),
            "archived_c3_gate_flagged": f_n, "archived_c3_gate_correct": f_ok,
            "archived_c3_gate_accuracy": round(f_ok / f_n, 4), "e2e_coverage": round(f_ok / n_g, 4),
        })
    write_csv(OUT_DIR / "viet_stage2_logreg_converged.csv", v_lr_rows)

    # Summarize LOLO-24 Stage 2 LogReg-C3 by L1, Overall, and Paired Contrasts vs MLP-C3 / C1+SA / Target-Prior
    lr_by_l1 = []
    lr_overall = []
    lr_paired = []
    for sc in ("all_target_phones", "consonants"):
        for l1, pairs in rev.LOLO_PAIRS.items():
            spks = [p[0] for p in pairs]
            gold = sum(lolo_s2_lr_lookup[(sc, s)]["gold_errors"] for s in spks)
            orc = sum(lolo_s2_lr_lookup[(sc, s)]["oracle_correct"] for s in spks)
            gn = sum(lolo_s2_lr_lookup[(sc, s)]["c3_gate_flagged"] for s in spks)
            gok = sum(lolo_s2_lr_lookup[(sc, s)]["c3_gate_correct"] for s in spks)
            lr_by_l1.append({
                "scope": sc, "l1": l1, "gold_errors": gold,
                "oracle_accuracy": round(orc / gold, 4),
                "c3_gate_flagged": gn, "c3_gate_correct": gok,
                "c3_gate_accuracy": round(gok / gn, 4),
                "e2e_coverage": round(gok / gold, 4),
            })
        gold = sum(lolo_s2_lr_lookup[(sc, s)]["gold_errors"] for s in all_speakers)
        orc = sum(lolo_s2_lr_lookup[(sc, s)]["oracle_correct"] for s in all_speakers)
        gn = sum(lolo_s2_lr_lookup[(sc, s)]["c3_gate_flagged"] for s in all_speakers)
        gok = sum(lolo_s2_lr_lookup[(sc, s)]["c3_gate_correct"] for s in all_speakers)
        ci_g = rev.cluster_bootstrap_ci(
            all_speakers,
            lambda ss: 100.0 * sum(lolo_s2_lr_lookup[(sc, s)]["c3_gate_correct"] for s in ss)
            / sum(lolo_s2_lr_lookup[(sc, s)]["c3_gate_flagged"] for s in ss),
        )
        ci_e2e = rev.cluster_bootstrap_ci(
            all_speakers,
            lambda ss: 100.0 * sum(lolo_s2_lr_lookup[(sc, s)]["c3_gate_correct"] for s in ss)
            / sum(lolo_s2_lr_lookup[(sc, s)]["gold_errors"] for s in ss),
        )
        lr_overall.append({
            "scope": sc, "model": "LogReg-C3", "gold_errors": gold,
            "oracle_correct": orc, "oracle_accuracy": round(orc / gold, 4),
            "c3_gate_flagged": gn, "c3_gate_correct": gok,
            "c3_gate_accuracy": round(gok / gn, 4),
            "c3_gate_ci95_lo_pct": round(ci_g["ci_lo"], 2), "c3_gate_ci95_hi_pct": round(ci_g["ci_hi"], 2),
            "e2e_coverage": round(gok / gold, 4),
            "e2e_ci95_lo_pct": round(ci_e2e["ci_lo"], 2), "e2e_ci95_hi_pct": round(ci_e2e["ci_hi"], 2),
        })

        for other in ("C3", "C1+SA", "C1", "Target-Prior", "Raw CTC"):
            def acc_lr(ss):
                return 100.0 * sum(lolo_s2_lr_lookup[(sc, s)]["c3_gate_correct"] for s in ss) / sum(lolo_s2_lr_lookup[(sc, s)]["c3_gate_flagged"] for s in ss)
            def acc_other(ss):
                return 100.0 * sum(int(s2_existing_lookup[(sc, other, s)]["c3_gate_correct"]) for s in ss) / sum(int(s2_existing_lookup[(sc, other, s)]["c3_gate_flagged"]) for s in ss)
            ci = rev.cluster_bootstrap_ci(all_speakers, lambda ss: acc_lr(ss) - acc_other(ss))
            diffs = [acc_lr([s]) - acc_other([s]) for s in all_speakers]
            wins = sum(1 for d in diffs if d > 0)
            _, pval = wilcoxon(diffs)
            lr_paired.append({
                "scope": sc, "contrast": f"LogReg-C3 minus {other}",
                "point_pp": round(ci["point"], 3), "ci95_lo_pp": round(ci["ci_lo"], 3),
                "ci95_hi_pp": round(ci["ci_hi"], 3), "speakers_positive": f"{wins}/24",
                "wilcoxon_p": round(float(pval), 6),
            })

    write_csv(OUT_DIR / "lolo24_stage2_logreg_by_l1.csv", lr_by_l1)
    write_csv(OUT_DIR / "lolo24_stage2_logreg_overall.csv", lr_overall)
    write_csv(OUT_DIR / "lolo24_stage2_logreg_paired.csv", lr_paired)

    # Summarize LOLO-24 Stage 1 calibration
    cal_overall = []
    cal_paired = []
    for sc in ("all_target_phones", "consonants"):
        for cname in ("Global_ValF1", "Global_ValMCC", "PerPhone_ValMCC_All", "PerPhone_ValMCC_LowSpecOnly"):
            tp = sum(lolo_cal_lookup[(sc, cname, s)][0] for s in all_speakers)
            fp = sum(lolo_cal_lookup[(sc, cname, s)][1] for s in all_speakers)
            fn = sum(lolo_cal_lookup[(sc, cname, s)][2] for s in all_speakers)
            tn = sum(lolo_cal_lookup[(sc, cname, s)][3] for s in all_speakers)
            prec = tp / (tp + fp)
            rec = tp / (tp + fn)
            f1 = 2 * tp / (2 * tp + fp + fn)
            spec = tn / (tn + fp)
            bal = 0.5 * (rec + spec)
            mcc = (tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            cal_overall.append({
                "scope": sc, "calibration": cname, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                "specificity": round(spec, 4), "balanced_accuracy": round(bal, 4), "mcc": round(mcc, 4),
            })
        # Paired contrast on F1 & MCC vs Global_ValF1
        def f1_of(cn, ss):
            tp = sum(lolo_cal_lookup[(sc, cn, s)][0] for s in ss)
            fp = sum(lolo_cal_lookup[(sc, cn, s)][1] for s in ss)
            fn = sum(lolo_cal_lookup[(sc, cn, s)][2] for s in ss)
            return 100.0 * 2 * tp / (2 * tp + fp + fn)
        def mcc_of(cn, ss):
            tp = sum(lolo_cal_lookup[(sc, cn, s)][0] for s in ss)
            fp = sum(lolo_cal_lookup[(sc, cn, s)][1] for s in ss)
            fn = sum(lolo_cal_lookup[(sc, cn, s)][2] for s in ss)
            tn = sum(lolo_cal_lookup[(sc, cn, s)][3] for s in ss)
            return (tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        for cn in ("Global_ValMCC", "PerPhone_ValMCC_All", "PerPhone_ValMCC_LowSpecOnly"):
            ci_f1 = rev.cluster_bootstrap_ci(all_speakers, lambda ss: f1_of(cn, ss) - f1_of("Global_ValF1", ss))
            ci_mcc = rev.cluster_bootstrap_ci(all_speakers, lambda ss: mcc_of(cn, ss) - mcc_of("Global_ValF1", ss))
            d_f1 = [f1_of(cn, [s]) - f1_of("Global_ValF1", [s]) for s in all_speakers]
            d_mcc = [mcc_of(cn, [s]) - mcc_of("Global_ValF1", [s]) for s in all_speakers]
            _, pf1 = wilcoxon(d_f1)
            _, pmcc = wilcoxon(d_mcc)
            cal_paired.append({
                "scope": sc, "contrast": f"{cn} minus Global_ValF1",
                "f1_diff_pp": round(ci_f1["point"], 3), "f1_ci95_lo": round(ci_f1["ci_lo"], 3), "f1_ci95_hi": round(ci_f1["ci_hi"], 3),
                "f1_wins": f"{sum(x>0 for x in d_f1)}/24", "f1_p": round(float(pf1), 6),
                "mcc_diff": round(ci_mcc["point"], 4), "mcc_ci95_lo": round(ci_mcc["ci_lo"], 4), "mcc_ci95_hi": round(ci_mcc["ci_hi"], 4),
                "mcc_wins": f"{sum(x>0 for x in d_mcc)}/24", "mcc_p": round(float(pmcc), 6),
            })

    write_csv(OUT_DIR / "lolo24_stage1_calibration_overall.csv", cal_overall)
    write_csv(OUT_DIR / "lolo24_stage1_calibration_paired.csv", cal_paired)

    print("\n=== LOLO-24 STAGE 2 LOGREG-C3 OVERALL ===")
    for r in lr_overall:
        print(" ", r)
    print("\n=== LOLO-24 STAGE 2 LOGREG-C3 BY L1 (all_target_phones) ===")
    for r in lr_by_l1:
        if r["scope"] == "all_target_phones":
            print(" ", r)
    print("\n=== LOLO-24 STAGE 2 LOGREG-C3 PAIRED (all_target_phones) ===")
    for r in lr_paired:
        if r["scope"] == "all_target_phones":
            print(" ", r)
    print("\n=== LOLO-24 STAGE 1 CALIBRATION OVERALL (all_target_phones) ===")
    for r in cal_overall:
        if r["scope"] == "all_target_phones":
            print(" ", r)
    print("\n=== LOLO-24 STAGE 1 CALIBRATION PAIRED (all_target_phones) ===")
    for r in cal_paired:
        if r["scope"] == "all_target_phones":
            print(" ", r)


if __name__ == "__main__":
    main()
