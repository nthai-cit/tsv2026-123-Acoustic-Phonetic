"""Fast P1 scientific polishes & verification audits (zero encoder re-runs):
  1. Confidence-based CTC baselines (Reviewer VI.7 / R2.3):
       - s^(1) = 1 - pi_{i, p_i} (Target Posterior Error Score, val-tuned threshold)
       - s^(2) = max_{q != p_i} pi_{i, q} - pi_{i, p_i} (Posterior Margin Error Score, val-tuned threshold)
     Evaluated on LOLO-24 Protocol A, LOLO-24 Protocol B (strictly zero-shot on 20 source speakers),
     and primary Vietnamese 4-fold benchmark, plus 24-speaker paired cluster bootstrap CIs & Wilcoxon tests.
  2. Paired 24-speaker uncertainty for E2E Deletion F1 (Reviewer VI.5):
       - 2S C3-MLP + LogReg-Unw vs. SS-LogReg-Unw (both det-F1 and diag-F1 on [0.05, 0.95] grid)
       - 10,000-draw 24-speaker paired cluster bootstrap 95% CI, Wilcoxon signed-rank p, 6-L1 sign count.
  3. Exact separate same-normalized-symbol exclusion vs. shared-anchor ER exclusion in BOTH
     Stage 1 and Stage 2 on LOLO-24 (Reviewer VI.9).
  4. Exact audit of same-normalized-symbol Stage 2 predictions (o_hat_i == p_i) on flagged errors
     for Bal/Unw MLP & LogReg (Reviewer VI.4).
"""
from __future__ import annotations

import csv
import importlib.util
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SUPP_DIR = ROOT / "supplementary"
DETAILS_CSV = ROOT / "data" / "eval_l2arctic_raw_regenerated_details.csv"
CACHE_JSON = ROOT / "data" / "meta_classifier_feature_cache.raw_v1.json"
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


def paired_boot_24(diffs: list[float], l1_groups: list[str], n_boot: int = 10000, seed: int = 42) -> dict:
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nz = arr[np.abs(arr) > 1e-12]
    pv = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else 1.0
    by_l1 = defaultdict(list)
    for g, d in zip(l1_groups, diffs):
        by_l1[g].append(d)
    l1_means = [float(np.mean(v)) for v in by_l1.values()]
    l1_pos = sum(1 for v in l1_means if v > 0)
    return {
        "mean_diff_pp": round(float(arr.mean()), 2),
        "ci95_lo_pp": round(float(lo), 2),
        "ci95_hi_pp": round(float(hi), 2),
        "wilcoxon_p": round(pv, 5),
        "spk_pos": f"{int((arr > 0).sum())}/{len(arr)}",
        "l1_pos": f"{l1_pos}/{len(l1_means)}",
    }


def compute_conf_scores_for_spk(b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return s1 = 1 - pi_{i,p_i} and s2 = max_{q != p_i} pi_{i,q} - pi_{i,p_i}."""
    post = b["post"].astype(np.float64)
    canon = b["canon"]
    has_exp = canon.sum(axis=1) > 0.5
    exp_idx = np.argmax(canon, axis=1)
    row_i = np.arange(b["n"])
    pi_target = np.where(has_exp, post[row_i, exp_idx], 0.0)
    post_other = post.copy()
    post_other[row_i[has_exp], exp_idx[has_exp]] = -1.0
    max_other = post_other.max(axis=1)
    return 1.0 - pi_target, max_other - pi_target


def eval_binary_summary(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    p = 100.0 * tp / (tp + fp) if (tp + fp) else 0.0
    r = 100.0 * tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "prec_pct": round(p, 2), "rec_pct": round(r, 2), "f1_pct": round(f1, 2), "mcc": round(mcc, 4), "roc_auc": round(auc, 4)}


def choose_diag_f1_thresh(y_err_v, obs_v, scores_v, pred_lbl_v, grid):
    best_t, best_f1 = grid[0], -1.0
    n_e = int(y_err_v.sum())
    for t in grid:
        fl = scores_v >= t
        nf = int(fl.sum())
        cd = sum(1 for k in range(len(y_err_v)) if fl[k] and y_err_v[k] == 1 and pred_lbl_v[k] == obs_v[k])
        pd = cd / nf if nf else 0.0
        rd = cd / n_e if n_e else 0.0
        f1d = round(2 * pd * rd / (pd + rd), 6) if (pd + rd) else 0.0
        if f1d > best_f1:
            best_f1, best_t = f1d, t
    return best_t


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== P1 FINAL POLISHES & VERIFICATION ON {device} ===")

    rev = load_module("rev_mod", ROOT / "code" / "run_revision_experiments.py")
    unw = load_module("unw_mod", ROOT / "code" / "run_unweighted_stage2_check.py")
    unw.rev = rev
    corpus = rev.PreloadedCorpus(DETAILS_CSV, CACHE_JSON)

    fold_pairs = [(l1, ts, vs) for l1, pairs in rev.LOLO_PAIRS.items() for ts, vs in pairs]
    all_spks = [ts for _, ts, _ in fold_pairs]
    spk_to_l1 = {ts: l1 for l1, ts, _ in fold_pairs}
    l1_list = [spk_to_l1[s] for s in all_spks]

    # =========================================================================
    # 1. CONFIDENCE-BASED CTC BASELINES (Reviewer VI.7 / R2.3)
    # =========================================================================
    print("\n[1/4] Computing Confidence-Based CTC Baselines (Target Posterior & Posterior Margin)...")
    grid_s1 = [round(x / 100.0, 2) for x in range(5, 96, 5)]
    grid_s2 = [round(x / 100.0, 2) for x in range(-95, 96, 5)]
    spk_scores = {s: compute_conf_scores_for_spk(corpus.speakers[s]) for s in all_spks}

    conf_summary = []
    conf_by_spk = []

    for proto_name, is_proto_b in [("LOLO-24_ProtocolA", False), ("LOLO-24_ProtocolB_ZeroShot", True)]:
        for b_idx, (bname, grid) in enumerate([
            ("CTC-TargetPost (1-pi_t)", grid_s1),
            ("CTC-Margin (max_other-pi_t)", grid_s2),
        ]):
            proto_b_thresh = {}
            if is_proto_b:
                for l1 in rev.LOLO_PAIRS:
                    src_spks = [s for s in all_spks if spk_to_l1[s] != l1]
                    src_y = np.concatenate([corpus.speakers[s]["y_err"] for s in src_spks])
                    src_sc = np.concatenate([spk_scores[s][b_idx] for s in src_spks])
                    tb_l1, _ = rev.choose_threshold(src_y, src_sc, grid)
                    proto_b_thresh[l1] = tb_l1

            yt_all, yp_all, sc_all = [], [], []
            spk_f1s = {}
            for l1, ts, vs in fold_pairs:
                if is_proto_b:
                    tb = proto_b_thresh[l1]
                else:
                    tb, _ = rev.choose_threshold(corpus.speakers[vs]["y_err"], spk_scores[vs][b_idx], grid)
                te_y = corpus.speakers[ts]["y_err"]
                te_s = spk_scores[ts][b_idx]
                te_p = (te_s >= tb).astype(np.int64)
                yt_all.append(te_y); yp_all.append(te_p); sc_all.append(te_s)
                sm = eval_binary_summary(te_y, te_p, te_s)
                spk_f1s[ts] = sm["f1_pct"]
                conf_by_spk.append({"protocol": proto_name, "baseline": bname, "l1": l1, "speaker": ts, "val_source": "20_source_spks" if is_proto_b else vs, "threshold": tb, **sm})

            ov = eval_binary_summary(np.concatenate(yt_all), np.concatenate(yp_all), np.concatenate(sc_all))
            ov_row = {
                "protocol": proto_name, "baseline": bname,
                "spk_mean_f1_pct": round(float(np.mean(list(spk_f1s.values()))), 2),
                "spk_sd_f1_pct": round(float(np.std(list(spk_f1s.values()), ddof=1)), 2),
                **ov,
            }
            conf_summary.append(ov_row)
            print(f"  [{proto_name:26s}] {bname:28s}: Pooled F1={ov_row['f1_pct']:5.2f}% (P={ov_row['prec_pct']:5.2f}% R={ov_row['rec_pct']:5.2f}%) MCC={ov_row['mcc']:.4f} AUC={ov_row['roc_auc']:.4f} Mean={ov_row['spk_mean_f1_pct']:5.2f}+/-{ov_row['spk_sd_f1_pct']:.2f}%")

    # Vietnamese 4-fold for both confidence baselines
    for b_idx, (bname, grid) in enumerate([
        ("CTC-TargetPost (1-pi_t)", grid_s1),
        ("CTC-Margin (max_other-pi_t)", grid_s2),
    ]):
        yt_v, yp_v, sc_v, v_f1s = [], [], [], []
        for ts, vs in rev.LOLO_PAIRS["Vietnamese"]:
            tb, _ = rev.choose_threshold(corpus.speakers[vs]["y_err"], spk_scores[vs][b_idx], grid)
            te_y = corpus.speakers[ts]["y_err"]; te_s = spk_scores[ts][b_idx]; te_p = (te_s >= tb).astype(np.int64)
            yt_v.append(te_y); yp_v.append(te_p); sc_v.append(te_s)
            v_f1s.append(eval_binary_summary(te_y, te_p, te_s)["f1_pct"])
        ov = eval_binary_summary(np.concatenate(yt_v), np.concatenate(yp_v), np.concatenate(sc_v))
        ov_row = {"protocol": "Vietnamese_4Fold", "baseline": bname, "spk_mean_f1_pct": round(float(np.mean(v_f1s)), 2), "spk_sd_f1_pct": round(float(np.std(v_f1s, ddof=1)), 2), **ov}
        conf_summary.append(ov_row)
        print(f"  [{'Vietnamese_4Fold':26s}] {bname:28s}: Pooled F1={ov_row['f1_pct']:5.2f}% (P={ov_row['prec_pct']:5.2f}% R={ov_row['rec_pct']:5.2f}%) MCC={ov_row['mcc']:.4f} AUC={ov_row['roc_auc']:.4f}")

    # Load per-speaker C0, C3, Raw CTC F1s from supplementary/lolo24_all_configs_stage1_by_speaker.csv
    c0_f1_map, c3_f1_map, raw_f1_map = {}, {}, {}
    with (SUPP_DIR / "lolo24_all_configs_stage1_by_speaker.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["scope"] != "all_target_phones":
                continue
            if r["model"] == "C0": c0_f1_map[r["test_speaker"]] = 100.0 * float(r["f1"])
            elif r["model"] == "C3": c3_f1_map[r["test_speaker"]] = 100.0 * float(r["f1"])
            elif r["model"] == "Raw CTC": raw_f1_map[r["test_speaker"]] = 100.0 * float(r["f1"])

    conf_paired_rows = []
    for bname in ("CTC-TargetPost (1-pi_t)", "CTC-Margin (max_other-pi_t)"):
        b_map = {r["speaker"]: r["f1_pct"] for r in conf_by_spk if r["protocol"] == "LOLO-24_ProtocolA" and r["baseline"] == bname}
        for ref_name, ref_map, reverse in [
            (f"{bname} - Raw CTC", raw_f1_map, False),
            (f"C0 - {bname}", c0_f1_map, True),
            (f"C3 - {bname}", c3_f1_map, True),
        ]:
            diffs = [(ref_map[s] - b_map[s]) if reverse else (b_map[s] - ref_map[s]) for s in all_spks]
            st = paired_boot_24(diffs, l1_list)
            conf_paired_rows.append({"comparison": ref_name, **st})
            print(f"  Paired {ref_name:44s}: {st['mean_diff_pp']:+6.2f} pp (95% CI [{st['ci95_lo_pp']:+6.2f}, {st['ci95_hi_pp']:+6.2f}], p={st['wilcoxon_p']:.5f}, spk={st['spk_pos']}, L1={st['l1_pos']})")

    write_csv(SUPP_DIR / "confidence_ctc_baselines_summary.csv", conf_summary)
    write_csv(SUPP_DIR / "confidence_ctc_baselines_by_speaker.csv", conf_by_spk)
    write_csv(SUPP_DIR / "confidence_ctc_baselines_paired_stats.csv", conf_paired_rows)

    # =========================================================================
    # 2, 3, 4. EXACT LOLO-24 C3 + SS-LOGREG-UNW PASS (CUDA)
    # =========================================================================
    print("\n[2-4/4] Running exact LOLO-24 C3 + SS-LogReg-Unw pass (paired E2E Del F1, separate exclusions & same-symbol S2 audit)...")
    grid_sym = [round(x / 100.0, 2) for x in range(5, 96, 5)]

    # Identify shared-anchor ER keys directly from raw CSV
    shared_anchor_keys: set[tuple] = set()
    with DETAILS_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    for i in range(len(raw_rows) - 1):
        a, b = raw_rows[i], raw_rows[i + 1]
        if a["speaker_id"] == b["speaker_id"] and a["sample_id"] == b["sample_id"] and a["start"] == b["start"] and a["end"] == b["end"]:
            shared_anchor_keys.add((a["speaker_id"], a["sample_id"], int(a["index"])))
            shared_anchor_keys.add((b["speaker_id"], b["sample_id"], int(b["index"])))

    # Per-speaker prediction collection
    all_y, all_s1_pred, all_s1_prob = [], [], []
    all_is_shared, all_is_same_sym, all_is_viet = [], [], []
    all_exp, all_obs = [], []
    all_s2 = {k: [] for k in ("MLP-Bal", "MLP-Unw", "LR-Bal", "LR-Unw")}
    e2e_del_per_spk = defaultdict(dict)

    flags_c3 = rev.CONFIG_FLAGS["C3"]
    for l1, ts, vs in fold_pairs:
        tr_spks = [s for s in all_spks if spk_to_l1[s] != l1]
        stats = corpus.compute_train_stats(tr_spks)
        tr_x, tr_y, _, _, _, tr_obs, _, _ = corpus.build_matrix(tr_spks, flags_c3, stats)
        va_x, va_y, _, _, _, va_obs, _, _ = corpus.build_matrix([vs], flags_c3, stats)
        te_x, te_y, _, _, te_exp, te_obs, _, te_keys = corpus.build_matrix([ts], flags_c3, stats)

        tr_s, [va_s, te_s] = rev.standardize_splits(tr_x, va_x, te_x)
        va_p, te_p = rev.train_stage1_mlp(tr_s, tr_y, va_s, te_s, device=device, weighted=True, epochs=80, seed=13)
        tb_det, _ = rev.choose_threshold(va_y, va_p, grid_sym)
        pred1 = (te_p >= tb_det).astype(np.int64)

        tr_ei = np.where(tr_y == 1)[0]
        va_ei = np.where(va_y == 1)[0]
        id2l = sorted({tr_obs[i] for i in tr_ei})
        l2id = {l: i for i, l in enumerate(id2l)}
        tr_ys2 = np.asarray([l2id[tr_obs[i]] for i in tr_ei], dtype=np.int64)
        va_truth_err = [va_obs[i] for i in va_ei]
        tr_s2, [va_s2_all, te_s2_all] = rev.standardize_splits(tr_x[tr_ei], va_x, te_x)
        va_s2_err = va_s2_all[va_ei]
        comb_s2 = np.vstack([va_s2_all, te_s2_all])
        n_va = len(va_y)

        mlp_bal_comb, _, _ = rev.train_stage2_mlp(tr_s2, tr_ys2, va_s2_err, va_truth_err, comb_s2, id2l, device=device, epochs=120, seed=17)
        mlp_unw_comb = unw.train_stage2_mlp_unweighted(tr_s2, tr_ys2, va_s2_err, va_truth_err, comb_s2, id2l, device=device, epochs=120, seed=17, rev=rev)
        lr_bal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=17, solver="lbfgs").fit(tr_s2, tr_ys2)
        lr_unw = LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=17, solver="lbfgs").fit(tr_s2, tr_ys2)
        lru_va = [id2l[int(i)] for i in lr_unw.predict(va_s2_all)]
        lru_te = [id2l[int(i)] for i in lr_unw.predict(te_s2_all)]
        lrb_te = [id2l[int(i)] for i in lr_bal.predict(te_s2_all)]
        mlp_bal_te = mlp_bal_comb[n_va:]
        mlp_unw_te = mlp_unw_comb[n_va:]

        tb_diag_2s = choose_diag_f1_thresh(va_y, va_obs, va_p, lru_va, grid_sym)

        # Single-Stage 41-class Unweighted Logistic Regression
        ss_id2l = ["<correct>"] + id2l
        ss_l2id = {l: i for i, l in enumerate(ss_id2l)}
        tr_y_ss = np.asarray([0 if tr_y[i] == 0 else ss_l2id[tr_obs[i]] for i in range(len(tr_y))], dtype=np.int64)
        ss_lr = LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=17, solver="lbfgs").fit(tr_s, tr_y_ss)
        va_ss_prob = ss_lr.predict_proba(va_s)
        te_ss_prob = ss_lr.predict_proba(te_s)
        va_ss_serr = 1.0 - va_ss_prob[:, 0]
        te_ss_serr = 1.0 - te_ss_prob[:, 0]
        va_ss_lbl = [ss_id2l[int(1 + np.argmax(va_ss_prob[i, 1:]))] for i in range(n_va)]
        te_ss_lbl = [ss_id2l[int(1 + np.argmax(te_ss_prob[i, 1:]))] for i in range(len(te_y))]
        tb_det_ss, _ = rev.choose_threshold(va_y, va_ss_serr, grid_sym)
        tb_diag_ss = choose_diag_f1_thresh(va_y, va_obs, va_ss_serr, va_ss_lbl, grid_sym)

        def del_f1_for(flags, pred_lbls):
            tp_d = sum(1 for k in range(len(te_y)) if flags[k] and te_y[k] == 1 and te_obs[k] == DELETE_LABEL and pred_lbls[k] == DELETE_LABEL)
            pred_d = sum(1 for k in range(len(te_y)) if flags[k] and pred_lbls[k] == DELETE_LABEL)
            true_d = sum(1 for k in range(len(te_y)) if te_y[k] == 1 and te_obs[k] == DELETE_LABEL)
            p = 100.0 * tp_d / pred_d if pred_d else 0.0
            r = 100.0 * tp_d / true_d if true_d else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            return {"tp": tp_d, "pred": pred_d, "true": true_d, "p": p, "r": r, "f1": f1}

        e2e_del_per_spk["2S_LR_Unw_det"][ts] = del_f1_for(te_p >= tb_det, lru_te)
        e2e_del_per_spk["2S_LR_Unw_diag"][ts] = del_f1_for(te_p >= tb_diag_2s, lru_te)
        e2e_del_per_spk["SS_LR_Unw_det"][ts] = del_f1_for(te_ss_serr >= tb_det_ss, te_ss_lbl)
        e2e_del_per_spk["SS_LR_Unw_diag"][ts] = del_f1_for(te_ss_serr >= tb_diag_ss, te_ss_lbl)

        all_y.append(te_y); all_s1_pred.append(pred1); all_s1_prob.append(te_p)
        all_is_shared.extend([k in shared_anchor_keys for k in te_keys])
        all_is_same_sym.extend([te_y[i] == 1 and te_obs[i] == te_exp[i] for i in range(len(te_y))])
        all_is_viet.extend([l1 == "Vietnamese"] * len(te_y))
        all_exp.extend(te_exp); all_obs.extend(te_obs)
        all_s2["MLP-Bal"].extend(mlp_bal_te)
        all_s2["MLP-Unw"].extend(mlp_unw_te)
        all_s2["LR-Bal"].extend(lrb_te)
        all_s2["LR-Unw"].extend(lru_te)

    # 2. Paired uncertainty for E2E Deletion F1
    print("\n=== PAIRED E2E DELETION F1 UNCERTAINTY (24 SPEAKERS, 10,000-DRAW BOOTSTRAP) ===")
    del_unc_rows = []
    for tag, k_a, k_b in [
        ("diag-F1: 2S_LR_Unw - SS_LR_Unw", "2S_LR_Unw_diag", "SS_LR_Unw_diag"),
        ("det-F1:  2S_LR_Unw - SS_LR_Unw", "2S_LR_Unw_det", "SS_LR_Unw_det"),
    ]:
        def pooled_d(k):
            tp = sum(e2e_del_per_spk[k][s]["tp"] for s in all_spks)
            pr = sum(e2e_del_per_spk[k][s]["pred"] for s in all_spks)
            tr = sum(e2e_del_per_spk[k][s]["true"] for s in all_spks)
            p = 100.0 * tp / pr; r = 100.0 * tp / tr; f1 = 2 * p * r / (p + r)
            return round(p, 2), round(r, 2), round(f1, 2)
        pa, ra, f1a = pooled_d(k_a); pb, rb, f1b = pooled_d(k_b)
        diffs = [e2e_del_per_spk[k_a][s]["f1"] - e2e_del_per_spk[k_b][s]["f1"] for s in all_spks]
        st = paired_boot_24(diffs, l1_list)
        rng = np.random.default_rng(42)
        tpa = np.array([e2e_del_per_spk[k_a][s]["tp"] for s in all_spks])
        pra = np.array([e2e_del_per_spk[k_a][s]["pred"] for s in all_spks])
        tra = np.array([e2e_del_per_spk[k_a][s]["true"] for s in all_spks])
        tpb = np.array([e2e_del_per_spk[k_b][s]["tp"] for s in all_spks])
        prb = np.array([e2e_del_per_spk[k_b][s]["pred"] for s in all_spks])
        idx_b = rng.integers(0, len(all_spks), size=(10000, len(all_spks)))
        fa_b = 200.0 * tpa[idx_b].sum(1) / (pra[idx_b].sum(1) + tra[idx_b].sum(1))
        fb_b = 200.0 * tpb[idx_b].sum(1) / (prb[idx_b].sum(1) + tra[idx_b].sum(1))
        p_lo, p_hi = np.percentile(fa_b - fb_b, [2.5, 97.5])
        row = {
            "comparison": tag, "model_a_pooled_f1": f1a, "model_b_pooled_f1": f1b,
            "pooled_diff_pp": round(f1a - f1b, 2),
            "pooled_boot_ci95_lo": round(float(p_lo), 2), "pooled_boot_ci95_hi": round(float(p_hi), 2),
            "spk_mean_diff_pp": st["mean_diff_pp"], "spk_ci95_lo": st["ci95_lo_pp"], "spk_ci95_hi": st["ci95_hi_pp"],
            "wilcoxon_p": st["wilcoxon_p"], "spk_pos": st["spk_pos"], "l1_pos": st["l1_pos"],
        }
        del_unc_rows.append(row)
        print(f"  {tag:32s}: Pooled {f1a:.2f}% vs {f1b:.2f}% (diff {row['pooled_diff_pp']:+.2f} pp; pooled-boot 95% CI [{p_lo:+.2f}, {p_hi:+.2f}]; spk-mean {st['mean_diff_pp']:+.2f} pp [{st['ci95_lo_pp']:+.2f}, {st['ci95_hi_pp']:+.2f}], p={st['wilcoxon_p']:.4f}, spk={st['spk_pos']}, L1={st['l1_pos']})")
    write_csv(SUPP_DIR / "e2e_deletion_paired_uncertainty.csv", del_unc_rows)

    # 3. Separate Same-Symbol vs Shared-Anchor ER Exclusion (Stage 1 AND Stage 2)
    y_arr = np.concatenate(all_y)
    p1_arr = np.concatenate(all_s1_pred)
    sc1_arr = np.concatenate(all_s1_prob)
    sh_arr = np.asarray(all_is_shared, dtype=bool)
    ss_arr = np.asarray(all_is_same_sym, dtype=bool)
    vi_arr = np.asarray(all_is_viet, dtype=bool)
    print(f"\n=== SEPARATE EXCLUSION SENSITIVITY (N={len(y_arr)}, shared={int(sh_arr.sum())}, same_sym={int(ss_arr.sum())}) ===")
    sens_rows = []
    for subset_name, mask in [
        ("Full_LOLO24", np.ones(len(y_arr), dtype=bool)),
        ("Exclude_SameSymbol_Errors_Only", ~ss_arr),
        ("Exclude_SharedAnchor_ER_Only", ~sh_arr),
        ("Exclude_Both_SameSym_and_ER", (~ss_arr) & (~sh_arr)),
    ]:
        s1m = eval_binary_summary(y_arr[mask], p1_arr[mask], sc1_arr[mask])
        g_idx = np.where(mask & (y_arr == 1) & (p1_arr == 1))[0]
        rec = {
            "subset": subset_name,
            "n_records": int(mask.sum()),
            "n_errors": int((y_arr[mask] == 1).sum()),
            "s1_f1_pct": s1m["f1_pct"], "s1_mcc": s1m["mcc"],
            "s2_gated_n": len(g_idx),
        }
        for mkey in ("MLP-Bal", "MLP-Unw", "LR-Bal", "LR-Unw"):
            ok = sum(1 for i in g_idx if all_s2[mkey][i] == all_obs[i])
            rec[f"s2_{mkey}_pct"] = round(100.0 * ok / len(g_idx), 2)
        sens_rows.append(rec)
        print(f"  {subset_name:32s}: N={rec['n_records']:6d} err={rec['n_errors']:5d} | S1 F1={rec['s1_f1_pct']:5.2f}% MCC={rec['s1_mcc']:.4f} | Gated={rec['s2_gated_n']:5d} | MLP-B={rec['s2_MLP-Bal_pct']:5.2f}% MLP-U={rec['s2_MLP-Unw_pct']:5.2f}% LR-B={rec['s2_LR-Bal_pct']:5.2f}% LR-U={rec['s2_LR-Unw_pct']:5.2f}%")
    write_csv(SUPP_DIR / "lolo24_same_symbol_and_non_shared_anchor_sensitivity.csv", sens_rows)

    # 4. Audit Same-Normalized-Symbol Stage 2 Predictions (o_hat_i == p_i)
    print("\n=== STAGE 2 SAME-NORMALIZED-SYMBOL PREDICTIONS (o_hat_i == p_i) AUDIT ===")
    ss_pred_rows = []
    for scope_name, scope_mask in [
        ("LOLO-24_All_24_Spks", np.ones(len(y_arr), dtype=bool)),
        ("Viet-4_LOLO_Gate", vi_arr),
    ]:
        all_fl = np.where(scope_mask & (p1_arr == 1))[0]
        err_fl = np.where(scope_mask & (y_arr == 1) & (p1_arr == 1))[0]
        for mkey in ("MLP-Bal", "MLP-Unw", "LR-Bal", "LR-Unw"):
            same_on_all_fl = sum(1 for i in all_fl if all_s2[mkey][i] == all_exp[i])
            same_on_err_fl = sum(1 for i in err_fl if all_s2[mkey][i] == all_exp[i])
            same_true_match = sum(1 for i in err_fl if all_s2[mkey][i] == all_exp[i] and all_obs[i] == all_exp[i])
            rec = {
                "scope": scope_name, "stage2_model": mkey,
                "all_flagged_n": len(all_fl),
                "pred_eq_target_all_flagged_n": same_on_all_fl,
                "pred_eq_target_all_flagged_pct": round(100.0 * same_on_all_fl / len(all_fl), 2),
                "true_err_flagged_n": len(err_fl),
                "pred_eq_target_err_flagged_n": same_on_err_fl,
                "pred_eq_target_err_flagged_pct": round(100.0 * same_on_err_fl / len(err_fl), 2),
                "pred_eq_target_truly_same_sym_err_n": same_true_match,
            }
            ss_pred_rows.append(rec)
            print(f"  [{scope_name:20s}] {mkey:8s}: o_hat==p_i on ALL flagged={same_on_all_fl:4d}/{len(all_fl)} ({rec['pred_eq_target_all_flagged_pct']:5.2f}%) | on true-err flagged={same_on_err_fl:4d}/{len(err_fl)} ({rec['pred_eq_target_err_flagged_pct']:5.2f}%, truly same-sym={same_true_match})")
    write_csv(SUPP_DIR / "stage2_same_symbol_predictions_audit.csv", ss_pred_rows)

    print(f"\nDONE P1 Final Polishes in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
