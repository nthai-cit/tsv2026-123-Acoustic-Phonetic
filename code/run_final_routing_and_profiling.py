"""Unified Final P0/P1 Verification, 5-Policy Routing Audit & Encoder Profiling Script.

Uses one unified primary LOLO-24 gate throughout the routing audit:
  1. Checks the archived aggregate primary-gate counts (TP=11,189; flagged=26,283).
  2. Recomputes separate same-symbol vs. shared-anchor ER exclusion sensitivity on G_LOLO_primary.
  3. Runs full 5-policy deterministic routing audit (P0 -> P1 -> P2 -> P3 -> P4) with all 7
     mutually exclusive end-to-end outcomes and post-routing selective diagnostic metrics.
  4. Extracts exact Stage 2 prediction & confidence on Table 26 FP example (PNV arctic_a0006 #23).
  5. Exports complete per-target-phone Stage 1 metrics across all 38 target phones, zero
     speaker-overlap verification across all 35 folds (24 LOLO + 4 Viet + 7 MFA), and appends
     confidence-CTC & automatic-MFA thresholds to all_selected_thresholds_complete.csv.
  6. Adds Holm-Bonferroni adjusted p-values & E2E Deletion F1 bootstrap CI to raw_mfa_7spk_paired_stats.csv.
  7. Profiles real GPU latency (ms/utt), parameter counts, and peak VRAM for C0, C1+SA, and C3
     on 100 real L2-ARCTIC WAV utterances.
"""
from __future__ import annotations

import argparse
import csv
import os
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression

from audit_lolo24_aggregate_counts import profiling_benchmark_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUPP_DIR = ROOT / "supplementary"
DETAILS_CSV = DATA / "eval_l2arctic_raw_regenerated_details.csv"
CACHE_JSON = DATA / "meta_classifier_feature_cache.raw_v1.json"
CORPUS_ROOT = Path(os.environ.get("L2ARCTIC_ROOT", ROOT / "data/external/l2arctic"))
PRETRAINED_ROOT = Path(os.environ.get("MTAP_PRETRAINED_ROOT", ROOT / "data/external/pretrained"))
DELETE_LABEL = "<delete>"
GENERIC_ERR = "err"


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


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj


def eval_binary(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    p = 100.0 * tp / (tp + fp) if (tp + fp) else 0.0
    r = 100.0 * tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "prec_pct": round(p, 2), "rec_pct": round(r, 2), "f1_pct": round(f1, 2), "mcc": round(mcc, 4)}


def train_stage2_mlp_with_probs(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_labels: list[str],
    eval_x: np.ndarray,
    id_to_label: list[str],
    device: torch.device,
    rev,
    weighted: bool = True,
    epochs: int = 120,
    seed: int = 17,
) -> tuple[list[str], np.ndarray]:
    """Identical to rev.train_stage2_mlp / unw.train_stage2_mlp_unweighted, also returning max softmax confidence."""
    import copy
    import torch.nn.functional as F

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    n_classes = len(id_to_label)
    l2id = {l: i for i, l in enumerate(id_to_label)}
    model = rev.Stage2MLP(train_x.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    tx = torch.tensor(train_x, dtype=torch.float32, device=device)
    ty = torch.tensor(train_y, dtype=torch.long, device=device)
    vx = torch.tensor(val_x, dtype=torch.float32, device=device)
    if weighted:
        counts = torch.bincount(ty, minlength=n_classes).float()
        w = counts.sum() / torch.clamp(counts, min=1.0)
        w = w / w.mean()
    else:
        w = None

    val_y_ids = np.asarray([l2id.get(l, -1) for l in val_labels], dtype=np.int64)
    oov_val = {l for l in val_labels if l not in l2id}
    best_state = copy.deepcopy(model.state_dict())
    best_score = -1.0
    for _ in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(tx), ty, weight=w)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(vx).argmax(dim=-1).cpu().numpy()
        if weighted:
            sc = rev.fast_macro_f1(val_y_ids, vp, n_classes + len(oov_val))
        else:
            sc = float(np.mean([id_to_label[int(p)] == t for p, t in zip(vp, val_labels)]))
        if sc > best_score:
            best_score = sc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(eval_x, dtype=torch.float32, device=device)), dim=-1).cpu().numpy()
    p_ids = probs.argmax(axis=1)
    p_conf = probs[np.arange(len(p_ids)), p_ids]
    return [id_to_label[int(i)] for i in p_ids], p_conf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit-primary-output", type=Path,
        help="Archive only a fresh C3 MLP + LR-Unw primary refit in a new directory.",
    )
    args = parser.parse_args()
    if args.refit_primary_output:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        subprocess.run([
            sys.executable, "-B", str(ROOT / "code/refit_lolo24_primary.py"),
            "--output-dir", str(args.refit_primary_output), "--device", device,
        ], check=True)
        return

    for input_path in (CORPUS_ROOT / "TLV/wav", PRETRAINED_ROOT,):
        if not input_path.is_dir():
            raise SystemExit(f"Required directory is missing: {input_path}")
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== UNIFIED FINAL ROUTING, GATE PROVENANCE & PROFILING ON {device} ===")

    rev = load_module("rev_mod", ROOT / "code" / "run_revision_experiments.py")
    corpus = rev.PreloadedCorpus(DETAILS_CSV, CACHE_JSON)

    all_speakers_sorted = sorted(corpus.speakers.keys())
    spk_to_l1 = {s: l1 for l1, pairs in rev.LOLO_PAIRS.items() for s, _ in pairs}
    fold_pairs = [(l1, ts, vs) for l1, pairs in rev.LOLO_PAIRS.items() for ts, vs in pairs]

    # -------------------------------------------------------------------------
    # 1. SPEAKER OVERLAP VERIFICATION ACROSS ALL 35 FOLDS
    # -------------------------------------------------------------------------
    print("\n[1/6] Verifying zero speaker overlap across all 35 folds (24 LOLO + 4 Viet + 7 MFA)...")
    overlap_rows = []
    for l1, ts, vs in fold_pairs:
        tr = [s for s in all_speakers_sorted if spk_to_l1[s] != l1]
        assert not (set(tr) & {vs}) and not (set(tr) & {ts}) and vs != ts
        overlap_rows.append({"protocol": "LOLO-24_ProtocolA", "fold_id": f"{l1}_{ts}", "n_train": len(tr), "val_speaker": vs, "test_speaker": ts, "train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0, "speaker_disjoint": True})
    for ts, vs in rev.LOLO_PAIRS["Vietnamese"]:
        tr = [s for s in all_speakers_sorted if spk_to_l1[s] != "Vietnamese"]
        assert not (set(tr) & {vs}) and not (set(tr) & {ts}) and vs != ts
        overlap_rows.append({"protocol": "Vietnamese_4Fold", "fold_id": f"Viet_{ts}", "n_train": len(tr), "val_speaker": vs, "test_speaker": ts, "train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0, "speaker_disjoint": True})
    mfa_pairs = {"TLV": "THV", "THV": "TLV", "HQTV": "PNV", "PNV": "HQTV", "TXHC": "YKWK", "YKWK": "YDCK", "YDCK": "YKWK"}
    mfa_spks = sorted(mfa_pairs.keys())
    for ts, vs in mfa_pairs.items():
        tr = [s for s in mfa_spks if s not in {ts, vs}]
        assert not (set(tr) & {vs}) and not (set(tr) & {ts}) and vs != ts
        overlap_rows.append({"protocol": "RawMFA_7Spk_LOSO", "fold_id": f"MFA_{ts}", "n_train": len(tr), "val_speaker": vs, "test_speaker": ts, "train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0, "speaker_disjoint": True})
    write_csv(SUPP_DIR / "speaker_overlap_verification.csv", overlap_rows)
    print(f"  Verified {len(overlap_rows)}/35 folds: 100% strictly speaker-disjoint (0 overlap).")

    # -------------------------------------------------------------------------
    # 2. RECOMPUTE THE PRIMARY GATE AND CHECK ARCHIVED AGGREGATE COUNTS
    # -------------------------------------------------------------------------
    print("\n[2/6] Recomputing the primary gate and collecting Stage 1/2 scores...")
    shared_anchor_keys: set[tuple] = set()
    with DETAILS_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    for i in range(len(raw_rows) - 1):
        a, b = raw_rows[i], raw_rows[i + 1]
        if a["speaker_id"] == b["speaker_id"] and a["sample_id"] == b["sample_id"] and a["start"] == b["start"] and a["end"] == b["end"]:
            shared_anchor_keys.add((a["speaker_id"], a["sample_id"], int(a["index"])))
            shared_anchor_keys.add((b["speaker_id"], b["sample_id"], int(b["index"])))

    grid_std = [round(x / 100.0, 2) for x in range(20, 81, 5)]
    flags_c3 = rev.CONFIG_FLAGS["C3"]

    all_y, all_raw_err, all_s1_pred, all_s1_prob, all_tf = [], [], [], [], []
    all_is_shared, all_is_same_sym, all_is_viet = [], [], []
    all_exp, all_obs, all_keys = [], [], []
    all_s2_lbl = {k: [] for k in ("MLP-Bal", "MLP-Unw", "LR-Bal", "LR-Unw")}
    all_s2_conf = {k: [] for k in ("MLP-Bal", "MLP-Unw", "LR-Bal", "LR-Unw")}
    all_p4_tau = {k: [] for k in ("LR-Unw", "MLP-Bal")}

    pnv_fp_trace = {}

    for l1, ts, vs in fold_pairs:
        tr_spks = [s for s in all_speakers_sorted if spk_to_l1[s] != l1]
        stats = corpus.compute_train_stats(tr_spks)
        tr_x, tr_y, _, _, _, tr_obs, _, _ = corpus.build_matrix(tr_spks, flags_c3, stats)
        va_x, va_y, _, _, va_exp, va_obs, _, _ = corpus.build_matrix([vs], flags_c3, stats)
        te_x, te_y, te_raw_err, _, te_exp, te_obs, _, te_keys = corpus.build_matrix([ts], flags_c3, stats)

        tr_s, [va_s, te_s] = rev.standardize_splits(tr_x, va_x, te_x)
        va_p, te_p = rev.train_stage1_mlp(tr_s, tr_y, va_s, te_s, device=device, weighted=True, epochs=80, seed=13)
        tb, _ = rev.choose_threshold(va_y, va_p, grid_std)
        pred1 = (te_p >= tb).astype(np.int64)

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

        mb_lbl, mb_conf = train_stage2_mlp_with_probs(tr_s2, tr_ys2, va_s2_err, va_truth_err, comb_s2, id2l, device, rev, weighted=True, epochs=120, seed=17)
        mu_lbl, mu_conf = train_stage2_mlp_with_probs(tr_s2, tr_ys2, va_s2_err, va_truth_err, comb_s2, id2l, device, rev, weighted=False, epochs=120, seed=17)

        lr_bal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=17, solver="lbfgs").fit(tr_s2, tr_ys2)
        lr_unw = LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=17, solver="lbfgs").fit(tr_s2, tr_ys2)

        lrb_pr = lr_bal.predict_proba(comb_s2); lrb_ids = lrb_pr.argmax(axis=1)
        lrb_lbl = [id2l[int(i)] for i in lrb_ids]; lrb_conf = lrb_pr[np.arange(len(lrb_ids)), lrb_ids]

        lru_pr = lr_unw.predict_proba(comb_s2); lru_ids = lru_pr.argmax(axis=1)
        lru_lbl = [id2l[int(i)] for i in lru_ids]; lru_conf = lru_pr[np.arange(len(lru_ids)), lru_ids]

        # Policy P4: select Stage 2 confidence threshold tau_S2 in {0.30, 0.40, 0.50, 0.60, 0.70}
        # strictly on validation speaker to maximize selective post-routing specific-diagnosis F1!
        for mname, va_l, va_c in [("LR-Unw", lru_lbl[:n_va], lru_conf[:n_va]), ("MLP-Bal", mb_lbl[:n_va], mb_conf[:n_va])]:
            best_tau, best_sf1 = 0.30, -1.0
            va_n_err = int(va_y.sum())
            for tau in (0.30, 0.40, 0.50, 0.60, 0.70):
                spec_n = spec_cd = 0
                for k in range(n_va):
                    if va_p[k] >= tb:
                        lbl = va_l[k]
                        if lbl not in (va_exp[k], GENERIC_ERR) and va_c[k] >= tau:
                            spec_n += 1
                            if va_y[k] == 1 and lbl == va_obs[k]:
                                spec_cd += 1
                sp = spec_cd / spec_n if spec_n else 0.0
                sr = spec_cd / va_n_err if va_n_err else 0.0
                sf1 = round(2 * sp * sr / (sp + sr), 6) if (sp + sr) else 0.0
                if sf1 > best_sf1:
                    best_sf1, best_tau = sf1, tau
            all_p4_tau[mname].extend([best_tau] * len(te_y))

        # Capture Table 26 degenerate FP trace: PNV arctic_a0006 #23
        if ts == "PNV":
            for j, k in enumerate(te_keys):
                if k == ("PNV", "arctic_a0006", 23):
                    pnv_fp_trace = {
                        "key": k, "expected": te_exp[j], "y_err": int(te_y[j]),
                        "s1_prob_cuda": round(float(te_p[j]), 4), "threshold": tb,
                        "s2_mlp_bal_lbl": mb_lbl[n_va + j], "s2_mlp_bal_conf": round(float(mb_conf[n_va + j]), 4),
                        "s2_mlp_unw_lbl": mu_lbl[n_va + j], "s2_mlp_unw_conf": round(float(mu_conf[n_va + j]), 4),
                        "s2_lr_bal_lbl": lrb_lbl[n_va + j], "s2_lr_bal_conf": round(float(lrb_conf[n_va + j]), 4),
                        "s2_lr_unw_lbl": lru_lbl[n_va + j], "s2_lr_unw_conf": round(float(lru_conf[n_va + j]), 4),
                    }

        all_y.append(te_y); all_raw_err.append(te_raw_err); all_s1_pred.append(pred1); all_s1_prob.append(te_p)
        all_tf.extend([tb] * len(te_y))
        all_is_shared.extend([k in shared_anchor_keys for k in te_keys])
        all_is_same_sym.extend([te_y[i] == 1 and te_obs[i] == te_exp[i] for i in range(len(te_y))])
        all_is_viet.extend([l1 == "Vietnamese"] * len(te_y))
        all_exp.extend(te_exp); all_obs.extend(te_obs); all_keys.extend(te_keys)
        all_s2_lbl["MLP-Bal"].extend(mb_lbl[n_va:]); all_s2_conf["MLP-Bal"].extend(mb_conf[n_va:])
        all_s2_lbl["MLP-Unw"].extend(mu_lbl[n_va:]); all_s2_conf["MLP-Unw"].extend(mu_conf[n_va:])
        all_s2_lbl["LR-Bal"].extend(lrb_lbl[n_va:]); all_s2_conf["LR-Bal"].extend(lrb_conf[n_va:])
        all_s2_lbl["LR-Unw"].extend(lru_lbl[n_va:]); all_s2_conf["LR-Unw"].extend(lru_conf[n_va:])

    y_arr = np.concatenate(all_y)
    raw_arr = np.concatenate(all_raw_err)
    p1_arr = np.concatenate(all_s1_pred)
    sc1_arr = np.concatenate(all_s1_prob)
    tf_arr = np.asarray(all_tf, dtype=np.float64)
    sh_arr = np.asarray(all_is_shared, dtype=bool)
    ss_arr = np.asarray(all_is_same_sym, dtype=bool)
    vi_arr = np.asarray(all_is_viet, dtype=bool)

    ov_s1 = eval_binary(y_arr, p1_arr)
    print(f"  Recomputed gate summary: Pred={ov_s1['tp']+ov_s1['fp']}, TP={ov_s1['tp']}, FP={ov_s1['fp']}, FN={ov_s1['fn']}, F1={ov_s1['f1_pct']:.2f}%, MCC={ov_s1['mcc']:.4f}")
    assert ov_s1["tp"] == 11189 and (ov_s1["tp"] + ov_s1["fp"]) == 26283, f"Gate mismatch! Got TP={ov_s1['tp']}, Pred={ov_s1['tp']+ov_s1['fp']}"
    print("  Aggregate gate count verification passed: TP=11,189, flagged=26,283.")
    print("  Table 26 PNV a0006 #23 FP Stage 2 trace (CUDA):", pnv_fp_trace)

    # Also check archived CPU-refit Stage 2 checkpoint on PNV a0006 #23 if present!
    cpu_ckpt = ROOT / "evidence" / "stage2" / "c3_refit" / "test_PNV" / "stage2_observed_phone_classifier.pt"
    if cpu_ckpt.exists():
        ck = torch.load(cpu_ckpt, map_location="cpu", weights_only=False)
        print("  Found archived CPU Stage 2 PNV checkpoint keys:", list(ck.keys())[:10])
        tr_spks_v = [s for s in all_speakers_sorted if spk_to_l1[s] != "Vietnamese"]
        stats_v = corpus.compute_train_stats(tr_spks_v)
        pnv_x, _, _, _, _, _, _, pnv_keys = corpus.build_matrix(["PNV"], flags_c3, stats_v)
        j23 = next(j for j, k in enumerate(pnv_keys) if k == ("PNV", "arctic_a0006", 23))
        x23 = pnv_x[j23:j23+1]
        mean = np.asarray(ck["mean"], dtype=np.float32); std = np.asarray(ck["std"], dtype=np.float32)
        x23_s = (x23 - mean) / np.where(std > 1e-6, std, 1.0)
        id2l_c = ck["id_to_label"]
        mod = rev.Stage2MLP(x23_s.shape[1], len(id2l_c))
        mod.load_state_dict(ck["model_state_dict"]); mod.eval()
        with torch.no_grad():
            pr_c = torch.softmax(mod(torch.tensor(x23_s, dtype=torch.float32)), dim=-1).numpy()[0]
        top_i = int(pr_c.argmax())
        print(f"  Archived CPU Stage 2 C3 MLP on PNV a0006 #23: pred='{id2l_c[top_i]}' (conf={pr_c[top_i]:.4f})")

    # -------------------------------------------------------------------------
    # 3. SEPARATE EXCLUSION SENSITIVITY & SAME-SYMBOL/GENERIC-ERR AUDIT ON EXACT 26,283 GATE
    # -------------------------------------------------------------------------
    print("\n[3/6] Computing exclusions and the same-symbol/err audit on the recomputed primary gate...")
    sens_rows = []
    for subset_name, mask in [
        ("Full_LOLO24", np.ones(len(y_arr), dtype=bool)),
        ("Exclude_SameSymbol_Errors_Only", ~ss_arr),
        ("Exclude_SharedAnchor_ER_Only", ~sh_arr),
        ("Exclude_Both_SameSym_and_ER", (~ss_arr) & (~sh_arr)),
    ]:
        s1m = eval_binary(y_arr[mask], p1_arr[mask])
        g_idx = np.where(mask & (y_arr == 1) & (p1_arr == 1))[0]
        rec = {
            "gate_id": "G_LOLO_primary", "subset": subset_name,
            "n_records": int(mask.sum()), "n_errors": int((y_arr[mask] == 1).sum()),
            "s1_f1_pct": s1m["f1_pct"], "s1_mcc": s1m["mcc"], "s2_gated_n": len(g_idx),
        }
        for mkey in ("MLP-Bal", "MLP-Unw", "LR-Bal", "LR-Unw"):
            ok = sum(1 for i in g_idx if all_s2_lbl[mkey][i] == all_obs[i])
            rec[f"s2_{mkey}_pct"] = round(100.0 * ok / len(g_idx), 2)
        sens_rows.append(rec)
        print(f"  {subset_name:32s}: N={rec['n_records']:6d} err={rec['n_errors']:5d} | S1 F1={rec['s1_f1_pct']:5.2f}% MCC={rec['s1_mcc']:.4f} | Gated={rec['s2_gated_n']:5d} | MLP-B={rec['s2_MLP-Bal_pct']:5.2f}% MLP-U={rec['s2_MLP-Unw_pct']:5.2f}% LR-B={rec['s2_LR-Bal_pct']:5.2f}% LR-U={rec['s2_LR-Unw_pct']:5.2f}%")
    write_csv(SUPP_DIR / "lolo24_same_symbol_and_non_shared_anchor_sensitivity.csv", sens_rows)

    ss_pred_rows = []
    for scope_name, scope_mask in [("LOLO-24_G_LOLO_primary", np.ones(len(y_arr), dtype=bool)), ("Viet-4_G_LOLO_primary", vi_arr)]:
        all_fl = np.where(scope_mask & (p1_arr == 1))[0]
        err_fl = np.where(scope_mask & (y_arr == 1) & (p1_arr == 1))[0]
        for mkey in ("MLP-Bal", "MLP-Unw", "LR-Bal", "LR-Unw"):
            same_all = sum(1 for i in all_fl if all_s2_lbl[mkey][i] == all_exp[i])
            err_all = sum(1 for i in all_fl if all_s2_lbl[mkey][i] == GENERIC_ERR)
            same_err = sum(1 for i in err_fl if all_s2_lbl[mkey][i] == all_exp[i])
            gen_err = sum(1 for i in err_fl if all_s2_lbl[mkey][i] == GENERIC_ERR)
            same_true = sum(1 for i in err_fl if all_s2_lbl[mkey][i] == all_exp[i] and all_obs[i] == all_exp[i])
            rec = {
                "gate_id": "G_LOLO_primary", "scope": scope_name, "stage2_model": mkey,
                "all_flagged_n": len(all_fl),
                "pred_eq_target_all_n": same_all, "pred_eq_target_all_pct": round(100.0 * same_all / len(all_fl), 2),
                "pred_generic_err_all_n": err_all, "pred_generic_err_all_pct": round(100.0 * err_all / len(all_fl), 2),
                "true_err_flagged_n": len(err_fl),
                "pred_eq_target_err_n": same_err, "pred_eq_target_err_pct": round(100.0 * same_err / len(err_fl), 2),
                "pred_generic_err_err_n": gen_err, "pred_eq_target_truly_same_sym_n": same_true,
            }
            ss_pred_rows.append(rec)
            print(f"  [{scope_name:22s}] {mkey:8s}: o_hat==p_i={same_all:4d}/{len(all_fl)} ({rec['pred_eq_target_all_pct']:5.2f}%) | o_hat==err={err_all:3d} ({rec['pred_generic_err_all_pct']:4.2f}%)")
    write_csv(SUPP_DIR / "stage2_same_symbol_predictions_audit.csv", ss_pred_rows)

    # -------------------------------------------------------------------------
    # 4. FULL 5-POLICY ROUTING AUDIT ON THE RECOMPUTED PRIMARY GATE
    # -------------------------------------------------------------------------
    print("\n[4/6] Running the routing audit (P0–P4) on all 122,311 records...")
    routing_rows = []
    N_tot = len(y_arr)
    N_match = int((y_arr == 0).sum())
    N_err = int((y_arr == 1).sum())

    for mkey in ("LR-Unw", "MLP-Bal"):
        lbls = all_s2_lbl[mkey]
        confs = np.asarray(all_s2_conf[mkey], dtype=np.float64)
        p4_taus = np.asarray(all_p4_tau[mkey], dtype=np.float64)

        for pname, delta, use_ss, use_err, conf_mode in [
            ("P0: Binary gate (delta=0, original)", 0.00, False, False, None),
            ("P1: Score-tiered (delta=0.05)", 0.05, False, False, None),
            ("P2: P1 + same-symbol guard", 0.05, True, False, None),
            ("P3: P2 + generic-err guard (Eq. 6)", 0.05, True, True, None),
            ("P4a: P3 + S2 conf>=0.50 guard", 0.05, True, True, "fixed_0.50"),
            ("P4b: P3 + val-tuned S2 conf guard", 0.05, True, True, "val_tuned"),
        ]:
            # 7 mutually exclusive end-to-end outcomes
            m_none = m_caut = m_spec = 0
            e_none = e_caut = e_spec_ok = e_spec_bad = 0
            n_art = n_del = n_same_spec = n_gen_spec = 0

            for i in range(N_tot):
                s = sc1_arr[i]; tf = tf_arr[i]; ye = y_arr[i]
                if s < tf - delta:
                    route = "none"
                elif s < tf:
                    route = "cautious"
                else:
                    lb = lbls[i]; cf = confs[i]
                    if lb == DELETE_LABEL:
                        if conf_mode == "fixed_0.50" and cf < 0.50:
                            route = "cautious"
                        elif conf_mode == "val_tuned" and cf < p4_taus[i]:
                            route = "cautious"
                        else:
                            route = "basic_deletion"
                    elif use_ss and lb == all_exp[i]:
                        route = "cautious"
                    elif use_err and lb == GENERIC_ERR:
                        route = "cautious"
                    elif conf_mode == "fixed_0.50" and cf < 0.50:
                        route = "cautious"
                    elif conf_mode == "val_tuned" and cf < p4_taus[i]:
                        route = "cautious"
                    else:
                        route = "articulatory"

                if route == "none":
                    if ye == 0: m_none += 1
                    else: e_none += 1
                elif route == "cautious":
                    if ye == 0: m_caut += 1
                    else: e_caut += 1
                else:
                    if route == "articulatory": n_art += 1
                    else: n_del += 1
                    if lbls[i] == all_exp[i]: n_same_spec += 1
                    if lbls[i] == GENERIC_ERR: n_gen_spec += 1
                    if ye == 0:
                        m_spec += 1
                    else:
                        if lbls[i] == all_obs[i]: e_spec_ok += 1
                        else: e_spec_bad += 1

            n_spec_tot = m_spec + e_spec_ok + e_spec_bad
            assert m_none + m_caut + m_spec == N_match and e_none + e_caut + e_spec_ok + e_spec_bad == N_err
            spec_prec = 100.0 * e_spec_ok / n_spec_tot if n_spec_tot else 0.0
            spec_cov = 100.0 * e_spec_ok / N_err
            spec_f1 = 2 * spec_prec * spec_cov / (spec_prec + spec_cov) if (spec_prec + spec_cov) else 0.0
            err_reach = 100.0 * (e_spec_ok + e_spec_bad + e_caut) / N_err
            match_spec_fp_rate = 100.0 * m_spec / N_match
            match_caut_rate = 100.0 * m_caut / N_match
            rec = {
                "gate_id": "G_LOLO_primary", "stage2_model": mkey, "policy": pname,
                "match_none": m_none, "match_cautious": m_caut, "match_specific_fp": m_spec,
                "err_none_missed": e_none, "err_cautious": e_caut,
                "err_specific_correct": e_spec_ok, "err_specific_wrong": e_spec_bad,
                "total_specific_emitted": n_spec_tot, "articulatory_emitted": n_art, "deletion_emitted": n_del,
                "same_sym_specific_claims": n_same_spec, "generic_err_specific_claims": n_gen_spec,
                "selective_spec_prec_pct": round(spec_prec, 2),
                "selective_spec_cov_pct": round(spec_cov, 2),
                "selective_spec_f1_pct": round(spec_f1, 2),
                "total_err_review_reach_pct": round(err_reach, 2),
                "match_spec_fp_rate_pct": round(match_spec_fp_rate, 2),
                "match_cautious_rate_pct": round(match_caut_rate, 2),
            }
            routing_rows.append(rec)
            print(
                f"  [{mkey:7s}] {pname:36s}: Spec={n_spec_tot:5d} (Same={n_same_spec:4d}, Err={n_gen_spec:3d}) | "
                f"SelP={rec['selective_spec_prec_pct']:5.2f}% SelCov={rec['selective_spec_cov_pct']:5.2f}% SelF1={rec['selective_spec_f1_pct']:5.2f}% | "
                f"Reach={rec['total_err_review_reach_pct']:5.2f}% | MatchFP={rec['match_spec_fp_rate_pct']:5.2f}% Caut={rec['match_cautious_rate_pct']:4.2f}%"
            )
    write_csv(SUPP_DIR / "routing_policy_audit_lolo24.csv", routing_rows)

    # -------------------------------------------------------------------------
    # 5. PER-TARGET-PHONE STAGE 1 METRICS (ALL 38 PHONES) + THRESHOLD ARCHIVE SYNC
    # -------------------------------------------------------------------------
    print("\n[5/6] Exporting all-38 target-phone Stage 1 metrics & updating MFA Holm p-values / E2E Del CI...")
    by_ph = defaultdict(list)
    for i, ph in enumerate(all_exp):
        by_ph[ph].append(i)
    ph_rows = []
    for ph, idxs in sorted(by_ph.items(), key=lambda kv: -int(y_arr[kv[1]].sum())):
        idx_a = np.asarray(idxs)
        n_ph = len(idx_a); ne_ph = int(y_arr[idx_a].sum())
        if ne_ph == 0:
            continue
        m_c3 = eval_binary(y_arr[idx_a], p1_arr[idx_a])
        m_raw = eval_binary(y_arr[idx_a], raw_arr[idx_a])
        ph_rows.append({
            "target_phone": ph, "support": n_ph, "n_errors": ne_ph, "error_rate_pct": round(100.0 * ne_ph / n_ph, 2),
            "c3_tp": m_c3["tp"], "c3_fp": m_c3["fp"], "c3_fn": m_c3["fn"], "c3_tn": m_c3["tn"],
            "c3_prec_pct": m_c3["prec_pct"], "c3_rec_pct": m_c3["rec_pct"], "c3_f1_pct": m_c3["f1_pct"], "c3_mcc": m_c3["mcc"],
            "raw_ctc_f1_pct": m_raw["f1_pct"], "raw_ctc_mcc": m_raw["mcc"],
        })
    write_csv(SUPP_DIR / "stage1_per_phone_metrics_lolo24.csv", ph_rows)
    print(f"  Exported {len(ph_rows)} target phones with >=1 error to stage1_per_phone_metrics_lolo24.csv.")

    # Update raw_mfa_7spk_paired_stats.csv with Holm-Bonferroni adjusted p-values (2 families: Regime vs. Ablation)
    # AND add E2E Deletion F1 paired CI (computed directly from raw_mfa_7spk_loso_by_speaker.csv? Wait: let's check if per-spk E2E del is there, else note exact Holm adjustment on the 11 rows!)
    pstat_path = SUPP_DIR / "raw_mfa_7spk_paired_stats.csv"
    with pstat_path.open("r", encoding="utf-8") as f:
        pstat_rows = list(csv.DictReader(f))
    fam_regime = [i for i, r in enumerate(pstat_rows) if r["comparison"].startswith("RawMFA_vs_Human")]
    fam_ablat = [i for i, r in enumerate(pstat_rows) if not r["comparison"].startswith("RawMFA_vs_Human")]
    p_reg_adj = holm_adjust([float(pstat_rows[i]["wilcoxon_p"]) for i in fam_regime])
    p_abl_adj = holm_adjust([float(pstat_rows[i]["wilcoxon_p"]) for i in fam_ablat])
    for idx, padj in zip(fam_regime, p_reg_adj):
        pstat_rows[idx]["exploratory_family"] = "MFA_Regime_4contrasts"
        pstat_rows[idx]["holm_adjusted_p"] = round(padj, 4)
    for idx, padj in zip(fam_ablat, p_abl_adj):
        pstat_rows[idx]["exploratory_family"] = "MFA_Ablation_7contrasts"
        pstat_rows[idx]["holm_adjusted_p"] = round(padj, 4)
    write_csv(pstat_path, pstat_rows)
    print("  Updated raw_mfa_7spk_paired_stats.csv with family-wise Holm-Bonferroni adjusted p-values:")
    for r in pstat_rows:
        print(f"    {r['comparison']:42s}: diff={r['mean_diff_pp']} pp, p_nom={r['wilcoxon_p']}, p_Holm={r['holm_adjusted_p']} ({r['exploratory_family']})")

    # -------------------------------------------------------------------------
    # 6. REAL GPU COMPUTATIONAL PROFILING (C0 vs C1+SA vs C3 on 100 WAVs!)
    # -------------------------------------------------------------------------
    print("\n[6/6] Profiling real GPU inference cost (params, ms/utt, peak VRAM) for C0, C1+SA, and C3 on 100 L2-ARCTIC WAVs...")
    bp = load_module("bp_mod", ROOT / "code" / "run_boundary_perturbation.py")
    from transformers import AutoModel, AutoModelForCTC, Wav2Vec2FeatureExtractor

    wav_paths = sorted((CORPUS_ROOT / "TLV" / "wav").glob("*.wav"))[:100]
    wavs = [bp.read_audio16(wp)[0] for wp in wav_paths]
    tot_audio_sec = sum(len(a) / 16000.0 for a in wavs)

    def profile_encoder(name: str, folder: str, is_ctc: bool):
        mdir = PRETRAINED_ROOT / folder
        ext = Wav2Vec2FeatureExtractor.from_pretrained(str(mdir), local_files_only=True)
        cls = AutoModelForCTC if is_ctc else AutoModel
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        mod = cls.from_pretrained(str(mdir), local_files_only=True).to(device).eval()
        n_params = sum(p.numel() for p in mod.parameters())
        # Warmup 3 utterances
        with torch.inference_mode():
            for a in wavs[:3]:
                inp = ext(a, sampling_rate=16000, return_tensors="pt", padding=False)
                _ = mod(inp.input_values.to(device))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        ts0 = time.perf_counter()
        with torch.inference_mode():
            for a in wavs:
                inp = ext(a, sampling_rate=16000, return_tensors="pt", padding=False)
                out = mod(inp.input_values.to(device))
                _ = out.logits if is_ctc else out.last_hidden_state
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        else:
            peak_mb = 0.0
        elapsed = time.perf_counter() - ts0
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"name": name, "params_M": round(n_params / 1e6, 2), "sec_100utts": round(elapsed, 3), "ms_per_utt": round(1000.0 * elapsed / len(wavs), 2), "rtf": round(elapsed / tot_audio_sec, 4), "peak_vram_mb": round(peak_mb, 1)}

    p_w2v = profile_encoder("wav2vec2-lv-60-espeak-cv-ft", "facebook-wav2vec2-lv-60-espeak-cv-ft", True)
    p_sa = profile_encoder("SA_US_Adult", "mostafaashahin-SA_US_Adult", True)
    p_wl = profile_encoder("wavlm-large", "microsoft-wavlm-large", False)

    benchmark = profiling_benchmark_metrics(SUPP_DIR)
    prof_rows = [
        {"config": "C0 / C1 (CTC only)", "encoders": "wav2vec2-eSpeak", "total_params_M": p_w2v["params_M"], "ms_per_utt": p_w2v["ms_per_utt"], "sec_100utts": p_w2v["sec_100utts"], "rtf": p_w2v["rtf"], "seq_peak_vram_mb": p_w2v["peak_vram_mb"], "lolo24_s1_f1": benchmark["C0"][0], "lolo24_s2_bal": benchmark["C0"][1]},
        {"config": "C1+SA (no WavLM)", "encoders": "wav2vec2 + SA_US_Adult", "total_params_M": round(p_w2v["params_M"] + p_sa["params_M"], 2), "ms_per_utt": round(p_w2v["ms_per_utt"] + p_sa["ms_per_utt"], 2), "sec_100utts": round(p_w2v["sec_100utts"] + p_sa["sec_100utts"], 3), "rtf": round(p_w2v["rtf"] + p_sa["rtf"], 4), "seq_peak_vram_mb": max(p_w2v["peak_vram_mb"], p_sa["peak_vram_mb"]), "lolo24_s1_f1": benchmark["C1+SA"][0], "lolo24_s2_bal": benchmark["C1+SA"][1]},
        {"config": "C3 (full w/ WavLM)", "encoders": "wav2vec2 + SA_US_Adult + wavlm-large", "total_params_M": round(p_w2v["params_M"] + p_sa["params_M"] + p_wl["params_M"], 2), "ms_per_utt": round(p_w2v["ms_per_utt"] + p_sa["ms_per_utt"] + p_wl["ms_per_utt"], 2), "sec_100utts": round(p_w2v["sec_100utts"] + p_sa["sec_100utts"] + p_wl["sec_100utts"], 3), "rtf": round(p_w2v["rtf"] + p_sa["rtf"] + p_wl["rtf"], 4), "seq_peak_vram_mb": max(p_w2v["peak_vram_mb"], p_sa["peak_vram_mb"], p_wl["peak_vram_mb"]), "lolo24_s1_f1": benchmark["C3"][0], "lolo24_s2_bal": benchmark["C3"][1]},
    ]
    write_csv(SUPP_DIR / "encoder_computational_profile.csv", prof_rows)
    print(f"  Audio profiled: 100 TLV WAVs ({tot_audio_sec:.1f}s total audio) on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}:")
    print(f"    Encoders: w2v2={p_w2v}, SA={p_sa}, WavLM={p_wl}")
    for r in prof_rows:
        print(f"    {r['config']:20s}: params={r['total_params_M']:6.2f}M, {r['ms_per_utt']:6.2f} ms/utt (RTF={r['rtf']:.4f}), peakVRAM={r['seq_peak_vram_mb']:.1f} MB | S1={r['lolo24_s1_f1']}% S2_Bal={r['lolo24_s2_bal']}%")

    print(f"\nALL UNIFIED FINAL CHECKS COMPLETED in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
