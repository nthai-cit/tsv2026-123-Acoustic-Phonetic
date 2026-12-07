"""Comprehensive P0 & P1 revision verification experiments for MTAP Major Revision.

Executes strictly leakage-free, reproducible experiments directly from the archived
24-speaker L2-ARCTIC feature cache (122,311 aligned target-phone segments):

  Exp A (P0-3): Canonical-only (42d), Acoustic-CTC-only (47d, strictly target-free),
                and Acoustic-Full target-free (82d) baselines vs C0 (90d) and C3 (130d)
                across BOTH Vietnamese 4 folds AND full 24-speaker LOLO-24.
  Exp B (P0-2): Single-Stage 41-class classifier (explicit <correct> + observed phones
                + <delete>) vs Two-Stage Cascade on identical C3 features & splits
                (both MLP & LogReg, unweighted & balanced, native argmax & val-thresholded).
  Exp C (P0-4, P0-5, P1-3): Exact End-to-End Diagnostic Precision/Recall/F1 directly from
                predictions for Vietnamese & LOLO-24 (cleanly separating Raw CTC own-gate
                vs C3-gate for Table 14) + Stage 2 Substitution-vs-Deletion 2x2 confusion
                matrices and top observed-phone confusions.
  Exp D (P0-1): LOLO-24 Validation Protocol Audit — per-L1 breakdown of same-L1 validation
                calibration + Protocol B Strictly Zero-Shot Cross-L1 nested source-L1 OOF
                threshold validation (ZERO target-L1 labels used anywhere!).
  Exp E (P1-2, P1-4, P0-6): Holm-Bonferroni adjusted Wilcoxon p-values + 6-L1 cluster
                sensitivity analysis, Stage 1 score probability calibration audit
                (Brier score & 15-bin ECE before/after validation-only temperature & Platt
                scaling), full 24-speaker Appendix summary table, and explicit LOLO-24
                split manifest JSON.
"""
from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DETAILS_CSV = DATA / "eval_l2arctic_raw_regenerated_details.csv"
CACHE_JSON = DATA / "meta_classifier_feature_cache.raw_v1.json"
ARCHIVED_STAGE1_ROOT = DATA / "models"
OUT_DIR = ROOT / "evidence" / "revision_experiments"
C3_NAME = "posterior_canonical_duration_energy_wavlm_sa"
CORRECT_LABEL = "<correct>"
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


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(probs[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def fit_temperature_scaling(val_y: np.ndarray, val_p: np.ndarray) -> float:
    logits = prob_to_logit(val_p)
    yv = val_y.astype(np.float64)

    def nll(temp: float) -> float:
        q = sigmoid(logits / temp)
        q = np.clip(q, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(yv * np.log(q) + (1.0 - yv) * np.log(1.0 - q)))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def fit_platt_scaling(val_y: np.ndarray, val_p: np.ndarray) -> LogisticRegression:
    logits = prob_to_logit(val_p).reshape(-1, 1)
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    clf.fit(logits, val_y)
    return clf


def build_special_matrix(
    corpus,
    speakers: list[str],
    mode: str,
    train_stats: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str], list[tuple]]:
    """Build strictly target-free acoustic or canonical-only matrices."""
    xs, ys, raw_errs, cons = [], [], [], []
    exp_norms, obs_norms, raw_lbls, keys = [], [], [], []
    for spk in speakers:
        b = corpus.speakers[spk]
        if mode == "Canonical-only":
            mat = b["canon"]  # 42 dims
        elif mode == "Acoustic-CTC-only":
            # 42 CTC posteriors + 5 strictly target-free summary stats (exclude summ[:, 0] = posterior:expected!)
            mat = np.hstack([b["post"], b["summ"][:, 1:6]])  # 47 dims
        elif mode == "Acoustic-Full-TF":
            # 42 CTC posteriors + 5 target-free stats + 3 target-free dur (d, log d, dur_utt)
            # + 1 target-free energy + 1 WavLM scalar + 30 raw SA probs (exclude sa_match!) = 82 dims
            d = b["dur_raw"]
            dur_tf = np.column_stack([d, np.log(np.maximum(d, 1e-6)), b["dur_utt"]]).astype(np.float32)
            eng_tf = b["energy_raw"].reshape(-1, 1).astype(np.float32)
            mat = np.hstack([b["post"], b["summ"][:, 1:6], dur_tf, eng_tf, b["wavlm"], b["sa_probs"]])
        else:
            raise ValueError(f"Unknown special mode: {mode}")
        xs.append(mat.astype(np.float32))
        ys.append(b["y_err"])
        raw_errs.append(b["raw_err"])
        cons.append(b["is_cons"])
        exp_norms.extend(b["exp_norm"])
        obs_norms.extend(b["obs_norm"])
        raw_lbls.extend(b["raw_lbl"])
        keys.extend(b["keys"])
    return (
        np.vstack(xs),
        np.concatenate(ys),
        np.concatenate(raw_errs),
        np.concatenate(cons),
        exp_norms,
        obs_norms,
        raw_lbls,
        keys,
    )


def e2e_diag_metrics(
    y_true_err: np.ndarray,
    true_obs: list[str],
    pred_err_flag: np.ndarray,
    pred_obs: list[str],
) -> dict:
    """Compute exact Stage 1 detection counts + End-to-End Diagnostic P/R/F1."""
    tp = int(np.sum((y_true_err == 1) & (pred_err_flag == 1)))
    fp = int(np.sum((y_true_err == 0) & (pred_err_flag == 1)))
    fn = int(np.sum((y_true_err == 1) & (pred_err_flag == 0)))
    tn = int(np.sum((y_true_err == 0) & (pred_err_flag == 0)))
    n_err = tp + fn
    n_pred_err = tp + fp
    cd = sum(1 for yt, yp, to, po in zip(y_true_err, pred_err_flag, true_obs, pred_obs) if yt == 1 and yp == 1 and to == po)
    orc_cd = sum(1 for yt, to, po in zip(y_true_err, true_obs, pred_obs) if yt == 1 and to == po)
    p_diag = cd / n_pred_err if n_pred_err else 0.0
    r_diag = cd / n_err if n_err else 0.0
    f1_diag = 2 * p_diag * r_diag / (p_diag + r_diag) if (p_diag + r_diag) else 0.0
    gate_acc = cd / tp if tp else 0.0
    orc_acc = orc_cd / n_err if n_err else 0.0
    s1_prec = tp / n_pred_err if n_pred_err else 0.0
    s1_rec = tp / n_err if n_err else 0.0
    s1_f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    s1_mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    return {
        "n": int(len(y_true_err)), "n_err": n_err, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "pred_errors": n_pred_err, "cd": cd, "orc_cd": orc_cd,
        "s1_prec": s1_prec, "s1_rec": s1_rec, "s1_f1": s1_f1, "s1_mcc": s1_mcc,
        "gate_acc": gate_acc, "orc_acc": orc_acc,
        "p_diag": p_diag, "r_diag": r_diag, "f1_diag": f1_diag,
    }


def op_confusion_2x2(
    y_true_err: np.ndarray,
    true_obs: list[str],
    pred_err_flag: np.ndarray,
    pred_obs: list[str],
) -> tuple[dict, Counter]:
    """2x2 Substitution vs Deletion confusion on flagged true errors (TP) + top label confusions."""
    ss = sd = ds = dd = 0
    sub_exact = 0
    top_conf = Counter()
    for yt, yp, to, po in zip(y_true_err, pred_err_flag, true_obs, pred_obs):
        if yt != 1 or yp != 1:
            continue
        t_del = (to == DELETE_LABEL)
        p_del = (po == DELETE_LABEL)
        if not t_del and not p_del:
            ss += 1
            if to == po:
                sub_exact += 1
            else:
                top_conf[(to, po)] += 1
        elif not t_del and p_del:
            sd += 1
            top_conf[(to, DELETE_LABEL)] += 1
        elif t_del and not p_del:
            ds += 1
            top_conf[(DELETE_LABEL, po)] += 1
        else:
            dd += 1
    tot_sub = ss + sd
    tot_del = ds + dd
    return {
        "flagged_errors": ss + sd + ds + dd,
        "true_sub_pred_sub": ss,
        "true_sub_pred_del": sd,
        "true_del_pred_sub": ds,
        "true_del_pred_del": dd,
        "sub_op_recall_pct": round(100.0 * ss / tot_sub, 2) if tot_sub else 0.0,
        "sub_exact_acc_pct": round(100.0 * sub_exact / tot_sub, 2) if tot_sub else 0.0,
        "del_op_recall_pct": round(100.0 * dd / tot_del, 2) if tot_del else 0.0,
        "del_prec_pct": round(100.0 * dd / (sd + dd), 2) if (sd + dd) else 0.0,
        "del_f1_pct": round(100.0 * 2 * dd / (2 * dd + sd + ds), 2) if (2 * dd + sd + ds) else 0.0,
        "op_binary_acc_pct": round(100.0 * (ss + dd) / (ss + sd + ds + dd), 2) if (ss + sd + ds + dd) else 0.0,
    }, top_conf


def train_single_stage_mlp_shared(
    tr_x: np.ndarray,
    tr_y_cls: np.ndarray,
    val_dict: dict[str, tuple[np.ndarray, np.ndarray, list[str]]],
    test_dict: dict[str, np.ndarray],
    id_to_lbl: list[str],
    device: torch.device,
    weight_mode: str,
    epochs: int = 120,
    seed: int = 17,
    rev=None,
) -> dict[str, dict]:
    """Train one Single-Stage MLP per L1 (exact same 20 train speakers for all 4 folds) and
    select each fold's best epoch strictly on that fold's validation speaker!
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    n_classes = len(id_to_lbl)
    corr_id = id_to_lbl.index(CORRECT_LABEL)
    assert corr_id == 0

    model = rev.Stage2MLP(tr_x.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    tx = torch.tensor(tr_x, dtype=torch.float32, device=device)
    ty = torch.tensor(tr_y_cls, dtype=torch.long, device=device)

    if weight_mode == "unweighted":
        weights = None
    elif weight_mode == "balanced":
        counts = torch.bincount(ty, minlength=n_classes).float()
        weights = counts.sum() / torch.clamp(counts, min=1.0)
        weights = weights / weights.mean()
    elif weight_mode == "sqrt_balanced":
        counts = torch.bincount(ty, minlength=n_classes).float()
        weights = torch.sqrt(counts.sum() / torch.clamp(counts, min=1.0))
        weights = weights / weights.mean()
    else:
        raise ValueError(weight_mode)

    val_tensors = {s: torch.tensor(v[0], dtype=torch.float32, device=device) for s, v in val_dict.items()}
    test_tensors = {s: torch.tensor(arr, dtype=torch.float32, device=device) for s, arr in test_dict.items()}

    # Track best epoch per validation speaker by validation F1_diag (strictly validation-only!)
    best_per_val = {s: {"score": -1.0, "epoch": 0, "state": None} for s in val_dict}
    eval_epochs = set(range(10, epochs + 1, 5)) | {epochs}

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(tx), ty, weight=weights)
        loss.backward()
        opt.step()

        if ep in eval_epochs:
            model.eval()
            with torch.no_grad():
                for val_spk, (vx_np, vy_err, vobs) in val_dict.items():
                    probs = torch.softmax(model(val_tensors[val_spk]), dim=-1).cpu().numpy()
                    s_err = 1.0 - probs[:, 0]
                    # Top non-correct label
                    top_err_ids = 1 + np.argmax(probs[:, 1:], axis=1)
                    pred_obs = [id_to_lbl[int(i)] for i in top_err_ids]
                    # Best threshold on val for binary F1 -> check resulting val F1_diag + s1_f1 average?
                    # Even cleaner & strictly aligned: select epoch by validation F1_diag at optimal val threshold
                    best_ep_f1d = -1.0
                    for t in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
                        m = e2e_diag_metrics(vy_err, vobs, (s_err >= t).astype(np.int64), pred_obs)
                        if m["f1_diag"] > best_ep_f1d:
                            best_ep_f1d = m["f1_diag"]
                    if best_ep_f1d > best_per_val[val_spk]["score"]:
                        best_per_val[val_spk]["score"] = best_ep_f1d
                        best_per_val[val_spk]["epoch"] = ep
                        best_per_val[val_spk]["state"] = copy.deepcopy(model.state_dict())

    # Produce val & test probability outputs for each (test_spk, val_spk)
    outputs = {}
    for val_spk in val_dict:
        model.load_state_dict(best_per_val[val_spk]["state"])
        model.eval()
        with torch.no_grad():
            vp = torch.softmax(model(val_tensors[val_spk]), dim=-1).cpu().numpy()
            tp_map = {ts: torch.softmax(model(test_tensors[ts]), dim=-1).cpu().numpy() for ts in test_dict}
        outputs[val_spk] = {"best_epoch": best_per_val[val_spk]["epoch"], "val_probs": vp, "test_probs": tp_map}
    return outputs


def decode_single_stage(
    val_probs: np.ndarray,
    val_y_err: np.ndarray,
    val_obs: list[str],
    test_probs: np.ndarray,
    id_to_lbl: list[str],
    rev,
) -> dict:
    """Decode single-stage multiclass probabilities under:
      (1) native argmax (error iff argmax != <correct>)
      (2) val-tuned threshold on s_err = 1 - P(<correct>) maximizing val Stage 1 binary F1
      (3) val-tuned threshold on s_err = 1 - P(<correct>) maximizing val E2E F1_diag
    """
    val_s_err = 1.0 - val_probs[:, 0]
    test_s_err = 1.0 - test_probs[:, 0]
    val_top_err = [id_to_lbl[int(1 + i)] for i in np.argmax(val_probs[:, 1:], axis=1)]
    test_top_err = [id_to_lbl[int(1 + i)] for i in np.argmax(test_probs[:, 1:], axis=1)]

    # (1) Native argmax
    native_flag = (np.argmax(test_probs, axis=1) != 0).astype(np.int64)

    # (2) Val-tuned binary F1 threshold
    grid = [round(x / 100, 2) for x in range(5, 96, 5)]
    t_f1, _ = rev.choose_threshold(val_y_err, val_s_err, grid)
    valf1_flag = (test_s_err >= t_f1).astype(np.int64)

    # (3) Val-tuned E2E F1_diag threshold
    best_td = grid[0]
    best_f1d = -1.0
    for t in grid:
        m = e2e_diag_metrics(val_y_err, val_obs, (val_s_err >= t).astype(np.int64), val_top_err)
        if round(m["f1_diag"], 4) > best_f1d:
            best_f1d = round(m["f1_diag"], 4)
            best_td = t
    valdiag_flag = (test_s_err >= best_td).astype(np.int64)

    return {
        "native": (native_flag, test_top_err, None),
        "val_s1f1": (valf1_flag, test_top_err, t_f1),
        "val_f1diag": (valdiag_flag, test_top_err, best_td),
        "test_s_err": test_s_err,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running P0/P1 revision experiments on device: {device}")

    rev = load_module("rev_mod", ROOT / "code" / "run_revision_experiments.py")
    upg = load_module("upg_mod", ROOT / "code" / "run_revision_upgrades.py")
    s1_mod = load_module("s1_mod", ROOT / "code" / "25_train_meta_mdd_classifier.py")

    corpus = rev.PreloadedCorpus(DETAILS_CSV, CACHE_JSON)
    archived_gates = rev.load_archived_viet_c3_gates()
    all_speakers = sorted(corpus.speakers.keys())

    # =========================================================================
    # SAVE EXPLICIT LOLO-24 SPLIT MANIFEST (P0-6)
    # =========================================================================
    split_manifest = {
        "protocol_name": "LOLO-24 (Cross-L1 training with held-out target-L1 opposite-sex speaker validation)",
        "total_speakers": len(all_speakers),
        "total_segments": sum(corpus.speakers[s]["n"] for s in all_speakers),
        "total_reference_errors": sum(int(corpus.speakers[s]["y_err"].sum()) for s in all_speakers),
        "folds": [],
    }
    for l1, pairs in rev.LOLO_PAIRS.items():
        l1_spks = {s for p in pairs for s in p}
        train_spks = [s for s in all_speakers if s not in l1_spks]
        for test_spk, val_spk in pairs:
            unused = sorted(l1_spks - {test_spk, val_spk})
            split_manifest["folds"].append({
                "l1": l1,
                "test_speaker": test_spk,
                "validation_speaker": val_spk,
                "unused_same_l1_speakers": unused,
                "train_speakers": train_spks,
                "train_segments": sum(corpus.speakers[s]["n"] for s in train_spks),
                "val_segments": corpus.speakers[val_spk]["n"],
                "val_errors": int(corpus.speakers[val_spk]["y_err"].sum()),
                "test_segments": corpus.speakers[test_spk]["n"],
                "test_errors": int(corpus.speakers[test_spk]["y_err"].sum()),
            })
    (OUT_DIR / "lolo24_split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    # Load existing LOLO-24 Stage 1 & Stage 2 per-speaker CSVs for exact baseline lookups
    existing_s1_rows = list(csv.DictReader(open(OUT_DIR / "lolo24_stage1_by_speaker.csv", encoding="utf-8-sig")))
    existing_s2_rows = list(csv.DictReader(open(OUT_DIR / "lolo24_stage2_by_speaker.csv", encoding="utf-8-sig")))
    existing_lr_rows = list(csv.DictReader(open(OUT_DIR / "lolo24_stage2_logreg_by_speaker.csv", encoding="utf-8-sig")))
    s1_ex = {(r["scope"], r["model"], r["test_speaker"]): r for r in existing_s1_rows}
    s2_ex = {(r["scope"], r["model"], r["test_speaker"]): r for r in existing_s2_rows}
    lr_ex = {(r["scope"], r["test_speaker"]): r for r in existing_lr_rows}

    # =========================================================================
    # EXP A (P0-3): CANONICAL-ONLY, ACOUSTIC-CTC-ONLY & ACOUSTIC-FULL-TF BASELINES
    # =========================================================================
    print("\n--- EXP A (P0-3): Canonical-only & Target-Free Acoustic Baselines (LOLO-24 + Viet) ---")
    spec_modes = [
        ("Canonical-only", 42),
        ("Acoustic-CTC-only", 47),
        ("Acoustic-Full-TF", 82),
    ]
    spec_s1_lookup = {}  # (scope, mode, spk) -> (tp, fp, fn, tn)
    spec_s2_lookup = {}  # (scope, mode, spk) -> dict
    c3_lolo_gates = {}   # spk -> binary gate (reproduced deterministically & verified!)
    c3_lolo_probs = {}   # spk -> (va_y, va_p, te_y, te_p, va_exp, te_exp, te_cons, te_obs)
    c3_s2_preds_lolo = {}   # spk -> (mlp_preds, lr_preds, prior_preds, raw_preds, raw_err)

    for l1, pairs in rev.LOLO_PAIRS.items():
        l1_spks = {s for p in pairs for s in p}
        train_spks = [s for s in all_speakers if s not in l1_spks]
        t_stats = corpus.compute_train_stats(train_spks)

        # Reproduce exact C3 Stage 1 gates & Stage 2 predictions (for matched C3 gate, confusion & calibration)
        tr_c3_x, tr_c3_y, _, _, tr_c3_exp, tr_c3_obs, _, _ = corpus.build_matrix(train_spks, rev.CONFIG_FLAGS["C3"], t_stats)
        prior_map, prior_fb = rev.train_target_prior(tr_c3_exp, tr_c3_obs, tr_c3_y)

        # Stage 2 C3 LogReg (once per L1)
        tr_err_idx = np.where(tr_c3_y == 1)[0]
        tr_obs_err = [tr_c3_obs[i] for i in tr_err_idx]
        id_to_lbl = sorted(set(tr_obs_err))
        lbl_to_id = {l: i for i, l in enumerate(id_to_lbl)}
        tr_y_s2 = np.asarray([lbl_to_id[l] for l in tr_obs_err], dtype=np.int64)
        tr_c3_s2_raw = tr_c3_x[tr_err_idx]
        m_s2 = tr_c3_s2_raw.mean(axis=0, keepdims=True)
        sd_s2 = tr_c3_s2_raw.std(axis=0, keepdims=True)
        sd_s2[sd_s2 < 1e-6] = 1.0
        tr_c3_s2 = (tr_c3_s2_raw - m_s2) / sd_s2
        clf_lr_s2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=17, solver="lbfgs")
        clf_lr_s2.fit(tr_c3_s2, tr_y_s2)

        for test_spk, val_spk in pairs:
            va_x, va_y, _, _, va_exp, va_obs, _, _ = corpus.build_matrix([val_spk], rev.CONFIG_FLAGS["C3"], t_stats)
            te_x, te_y, te_raw_err, te_cons, te_exp, te_obs, te_raw_lbl, _ = corpus.build_matrix([test_spk], rev.CONFIG_FLAGS["C3"], t_stats)
            tr_xs, [va_xs, te_xs] = rev.standardize_splits(tr_c3_x, va_x, te_x)
            va_p, te_p = rev.train_stage1_mlp(tr_xs, tr_c3_y, va_xs, te_xs, device=device, weighted=True, epochs=80, seed=13)
            grid = [round(x / 100, 2) for x in range(20, 81, 5)]
            t_best, _ = rev.choose_threshold(va_y, va_p, grid)
            gate = (te_p >= t_best).astype(np.int64)
            assert int(((te_y == 1) & (gate == 1)).sum()) == int(s1_ex[("all_target_phones", "C3", test_spk)]["tp"]), f"Gate mismatch {test_spk}"
            c3_lolo_gates[test_spk] = gate
            c3_lolo_probs[test_spk] = (va_y, va_p, te_y, te_p, va_exp, te_exp, te_cons, te_obs, t_best, l1, val_spk)

            # Stage 2 C3 MLP & LogReg predictions on ALL test segments (for exact E2E & confusion!)
            va_err_idx = np.where(va_y == 1)[0]
            tr_s2_m, [va_s2_m, te_s2_all] = rev.standardize_splits(tr_c3_s2_raw, va_x[va_err_idx], te_x)
            va_truth = [va_obs[i] for i in va_err_idx]
            mlp_all_preds, _, _ = rev.train_stage2_mlp(tr_s2_m, tr_y_s2, va_s2_m, va_truth, te_s2_all, id_to_lbl, device=device, epochs=120, seed=17)
            lr_all_preds = [id_to_lbl[int(i)] for i in clf_lr_s2.predict((te_x - m_s2) / sd_s2)]
            prior_all_preds = [prior_map.get(e, prior_fb) for e in te_exp]
            c3_s2_preds_lolo[test_spk] = (mlp_all_preds, lr_all_preds, prior_all_preds, te_raw_lbl, te_raw_err)

        # Now run special feature-subset baselines (Canonical-only, Acoustic-CTC-only, Acoustic-Full-TF)
        for mname, expected_dim in spec_modes:
            tr_mx, tr_my, _, _, _, tr_mobs, _, _ = build_special_matrix(corpus, train_spks, mname, t_stats)
            assert tr_mx.shape[1] == expected_dim, f"{mname}: got {tr_mx.shape[1]} expected {expected_dim}"
            tr_m_err = np.where(tr_my == 1)[0]
            tr_m_obs = [tr_mobs[i] for i in tr_m_err]
            m_id2l = sorted(set(tr_m_obs))
            m_l2id = {l: i for i, l in enumerate(m_id2l)}
            tr_m_ys2 = np.asarray([m_l2id[l] for l in tr_m_obs], dtype=np.int64)

            for test_spk, val_spk in pairs:
                va_mx, va_my, _, _, _, va_mobs, _, _ = build_special_matrix(corpus, [val_spk], mname, t_stats)
                te_mx, te_my, _, te_mcons, _, te_mobs, _, _ = build_special_matrix(corpus, [test_spk], mname, t_stats)
                tr_s, [va_s, te_s] = rev.standardize_splits(tr_mx, va_mx, te_mx)
                va_p, te_p = rev.train_stage1_mlp(tr_s, tr_my, va_s, te_s, device=device, weighted=True, epochs=80, seed=13)
                grid = [round(x / 100, 2) for x in range(20, 81, 5)]
                t_b, _ = rev.choose_threshold(va_my, va_p, grid)
                te_pred = (te_p >= t_b).astype(np.int64)
                for sc, mask in [("all_target_phones", np.ones_like(te_my, dtype=bool)), ("consonants", te_mcons == 1)]:
                    m = rev.binary_counts(te_my[mask], te_pred[mask])
                    spec_s1_lookup[(sc, mname, test_spk)] = (m["tp"], m["fp"], m["fn"], m["tn"])

                # Stage 2 on same fixed C3 gate
                va_ei = np.where(va_my == 1)[0]
                te_ei = np.where(te_my == 1)[0]
                tr_s2x, [va_s2x, te_s2x] = rev.standardize_splits(tr_mx[tr_m_err], va_mx[va_ei], te_mx[te_ei])
                s2_preds, _, _ = rev.train_stage2_mlp(tr_s2x, tr_m_ys2, va_s2x, [va_mobs[i] for i in va_ei], te_s2x, m_id2l, device=device, epochs=120, seed=17)
                te_truth = [te_mobs[i] for i in te_ei]
                err_c3g = c3_lolo_gates[test_spk][te_ei]
                err_cons = te_mcons[te_ei]
                for sc, only_c in [("all_target_phones", False), ("consonants", True)]:
                    idxs = [i for i in range(len(te_truth)) if (not only_c or err_cons[i] == 1)]
                    c3_idxs = [i for i in idxs if err_c3g[i] == 1]
                    spec_s2_lookup[(sc, mname, test_spk)] = {
                        "gold": len(idxs),
                        "orc_ok": sum(1 for i in idxs if s2_preds[i] == te_truth[i]),
                        "c3_n": len(c3_idxs),
                        "c3_ok": sum(1 for i in c3_idxs if s2_preds[i] == te_truth[i]),
                    }
        print(f"  Exp A finished {l1} ({time.perf_counter()-t0:.1f}s)")

    # Summarize Exp A for BOTH Vietnamese 4 folds AND LOLO-24
    exp_a_rows = []
    viet_spks = ["TLV", "THV", "HQTV", "PNV"]
    for bench, spk_list in [("Vietnamese-4", viet_spks), ("LOLO-24", all_speakers)]:
        for sc in ("all_target_phones", "consonants"):
            for mname, dim in [("Raw CTC", 42), ("Canonical-only", 42), ("Acoustic-CTC-only", 47), ("Acoustic-Full-TF", 82), ("C0", 90), ("C3", 130)]:
                if mname in {"Raw CTC", "C0", "C3"}:
                    tp = sum(int(s1_ex[(sc, mname, s)]["tp"]) for s in spk_list)
                    fp = sum(int(s1_ex[(sc, mname, s)]["fp"]) for s in spk_list)
                    fn = sum(int(s1_ex[(sc, mname, s)]["fn"]) for s in spk_list)
                    tn = sum(int(s1_ex[(sc, mname, s)]["tn"]) for s in spk_list)
                    s2_gold = sum(int(s2_ex[(sc, mname, s)]["gold_errors"]) for s in spk_list)
                    s2_orc = sum(int(s2_ex[(sc, mname, s)]["oracle_correct"]) for s in spk_list)
                    s2_c3n = sum(int(s2_ex[(sc, mname, s)]["c3_gate_flagged"]) for s in spk_list)
                    s2_c3ok = sum(int(s2_ex[(sc, mname, s)]["c3_gate_correct"]) for s in spk_list)
                else:
                    tp = sum(spec_s1_lookup[(sc, mname, s)][0] for s in spk_list)
                    fp = sum(spec_s1_lookup[(sc, mname, s)][1] for s in spk_list)
                    fn = sum(spec_s1_lookup[(sc, mname, s)][2] for s in spk_list)
                    tn = sum(spec_s1_lookup[(sc, mname, s)][3] for s in spk_list)
                    s2_gold = sum(spec_s2_lookup[(sc, mname, s)]["gold"] for s in spk_list)
                    s2_orc = sum(spec_s2_lookup[(sc, mname, s)]["orc_ok"] for s in spk_list)
                    s2_c3n = sum(spec_s2_lookup[(sc, mname, s)]["c3_n"] for s in spk_list)
                    s2_c3ok = sum(spec_s2_lookup[(sc, mname, s)]["c3_ok"] for s in spk_list)
                prec = tp / (tp + fp) if (tp + fp) else 0.0
                rec = tp / (tp + fn) if (tp + fn) else 0.0
                f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                dn = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                mcc = (tp * tn - fp * fn) / dn if dn else 0.0
                ci_lo = ci_hi = ""
                if bench == "LOLO-24":
                    def _mf1(ss, _m=mname, _sc=sc):
                        if _m in {"Raw CTC", "C0", "C3"}:
                            t1 = sum(int(s1_ex[(_sc, _m, s)]["tp"]) for s in ss)
                            f1p = sum(int(s1_ex[(_sc, _m, s)]["fp"]) for s in ss)
                            f1n = sum(int(s1_ex[(_sc, _m, s)]["fn"]) for s in ss)
                        else:
                            t1 = sum(spec_s1_lookup[(_sc, _m, s)][0] for s in ss)
                            f1p = sum(spec_s1_lookup[(_sc, _m, s)][1] for s in ss)
                            f1n = sum(spec_s1_lookup[(_sc, _m, s)][2] for s in ss)
                        return 100.0 * 2 * t1 / (2 * t1 + f1p + f1n)
                    ci = rev.cluster_bootstrap_ci(all_speakers, _mf1)
                    ci_lo, ci_hi = round(ci["ci_lo"], 2), round(ci["ci_hi"], 2)
                exp_a_rows.append({
                    "benchmark": bench, "scope": sc, "model": mname, "dim": dim,
                    "s1_prec_pct": round(100 * prec, 2), "s1_rec_pct": round(100 * rec, 2),
                    "s1_f1_pct": round(100 * f1, 2), "s1_f1_ci95_lo": ci_lo, "s1_f1_ci95_hi": ci_hi,
                    "s1_mcc": round(mcc, 4),
                    "s2_oracle_pct": round(100 * s2_orc / s2_gold, 2),
                    "s2_c3gate_pct": round(100 * s2_c3ok / s2_c3n, 2),
                    "s2_c3gate_e2e_pct": round(100 * s2_c3ok / s2_gold, 2),
                })
    write_csv(OUT_DIR / "p0_canonical_ctc_baselines.csv", exp_a_rows)

    # Paired LOLO-24 contrasts for Exp A
    exp_a_paired = []
    for sc in ("all_target_phones", "consonants"):
        def _s1f1(m, ss):
            if m in {"Raw CTC", "C0", "C3"}:
                t = sum(int(s1_ex[(sc, m, s)]["tp"]) for s in ss)
                p = sum(int(s1_ex[(sc, m, s)]["fp"]) for s in ss)
                n = sum(int(s1_ex[(sc, m, s)]["fn"]) for s in ss)
            else:
                t = sum(spec_s1_lookup[(sc, m, s)][0] for s in ss)
                p = sum(spec_s1_lookup[(sc, m, s)][1] for s in ss)
                n = sum(spec_s1_lookup[(sc, m, s)][2] for s in ss)
            return 100.0 * 2 * t / (2 * t + p + n)

        for a, b in [
            ("C3", "Canonical-only"),
            ("C3", "Acoustic-CTC-only"),
            ("C3", "Acoustic-Full-TF"),
            ("C0", "Canonical-only"),
            ("C0", "Acoustic-CTC-only"),
            ("Acoustic-CTC-only", "Canonical-only"),
            ("Acoustic-Full-TF", "Canonical-only"),
        ]:
            ci = rev.cluster_bootstrap_ci(all_speakers, lambda ss: _s1f1(a, ss) - _s1f1(b, ss))
            diffs = [_s1f1(a, [s]) - _s1f1(b, [s]) for s in all_speakers]
            _, pval = wilcoxon(diffs)
            exp_a_paired.append({
                "scope": sc, "contrast": f"{a} minus {b}",
                "point_pp": round(ci["point"], 3), "ci95_lo_pp": round(ci["ci_lo"], 3),
                "ci95_hi_pp": round(ci["ci_hi"], 3), "wins": f"{sum(d > 0 for d in diffs)}/24",
                "wilcoxon_p": round(float(pval), 6),
            })
    write_csv(OUT_DIR / "p0_canonical_ctc_paired.csv", exp_a_paired)
    print("Exp A (LOLO-24 all_target_phones):")
    for r in exp_a_rows:
        if r["benchmark"] == "LOLO-24" and r["scope"] == "all_target_phones":
            print(f"  {r['model']:20s} ({r['dim']:3d}d) S1_F1={r['s1_f1_pct']:5.2f}% MCC={r['s1_mcc']:.4f} S2_C3Gate={r['s2_c3gate_pct']:5.2f}%")

    # =========================================================================
    # EXP B (P0-2): SINGLE-STAGE MULTICLASS (41 CLASSES) VS TWO-STAGE CASCADE
    # =========================================================================
    print("\n--- EXP B (P0-2): Single-Stage (41 classes: <correct> + phones + <delete>) vs Two-Stage Cascade ---")
    ss_by_speaker = []
    ss_lookup = {}  # (scope, variant, spk) -> e2e_diag_metrics dict + c3_gate_ok

    for l1, pairs in rev.LOLO_PAIRS.items():
        l1_spks = {s for p in pairs for s in p}
        train_spks = [s for s in all_speakers if s not in l1_spks]
        t_stats = corpus.compute_train_stats(train_spks)

        tr_x_raw, tr_y_err, _, _, _, tr_obs, _, _ = corpus.build_matrix(train_spks, rev.CONFIG_FLAGS["C3"], t_stats)
        # Build 41-class target: class 0 = <correct>, classes 1..K = sorted observed error labels
        err_vocab = sorted({o for y, o in zip(tr_y_err, tr_obs) if y == 1})
        id_to_lbl = [CORRECT_LABEL] + err_vocab
        lbl_to_id = {l: i for i, l in enumerate(id_to_lbl)}
        tr_y_cls = np.asarray([0 if y == 0 else lbl_to_id[o] for y, o in zip(tr_y_err, tr_obs)], dtype=np.int64)

        mean = tr_x_raw.mean(axis=0, keepdims=True)
        std = tr_x_raw.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        tr_x = (tr_x_raw - mean) / std

        # Assemble val & test standardized tensors for all 4 speakers of this L1
        spk_data = {}
        val_dict = {}
        test_dict = {}
        for spk in sorted(l1_spks):
            sx_raw, sy_err, _, scons, _, sobs, _, _ = corpus.build_matrix([spk], rev.CONFIG_FLAGS["C3"], t_stats)
            sx = (sx_raw - mean) / std
            spk_data[spk] = (sx, sy_err, scons, sobs)
            val_dict[spk] = (sx, sy_err, sobs)
            test_dict[spk] = sx

        # 1) SingleStage-MLP (unweighted) & (sqrt_balanced)
        mlp_unw = train_single_stage_mlp_shared(tr_x, tr_y_cls, val_dict, test_dict, id_to_lbl, device, "unweighted", epochs=120, seed=17, rev=rev)
        mlp_sqw = train_single_stage_mlp_shared(tr_x, tr_y_cls, val_dict, test_dict, id_to_lbl, device, "sqrt_balanced", epochs=120, seed=17, rev=rev)

        # 2) SingleStage-LogReg (unweighted) & (balanced) — fit ONCE per L1!
        lr_unw = LogisticRegression(C=1.0, class_weight=None, max_iter=1000, random_state=17, solver="lbfgs")
        lr_unw.fit(tr_x, tr_y_cls)
        lr_bal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=17, solver="lbfgs")
        lr_bal.fit(tr_x, tr_y_cls)

        for test_spk, val_spk in pairs:
            _, vy_err, _, vobs = spk_data[val_spk]
            te_x, ty_err, tcons, tobs = spk_data[test_spk]
            c3_g = c3_lolo_gates[test_spk]

            model_prob_pairs = [
                ("SS-MLP-Unw", mlp_unw[val_spk]["val_probs"], mlp_unw[val_spk]["test_probs"][test_spk]),
                ("SS-MLP-SqrtW", mlp_sqw[val_spk]["val_probs"], mlp_sqw[val_spk]["test_probs"][test_spk]),
                ("SS-LogReg-Unw", lr_unw.predict_proba(spk_data[val_spk][0]), lr_unw.predict_proba(te_x)),
                ("SS-LogReg-Bal", lr_bal.predict_proba(spk_data[val_spk][0]), lr_bal.predict_proba(te_x)),
            ]

            for base_name, vp, tp_probs in model_prob_pairs:
                dec = decode_single_stage(vp, vy_err, vobs, tp_probs, id_to_lbl, rev)
                for dec_name in ("native", "val_s1f1", "val_f1diag"):
                    flag, pred_lbls, thr = dec[dec_name]
                    vname = f"{base_name}_{dec_name}"
                    for sc, mask in [("all_target_phones", np.ones_like(ty_err, dtype=bool)), ("consonants", tcons == 1)]:
                        idx = np.where(mask)[0]
                        m = e2e_diag_metrics(ty_err[idx], [tobs[i] for i in idx], flag[idx], [pred_lbls[i] for i in idx])
                        # Also compute accuracy on the exact fixed C3 gate for fair label comparison!
                        c3_idx = [i for i in idx if ty_err[i] == 1 and c3_g[i] == 1]
                        c3_ok = sum(1 for i in c3_idx if pred_lbls[i] == tobs[i])
                        rec = {
                            "l1": l1, "test_speaker": test_spk, "scope": sc, "variant": vname,
                            "threshold": "" if thr is None else thr,
                            "c3_gate_n": len(c3_idx), "c3_gate_ok": c3_ok,
                            **m,
                        }
                        ss_by_speaker.append(rec)
                        ss_lookup[(sc, vname, test_spk)] = rec

            # Also record Two-Stage Cascades & Raw CTC in the exact same dict for apple-to-apple paired tests!
            mlp_all_p, lr_all_p, prior_all_p, raw_all_p, raw_err = c3_s2_preds_lolo[test_spk]
            for vname, flag, plbls in [
                ("TwoStage-RawCTC", raw_err, raw_all_p),
                ("TwoStage-C3Gate+RawCTC", c3_g, raw_all_p),
                ("TwoStage-C3Gate+Prior", c3_g, prior_all_p),
                ("TwoStage-C3MLP+C3MLP", c3_g, mlp_all_p),
                ("TwoStage-C3MLP+LogReg", c3_g, lr_all_p),
            ]:
                for sc, mask in [("all_target_phones", np.ones_like(ty_err, dtype=bool)), ("consonants", tcons == 1)]:
                    idx = np.where(mask)[0]
                    m = e2e_diag_metrics(ty_err[idx], [tobs[i] for i in idx], flag[idx], [plbls[i] for i in idx])
                    c3_idx = [i for i in idx if ty_err[i] == 1 and c3_g[i] == 1]
                    c3_ok = sum(1 for i in c3_idx if plbls[i] == tobs[i])
                    rec = {
                        "l1": l1, "test_speaker": test_spk, "scope": sc, "variant": vname,
                        "threshold": "", "c3_gate_n": len(c3_idx), "c3_gate_ok": c3_ok, **m,
                    }
                    ss_by_speaker.append(rec)
                    ss_lookup[(sc, vname, test_spk)] = rec

        print(f"  Exp B finished {l1} (LR_unw iters={lr_unw.n_iter_[0]}, LR_bal iters={lr_bal.n_iter_[0]}; {time.perf_counter()-t0:.1f}s)")

    write_csv(OUT_DIR / "p0_single_stage_by_speaker.csv", ss_by_speaker)

    # Summarize Exp B across Vietnamese-4 & LOLO-24
    all_ss_variants = [
        "TwoStage-RawCTC", "TwoStage-C3Gate+RawCTC", "TwoStage-C3Gate+Prior",
        "TwoStage-C3MLP+C3MLP", "TwoStage-C3MLP+LogReg",
        "SS-MLP-Unw_native", "SS-MLP-Unw_val_s1f1", "SS-MLP-Unw_val_f1diag",
        "SS-MLP-SqrtW_native", "SS-MLP-SqrtW_val_s1f1", "SS-MLP-SqrtW_val_f1diag",
        "SS-LogReg-Unw_native", "SS-LogReg-Unw_val_s1f1", "SS-LogReg-Unw_val_f1diag",
        "SS-LogReg-Bal_native", "SS-LogReg-Bal_val_s1f1", "SS-LogReg-Bal_val_f1diag",
    ]

    def agg_ss(sc: str, vname: str, spks: list[str]) -> dict:
        tp = sum(ss_lookup[(sc, vname, s)]["tp"] for s in spks)
        fp = sum(ss_lookup[(sc, vname, s)]["fp"] for s in spks)
        fn = sum(ss_lookup[(sc, vname, s)]["fn"] for s in spks)
        tn = sum(ss_lookup[(sc, vname, s)]["tn"] for s in spks)
        n_err = tp + fn
        pred_e = tp + fp
        cd = sum(ss_lookup[(sc, vname, s)]["cd"] for s in spks)
        orc_cd = sum(ss_lookup[(sc, vname, s)]["orc_cd"] for s in spks)
        c3_n = sum(ss_lookup[(sc, vname, s)]["c3_gate_n"] for s in spks)
        c3_ok = sum(ss_lookup[(sc, vname, s)]["c3_gate_ok"] for s in spks)
        s1_p = tp / pred_e if pred_e else 0.0
        s1_r = tp / n_err if n_err else 0.0
        s1_f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        dn = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        s1_mcc = (tp * tn - fp * fn) / dn if dn else 0.0
        pd = cd / pred_e if pred_e else 0.0
        rd = cd / n_err if n_err else 0.0
        f1d = 2 * pd * rd / (pd + rd) if (pd + rd) else 0.0
        return {
            "n_err": n_err, "pred_errors": pred_e, "tp": tp, "fp": fp, "cd": cd,
            "s1_prec_pct": round(100 * s1_p, 2), "s1_rec_pct": round(100 * s1_r, 2),
            "s1_f1_pct": round(100 * s1_f1, 2), "s1_mcc": round(s1_mcc, 4),
            "oracle_acc_pct": round(100 * orc_cd / n_err, 2),
            "c3_gate_acc_pct": round(100 * c3_ok / c3_n, 2),
            "own_gate_acc_pct": round(100 * cd / tp, 2) if tp else 0.0,
            "p_diag_pct": round(100 * pd, 2),
            "r_diag_pct": round(100 * rd, 2),
            "f1_diag_pct": round(100 * f1d, 2),
        }

    ss_summary_rows = []
    for bench, spk_list in [("Vietnamese-4", viet_spks), ("LOLO-24", all_speakers)]:
        for sc in ("all_target_phones", "consonants"):
            for vname in all_ss_variants:
                a = agg_ss(sc, vname, spk_list)
                f1d_lo = f1d_hi = ""
                if bench == "LOLO-24":
                    ci = rev.cluster_bootstrap_ci(all_speakers, lambda ss, _v=vname, _sc=sc: agg_ss(_sc, _v, ss)["f1_diag_pct"])
                    f1d_lo, f1d_hi = round(ci["ci_lo"], 2), round(ci["ci_hi"], 2)
                ss_summary_rows.append({"benchmark": bench, "scope": sc, "variant": vname, **a, "f1_diag_ci95_lo": f1d_lo, "f1_diag_ci95_hi": f1d_hi})
    write_csv(OUT_DIR / "p0_single_stage_vs_cascade.csv", ss_summary_rows)

    # Paired LOLO-24 comparisons: Two-Stage vs best Single-Stage variants
    ss_paired = []
    for sc in ("all_target_phones", "consonants"):
        for metric_key in ("s1_f1_pct", "f1_diag_pct", "c3_gate_acc_pct"):
            for a, b in [
                ("TwoStage-C3MLP+LogReg", "SS-MLP-Unw_val_s1f1"),
                ("TwoStage-C3MLP+LogReg", "SS-MLP-Unw_val_f1diag"),
                ("TwoStage-C3MLP+LogReg", "SS-MLP-SqrtW_val_s1f1"),
                ("TwoStage-C3MLP+LogReg", "SS-LogReg-Unw_val_s1f1"),
                ("TwoStage-C3MLP+LogReg", "SS-LogReg-Bal_val_s1f1"),
                ("TwoStage-C3MLP+C3MLP", "SS-MLP-Unw_val_s1f1"),
                ("TwoStage-C3MLP+C3MLP", "SS-MLP-SqrtW_val_s1f1"),
                ("TwoStage-C3MLP+C3MLP", "SS-LogReg-Unw_val_s1f1"),
            ]:
                ci = rev.cluster_bootstrap_ci(all_speakers, lambda ss: agg_ss(sc, a, ss)[metric_key] - agg_ss(sc, b, ss)[metric_key])
                diffs = [agg_ss(sc, a, [s])[metric_key] - agg_ss(sc, b, [s])[metric_key] for s in all_speakers]
                _, pval = wilcoxon(diffs)
                ss_paired.append({
                    "scope": sc, "metric": metric_key, "contrast": f"{a} minus {b}",
                    "point_pp": round(ci["point"], 3), "ci95_lo_pp": round(ci["ci_lo"], 3),
                    "ci95_hi_pp": round(ci["ci_hi"], 3), "wins": f"{sum(d > 0 for d in diffs)}/24",
                    "wilcoxon_p": round(float(pval), 6),
                })
    write_csv(OUT_DIR / "p0_single_stage_paired.csv", ss_paired)

    print("Exp B Summary (LOLO-24 all_target_phones):")
    for r in ss_summary_rows:
        if r["benchmark"] == "LOLO-24" and r["scope"] == "all_target_phones":
            print(f"  {r['variant']:26s} S1_F1={r['s1_f1_pct']:5.2f}% MCC={r['s1_mcc']:.4f} C3Gate={r['c3_gate_acc_pct']:5.2f}% P_d={r['p_diag_pct']:5.2f}% R_d={r['r_diag_pct']:5.2f}% F1_d={r['f1_diag_pct']:5.2f}%")

    # =========================================================================
    # EXP C (P0-4, P0-5, P1-3): EXACT VIETNAMESE ARCHIVED E2E P/R/F1 & STAGE 2 CONFUSIONS
    # =========================================================================
    print("\n--- EXP C (P0-4, P0-5, P1-3): Exact Vietnamese Archived E2E P/R/F1 & Stage 2 Confusion Matrices ---")
    # Load exact archived Vietnamese Stage 1 predictions & CPU-refitted Stage 2 predictions + converged LogReg-C3
    viet_refit_csv = ROOT / "evidence" / "stage2_refit" / "stage2_c3_refit_predictions.csv"
    e2e_prf_rows = []
    op_conf_rows = []
    top_conf_rows = []

    # First check archived Vietnamese exact counts directly from Stage 1 test_predictions + stage2_refit + converged LogReg
    all_details = s1_mod.load_details(DETAILS_CSV)
    # Build Vietnamese Stage 2 predictions on archived C3 gate from LOLO Vietnamese fold (same 20 train speakers!)
    v_tr_spks = [s for s in all_speakers if s not in set(viet_spks)]
    v_stats = corpus.compute_train_stats(v_tr_spks)
    v_tr_x, v_tr_y, _, _, v_tr_exp, v_tr_obs, _, _ = corpus.build_matrix(v_tr_spks, rev.CONFIG_FLAGS["C3"], v_stats)
    v_prior_map, v_prior_fb = rev.train_target_prior(v_tr_exp, v_tr_obs, v_tr_y)

    # Fit converged LogReg-C3 on Vietnamese training errors (exact same as run_revision_upgrades.py)
    v_ei = np.where(v_tr_y == 1)[0]
    v_id2l = sorted({v_tr_obs[i] for i in v_ei})
    v_l2id = {l: i for i, l in enumerate(v_id2l)}
    v_ys2 = np.asarray([v_l2id[v_tr_obs[i]] for i in v_ei], dtype=np.int64)
    v_xs2_raw = v_tr_x[v_ei]
    v_m = v_xs2_raw.mean(axis=0, keepdims=True)
    v_sd = v_xs2_raw.std(axis=0, keepdims=True)
    v_sd[v_sd < 1e-6] = 1.0
    v_clf_lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=17, solver="lbfgs")
    v_clf_lr.fit((v_xs2_raw - v_m) / v_sd, v_ys2)

    # Read archived CPU refitted Stage 2 C3 predictions (exact 1,906 / 3,573 refit!)
    cpu_s2_lookup = {}
    for spk in viet_spks:
        cand = ROOT / "evidence" / "stage2" / "c3_refit" / f"test_{spk}" / "source_only" / C3_NAME / "test_error_predictions.csv"
        if cand.exists():
            for r in csv.DictReader(open(cand, encoding="utf-8-sig")):
                cpu_s2_lookup[(r["speaker_id"], r["sample_id"], int(r["index"]))] = r["stage2_predicted"]
    print(f"  Loaded {len(cpu_s2_lookup)} archived CPU Stage 2 predictions")

    # Assemble Vietnamese exact arrays across all 20,646 rows
    vy_all, vraw_err_all, varch_g_all, vcons_all = [], [], [], []
    vobs_all, vraw_lbl_all, vprior_lbl_all, vlr_lbl_all, vcpu_lbl_all, vgpu_lbl_all = [], [], [], [], [], []
    for spk in viet_spks:
        tx, ty, traw_e, tcons, texp, tobs, traw_l, tkeys = corpus.build_matrix([spk], rev.CONFIG_FLAGS["C3"], v_stats)
        ag = np.asarray([archived_gates[k] for k in tkeys], dtype=np.int64)
        lr_p = [v_id2l[int(i)] for i in v_clf_lr.predict((tx - v_m) / v_sd)]
        pr_p = [v_prior_map.get(e, v_prior_fb) for e in texp]
        gpu_p = c3_s2_preds_lolo[spk][0]
        cpu_p = [cpu_s2_lookup.get(k, "") for k in tkeys] if cpu_s2_lookup else gpu_p
        vy_all.append(ty)
        vraw_err_all.append(traw_e)
        varch_g_all.append(ag)
        vcons_all.append(tcons)
        vobs_all.extend(tobs)
        vraw_lbl_all.extend(traw_l)
        vprior_lbl_all.extend(pr_p)
        vlr_lbl_all.extend(lr_p)
        vcpu_lbl_all.extend(cpu_p)
        vgpu_lbl_all.extend(gpu_p)

    vy_all = np.concatenate(vy_all)
    vraw_err_all = np.concatenate(vraw_err_all)
    varch_g_all = np.concatenate(varch_g_all)
    vcons_all = np.concatenate(vcons_all)

    viet_pipelines = [
        ("Raw CTC gate + Raw CTC label", vraw_err_all, vraw_lbl_all),
        ("C3 gate + Raw CTC label", varch_g_all, vraw_lbl_all),
        ("C3 gate + Target prior", varch_g_all, vprior_lbl_all),
        ("C3 gate + C3 MLP (CPU refit)" if cpu_s2_lookup else "C3 gate + C3 MLP (GPU)", varch_g_all, vcpu_lbl_all),
        ("C3 gate + LogReg-C3", varch_g_all, vlr_lbl_all),
    ]
    for sc, mask in [("all_target_phones", np.ones_like(vy_all, dtype=bool)), ("consonants", vcons_all == 1)]:
        idx = np.where(mask)[0]
        for pname, flg, lbls in viet_pipelines:
            m = e2e_diag_metrics(vy_all[idx], [vobs_all[i] for i in idx], flg[idx], [lbls[i] for i in idx])
            e2e_prf_rows.append({
                "benchmark": "Vietnamese-4 (archived C3 gate)", "scope": sc, "pipeline": pname,
                "ref_errors": m["n_err"], "pred_errors": m["pred_errors"], "tr_tp": m["tp"], "cd": m["cd"],
                "gate_acc_pct": round(100 * m["gate_acc"], 2),
                "p_diag_pct": round(100 * m["p_diag"], 2),
                "r_diag_pct": round(100 * m["r_diag"], 2),
                "f1_diag_pct": round(100 * m["f1_diag"], 2),
                "f1_diag_ci95_lo": "", "f1_diag_ci95_hi": "",
            })

    # Add LOLO-24 exact E2E P/R/F1 rows (with 24-speaker bootstrap CIs!)
    for sc in ("all_target_phones", "consonants"):
        for vname, label in [
            ("TwoStage-RawCTC", "Raw CTC gate + Raw CTC label"),
            ("TwoStage-C3Gate+RawCTC", "C3 gate + Raw CTC label"),
            ("TwoStage-C3Gate+Prior", "C3 gate + Target prior"),
            ("TwoStage-C3MLP+C3MLP", "C3 gate + C3 MLP"),
            ("TwoStage-C3MLP+LogReg", "C3 gate + LogReg-C3"),
            ("SS-MLP-Unw_val_s1f1", "Single-Stage MLP (unw., val-F1)"),
            ("SS-MLP-SqrtW_val_s1f1", "Single-Stage MLP (sqrt-w., val-F1)"),
            ("SS-LogReg-Unw_val_s1f1", "Single-Stage LogReg (unw., val-F1)"),
        ]:
            a = agg_ss(sc, vname, all_speakers)
            ci = rev.cluster_bootstrap_ci(all_speakers, lambda ss, _v=vname, _sc=sc: agg_ss(_sc, _v, ss)["f1_diag_pct"])
            e2e_prf_rows.append({
                "benchmark": "LOLO-24", "scope": sc, "pipeline": label,
                "ref_errors": a["n_err"], "pred_errors": a["pred_errors"], "tr_tp": a["tp"], "cd": a["cd"],
                "gate_acc_pct": a["own_gate_acc_pct"],
                "p_diag_pct": a["p_diag_pct"], "r_diag_pct": a["r_diag_pct"], "f1_diag_pct": a["f1_diag_pct"],
                "f1_diag_ci95_lo": round(ci["ci_lo"], 2), "f1_diag_ci95_hi": round(ci["ci_hi"], 2),
            })
    write_csv(OUT_DIR / "p0_e2e_diagnostic_prf.csv", e2e_prf_rows)

    # Stage 2 2x2 Substitution vs Deletion confusion matrices (P1-3)
    for label, flg, lbls in [
        ("Viet-4 C3 MLP (archived gate)", varch_g_all, vcpu_lbl_all if cpu_s2_lookup else vgpu_lbl_all),
        ("Viet-4 LogReg-C3 (archived gate)", varch_g_all, vlr_lbl_all),
    ]:
        cm, tc = op_confusion_2x2(vy_all, vobs_all, flg, lbls)
        op_conf_rows.append({"benchmark_model": label, **cm})
        for rank, ((t_l, p_l), cnt) in enumerate(tc.most_common(12), 1):
            top_conf_rows.append({"benchmark_model": label, "rank": rank, "true_observed": t_l, "predicted": p_l, "count": cnt})

    # LOLO-24 pooled 2x2 confusion matrices
    lolo_y_all = np.concatenate([c3_lolo_probs[s][2] for s in all_speakers])
    lolo_g_all = np.concatenate([c3_lolo_gates[s] for s in all_speakers])
    lolo_obs_all = [o for s in all_speakers for o in c3_lolo_probs[s][7]]
    lolo_mlp_all = [p for s in all_speakers for p in c3_s2_preds_lolo[s][0]]
    lolo_lr_all = [p for s in all_speakers for p in c3_s2_preds_lolo[s][1]]
    for label, lbls in [
        ("LOLO-24 C3 MLP (C3 gate)", lolo_mlp_all),
        ("LOLO-24 LogReg-C3 (C3 gate)", lolo_lr_all),
    ]:
        cm, tc = op_confusion_2x2(lolo_y_all, lolo_obs_all, lolo_g_all, lbls)
        op_conf_rows.append({"benchmark_model": label, **cm})
        for rank, ((t_l, p_l), cnt) in enumerate(tc.most_common(12), 1):
            top_conf_rows.append({"benchmark_model": label, "rank": rank, "true_observed": t_l, "predicted": p_l, "count": cnt})

    write_csv(OUT_DIR / "p1_stage2_op_confusion.csv", op_conf_rows)
    write_csv(OUT_DIR / "p1_stage2_top_confusions.csv", top_conf_rows)

    print("Exp C E2E Diagnostic P/R/F1 (all_target_phones):")
    for r in e2e_prf_rows:
        if r["scope"] == "all_target_phones":
            print(f"  [{r['benchmark'][:7]}] {r['pipeline']:35s} Pred={r['pred_errors']:5d} TR={r['tr_tp']:5d} CD={r['cd']:4d} P_d={r['p_diag_pct']:5.2f}% R_d={r['r_diag_pct']:5.2f}% F1_d={r['f1_diag_pct']:5.2f}%")
    print("Exp C Stage 2 Sub-vs-Del 2x2 Confusion:")
    for r in op_conf_rows:
        print(f"  {r['benchmark_model']:34s} Sub->Sub={r['true_sub_pred_sub']} Sub->Del={r['true_sub_pred_del']} Del->Sub={r['true_del_pred_sub']} Del->Del={r['true_del_pred_del']} SubExact={r['sub_exact_acc_pct']}% DelRec={r['del_op_recall_pct']}% DelPrec={r['del_prec_pct']}% DelF1={r['del_f1_pct']}%")

    # =========================================================================
    # EXP D (P0-1): LOLO-24 PROTOCOL AUDIT — SAME-L1 VAL BREAKDOWN +
    #               PROTOCOL B STRICTLY ZERO-SHOT NESTED SOURCE-L1 OOF VALIDATION
    # =========================================================================
    print("\n--- EXP D (P0-1): LOLO-24 Validation Protocol Audit (Protocol A vs Strictly Zero-Shot Protocol B) ---")
    # Part D1: Per-L1 breakdown of Protocol A calibration from existing CSV
    cal_by_spk = list(csv.DictReader(open(OUT_DIR / "lolo24_stage1_calibration_by_speaker.csv", encoding="utf-8-sig")))
    cal_by_l1_rows = []
    for l1 in rev.LOLO_PAIRS:
        for cname in ("Global_ValF1", "Global_ValMCC", "PerPhone_ValMCC_All", "PerPhone_ValMCC_LowSpecOnly"):
            sub = [r for r in cal_by_spk if r["l1"] == l1 and r["scope"] == "all_target_phones" and r["calibration"] == cname]
            tp = sum(int(r["tp"]) for r in sub)
            fp = sum(int(r["fp"]) for r in sub)
            fn = sum(int(r["fn"]) for r in sub)
            tn = sum(int(r["tn"]) for r in sub)
            f1 = 2 * tp / (2 * tp + fp + fn)
            spec = tn / (tn + fp)
            dn = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            mcc = (tp * tn - fp * fn) / dn
            cal_by_l1_rows.append({
                "l1": l1, "calibration": cname, "errors": tp + fn, "err_rate_pct": round(100 * (tp + fn) / (tp + fp + fn + tn), 2),
                "f1_pct": round(100 * f1, 2), "spec_pct": round(100 * spec, 2), "mcc": round(mcc, 4),
            })
    write_csv(OUT_DIR / "p0_lolo24_cal_by_l1.csv", cal_by_l1_rows)

    # Part D2: Protocol B — STRICTLY ZERO-SHOT Cross-L1 Validation (nested 5-fold LOLO inside the 20 source speakers!)
    zs_counts = defaultdict(lambda: {})  # (scope, rule, spk) -> (tp, fp, fn, tn)
    zs_l1_rows = []
    grid_g = [round(x / 100, 2) for x in range(20, 81, 5)]

    for target_l1, pairs in rev.LOLO_PAIRS.items():
        source_l1s = [k for k in rev.LOLO_PAIRS if k != target_l1]
        oof_y_list, oof_p_list, oof_exp_list = [], [], []
        for inner_val_l1 in source_l1s:
            inner_val_spks = [p[0] for p in rev.LOLO_PAIRS[inner_val_l1]]
            inner_tr_spks = [p[0] for k in source_l1s if k != inner_val_l1 for p in rev.LOLO_PAIRS[k]]
            assert len(inner_tr_spks) == 16 and len(inner_val_spks) == 4
            in_stats = corpus.compute_train_stats(inner_tr_spks)
            itr_x, itr_y, _, _, _, _, _, _ = corpus.build_matrix(inner_tr_spks, rev.CONFIG_FLAGS["C3"], in_stats)
            iva_x, iva_y, _, _, iva_exp, _, _, _ = corpus.build_matrix(inner_val_spks, rev.CONFIG_FLAGS["C3"], in_stats)
            itr_xs, [iva_xs] = rev.standardize_splits(itr_x, iva_x)
            _, iva_p = rev.train_stage1_mlp(itr_xs, itr_y, iva_xs, iva_xs, device=device, weighted=True, epochs=80, seed=13)
            oof_y_list.append(iva_y)
            oof_p_list.append(iva_p)
            oof_exp_list.extend(iva_exp)

        oof_y = np.concatenate(oof_y_list)
        oof_p = np.concatenate(oof_p_list)
        t_zs_f1 = upg.choose_threshold_metric(oof_y, oof_p, grid_g, "f1", rev)
        t_zs_mcc = upg.choose_threshold_metric(oof_y, oof_p, grid_g, "mcc", rev)
        per_ph_zs = upg.fit_per_phone_val_thresholds(oof_y, oof_p, oof_exp_list, t_zs_f1, rev, min_pos=20, min_neg=20)

        for test_spk, _ in pairs:
            _, _, te_y, te_p, _, te_exp, te_cons, _, _, _, _ = c3_lolo_probs[test_spk]
            preds_map = {
                "ZeroShot_Global_F1": (te_p >= t_zs_f1).astype(np.int64),
                "ZeroShot_Global_MCC": (te_p >= t_zs_mcc).astype(np.int64),
                "ZeroShot_PerPhone_MCC": upg.apply_per_phone_thresholds(te_p, te_exp, per_ph_zs, t_zs_f1),
            }
            for rname, pr in preds_map.items():
                for sc, mask in [("all_target_phones", np.ones_like(te_y, dtype=bool)), ("consonants", te_cons == 1)]:
                    m = rev.binary_counts(te_y[mask], pr[mask])
                    zs_counts[(sc, rname, test_spk)] = (m["tp"], m["fp"], m["fn"], m["tn"])
        zs_l1_rows.append({"held_out_l1": target_l1, "zs_global_f1_t": t_zs_f1, "zs_global_mcc_t": t_zs_mcc})

    # Compare Protocol A (Target-L1 Val) vs Protocol B (Strictly Zero-Shot Nested Source-L1 Val)
    proto_audit_rows = []
    for sc in ("all_target_phones", "consonants"):
        # Add Protocol A Global_ValF1 & PerPhone_ValMCC_All
        cal_ex = {(r["scope"], r["calibration"], r["test_speaker"]): (int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"])) for r in cal_by_spk}
        for label, lookup_dict, key_name in [
            ("Protocol A (Target-L1 Val): Global Val-F1", cal_ex, "Global_ValF1"),
            ("Protocol A (Target-L1 Val): Per-Phone Val-MCC", cal_ex, "PerPhone_ValMCC_All"),
            ("Protocol B (Strictly Zero-Shot OOF): Global Val-F1", zs_counts, "ZeroShot_Global_F1"),
            ("Protocol B (Strictly Zero-Shot OOF): Global Val-MCC", zs_counts, "ZeroShot_Global_MCC"),
            ("Protocol B (Strictly Zero-Shot OOF): Per-Phone Val-MCC", zs_counts, "ZeroShot_PerPhone_MCC"),
        ]:
            tp = sum(lookup_dict[(sc, key_name, s)][0] for s in all_speakers)
            fp = sum(lookup_dict[(sc, key_name, s)][1] for s in all_speakers)
            fn = sum(lookup_dict[(sc, key_name, s)][2] for s in all_speakers)
            tn = sum(lookup_dict[(sc, key_name, s)][3] for s in all_speakers)
            prec = tp / (tp + fp)
            rec = tp / (tp + fn)
            f1 = 2 * tp / (2 * tp + fp + fn)
            spec = tn / (tn + fp)
            dn = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            mcc = (tp * tn - fp * fn) / dn
            ci = rev.cluster_bootstrap_ci(
                all_speakers,
                lambda ss, _ld=lookup_dict, _kn=key_name: 100.0 * 2 * sum(_ld[(sc, _kn, s)][0] for s in ss) / (
                    2 * sum(_ld[(sc, _kn, s)][0] for s in ss) + sum(_ld[(sc, _kn, s)][1] for s in ss) + sum(_ld[(sc, _kn, s)][2] for s in ss)
                ),
            )
            # Paired diff vs Protocol A Global_ValF1
            def _f1_one(ld, kn, s):
                t, p, n, _ = ld[(sc, kn, s)]
                return 100.0 * 2 * t / (2 * t + p + n)
            diffs = [_f1_one(lookup_dict, key_name, s) - _f1_one(cal_ex, "Global_ValF1", s) for s in all_speakers]
            pval = 1.0 if all(abs(d) < 1e-12 for d in diffs) else float(wilcoxon(diffs)[1])
            proto_audit_rows.append({
                "scope": sc, "protocol_rule": label,
                "prec_pct": round(100 * prec, 2), "rec_pct": round(100 * rec, 2),
                "spec_pct": round(100 * spec, 2), "f1_pct": round(100 * f1, 2),
                "f1_ci95_lo": round(ci["ci_lo"], 2), "f1_ci95_hi": round(ci["ci_hi"], 2),
                "mcc": round(mcc, 4), "wilcoxon_p_vs_protoA": round(pval, 6),
            })

    # Per-L1 breakdown for Protocol B ZeroShot_Global_F1 & ZeroShot_PerPhone_MCC
    zs_by_l1_full = []
    for l1, pairs in rev.LOLO_PAIRS.items():
        spks = [p[0] for p in pairs]
        for rule in ("ZeroShot_Global_F1", "ZeroShot_PerPhone_MCC"):
            tp = sum(zs_counts[("all_target_phones", rule, s)][0] for s in spks)
            fp = sum(zs_counts[("all_target_phones", rule, s)][1] for s in spks)
            fn = sum(zs_counts[("all_target_phones", rule, s)][2] for s in spks)
            tn = sum(zs_counts[("all_target_phones", rule, s)][3] for s in spks)
            f1 = 2 * tp / (2 * tp + fp + fn)
            dn = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            zs_by_l1_full.append({"l1": l1, "rule": rule, "f1_pct": round(100 * f1, 2), "spec_pct": round(100 * tn / (tn + fp), 2), "mcc": round((tp * tn - fp * fn) / dn, 4)})

    write_csv(OUT_DIR / "p0_lolo24_protocol_audit.csv", proto_audit_rows)
    write_csv(OUT_DIR / "p0_lolo24_zeroshot_by_l1.csv", zs_by_l1_full)
    print("Exp D Protocol Audit (all_target_phones):")
    for r in proto_audit_rows:
        if r["scope"] == "all_target_phones":
            print(f"  {r['protocol_rule']:54s} F1={r['f1_pct']:5.2f}% [{r['f1_ci95_lo']:.2f}, {r['f1_ci95_hi']:.2f}] Spec={r['spec_pct']:5.2f}% MCC={r['mcc']:.4f}")

    # =========================================================================
    # EXP E1 (P1-2): HOLM-BONFERRONI ADJUSTED P-VALUES + 6-L1 SENSITIVITY ANALYSIS
    # =========================================================================
    print("\n--- EXP E1 (P1-2): Holm-Bonferroni & 6-L1 Cluster Sensitivity ---")
    # Assemble exact 15 contrasts shown in Table 16 (6 Stage 1 + 9 Stage 2)
    l1_names = list(rev.LOLO_PAIRS.keys())
    s1_contrasts_t16 = [
        ("C3", "Raw CTC"), ("C3", "C0"), ("C3", "C1"), ("C3", "C2"), ("C3", "C1+SA"), ("C3", "LogReg-C3"),
    ]
    s2_contrasts_t16 = [
        ("LogReg-C3", "Raw CTC"), ("LogReg-C3", "Target-Prior"), ("LogReg-C3", "C3"), ("LogReg-C3", "C1+SA"),
        ("C3", "Raw CTC"), ("C3", "Target-Prior"), ("C3", "C0"), ("C1+SA", "C1"), ("C3", "C1+SA"),
    ]

    def get_s1_f1(model, spks, sc="all_target_phones"):
        tp = sum(int(s1_ex[(sc, model, s)]["tp"]) for s in spks)
        fp = sum(int(s1_ex[(sc, model, s)]["fp"]) for s in spks)
        fn = sum(int(s1_ex[(sc, model, s)]["fn"]) for s in spks)
        return 100.0 * 2 * tp / (2 * tp + fp + fn)

    def get_s2_acc(model, spks, sc="all_target_phones"):
        if model == "LogReg-C3":
            ok = sum(int(lr_ex[(sc, s)]["c3_gate_correct"]) for s in spks)
            n = sum(int(lr_ex[(sc, s)]["c3_gate_flagged"]) for s in spks)
        else:
            ok = sum(int(s2_ex[(sc, model, s)]["c3_gate_correct"]) for s in spks)
            n = sum(int(s2_ex[(sc, model, s)]["c3_gate_flagged"]) for s in spks)
        return 100.0 * ok / n

    holm_rows = []
    for fam, clist, fn in [("Stage 1 Micro-F1", s1_contrasts_t16, get_s1_f1), ("Stage 2 Fixed-Gate Acc.", s2_contrasts_t16, get_s2_acc)]:
        raw_ps = []
        tmp = []
        for a, b in clist:
            ci24 = rev.cluster_bootstrap_ci(all_speakers, lambda ss, _a=a, _b=b, _f=fn: _f(_a, ss) - _f(_b, ss))
            d24 = [fn(a, [s]) - fn(b, [s]) for s in all_speakers]
            _, pval = wilcoxon(d24)
            # 6-L1 group-level differences + 6-L1 cluster bootstrap (resampling the 6 L1 groups!)
            l1_diffs = [fn(a, [p[0] for p in rev.LOLO_PAIRS[l]]) - fn(b, [p[0] for p in rev.LOLO_PAIRS[l]]) for l in l1_names]
            ci_l1 = rev.cluster_bootstrap_ci(
                l1_names,
                lambda ls, _a=a, _b=b, _f=fn: _f(_a, [p[0] for l in ls for p in rev.LOLO_PAIRS[l]]) - _f(_b, [p[0] for l in ls for p in rev.LOLO_PAIRS[l]]),
            )
            raw_ps.append(float(pval))
            tmp.append({
                "family": fam, "contrast": f"{a} minus {b}",
                "point_pp": round(ci24["point"], 2),
                "ci95_spk_lo": round(ci24["ci_lo"], 2), "ci95_spk_hi": round(ci24["ci_hi"], 2),
                "spk_pos": f"{sum(d > 0 for d in d24)}/24",
                "wilcoxon_p": round(float(pval), 6),
                "l1_pos": f"{sum(d > 0 for d in l1_diffs)}/6",
                "l1_mean_pp": round(statistics.mean(l1_diffs), 2),
                "l1_min_pp": round(min(l1_diffs), 2), "l1_max_pp": round(max(l1_diffs), 2),
                "ci95_l1_lo": round(ci_l1["ci_lo"], 2), "ci95_l1_hi": round(ci_l1["ci_hi"], 2),
            })
        p_adj = holm_bonferroni(raw_ps)
        for row, pa in zip(tmp, p_adj):
            row["holm_p_family"] = round(pa, 6)
            holm_rows.append(row)
    # Also compute overall 15-test Holm-Bonferroni
    all_raw_p = [r["wilcoxon_p"] for r in holm_rows]
    all_adj_p = holm_bonferroni(all_raw_p)
    for r, pa in zip(holm_rows, all_adj_p):
        r["holm_p_all15"] = round(pa, 6)
    write_csv(OUT_DIR / "p1_lolo24_holm_and_l1_sensitivity.csv", holm_rows)
    print("Exp E1 Holm-Bonferroni & 6-L1 Sensitivity:")
    for r in holm_rows:
        print(f"  [{r['family'][:7]}] {r['contrast']:24s} diff={r['point_pp']:+6.2f} p={r['wilcoxon_p']:.5f} holm_fam={r['holm_p_family']:.5f} L1={r['l1_pos']} L1_CI=[{r['ci95_l1_lo']:+.2f},{r['ci95_l1_hi']:+.2f}]")

    # =========================================================================
    # EXP E2 (P1-4): PROBABILITY CALIBRATION AUDIT (BRIER SCORE & 15-BIN ECE)
    # =========================================================================
    print("\n--- EXP E2 (P1-4): Stage 1 Error Score Calibration Audit (Brier & 15-bin ECE) ---")
    cal_ece_rows = []
    # 1) Archived Vietnamese C3 Stage 1 checkpoints
    cache = s1_mod.load_json(CACHE_JSON)
    cidx = s1_mod.build_cache_index(cache)
    va_y_list_v, te_y_list_v, raw_p_v, temp_p_v, platt_p_v = [], [], [], [], []
    for test_spk, val_spk in rev.LOLO_PAIRS["Vietnamese"]:
        fold_dir = ARCHIVED_STAGE1_ROOT / f"test_{test_spk}" / "source_only" / C3_NAME
        ck = upg.load_archived_stage1_ckpt(fold_dir / "meta_mdd_classifier.pt")
        net = s1_mod.MLP(len(ck["feature_names"]))
        net.load_state_dict(ck["model"])
        net.eval()
        val_rows = s1_mod.collect_rows(all_details, [val_spk])
        te_rows = s1_mod.collect_rows(all_details, [test_spk])
        val_x, val_y, _ = s1_mod.vectorize(val_rows, cache, cidx, ck["phones"], ck["sa_attrs"], C3_NAME, ck["train_feature_stats"])
        te_x, te_y, _ = s1_mod.vectorize(te_rows, cache, cidx, ck["phones"], ck["sa_attrs"], C3_NAME, ck["train_feature_stats"])
        vp = s1_mod.predict_probs(net, (val_x - ck["mean"]) / ck["std"])[:, 1]
        tp = s1_mod.predict_probs(net, (te_x - ck["mean"]) / ck["std"])[:, 1]
        T = fit_temperature_scaling(val_y, vp)
        platt = fit_platt_scaling(val_y, vp)
        te_y_list_v.append(te_y)
        raw_p_v.append(tp)
        temp_p_v.append(sigmoid(prob_to_logit(tp) / T))
        platt_p_v.append(platt.predict_proba(prob_to_logit(tp).reshape(-1, 1))[:, 1])

    yv = np.concatenate(te_y_list_v)
    for method, parr in [
        ("Raw weighted-CE score s_i", np.concatenate(raw_p_v)),
        ("Val-only temperature scaling", np.concatenate(temp_p_v)),
        ("Val-only Platt scaling", np.concatenate(platt_p_v)),
    ]:
        cal_ece_rows.append({
            "benchmark": "Vietnamese-4 (archived C3)", "method": method,
            "roc_auc": round(float(roc_auc_score(yv, parr)), 4),
            "brier": round(float(brier_score_loss(yv, parr)), 4),
            "ece_15bin": round(expected_calibration_error(yv, parr, 15), 4),
            "mean_pred": round(float(parr.mean()), 4),
            "emp_error_rate": round(float(yv.mean()), 4),
        })

    # 2) LOLO-24 C3 Stage 1 scores
    te_y_l, raw_p_l, temp_p_l, platt_p_l = [], [], [], []
    for spk in all_speakers:
        vy, vp, ty, tp, _, _, _, _, _, _, _ = c3_lolo_probs[spk]
        T = fit_temperature_scaling(vy, vp)
        platt = fit_platt_scaling(vy, vp)
        te_y_l.append(ty)
        raw_p_l.append(tp)
        temp_p_l.append(sigmoid(prob_to_logit(tp) / T))
        platt_p_l.append(platt.predict_proba(prob_to_logit(tp).reshape(-1, 1))[:, 1])
    yl = np.concatenate(te_y_l)
    for method, parr in [
        ("Raw weighted-CE score s_i", np.concatenate(raw_p_l)),
        ("Val-only temperature scaling", np.concatenate(temp_p_l)),
        ("Val-only Platt scaling", np.concatenate(platt_p_l)),
    ]:
        cal_ece_rows.append({
            "benchmark": "LOLO-24 (C3)", "method": method,
            "roc_auc": round(float(roc_auc_score(yl, parr)), 4),
            "brier": round(float(brier_score_loss(yl, parr)), 4),
            "ece_15bin": round(expected_calibration_error(yl, parr, 15), 4),
            "mean_pred": round(float(parr.mean()), 4),
            "emp_error_rate": round(float(yl.mean()), 4),
        })
    write_csv(OUT_DIR / "p1_score_calibration_ece.csv", cal_ece_rows)
    print("Exp E2 Calibration Audit (Brier / ECE):")
    for r in cal_ece_rows:
        print(f"  [{r['benchmark'][:10]}] {r['method']:28s} AUC={r['roc_auc']:.4f} Brier={r['brier']:.4f} ECE={r['ece_15bin']:.4f} mean={r['mean_pred']:.4f} (true={r['emp_error_rate']:.4f})")

    # =========================================================================
    # EXP E3 (P1-1): COMPLETE 24-SPEAKER LOLO-24 APPENDIX SUMMARY TABLE
    # =========================================================================
    app_spk_rows = []
    for l1, pairs in rev.LOLO_PAIRS.items():
        for test_spk, val_spk in pairs:
            r_raw = s1_ex[("all_target_phones", "Raw CTC", test_spk)]
            r_c3 = s1_ex[("all_target_phones", "C3", test_spk)]
            r_s2c3 = s2_ex[("all_target_phones", "C3", test_spk)]
            r_s2lr = lr_ex[("all_target_phones", test_spk)]
            n_seg = int(r_c3["n"])
            n_err = int(r_c3["tp"]) + int(r_c3["fn"])
            e2e_lr = ss_lookup[("all_target_phones", "TwoStage-C3MLP+LogReg", test_spk)]
            app_spk_rows.append({
                "l1": l1, "test_speaker": test_spk, "val_speaker": val_spk,
                "segments": n_seg, "ref_errors": n_err, "err_rate_pct": round(100 * n_err / n_seg, 2),
                "threshold": r_c3["threshold"],
                "raw_s1_f1_pct": round(100 * float(r_raw["f1"]), 2),
                "c3_s1_f1_pct": round(100 * float(r_c3["f1"]), 2),
                "c3_s1_mcc": round(float(r_c3["mcc"]), 4),
                "s2_c3_gate_pct": round(100 * float(r_s2c3["c3_gate_accuracy"]), 2),
                "s2_lr_gate_pct": round(100 * float(r_s2lr["c3_gate_accuracy"]), 2),
                "e2e_lr_f1_diag_pct": round(100 * e2e_lr["f1_diag"], 2),
            })
    write_csv(OUT_DIR / "p1_lolo24_all24_speakers_table.csv", app_spk_rows)

    print(f"\nALL P0/P1 EXPERIMENTS COMPLETED SUCCESSFULLY in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
