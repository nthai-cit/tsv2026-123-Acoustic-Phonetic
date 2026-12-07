"""Controlled 2x2 factorial check disentangling class weighting vs two-stage vs single-stage.

Tests Two-Stage Stage 2 (Unweighted MLP & Unweighted LogReg) on the EXACT same C3 gate
and splits as Exp B, comparing directly against:
  - Two-Stage Balanced (C3-MLP + Balanced MLP / Balanced LogReg)
  - Two-Stage Unweighted (C3-MLP + Unweighted MLP / Unweighted LogReg)
  - Single-Stage Unweighted (SS-LogReg-Unw_val_s1f1 & SS-MLP-Unw_val_s1f1 & SS-MLP-SqrtW_val_s1f1)
  - Single-Stage Balanced (SS-LogReg-Bal_val_s1f1)
Reports micro C3-gate accuracy, macro-F1 over observed classes, Stage 1 F1, E2E P_diag/R_diag/F1_diag,
and 24-speaker paired bootstrap + Wilcoxon tests.
"""
from __future__ import annotations

import copy
import csv
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DETAILS_CSV = DATA / "eval_l2arctic_raw_regenerated_details.csv"
CACHE_JSON = DATA / "meta_classifier_feature_cache.raw_v1.json"
OUT_DIR = ROOT / "evidence" / "revision_experiments"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def macro_f1_labels(y_true: list[str], y_pred: list[str]) -> float:
    classes = sorted(set(y_true) | set(y_pred))
    f1s = []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        d = 2 * tp + fp + fn
        f1s.append((2 * tp / d) if d else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def train_stage2_mlp_unweighted(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_labels: list[str],
    test_x: np.ndarray,
    id_to_label: list[str],
    device: torch.device,
    epochs: int = 120,
    seed: int = 17,
    select_by: str = "acc",
    rev=None,
) -> list[str]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    n_classes = len(id_to_label)
    model = rev.Stage2MLP(train_x.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    tx = torch.tensor(train_x, dtype=torch.float32, device=device)
    ty = torch.tensor(train_y, dtype=torch.long, device=device)
    vx = torch.tensor(val_x, dtype=torch.float32, device=device)

    best_state = copy.deepcopy(model.state_dict())
    best_score = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(tx), ty)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vp = [id_to_label[int(i)] for i in model(vx).argmax(dim=-1).cpu().numpy()]
        sc = (sum(1 for a, b in zip(val_labels, vp) if a == b) / len(val_labels)) if select_by == "acc" else macro_f1_labels(val_labels, vp)
        if sc > best_score:
            best_score = sc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tp_ids = model(torch.tensor(test_x, dtype=torch.float32, device=device)).argmax(dim=-1).cpu().numpy()
    return [id_to_label[int(i)] for i in tp_ids]


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rev = load_module("rev_mod", ROOT / "code" / "run_revision_experiments.py")
    p0 = load_module("p0_mod", ROOT / "code" / "run_p0_p1_experiments.py")
    corpus = rev.PreloadedCorpus(DETAILS_CSV, CACHE_JSON)
    all_speakers = sorted(corpus.speakers.keys())
    viet_spks = ["TLV", "THV", "HQTV", "PNV"]
    archived_gates = rev.load_archived_viet_c3_gates()

    # Load existing Exp B single-stage per-speaker records for exact paired comparison
    ss_rows = list(csv.DictReader(open(OUT_DIR / "p0_single_stage_by_speaker.csv", encoding="utf-8-sig")))
    ss_ex = {(r["scope"], r["variant"], r["test_speaker"]): r for r in ss_rows}

    # Reproduce exact C3 Stage 1 gates + fit Stage 2 Unweighted LogReg & Unweighted MLP + Balanced LogReg (for macro-F1!)
    lookup = {}
    pooled_labels = {}  # (bench, sc, model) -> (truth_on_c3gate, pred_on_c3gate)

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

        clf_lr_unw = LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=17, solver="lbfgs")
        clf_lr_unw.fit(tr_xs2, tr_ys2)
        clf_lr_bal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=17, solver="lbfgs")
        clf_lr_bal.fit(tr_xs2, tr_ys2)

        for test_spk, val_spk in pairs:
            va_x, va_y, _, _, _, va_obs, _, _ = corpus.build_matrix([val_spk], rev.CONFIG_FLAGS["C3"], t_stats)
            te_x, te_y, _, te_cons, _, te_obs, _, te_keys = corpus.build_matrix([test_spk], rev.CONFIG_FLAGS["C3"], t_stats)
            tr_s1, [va_s1, te_s1] = rev.standardize_splits(tr_x, va_x, te_x)
            va_p, te_p = rev.train_stage1_mlp(tr_s1, tr_y, va_s1, te_s1, device=device, weighted=True, epochs=80, seed=13)
            t_b, _ = rev.choose_threshold(va_y, va_p, [round(x / 100, 2) for x in range(20, 81, 5)])
            c3_g = (te_p >= t_b).astype(np.int64)

            va_ei = np.where(va_y == 1)[0]
            va_xs2 = (va_x[va_ei] - m2) / sd2
            te_xs2 = (te_x - m2) / sd2
            va_truth = [va_obs[i] for i in va_ei]

            p_lr_unw = [id2l[int(i)] for i in clf_lr_unw.predict(te_xs2)]
            p_lr_bal = [id2l[int(i)] for i in clf_lr_bal.predict(te_xs2)]
            p_mlp_unw = train_stage2_mlp_unweighted(tr_xs2, tr_ys2, va_xs2, va_truth, te_xs2, id2l, device, epochs=120, seed=17, select_by="acc", rev=rev)
            p_mlp_bal, _, _ = rev.train_stage2_mlp(tr_xs2, tr_ys2, va_xs2, va_truth, te_xs2, id2l, device, epochs=120, seed=17)

            for mname, plbls in [
                ("TwoStage-C3MLP+LogRegUnw", p_lr_unw),
                ("TwoStage-C3MLP+LogRegBal", p_lr_bal),
                ("TwoStage-C3MLP+MLPUnw", p_mlp_unw),
                ("TwoStage-C3MLP+MLPBal", p_mlp_bal),
            ]:
                for sc, mask in [("all_target_phones", np.ones_like(te_y, dtype=bool)), ("consonants", te_cons == 1)]:
                    idx = np.where(mask)[0]
                    m = p0.e2e_diag_metrics(te_y[idx], [te_obs[i] for i in idx], c3_g[idx], [plbls[i] for i in idx])
                    lookup[(sc, mname, test_spk)] = m
                    g_idx = [i for i in idx if te_y[i] == 1 and c3_g[i] == 1]
                    pooled_labels.setdefault(("LOLO-24", sc, mname), ([], []))
                    pooled_labels[("LOLO-24", sc, mname)][0].extend([te_obs[i] for i in g_idx])
                    pooled_labels[("LOLO-24", sc, mname)][1].extend([plbls[i] for i in g_idx])
                    if l1 == "Vietnamese":
                        ag = np.asarray([archived_gates[k] for k in te_keys], dtype=np.int64)
                        ma = p0.e2e_diag_metrics(te_y[idx], [te_obs[i] for i in idx], ag[idx], [plbls[i] for i in idx])
                        lookup[(sc, mname + "_ArchViet", test_spk)] = ma
                        ga_idx = [i for i in idx if te_y[i] == 1 and ag[i] == 1]
                        pooled_labels.setdefault(("Viet-Arch", sc, mname), ([], []))
                        pooled_labels[("Viet-Arch", sc, mname)][0].extend([te_obs[i] for i in ga_idx])
                        pooled_labels[("Viet-Arch", sc, mname)][1].extend([plbls[i] for i in ga_idx])

        print(f"  Finished {l1} (LR_unw iters={clf_lr_unw.n_iter_[0]}, LR_bal iters={clf_lr_bal.n_iter_[0]}; {time.perf_counter()-t0:.1f}s)")

    # Aggregate & compare directly with Single-Stage Unweighted!
    out_rows = []
    for bench, spks, suffix in [("LOLO-24", all_speakers, ""), ("Viet-Arch", viet_spks, "_ArchViet")]:
        for sc in ("all_target_phones", "consonants"):
            for mname in ["TwoStage-C3MLP+MLPBal", "TwoStage-C3MLP+LogRegBal", "TwoStage-C3MLP+MLPUnw", "TwoStage-C3MLP+LogRegUnw"]:
                k = mname + suffix
                tp = sum(lookup[(sc, k, s)]["tp"] for s in spks)
                fp = sum(lookup[(sc, k, s)]["fp"] for s in spks)
                fn = sum(lookup[(sc, k, s)]["fn"] for s in spks)
                cd = sum(lookup[(sc, k, s)]["cd"] for s in spks)
                orc = sum(lookup[(sc, k, s)]["orc_cd"] for s in spks)
                n_err = tp + fn
                pred_e = tp + fp
                pd = cd / pred_e
                rd = cd / n_err
                f1d = 2 * pd * rd / (pd + rd)
                tr_l, pr_l = pooled_labels[(bench, sc, mname)]
                mf1 = macro_f1_labels(tr_l, pr_l)
                out_rows.append({
                    "benchmark": bench, "scope": sc, "model": mname,
                    "oracle_acc_pct": round(100 * orc / n_err, 2),
                    "c3_gate_acc_pct": round(100 * cd / tp, 2),
                    "c3_gate_macro_f1_pct": round(100 * mf1, 2),
                    "p_diag_pct": round(100 * pd, 2),
                    "r_diag_pct": round(100 * rd, 2),
                    "f1_diag_pct": round(100 * f1d, 2),
                })

    p0.write_csv(OUT_DIR / "p0_two_stage_unweighted_control.csv", out_rows)

    # Paired LOLO-24 Wilcoxon: TwoStage-C3MLP+LogRegUnw & TwoStage-C3MLP+MLPUnw vs SS-LogReg-Unw_val_s1f1!
    paired_ctrl = []
    for sc in ("all_target_phones", "consonants"):
        def get_metric(m, ss, key):
            if m.startswith("SS-"):
                tp = sum(int(ss_ex[(sc, m, s)]["tp"]) for s in ss)
                fp = sum(int(ss_ex[(sc, m, s)]["fp"]) for s in ss)
                fn = sum(int(ss_ex[(sc, m, s)]["fn"]) for s in ss)
                cd = sum(int(ss_ex[(sc, m, s)]["cd"]) for s in ss)
                c3n = sum(int(ss_ex[(sc, m, s)]["c3_gate_n"]) for s in ss)
                c3ok = sum(int(ss_ex[(sc, m, s)]["c3_gate_ok"]) for s in ss)
            else:
                tp = sum(lookup[(sc, m, s)]["tp"] for s in ss)
                fp = sum(lookup[(sc, m, s)]["fp"] for s in ss)
                fn = sum(lookup[(sc, m, s)]["fn"] for s in ss)
                cd = sum(lookup[(sc, m, s)]["cd"] for s in ss)
                c3n, c3ok = tp, cd
            if key == "c3_gate_acc":
                return 100.0 * c3ok / c3n
            pd = cd / (tp + fp)
            rd = cd / (tp + fn)
            return 100.0 * 2 * pd * rd / (pd + rd)

        for key in ("c3_gate_acc", "f1_diag"):
            for a, b in [
                ("TwoStage-C3MLP+LogRegUnw", "SS-LogReg-Unw_val_s1f1"),
                ("TwoStage-C3MLP+MLPUnw", "SS-MLP-Unw_val_s1f1"),
                ("TwoStage-C3MLP+MLPUnw", "SS-MLP-SqrtW_val_s1f1"),
                ("TwoStage-C3MLP+LogRegUnw", "TwoStage-C3MLP+LogRegBal"),
                ("TwoStage-C3MLP+MLPUnw", "TwoStage-C3MLP+MLPBal"),
            ]:
                ci = rev.cluster_bootstrap_ci(all_speakers, lambda ss: get_metric(a, ss, key) - get_metric(b, ss, key))
                d = [get_metric(a, [s], key) - get_metric(b, [s], key) for s in all_speakers]
                _, pv = wilcoxon(d)
                paired_ctrl.append({
                    "scope": sc, "metric": key, "contrast": f"{a} minus {b}",
                    "point_pp": round(ci["point"], 2), "ci95_lo": round(ci["ci_lo"], 2), "ci95_hi": round(ci["ci_hi"], 2),
                    "wins": f"{sum(x > 0 for x in d)}/24", "wilcoxon_p": round(float(pv), 6),
                })
    p0.write_csv(OUT_DIR / "p0_two_stage_unweighted_paired.csv", paired_ctrl)

    print("\n=== CONTROLLED 2x2 FACTORIAL (Two-Stage Unweighted vs Balanced) ===")
    for r in out_rows:
        if r["scope"] == "all_target_phones":
            print(f"  [{r['benchmark']:9s}] {r['model']:26s} Oracle={r['oracle_acc_pct']:5.2f}% C3Gate={r['c3_gate_acc_pct']:5.2f}% MacroF1={r['c3_gate_macro_f1_pct']:5.2f}% P_d={r['p_diag_pct']:5.2f}% R_d={r['r_diag_pct']:5.2f}% F1_d={r['f1_diag_pct']:5.2f}%")
    print("\n=== PAIRED LOLO-24 CONTROLS (all_target_phones) ===")
    for r in paired_ctrl:
        if r["scope"] == "all_target_phones":
            print(f"  [{r['metric']:11s}] {r['contrast']:50s} diff={r['point_pp']:+6.2f} [{r['ci95_lo']:+.2f},{r['ci95_hi']:+.2f}] wins={r['wins']} p={r['wilcoxon_p']:.5f}")


if __name__ == "__main__":
    main()
