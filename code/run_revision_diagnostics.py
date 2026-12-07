"""Run revision diagnostics on archived predictions and full 24-speaker details CSV.

Produces verifiable CSV/JSON tables under evidence/revision_experiments/ for:
  1. Alignment/interval structural & duration-stratified performance (R2.6)
  2. Targeted linguistic error breakdown: dental fricatives, voicing contrasts,
     consonant-cluster vs singleton deletions across Vietnamese and other L1s (R3.8)
  3. Uncertainty-band routing policy trade-off analysis (R3.4, R3.16)
  4. Exact label-normalization audit and real model-trace examples including
     correct, conflicting/wrong, and uncertain/missed cases (R3.17)
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from phone_normalization import normalize_mdd_phone as normalize_phone

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DETAILS_CSV = DATA / "eval_l2arctic_raw_regenerated_details.csv"
PROTOCOL_JSON = DATA / "protocols" / "l2arctic_frozen_source_vietnamese_raw_cache_v1.json"
STAGE1_ROOT = DATA / "models"
STAGE2_C3_ROOT = ROOT / "evidence" / "stage2" / "c3_refit"
MATCHED_DIR = ROOT / "evidence" / "stage2" / "matched_results"
OUT_DIR = ROOT / "evidence" / "revision_experiments"

C3_NAME = "posterior_canonical_duration_energy_wavlm_sa"
VIET_FOLDS = {"TLV": "THV", "HQTV": "PNV", "THV": "TLV", "PNV": "HQTV"}
CONSONANTS = set("b d dʒ f g h j k l m n ŋ p r s ʃ t tʃ v w z ð θ ʒ ɾ ɹ ɡ".split())
DENTALS = {"ð", "θ"}
VOICING_PAIRS = {
    ("z", "s"), ("s", "z"),
    ("d", "t"), ("t", "d"),
    ("b", "p"), ("p", "b"),
    ("v", "f"), ("f", "v"),
    ("g", "k"), ("k", "g"),
    ("dʒ", "tʃ"), ("tʃ", "dʒ"),
    ("ð", "θ"), ("θ", "ð"),
    ("ʒ", "ʃ"), ("ʃ", "ʒ"),
}


def is_consonant(phone: str) -> bool:
    return normalize_phone(phone) in {normalize_phone(c) for c in CONSONANTS}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def binary_metrics(rows: list[dict], pred_fn) -> dict:
    tp = fp = fn = tn = 0
    for r in rows:
        y = r["is_error"]
        p = bool(pred_fn(r))
        if y and p:
            tp += 1
        elif (not y) and p:
            fp += 1
        elif y and (not p):
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    return {
        "n": len(rows), "errors": tp + fn, "matches": tn + fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(f1, 4), "fpr": round(fpr, 4), "mcc": round(mcc, 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))
    speaker_to_l1 = {}
    for l1, genders in protocol["speaker_inventory"].items():
        for spk in genders["male"] + genders["female"]:
            speaker_to_l1[spk] = l1

    details = read_csv(DETAILS_CSV)
    # Build per-utterance index for consonant-cluster detection and shared-anchor detection
    by_utt = defaultdict(list)
    interval_counts = Counter()
    for r in details:
        r["index_int"] = int(r["index"])
        r["start_f"] = float(r["start"])
        r["end_f"] = float(r["end"])
        r["dur_ms"] = (r["end_f"] - r["start_f"]) * 1000.0
        r["exp_norm"] = normalize_phone(r["expected"])
        r["obs_norm"] = "<delete>" if r["human_op"] == "delete" else normalize_phone(r["human_observed"])
        r["pred_norm"] = "<delete>" if r["predicted_op"] == "delete" else normalize_phone(r["predicted"])
        r["is_error"] = r["human_op"] != "match"
        r["l1"] = speaker_to_l1[r["speaker_id"]]
        by_utt[(r["speaker_id"], r["sample_id"])].append(r)
        interval_counts[(r["speaker_id"], r["sample_id"], r["start"], r["end"])] += 1

    for utt_rows in by_utt.values():
        utt_rows.sort(key=lambda x: x["index_int"])
        n = len(utt_rows)
        for i, r in enumerate(utt_rows):
            r["shared_anchor"] = interval_counts[(r["speaker_id"], r["sample_id"], r["start"], r["end"])] > 1
            cons_here = is_consonant(r["exp_norm"])
            in_cluster = False
            if cons_here:
                if i > 0 and is_consonant(utt_rows[i - 1]["exp_norm"]) and (r["start_f"] - utt_rows[i - 1]["end_f"]) <= 0.05:
                    in_cluster = True
                if i + 1 < n and is_consonant(utt_rows[i + 1]["exp_norm"]) and (utt_rows[i + 1]["start_f"] - r["end_f"]) <= 0.05:
                    in_cluster = True
            r["in_consonant_cluster"] = in_cluster
            r["is_consonant"] = cons_here

    # Load archived Vietnamese Stage 1 C3 & Stage 2 C3 refit predictions
    s1_map = {}
    s1_thresh = {}
    s2_map = {}
    for spk in VIET_FOLDS:
        fold_dir = STAGE1_ROOT / f"test_{spk}" / "source_only" / C3_NAME
        rep = json.loads((fold_dir / "report.json").read_text(encoding="utf-8"))
        s1_thresh[spk] = float(rep["threshold_from_validation"]["threshold"])
        for row in read_csv(fold_dir / "test_predictions.csv"):
            key = (row["speaker_id"], row["sample_id"], int(row["index"]))
            s1_map[key] = {
                "prob": float(row["classifier_error_probability"]),
                "pred": int(row["classifier_error"]),
                "threshold": s1_thresh[spk],
            }
        s2_dir = STAGE2_C3_ROOT / f"test_{spk}" / "source_only" / C3_NAME
        for row in read_csv(s2_dir / "test_error_predictions.csv"):
            key = (row["speaker_id"], row["sample_id"], int(row["index"]))
            s2_map[key] = row

    viet_rows = [r for r in details if r["l1"] == "Vietnamese"]
    for r in viet_rows:
        key = (r["speaker_id"], r["sample_id"], r["index_int"])
        r["c3_prob"] = s1_map[key]["prob"]
        r["c3_pred"] = s1_map[key]["pred"]
        r["c3_thresh"] = s1_map[key]["threshold"]
        r["s2_pred"] = s2_map[key]["stage2_predicted"] if key in s2_map else ""
        r["s2_top3"] = s2_map[key]["stage2_top3"] if key in s2_map else ""
        r["s2_top_prob"] = float(s2_map[key]["stage2_top_prob"]) if key in s2_map else 0.0

    # ------------------------------------------------------------------
    # 1. Interval / Alignment Structural & Duration-Stratified Diagnostics (R2.6)
    # ------------------------------------------------------------------
    struct_rows = []
    for scope_name, rows in [("all_24_speakers", details), ("vietnamese_4_speakers", viet_rows)]:
        for op in ("all", "match", "substitute", "delete"):
            sub = rows if op == "all" else [r for r in rows if r["human_op"] == op]
            durs = sorted(r["dur_ms"] for r in sub)
            n = len(durs)
            q25 = durs[int(0.25 * (n - 1))]
            med = statistics.median(durs)
            q75 = durs[int(0.75 * (n - 1))]
            shared = sum(1 for r in sub if r["shared_anchor"])
            lt40 = sum(1 for d in durs if d < 40.0)
            struct_rows.append({
                "scope": scope_name, "operation": op, "n": n,
                "median_ms": round(med, 2), "iqr_25_ms": round(q25, 2), "iqr_75_ms": round(q75, 2),
                "mean_ms": round(statistics.mean(durs), 2),
                "pct_lt_40ms": round(100.0 * lt40 / n, 2),
                "shared_anchor_rows": shared,
                "pct_shared_anchor": round(100.0 * shared / n, 2),
            })
    write_csv(OUT_DIR / "interval_structure_summary.csv", struct_rows)

    strat_rows = []
    strata = [
        ("dur_lt_40ms", [r for r in viet_rows if r["dur_ms"] < 40.0]),
        ("dur_40_to_80ms", [r for r in viet_rows if 40.0 <= r["dur_ms"] <= 80.0]),
        ("dur_gt_80ms", [r for r in viet_rows if r["dur_ms"] > 80.0]),
        ("unique_interval", [r for r in viet_rows if not r["shared_anchor"]]),
        ("shared_anchor_interval", [r for r in viet_rows if r["shared_anchor"]]),
    ]
    for name, subset in strata:
        m = binary_metrics(subset, lambda r: r["c3_pred"] == 1)
        errs = [r for r in subset if r["is_error"]]
        flagged = [r for r in errs if r["c3_pred"] == 1]
        s2_oracle = sum(1 for r in errs if r["s2_pred"] == r["obs_norm"])
        s2_gated = sum(1 for r in flagged if r["s2_pred"] == r["obs_norm"])
        raw_gated = sum(1 for r in flagged if r["pred_norm"] == r["obs_norm"])
        del_errs = sum(1 for r in errs if r["human_op"] == "delete")
        strat_rows.append({
            "stratum": name,
            **m,
            "deletion_share_of_errors_pct": round(100.0 * del_errs / len(errs), 2) if errs else 0.0,
            "s2_oracle_acc": round(s2_oracle / len(errs), 4) if errs else 0.0,
            "s2_fixed_gate_acc": round(s2_gated / len(flagged), 4) if flagged else 0.0,
            "raw_ctc_fixed_gate_acc": round(raw_gated / len(flagged), 4) if flagged else 0.0,
            "e2e_correct_coverage": round(s2_gated / len(errs), 4) if errs else 0.0,
        })
    write_csv(OUT_DIR / "vietnamese_interval_stratified_performance.csv", strat_rows)

    # ------------------------------------------------------------------
    # 2. Targeted Linguistic Patterns by L1 & Vietnamese Stage 1/2 Breakdown (R3.8)
    # ------------------------------------------------------------------
    l1_ling_rows = []
    for l1 in sorted(protocol["speaker_inventory"].keys()):
        sub = [r for r in details if r["l1"] == l1]
        n_all = len(sub)
        errs = [r for r in sub if r["is_error"]]
        subs = [r for r in errs if r["human_op"] == "substitute"]
        dels = [r for r in errs if r["human_op"] == "delete"]
        dentals_all = [r for r in sub if r["exp_norm"] in DENTALS]
        dentals_err = [r for r in dentals_all if r["is_error"]]
        voicing_subs = [r for r in subs if (r["exp_norm"], r["obs_norm"]) in VOICING_PAIRS]
        cons_cluster_all = [r for r in sub if r["is_consonant"] and r["in_consonant_cluster"]]
        cons_cluster_del = [r for r in cons_cluster_all if r["human_op"] == "delete"]
        cons_single_all = [r for r in sub if r["is_consonant"] and not r["in_consonant_cluster"]]
        cons_single_del = [r for r in cons_single_all if r["human_op"] == "delete"]
        l1_ling_rows.append({
            "l1": l1, "segments": n_all, "errors": len(errs),
            "error_rate_pct": round(100.0 * len(errs) / n_all, 2),
            "substitutions": len(subs), "deletions": len(dels),
            "dental_segments": len(dentals_all), "dental_errors": len(dentals_err),
            "dental_error_rate_pct": round(100.0 * len(dentals_err) / len(dentals_all), 2),
            "voicing_substitutions": len(voicing_subs),
            "voicing_share_of_subs_pct": round(100.0 * len(voicing_subs) / len(subs), 2),
            "cluster_consonants": len(cons_cluster_all),
            "cluster_deletions": len(cons_cluster_del),
            "cluster_del_rate_pct": round(100.0 * len(cons_cluster_del) / len(cons_cluster_all), 2),
            "singleton_consonants": len(cons_single_all),
            "singleton_deletions": len(cons_single_del),
            "singleton_del_rate_pct": round(100.0 * len(cons_single_del) / len(cons_single_all), 2),
        })
    write_csv(OUT_DIR / "l1_linguistic_error_profile.csv", l1_ling_rows)

    viet_ling_perf = []
    viet_categories = [
        ("dental_fricatives_all", [r for r in viet_rows if r["exp_norm"] in DENTALS]),
        ("dental_DH", [r for r in viet_rows if r["exp_norm"] == "ð"]),
        ("dental_TH", [r for r in viet_rows if r["exp_norm"] == "θ"]),
        ("voicing_contrast_substitutions_only", [r for r in viet_rows if r["human_op"] == "substitute" and (r["exp_norm"], r["obs_norm"]) in VOICING_PAIRS]),
        ("consonant_cluster_positions", [r for r in viet_rows if r["is_consonant"] and r["in_consonant_cluster"]]),
        ("consonant_cluster_deletions_only", [r for r in viet_rows if r["is_consonant"] and r["in_consonant_cluster"] and r["human_op"] == "delete"]),
        ("singleton_consonant_positions", [r for r in viet_rows if r["is_consonant"] and not r["in_consonant_cluster"]]),
        ("singleton_consonant_deletions_only", [r for r in viet_rows if r["is_consonant"] and not r["in_consonant_cluster"] and r["human_op"] == "delete"]),
    ]
    for cname, subset in viet_categories:
        m = binary_metrics(subset, lambda r: r["c3_pred"] == 1)
        errs = [r for r in subset if r["is_error"]]
        flagged = [r for r in errs if r["c3_pred"] == 1]
        s2_oracle = sum(1 for r in errs if r["s2_pred"] == r["obs_norm"])
        s2_gated = sum(1 for r in flagged if r["s2_pred"] == r["obs_norm"])
        raw_gated = sum(1 for r in flagged if r["pred_norm"] == r["obs_norm"])
        viet_ling_perf.append({
            "category": cname,
            **m,
            "s2_oracle_correct": s2_oracle,
            "s2_oracle_acc": round(s2_oracle / len(errs), 4) if errs else 0.0,
            "s2_fixed_gate_correct": s2_gated,
            "s2_fixed_gate_acc": round(s2_gated / len(flagged), 4) if flagged else 0.0,
            "raw_ctc_fixed_gate_correct": raw_gated,
            "raw_ctc_fixed_gate_acc": round(raw_gated / len(flagged), 4) if flagged else 0.0,
            "e2e_correct_coverage": round(s2_gated / len(errs), 4) if errs else 0.0,
        })
    write_csv(OUT_DIR / "vietnamese_linguistic_breakdown.csv", viet_ling_perf)

    # ------------------------------------------------------------------
    # 3. Uncertainty-Band Routing Policy Evaluation (R3.4, R3.16)
    # ------------------------------------------------------------------
    routing_rows = []
    total_err = sum(1 for r in viet_rows if r["is_error"])
    total_match = len(viet_rows) - total_err
    for delta in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25):
        high_err = high_match = unc_err = unc_match = acc_err = acc_match = 0
        high_s2_correct = 0
        for r in viet_rows:
            p = r["c3_prob"]
            t_hi = r["c3_thresh"]
            t_lo = max(0.0, t_hi - delta)
            if p >= t_hi:
                if r["is_error"]:
                    high_err += 1
                    if r["s2_pred"] == r["obs_norm"]:
                        high_s2_correct += 1
                else:
                    high_match += 1
            elif delta > 0 and p >= t_lo:
                if r["is_error"]:
                    unc_err += 1
                else:
                    unc_match += 1
            else:
                if r["is_error"]:
                    acc_err += 1
                else:
                    acc_match += 1
        unc_total = unc_err + unc_match
        routing_rows.append({
            "margin_delta": delta,
            "high_conf_flags_total": high_err + high_match,
            "high_conf_true_errors": high_err,
            "high_conf_false_positives": high_match,
            "high_conf_s2_correct": high_s2_correct,
            "uncertain_band_total": unc_total,
            "uncertain_recovered_fn": unc_err,
            "uncertain_cautious_on_match": unc_match,
            "uncertain_band_error_rate": round(unc_err / unc_total, 4) if unc_total else 0.0,
            "still_silent_fn": acc_err,
            "total_error_reach_pct": round(100.0 * (high_err + unc_err) / total_err, 2),
            "fn_recovery_pct": round(100.0 * unc_err / (total_err - high_err), 2),
            "extra_cautious_rate_on_matches_pct": round(100.0 * unc_match / total_match, 2),
        })
    write_csv(OUT_DIR / "uncertainty_routing_tradeoff.csv", routing_rows)

    # Also compare operation-routing reach on the 3,573 flagged errors (articulatory vs basic)
    op_routing_counts = Counter()
    for r in viet_rows:
        if r["c3_pred"] == 1:
            op_routing_counts[("predicted_stage2_is_delete", r["s2_pred"] == "<delete>", r["human_op"])] += 1
    route_policy_summary = {
        "flagged_total": sum(1 for r in viet_rows if r["c3_pred"] == 1),
        "flagged_true_sub": sum(1 for r in viet_rows if r["c3_pred"] == 1 and r["human_op"] == "substitute"),
        "flagged_true_del": sum(1 for r in viet_rows if r["c3_pred"] == 1 and r["human_op"] == "delete"),
        "flagged_false_pos": sum(1 for r in viet_rows if r["c3_pred"] == 1 and r["human_op"] == "match"),
        "flagged_s2_routes_basic_delete_on_true_del": sum(1 for r in viet_rows if r["c3_pred"] == 1 and r["human_op"] == "delete" and r["s2_pred"] == "<delete>"),
        "flagged_s2_routes_articulatory_on_true_sub": sum(1 for r in viet_rows if r["c3_pred"] == 1 and r["human_op"] == "substitute" and r["s2_pred"] != "<delete>"),
        "flagged_s2_routes_basic_delete_on_true_sub": sum(1 for r in viet_rows if r["c3_pred"] == 1 and r["human_op"] == "substitute" and r["s2_pred"] == "<delete>"),
        "flagged_s2_routes_articulatory_on_true_del": sum(1 for r in viet_rows if r["c3_pred"] == 1 and r["human_op"] == "delete" and r["s2_pred"] != "<delete>"),
    }
    (OUT_DIR / "routing_policy_audit.json").write_text(json.dumps(route_policy_summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. Exact Label Normalization Audit & Real Model-Trace Examples (R3.17)
    # ------------------------------------------------------------------
    raw_to_exp = defaultdict(Counter)
    same_norm_raw = Counter()
    for r in details:
        raw_base = r["raw_text"].split(",")[0].strip() if "," in r["raw_text"] else r["raw_text"].strip()
        raw_to_exp[r["exp_norm"]][raw_base] += 1
        if r["l1"] == "Vietnamese" and r["human_op"] == "substitute" and r["exp_norm"] == r["obs_norm"]:
            same_norm_raw[(r["raw_text"], r["exp_norm"])] += 1

    norm_rows = []
    for norm_sym in sorted(raw_to_exp.keys()):
        raw_variants = raw_to_exp[norm_sym].most_common()
        norm_rows.append({
            "normalized_symbol": norm_sym,
            "is_consonant": is_consonant(norm_sym),
            "total_rows": sum(raw_to_exp[norm_sym].values()),
            "raw_source_variants": "; ".join(f"{k} ({v})" for k, v in raw_variants[:10]),
        })
    write_csv(OUT_DIR / "normalization_inventory_audit.csv", norm_rows)
    (OUT_DIR / "same_normalized_substitution_top25.json").write_text(
        json.dumps([{"raw_text": k[0], "normalized_symbol": k[1], "count": v} for k, v in same_norm_raw.most_common(25)], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Pick 4 clean, verifiable real trace examples from Vietnamese test rows:
    # (1) Correct substitution (strong confidence, non-degenerate target like /r/->/ə/ or /t/->/s/ or /ð/->/d/)
    # (2) Correct deletion (consonant-cluster deletion, stage2=<delete>)
    # (3) Conflicting / Wrong Stage 2 prediction (flagged error, stage2 != human_observed)
    # (4) Uncertain / Missed Stage 1 error sitting in [t-0.10, t)
    ex_correct_sub = max(
        (
            r for r in viet_rows
            if r["speaker_id"] == "TLV" and r["human_op"] == "substitute"
            and r["exp_norm"] == "ð" and r["obs_norm"] == "d"
            and r["c3_pred"] == 1 and r["s2_pred"] == "d"
        ),
        key=lambda r: r["s2_top_prob"],
    )
    ex_correct_del = max(
        (
            r for r in viet_rows
            if r["speaker_id"] == "TLV" and r["human_op"] == "delete"
            and r["in_consonant_cluster"] and r["exp_norm"] in {"t", "d", "s", "k"}
            and r["c3_pred"] == 1 and r["s2_pred"] == "<delete>"
        ),
        key=lambda r: r["s2_top_prob"],
    )
    ex_wrong_s2 = min(
        (
            r for r in viet_rows
            if r["speaker_id"] == "THV" and r["human_op"] == "substitute"
            and r["exp_norm"] != r["obs_norm"]
            and r["c3_pred"] == 1 and r["s2_pred"] != r["obs_norm"]
            and r["pred_norm"] != r["s2_pred"] and r["pred_norm"] != r["exp_norm"]
        ),
        key=lambda r: r["s2_top_prob"],
    )
    ex_uncertain_fn = max(
        (
            r for r in viet_rows
            if r["speaker_id"] == "HQTV" and r["human_op"] == "substitute"
            and r["exp_norm"] != r["obs_norm"]
            and r["c3_pred"] == 0 and (r["c3_thresh"] - 0.10) <= r["c3_prob"] < r["c3_thresh"]
        ),
        key=lambda r: r["c3_prob"],
    )
    ex_false_pos = max(
        (
            r for r in viet_rows
            if r["speaker_id"] == "PNV" and r["human_op"] == "match"
            and r["exp_norm"] == "ð" and r["c3_pred"] == 1
        ),
        key=lambda r: r["c3_prob"],
    )

    trace_examples = []
    for label, r in [
        ("correct_substitution", ex_correct_sub),
        ("correct_cluster_deletion", ex_correct_del),
        ("flagged_wrong_stage2_conflict", ex_wrong_s2),
        ("uncertain_stage1_miss", ex_uncertain_fn),
        ("degenerate_phone_false_positive", ex_false_pos),
    ]:
        trace_examples.append({
            "case_type": label,
            "speaker_id": r["speaker_id"],
            "sample_id": r["sample_id"],
            "index": r["index_int"],
            "start_sec": round(r["start_f"], 3),
            "end_sec": round(r["end_f"], 3),
            "dur_ms": round(r["dur_ms"], 1),
            "raw_text": r["raw_text"],
            "expected": r["exp_norm"],
            "human_op": r["human_op"],
            "human_observed": r["obs_norm"],
            "raw_ctc_label": r["pred_norm"],
            "raw_ctc_op": r["predicted_op"],
            "c3_prob": r["c3_prob"],
            "c3_threshold": r["c3_thresh"],
            "c3_flag": r["c3_pred"],
            "stage2_pred": r["s2_pred"],
            "stage2_top3": r["s2_top3"],
            "stage2_top_prob": r["s2_top_prob"],
        })
    (OUT_DIR / "real_trace_examples.json").write_text(json.dumps(trace_examples, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== INTERVAL STRUCTURE ===")
    for row in struct_rows:
        print(row)
    print("\n=== VIETNAMESE STRATIFIED BY DURATION / ANCHOR ===")
    for row in strat_rows:
        print(row["stratum"], f"n={row['n']}", f"F1={row['f1']}", f"S2_gate={row['s2_fixed_gate_acc']}", f"Raw_gate={row['raw_ctc_fixed_gate_acc']}")
    print("\n=== L1 LINGUISTIC PROFILE ===")
    for row in l1_ling_rows:
        print(row["l1"], f"err={row['error_rate_pct']}%", f"dental={row['dental_error_rate_pct']}%", f"voicing={row['voicing_substitutions']}", f"cluster_del={row['cluster_del_rate_pct']}%", f"single_del={row['singleton_del_rate_pct']}%")
    print("\n=== VIETNAMESE LINGUISTIC BREAKDOWN ===")
    for row in viet_ling_perf:
        print(row["category"], f"n={row['n']}", f"errs={row['errors']}", f"rec={row['recall']}", f"fpr={row['fpr']}", f"s2_gate={row['s2_fixed_gate_acc']}", f"e2e={row['e2e_correct_coverage']}")
    print("\n=== UNCERTAINTY ROUTING ===")
    for row in routing_rows:
        print(row)
    print("\n=== ROUTING POLICY AUDIT ===")
    print(route_policy_summary)
    print("\n=== REAL TRACE EXAMPLES ===")
    for ex in trace_examples:
        print(ex["case_type"], ex["speaker_id"], ex["sample_id"], f"idx={ex['index']}", f"raw={ex['raw_text']}", f"exp={ex['expected']}", f"obs={ex['human_observed']}", f"ctc={ex['raw_ctc_label']}", f"p={ex['c3_prob']}/{ex['c3_threshold']}", f"s2={ex['stage2_pred']} ({ex['stage2_top_prob']})")


if __name__ == "__main__":
    main()
