"""Check LOLO-24 Tables 10 and 20 from archived speaker and route counts."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group_by_fold(rows):
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["scope"], row["model"]]
        speaker = row["test_speaker"]
        if speaker in group:
            raise ValueError(f"Duplicate speaker: {row['scope']}, {row['model']}, {speaker}")
        group[speaker] = row
    universe = set().union(*groups.values())
    if len(universe) != 24 or any(group.keys() != universe for group in groups.values()):
        raise ValueError("Each method and scope must cover the same 24 speakers")
    return {key: [group[s] for s in sorted(universe)] for key, group in groups.items()}


def f1(tp, fp, fn):
    return 200 * tp / (2 * tp + fp + fn)


def pct(n, d):
    return round(100 * n / d, 2)


def profiling_benchmark_metrics(tables):
    """Compute the historical LOLO-24 columns reported alongside encoder timings."""
    detectors = {
        row["model"]: row for row in read(tables / "lolo24_stage1_recomputed.csv")
        if row["scope"] == "all_target_phones"
    }
    diagnoses = {
        row["model"]: row for row in read(tables / "lolo24_stage2_recomputed.csv")
        if row["scope"] == "all_target_phones"
    }
    detected_errors = int(detectors["C3"]["tp"])
    result = {}
    for model in ("C0", "C1+SA", "C3"):
        detection = detectors[model]
        diagnosis = diagnoses[model]
        if int(diagnosis["gate_errors"]) != detected_errors:
            raise ValueError(f"Unexpected historical fixed C3 gate size for {model}")
        tp, fp, fn = (int(detection[key]) for key in ("tp", "fp", "fn"))
        result[model] = (round(f1(tp, fp, fn), 2), pct(int(diagnosis["correct"]), detected_errors))
    return result


def cluster_ci(numerators, denominators):
    rng = np.random.default_rng(42)
    samples = rng.integers(0, 24, size=(10000, 24))
    values = 100 * np.asarray(numerators)[samples].sum(axis=1) / np.asarray(denominators)[samples].sum(axis=1)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def stage1(rows):
    output = []
    for (scope, model), group in group_by_fold(rows).items():
        counts = [tuple(int(r[key]) for key in ("tp", "fp", "fn", "tn")) for r in group]
        tp, fp, fn, tn = map(sum, zip(*counts))
        if scope == "all_target_phones" and (tp + fp + fn + tn, tp + fn) != (122311, 18427):
            raise ValueError(f"Unexpected all-target counts for {model}")
        by_speaker = [f1(t, f, miss) for t, f, miss, _ in counts]
        lo, hi = cluster_ci([2 * t for t, _, _, _ in counts], [2 * t + f + m for t, f, m, _ in counts])
        output.append({
            "scope": scope, "model": model, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "pooled_f1_pct": round(f1(tp, fp, fn), 2), "ci95_lo_pct": lo, "ci95_hi_pct": hi,
            "speaker_mean_f1_pct": round(statistics.mean(by_speaker), 2),
            "speaker_sd_f1_pct": round(statistics.stdev(by_speaker), 2),
            "mcc": round((tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)), 4),
        })
    return output


def stage2(rows, detector_rows):
    gates = {(r["scope"], r["model"]): r for r in detector_rows}
    output = []
    for (scope, model), group in group_by_fold(rows).items():
        gold = sum(int(r["gold_errors"]) for r in group)
        correct = [int(r["c3_gate_correct"]) for r in group]
        eligible = [int(r["c3_gate_flagged"]) for r in group]
        passed = gates[scope, "C3"]
        if (gold, sum(eligible)) != (passed["tp"] + passed["fn"], passed["tp"]):
            raise ValueError(f"Stage 1 and fixed Stage 2 gate counts differ: {scope}, {model}")
        flagged = passed["tp"] + passed["fp"]
        lo, hi = cluster_ci(correct, eligible)
        def result(name, right, cohort, flags, lo, hi):
            return {
                "scope": scope, "model": name, "reference_errors": gold, "all_alerts": flags,
                "gate_errors": cohort, "correct": right, "gate_accuracy_pct": pct(right, cohort),
                "gate_ci95_lo_pct": lo, "gate_ci95_hi_pct": hi,
                "e2e_recall_pct": pct(right, gold), "e2e_f1_pct": pct(2 * right, flags + gold),
            }
        output.append(result(model, sum(correct), sum(eligible), flagged, lo, hi))
        if model == "Raw CTC":
            raw = gates[scope, "Raw CTC"]
            own = sum(int(r["own_gate_correct"]) for r in group)
            output.append(result("Raw CTC (own gate)", own, raw["tp"], raw["tp"] + raw["fp"], "", ""))
    return output


def routing(rows):
    output = []
    for row in rows:
        match_none, match_cautious, match_fp, missed, cautious, correct, wrong, valid, emitted = (
            int(row[key]) for key in (
                "match_none", "match_cautious", "match_specific_fp", "err_none_missed",
                "err_cautious", "err_specific_correct", "err_specific_wrong", "valid_specific_correct",
                "total_specific_emitted",
            )
        )
        errors, matches = missed + cautious + correct + wrong, match_none + match_cautious + match_fp
        if (errors, matches, match_fp + correct + wrong) != (18427, 103884, emitted):
            raise ValueError(f"Invalid contingency counts: {row['policy']}")
        metrics = {
            "selective_spec_prec_pct": pct(correct, emitted),
            "selective_spec_cov_pct": pct(correct, errors),
            "selective_spec_f1_pct": pct(2 * correct, emitted + errors),
            "valid_spec_prec_pct": pct(valid, emitted),
            "valid_spec_cov_pct": pct(valid, errors),
            "valid_spec_f1_pct": pct(2 * valid, emitted + errors),
            "total_err_review_reach_pct": pct(errors - missed, errors),
            "match_spec_fp_rate_pct": pct(match_fp, matches),
            "match_cautious_rate_pct": pct(match_cautious, matches),
        }
        if any(float(row[key]) != value for key, value in metrics.items()):
            raise ValueError(f"Archived routing percentages do not match counts: {row['policy']}")
        output.append({
            "model": row["stage2_model"], "policy": row["policy"], "specific_emitted": emitted,
            "normalized_correct": correct, "valid_specific_correct": valid, **metrics,
            "match_any_intervention_pct": pct(match_cautious + match_fp, matches),
        })
    if len({(row["model"], row["policy"]) for row in output}) != len(output) or len(output) != 12:
        raise ValueError("Expected six operating points for each Stage 2 model")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    read_table = lambda name: read(args.tables / name)
    detectors = stage1(read_table("lolo24_all_configs_stage1_by_speaker.csv"))
    diagnoses = stage2(read_table("lolo24_all_configs_stage2_mlp_by_speaker.csv")
                       + read_table("lolo24_stage2_logreg_by_speaker.csv"), detectors)
    routed = routing(read_table("routing_policy_audit_lolo24.csv"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (("lolo24_stage1_recomputed", detectors), ("lolo24_stage2_recomputed", diagnoses),
                        ("lolo24_routing_recomputed", routed)):
        write(args.output_dir / f"{name}.csv", table)
        print(f"{name}: {len(table)} rows")


if __name__ == "__main__":
    main()
