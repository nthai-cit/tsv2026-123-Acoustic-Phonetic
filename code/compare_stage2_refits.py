"""Compare Stage 2 refits after holding the archived C3 detection gate fixed."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from audit_matched_diagnosis import CONSONANTS, FOLDS, index_rows, load_rows, token_key, write_rows

CONFIGURATIONS = {
    "c0": "posterior_canonical",
    "c1": "posterior_canonical_duration_energy",
    "c2": "posterior_canonical_duration_energy_wavlm",
    "c3": "posterior_canonical_duration_energy_wavlm_sa",
}


def load_predictions(stage2_audit, config, fold):
    return index_rows(load_rows(
        stage2_audit / f"{config}_refit" / fold / "source_only"
        / CONFIGURATIONS[config] / "test_error_predictions.csv"
    ))


def cohort_summary(scope, mode, config, rows):
    correct = sum(r[config] == r["human_observed"] for r in rows)
    true_alerts = [r for r in rows if r["c3_stage1_gate"] == "True"]
    gated_correct = sum(r[config] == r["human_observed"] for r in true_alerts)
    return {
        "scope": scope, "mode": mode, "stage2_configuration": config,
        "gold_errors": len(rows), "oracle_correct": correct, "oracle_accuracy": correct / len(rows),
        "shared_gate_flagged_true_errors": len(true_alerts), "shared_gate_correct": gated_correct,
        "shared_gate_accuracy": gated_correct / len(true_alerts),
        "shared_gate_conditional_der": 1.0 - gated_correct / len(true_alerts),
        "end_to_end_exact_label_recall": gated_correct / len(rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage2-audit", type=Path, required=True)
    p.add_argument("--matched-dir", type=Path)
    args = p.parse_args()
    matched = args.matched_dir or args.stage2_audit / "matched_results"
    all_rows = load_rows(matched / "paired_error_records.local.csv")
    folds = defaultdict(list)
    for row in all_rows:
        folds[row["fold"]].append(row)

    for config in CONFIGURATIONS:
        for fold in FOLDS:
            records = folds[fold]
            predictions = load_predictions(args.stage2_audit, config, fold)
            if set(map(token_key, records)) != predictions.keys():
                raise ValueError(f"Different key cohort for {config}/{fold}")
            for row in records:
                pred = predictions[token_key(row)]
                if any(row[k] != pred[k] for k in ("expected", "human_observed", "human_op")):
                    raise ValueError(f"Different target or reference label at {token_key(row)!r}")
                row[config] = pred["stage2_predicted"]

    results = [
        cohort_summary(scope, mode, config, cohort)
        for scope, rows in [("pooled", all_rows), *folds.items()]
        for mode, cohort in (
            ("strict_all", rows), ("consonant_only", [r for r in rows if r["expected"] in CONSONANTS])
        )
        for config in CONFIGURATIONS
    ]
    write_rows(matched / "stage2_ablation_shared_c3_gate.csv", results)
    for result in results[:8]:
        print(result)


if __name__ == "__main__":
    main()
