"""Report fixed-cohort diagnosis by annotation operation and normalized-label sensitivity."""
import argparse
import csv
from pathlib import Path
from audit_matched_diagnosis import write_rows


def summarize(records):
    equal = lambda r: r["human_observed"] == r["expected"]
    subsets = {
        "all": records,
        "substitution_only": [r for r in records if r["human_op"] == "substitute"],
        "deletion_only": [r for r in records if r["human_op"] == "delete"],
        "substitution_same_normalized_label": [r for r in records if r["human_op"] == "substitute" and equal(r)],
        "substitution_different_normalized_label": [r for r in records if r["human_op"] == "substitute" and not equal(r)],
        "exclude_equal_normalized_label_substitutions": [
            r for r in records if r["human_op"] != "substitute" or not equal(r)
        ],
    }
    for split, items in subsets.items():
        raw_detected = [r for r in items if r["raw_ctc_gate"] == "True"]
        c3_detected = [r for r in items if r["c3_stage1_gate"] == "True"]
        raw_correct = sum(r["raw_ctc_label"] == r["human_observed"] for r in items)
        c3_correct = sum(r["stage2_label"] == r["human_observed"] for r in items)
        raw_operational = sum(r["raw_ctc_label"] == r["human_observed"] for r in raw_detected)
        c3_gate_raw_correct = sum(r["raw_ctc_label"] == r["human_observed"] for r in c3_detected)
        c3_operational = sum(r["stage2_label"] == r["human_observed"] for r in c3_detected)
        yield {
            "subset": split,
            "reference_errors": len(items),
            "raw_gate_detections": len(raw_detected),
            "c3_gate_detections": len(c3_detected),
            "raw_ctc_oracle_correct": raw_correct,
            "stage2_oracle_correct": c3_correct,
            "raw_ctc_own_gate_correct": raw_operational,
            "raw_ctc_shared_c3_gate_correct": c3_gate_raw_correct,
            "stage2_shared_c3_gate_correct": c3_operational,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-dir", type=Path, required=True)
    args = parser.parse_args()
    with (args.matched_dir / "paired_error_records.local.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    output = list(summarize(rows))
    write_rows(args.matched_dir / "operation_and_mapping_sensitivity.csv", output)
    for row in output:
        print(row)


if __name__ == "__main__":
    main()
