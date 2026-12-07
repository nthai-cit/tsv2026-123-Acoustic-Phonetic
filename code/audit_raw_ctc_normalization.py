"""Compare archived and normalized Raw CTC decisions on identical targets."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from audit_matched_diagnosis import FOLDS, load_rows, normalize_phone, token_key

COLUMNS = ("speaker_id", "sample_id", "index", "expected", "human_observed",
           "human_op", "predicted", "predicted_op")
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", type=Path, default=ROOT / "data/eval_l2arctic_raw_regenerated_details.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    counts = Counter()
    seen = set()
    vietnamese = {fold.removeprefix("test_") for fold in FOLDS}
    for row in load_rows(args.details):
        key = token_key(row)
        if key in seen:
            raise ValueError(f"Duplicate target ID: {key}")
        seen.add(key)
        error = row["human_op"] != "match"
        historical = row["predicted_op"] != "match"
        normalized = (
            row["predicted_op"] == "delete"
            or normalize_phone(row["expected"]) != normalize_phone(row["predicted"])
        )
        scopes = ("LOLO-24", "Viet-4") if key[0] in vietnamese else ("LOLO-24",)
        for scope in scopes:
            counts[scope, error, historical, normalized] += 1

    output = []
    for scope in ("LOLO-24", "Viet-4"):
        for policy, index in (("archived_operation", 2), ("normalized_label_comparison", 3)):
            confusion = Counter()
            for key, count in counts.items():
                if key[0] == scope:
                    confusion[key[1], key[index]] += count
            tp, fp = confusion[True, True], confusion[False, True]
            fn, tn = confusion[True, False], confusion[False, False]
            output.append({
                "population": scope, "decision": policy, "n": tp + fp + fn + tn,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "error_f1_pct": round(200 * tp / (2 * tp + fp + fn), 4),
                "false_accept_pct": round(100 * fn / (tp + fn), 4),
                "false_reject_pct": round(100 * fp / (fp + tn), 4),
                "changed_reference_error_flags_removed": counts[scope, True, True, False],
                "changed_reference_match_flags_removed": counts[scope, False, True, False],
                "changed_reference_error_flags_added": counts[scope, True, False, True],
                "changed_reference_match_flags_added": counts[scope, False, False, True],
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
