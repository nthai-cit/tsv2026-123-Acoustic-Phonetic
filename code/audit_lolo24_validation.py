"""Recompute the threshold objectives from the verified targeted validation replay."""
import argparse
import csv
import gzip
import json
import struct
from pathlib import Path

from audit_lolo24_primary_refit import DETAILS, digest, membership, records, require


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def candidates(rows, fold, replay, manifest, archived_cutoff):
    test = fold["test_speaker"]
    validation = fold["validation_speaker"]
    error_count = sum(error for _, error, _, _, _ in rows)
    gate = float32(replay["stage1_threshold"])
    metadata = {
        "test_speaker": test, "validation_speaker": validation, "validation_error_count": error_count,
        "original_fresh_test_verified": replay["fresh_test_verified"],
    }
    stages = (
        ("Stage1", manifest["stage1"]["validation_f1_grid"], manifest["stage1"]["rounding_decimals"],
         replay["stage1_threshold"], fold["stage1_threshold"], None),
        ("P4b", manifest["p4b"]["validation_selective_f1_grid"], manifest["p4b"]["rounding_decimals"],
         replay["p4b_threshold"], fold["p4b_threshold"], archived_cutoff),
    )
    for stage, grid, decimals, expected, fresh, historical in stages:
        results = []
        for threshold in grid:
            if stage == "Stage1":
                cutoff = float32(threshold)
                emitted = [error for score, error, _, _, _ in rows if score >= cutoff]
            else:
                emitted = [error and exact for score, error, valid, exact, confidence in rows
                           if score >= gate and valid and confidence >= threshold]
            tp = sum(emitted)
            fp = len(emitted) - tp
            fn = error_count - tp
            if stage == "Stage1":
                objective = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            else:
                precision = tp / len(emitted) if emitted else 0.0
                recall = tp / error_count if error_count else 0.0
                objective = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            results.append({
                **metadata, "objective": stage, "candidate": threshold, "tp": tp, "fp": fp, "fn": fn,
                "f1": objective, "rounded_f1": round(objective, decimals),
                "original_fresh_selected": threshold == fresh,
                "in_archived_p4b_cutoff_table": threshold == historical if historical is not None else None,
            })
        ranked = sorted(results, key=lambda row: (-row["rounded_f1"], row["candidate"]))
        require(ranked[0]["candidate"] == expected, f"{test} {stage} validation replay selects a different threshold")
        gap = ranked[0]["f1"] - ranked[1]["f1"]
        rounded_gap = round(ranked[0]["rounded_f1"] - ranked[1]["rounded_f1"], decimals)
        for row in results:
            row["selected"] = row is ranked[0]
            row["runner_up"] = row is ranked[1]
            row["winner_minus_runner_up_f1"] = gap
            row["winner_minus_runner_up_rounded_f1"] = rounded_gap
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--validation-replay", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--details", type=Path, default=DETAILS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.predictions / "fold_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    replay = json.loads((args.validation_replay / "validation_replay_manifest.json").read_text(encoding="utf-8"))
    require(digest(path) == replay["original_manifest_sha256"], "Original fold manifest hash mismatch")
    require(digest(Path(__file__).with_name("replay_lolo24_validation.py")) == replay["replay_producer_sha256"],
            "Validation replay producer hash mismatch")
    original = {row["test_speaker"]: row for row in manifest["folds"]}
    corpus = records(args.details)
    with (args.tables / "all_selected_thresholds_complete.csv").open(encoding="utf-8-sig", newline="") as source:
        archived = {row["test_speaker"]: float(row["threshold"]) for row in csv.DictReader(source)
                    if row["model"] == "P4b_S2_LR-Unw"}
    require(len(replay["folds"]) == len({fold["test_speaker"] for fold in replay["folds"]}) > 0,
            "Expected distinct replay folds")
    results = []
    for entry in replay["folds"]:
        speaker = entry["test_speaker"]
        fold = original[speaker]
        validation = fold["validation_speaker"]
        expected = corpus[validation]
        require(validation == entry["validation_speaker"], f"{speaker}: validation speaker mismatch")
        agrees = not entry["fresh_test_other_column_differences"] and max(entry["fresh_test_max_score_difference"].values()) <= 1e-10
        require(entry["fresh_test_verified"] == agrees and (not entry["fresh_test_csv_byte_match"] or agrees),
                f"{speaker}: inconsistent test replay comparison")
        require(entry["archived_fresh_test_sha256"] == fold["test_sha256"]
                and digest(args.predictions / fold["test_file"]) == fold["test_sha256"],
                f"{speaker}: referenced original fresh test file mismatch")
        require(entry["validation_file"] == f"fold_{speaker}_validation.csv.gz", "Unexpected validation filename")
        filepath = args.validation_replay / entry["validation_file"]
        require(digest(filepath) == entry["validation_sha256"], f"{speaker}: validation hash mismatch")
        rows = []
        keys = set()
        with gzip.open(filepath, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["speaker_id"], row["sample_id"], int(row["target_index"]))
                require(key in expected and key not in keys, f"{speaker}: invalid validation member {key}")
                keys.add(key)
                error, canonical, observed = expected[key]
                require((int(row["reference_error"]), row["canonical_phone"], row["reference_label"])
                        == (int(error), canonical, observed), f"{speaker}: validation reference mismatch {key}")
                label = row["stage2_label"]
                score, confidence = float(row["stage1_score"]), float(row["stage2_score"])
                require(label and 0 <= score <= 1 and 0 <= confidence <= 1, f"{speaker}: invalid scores or label {key}")
                rows.append((score, error, label not in (canonical, "err"), label == observed, confidence))
        require(len(rows) == entry["validation_rows"] and membership(keys) == fold["validation"],
                f"{speaker}: incomplete validation membership")
        results.extend(candidates(rows, fold, entry, manifest, archived[speaker]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    tied = sum(entry["fresh_test_verified"] for entry in replay["folds"])
    print(f"{len(replay['folds'])} replay validation folds; {len(results)} recomputed candidate objectives; "
          f"{tied} matched the original fresh held-out predictions within tolerance")


if __name__ == "__main__":
    main()
