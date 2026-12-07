"""Compare raw CTC and Stage 2 on fixed sets of the same reference errors."""
from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path

from phone_normalization import normalize_mdd_phone

FEATURE_SET = "posterior_canonical_duration_energy_wavlm_sa"
FOLDS = ("test_TLV", "test_HQTV", "test_THV", "test_PNV")
CONSONANTS = set("b d dʒ f g h j k l m n ŋ p r s ʃ t tʃ v w z ð θ ʒ".split())


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def token_key(row):
    return row["speaker_id"], row["sample_id"], int(row["index"])


def index_rows(rows):
    result = {token_key(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate (speaker, utterance, index) key")
    return result


def normalize_phone(label):
    return normalize_mdd_phone(label) or "<delete>"


def canonical_phone(row):
    return normalize_phone(row["expected"])


def reference_label(row):
    if row["human_op"] == "delete":
        return "<delete>"
    return normalize_phone(row["human_observed"])


def ctc_label(row):
    if row["wav2vec2_predicted_op"] == "delete":
        return "<delete>"
    return normalize_phone(row["wav2vec2_predicted"])


def join_fold(fold, stage1_root, stage2_root):
    relative = Path(fold) / "source_only" / FEATURE_SET
    stage1 = index_rows(load_rows(stage1_root / relative / "test_predictions.csv"))
    stage2 = index_rows(load_rows(stage2_root / relative / "test_error_predictions.csv"))
    gold_keys = {key for key, row in stage1.items() if int(row["true_error"]) == 1}
    if gold_keys != stage2.keys():
        raise ValueError(f"Stage 1/2 reference-error key mismatch for {fold}")
    records = []
    for key, first in stage1.items():
        second = stage2.get(key)
        truth = reference_label(first)
        raw = ctc_label(first)
        is_error = int(first["true_error"]) == 1
        if is_error != (first["human_op"] != "match"):
            raise ValueError(f"Inconsistent error label at {key!r}")
        if second and (
            second["human_observed"] != truth
            or second["wav2vec2_predicted"] != raw
            or second["human_op"] != first["human_op"]
            or second["expected"] != canonical_phone(first)
        ):
            raise ValueError(f"Different labels at {key!r}")
        records.append({
            "fold": fold,
            "speaker_id": key[0],
            "sample_id": key[1],
            "index": key[2],
            "expected": canonical_phone(first),
            "human_observed": truth,
            "human_op": first["human_op"],
            "is_error": is_error,
            "raw_ctc_gate": first["wav2vec2_predicted_op"] != "match",
            "c3_stage1_gate": bool(int(first["classifier_error"])),
            "raw_ctc_label": raw,
            "stage2_label": second["stage2_predicted"] if second else "",
        })
    return records


def common_cohorts(records):
    errors = [r for r in records if r["is_error"]]
    yield "oracle_all_reference_errors", errors
    yield "reference_errors_on_raw_ctc_gate", [r for r in errors if r["raw_ctc_gate"]]
    yield "reference_errors_on_c3_stage1_gate", [r for r in errors if r["c3_stage1_gate"]]
    yield "reference_errors_both_gates", [r for r in errors if r["raw_ctc_gate"] and r["c3_stage1_gate"]]


def accuracy_rows(scope, mode, records):
    for cohort_name, cohort in common_cohorts(records):
        for system in ("raw_ctc_label", "stage2_label"):
            correct = sum(r[system] == r["human_observed"] for r in cohort)
            n = len(cohort)
            yield {
                "scope": scope,
                "mode": mode,
                "cohort": cohort_name,
                "system": system,
                "n": n,
                "correct": correct,
                "incorrect": n - correct,
                "accuracy": correct / n if n else "",
                "error_rate": (n - correct) / n if n else "",
            }


def operational_rows(scope, mode, records):
    for system, gate, phone in (
        ("raw_ctc_gate_plus_raw_ctc_label", "raw_ctc_gate", "raw_ctc_label"),
        ("same_c3_stage1_gate_plus_raw_ctc_label", "c3_stage1_gate", "raw_ctc_label"),
        ("c3_stage1_stage2", "c3_stage1_gate", "stage2_label"),
    ):
        counts = Counter()
        for r in records:
            if not r["is_error"]:
                counts["FR" if r[gate] else "TA"] += 1
            elif not r[gate]:
                counts["FA"] += 1
            else:
                counts["CD" if r[phone] == r["human_observed"] else "DE"] += 1
        ta, fr, fa, cd, de = (counts[name] for name in ("TA", "FR", "FA", "CD", "DE"))
        gold_errors = cd + de + fa
        true_alerts = cd + de
        all_alerts = true_alerts + fr
        yield {
            "scope": scope,
            "mode": mode,
            "system": system,
            "all_target_segments": len(records),
            "reference_error_segments": gold_errors,
            "true_alerts": true_alerts,
            "all_alerts": all_alerts,
            "TA": ta,
            "FR": fr,
            "FA": fa,
            "CD": cd,
            "DE": de,
            "conditional_der": de / true_alerts,
            "end_to_end_diagnosis_recall": cd / gold_errors,
            "end_to_end_diagnosis_precision": cd / all_alerts,
            "end_to_end_diagnosis_f1": 2 * cd / (gold_errors + all_alerts),
            "end_to_end_missed_or_wrong": (fa + de) / gold_errors,
            "gold_error_detection_coverage": true_alerts / gold_errors,
        }


def transition_rows(records):
    grouped = defaultdict(list)
    for row in records:
        if row["is_error"]:
            grouped[row["human_op"], row["expected"], row["human_observed"]].append(row)
    for (op, expected, observed), cohort in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        yield {
            "human_op": op,
            "target": expected,
            "observed": observed,
            "n": len(cohort),
            "raw_ctc_detection": sum(row["raw_ctc_gate"] for row in cohort),
            "c3_stage1_detection": sum(row["c3_stage1_gate"] for row in cohort),
            "raw_ctc_oracle_correct": sum(row["raw_ctc_label"] == observed for row in cohort),
            "stage2_oracle_correct": sum(row["stage2_label"] == observed for row in cohort),
            "raw_ctc_operational_correct": sum(row["raw_ctc_gate"] and row["raw_ctc_label"] == observed for row in cohort),
            "stage2_operational_correct": sum(row["c3_stage1_gate"] and row["stage2_label"] == observed for row in cohort),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-root", type=Path, required=True)
    parser.add_argument("--stage2-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    by_fold = {fold: join_fold(fold, args.stage1_root, args.stage2_root) for fold in FOLDS}
    pooled = [r for records in by_fold.values() for r in records]
    assert len(index_rows(pooled)) == len(pooled) == 20646
    accuracy = []
    operational = []
    for scope, records in [("pooled", pooled), *by_fold.items()]:
        for mode, cohort in (
            ("strict_all", records),
            ("consonant_only", [r for r in records if r["expected"] in CONSONANTS]),
        ):
            accuracy.extend(accuracy_rows(scope, mode, cohort))
            operational.extend(operational_rows(scope, mode, cohort))
    original_raw = operational[0]
    assert tuple(original_raw[k] for k in ("TA", "FR", "FA", "CD", "DE")) == (11976, 3609, 2337, 662, 2062)
    assert operational[2]["true_alerts"] == 3573
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "matched_cohorts.csv", accuracy)
    write_rows(args.output_dir / "operational_diagnosis.csv", operational)
    write_rows(args.output_dir / "reference_error_transitions.csv", list(transition_rows(pooled)))
    write_rows(args.output_dir / "paired_error_records.local.csv", [r for r in pooled if r["is_error"]])
    print(json.dumps({"environment": platform.python_version(), "matched": accuracy[:8], "operational": operational[:3]}, indent=2))


if __name__ == "__main__":
    main()
