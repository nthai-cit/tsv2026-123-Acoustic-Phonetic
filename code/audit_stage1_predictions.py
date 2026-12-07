from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

FOLDS = {"TLV": "THV", "HQTV": "PNV", "THV": "TLV", "PNV": "HQTV"}
FEATURES = [
    "posterior_canonical",
    "posterior_canonical_duration_energy",
    "posterior_canonical_duration_energy_wavlm",
    "posterior_canonical_duration_energy_wavlm_sa",
]
CONSONANTS = set("b d dʒ f g h j k l m n p r s t tʃ v w z ð ŋ ɾ ʃ ʒ θ".split())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(n, d):
    return n / d if d else None


def metrics(rows, model_col):
    c = Counter((row["true_error"] == "1", row[model_col] == "1") for row in rows)
    tp, fp, fn, tn = (c[key] for key in [(True, True), (False, True), (True, False), (False, False)])
    return {
        "n": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "error_precision": ratio(tp, tp + fp), "error_recall": ratio(tp, tp + fn),
        "error_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "correct_precision": ratio(tn, tn + fn), "correct_recall": ratio(tn, tn + fp),
        "false_positive_rate": ratio(fp, fp + tn),
        "mcc": ratio(tp * tn - fp * fn, math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
    }


def scope_rows(rows):
    return {"all_target_phones": rows, "consonants": [r for r in rows if r["expected"] in CONSONANTS]}


def main():
    parser = argparse.ArgumentParser(description="Audit the archived MTAP Stage 1 predictions on the original speaker folds.")
    parser.add_argument("archive", type=Path, help="Directory with the original models/test_* trees")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {(r["fold_id"], r["feature_set"], r["mode"]): r for r in read_csv(args.archive / "source_only_summary.csv")}
    fold_results = []
    pooled_rows = defaultdict(list)
    thresholds = []
    memberships = []
    for speaker, validation in FOLDS.items():
        expected_identity = None
        for i, feature in enumerate(FEATURES):
            folder = args.archive / "models" / f"test_{speaker}" / "source_only" / feature
            records = read_csv(folder / "test_predictions.csv")
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            split = [report[k] for k in ("train_speakers", "validation_speakers", "test_speakers")]
            assert len(split[0]) == 20 and split[1:] == [[validation], [speaker]]
            assert not set(split[0]) & set(FOLDS)
            assert report["num_train_segments"] == 101665
            assert len(records) == report["num_test_segments"]
            if i == 0:
                for role, speakers in zip(("train", "validation", "test"), split):
                    memberships.extend({"fold_test_speaker": speaker, "role": role, "speaker": member} for member in speakers)
                memberships.extend({"fold_test_speaker": speaker, "role": "unused", "speaker": member} for member in FOLDS if member not in (speaker, validation))
            keys = {
                (r["speaker_id"], r["sample_id"], r["index"], r["expected"], r["human_observed"], r["true_error"])
                for r in records
            }
            assert len(keys) == len(records) and {r["speaker_id"] for r in records} == {speaker}
            if expected_identity is None:
                expected_identity = keys
            assert keys == expected_identity
            for r in records:
                r["raw_ctc_error"] = str(int(r["wav2vec2_predicted_op"] != "match"))
            sweep = read_csv(folder / "threshold_sweep.validation.csv")
            assert [float(r["threshold"]) for r in sweep] == [x / 100 for x in range(20, 81, 5)]
            best = max(sweep, key=lambda r: float(r["f1"]))
            assert float(best["threshold"]) == report["threshold_from_validation"]["threshold"]
            thresholds.extend({"test_speaker": speaker, "validation_speaker": validation, "configuration": f"C{i}", "selected": r == best, **r} for r in sweep)
            comparisons = {f"C{i}": "classifier_error"}
            if i == 0:
                comparisons["Raw CTC"] = "raw_ctc_error"
            for config, column in comparisons.items():
                pooled_rows[config].extend(records)
                for scope, rows in scope_rows(records).items():
                    result = metrics(rows, column)
                    old = summary[(f"test_{speaker}", feature, "strict_all" if scope == "all_target_phones" else "consonant_only")]
                    if config != "Raw CTC":
                        assert all(result[k] == int(old[k]) for k in ("tp", "fp", "fn", "tn"))
                    fold_results.append({"scope": scope, "test_speaker": speaker, "validation_speaker": validation, "configuration": config, "threshold": float(best["threshold"]) if config != "Raw CTC" else None, **result})
    save_csv(args.output / "fold_metrics.csv", fold_results)
    save_csv(args.output / "validation_thresholds.csv", thresholds)
    save_csv(args.output / "split_membership.csv", memberships)

    pooled_results = []
    per_phone = []
    error_pairs = []
    for config, rows in pooled_rows.items():
        column = "raw_ctc_error" if config == "Raw CTC" else "classifier_error"
        for scope, scoped in scope_rows(rows).items():
            fold_f1 = [r["error_f1"] for r in fold_results if r["scope"] == scope and r["configuration"] == config]
            pooled_results.append({
                "scope": scope, "configuration": config, **metrics(scoped, column),
                "speaker_mean_f1": statistics.mean(fold_f1), "speaker_sample_sd_f1": statistics.stdev(fold_f1),
                "speaker_min_f1": min(fold_f1), "speaker_max_f1": max(fold_f1),
            })
        by_phone = sorted(rows, key=lambda r: r["expected"])
        for phone, group in groupby(by_phone, key=lambda r: r["expected"]):
            per_phone.append({"configuration": config, "target_phone": phone, **metrics(list(group), column)})
        errs = sorted((r for r in rows if r["true_error"] == "1"), key=lambda r: (r["human_op"], r["expected"], r["human_observed"]))
        for pair, group in groupby(errs, key=lambda r: (r["human_op"], r["expected"], r["human_observed"])):
            subset = list(group)
            detected = sum(int(r[column]) for r in subset)
            error_pairs.append({
                "configuration": config, "reference_operation": pair[0], "target": pair[1],
                "reference_observed": pair[2], "n_errors": len(subset), "detected": detected,
                "missed": len(subset) - detected, "recall": detected / len(subset),
            })
    save_csv(args.output / "pooled_metrics.csv", pooled_results)
    save_csv(args.output / "per_target_phone.csv", per_phone)
    save_csv(args.output / "reference_error_pairs.csv", error_pairs)
    for result in pooled_results:
        print(result["scope"], result["configuration"], result["n"], f'{result["error_f1"]:.4f}')


if __name__ == "__main__":
    main()
