"""Evaluate a learned target-conditioned error-label prior with the Stage 2 gate fixed."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from audit_matched_diagnosis import (
    FOLDS,
    CONSONANTS,
    common_cohorts,
    load_rows,
    reference_label,
    normalize_phone,
    write_rows,
)


def top_category(counts):
    return min(counts, key=lambda label: (-counts[label], label))


def train_prior(train_errors):
    per_target = defaultdict(Counter)
    total = Counter()
    for item in train_errors:
        label = reference_label(item)
        per_target[normalize_phone(item["expected"])][label] += 1
        total[label] += 1
    return {target: top_category(counts) for target, counts in per_target.items()}, top_category(total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--details", type=Path, required=True)
    p.add_argument("--matched-dir", type=Path, required=True)
    args = p.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8-sig"))
    train_errors = defaultdict(list)
    for row in load_rows(args.details):
        if row["human_op"] != "match":
            train_errors[row["speaker_id"]].append(row)
    mapped = load_rows(args.matched_dir / "paired_error_records.local.csv")
    folds = defaultdict(list)
    for item in mapped:
        item["is_error"] = True
        for field in ("raw_ctc_gate", "c3_stage1_gate"):
            item[field] = item[field] == "True"
        folds[item["fold"]].append(item)

    for fold in FOLDS:
        run = next(r for r in protocol["run_table"] if r["variant"] == "source_only" and r["fold_id"] == fold)
        source = set(run["train_speakers"].split(","))
        assert source.isdisjoint(run["validation_speakers"].split(","))
        assert source.isdisjoint(run["test_speakers"].split(","))
        assert source.isdisjoint(r["speaker_id"] for r in folds[fold])
        prior, fallback = train_prior(r for speaker in sorted(source) for r in train_errors[speaker])
        for row in folds[fold]:
            row["target_conditioned_prior"] = prior.get(row["expected"], fallback)

    rows = []
    for scope, error_records in [("pooled", mapped), *folds.items()]:
        for mode, items in (
            ("strict_all", error_records),
            ("consonant_only", [row for row in error_records if row["expected"] in CONSONANTS]),
        ):
            for name, cohort in common_cohorts(items):
                for model in ("raw_ctc_label", "target_conditioned_prior", "stage2_label"):
                    correct = sum(r[model] == r["human_observed"] for r in cohort)
                    rows.append({
                        "scope": scope, "mode": mode, "cohort": name, "system": model,
                        "n": len(cohort), "correct": correct, "accuracy": correct / len(cohort),
                    })
    write_rows(args.matched_dir / "target_prior_baseline.csv", rows)
    for row in rows[:12]:
        print(row)


if __name__ == "__main__":
    main()
