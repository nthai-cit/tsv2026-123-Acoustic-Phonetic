"""Recompute primary learned LOLO-24 outcomes from the fresh saved predictions."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from phone_normalization import normalize_mdd_phone

ROOT = Path(__file__).resolve().parents[1]
ESM_DETAILS_SHA256 = "60072b9c034d5fdc70b8a455f2f1c9a5cfce0b0e7fa618ddbc432406adf28904"
DETAILS = ROOT / "data/eval_l2arctic_raw_regenerated_details.csv"
FEATURE_CACHE = ROOT / "data/meta_classifier_feature_cache.raw_v1.json"
GATE = ("tp", "fp", "fn", "tn")
ROUTING = (
    "match_none", "match_cautious", "match_specific_fp", "err_none_missed",
    "err_cautious", "err_specific_correct", "err_specific_wrong", "total_specific_emitted",
    "articulatory_emitted", "deletion_emitted", "same_sym_specific_claims",
    "generic_err_specific_claims", "valid_specific_correct",
)
DELETE = "<delete>"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def membership(keys):
    ordered = sorted(keys)
    packed = json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {"count": len(ordered), "sorted_keys_sha256": hashlib.sha256(packed).hexdigest()}


def records(path):
    corpus = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            speaker = row["speaker_id"]
            key = (speaker, row["sample_id"], int(row["index"]))
            require(key not in corpus[speaker], f"Duplicate corpus key {key}")
            op = row["human_op"]
            canonical = normalize_mdd_phone(row["expected"])
            observed = DELETE if op == "delete" else normalize_mdd_phone(row["human_observed"]) or DELETE
            corpus[speaker][key] = (op != "match", canonical, observed)
    return corpus


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs(args, manifest):
    details_hash = digest(args.details)
    if args.esm_projection:
        require(details_hash == ESM_DETAILS_SHA256, "ESM corpus projection hash mismatch")
        details_status = "ESM projection verified; full corpus details file not checked"
    else:
        require(details_hash == manifest["details_sha256"], "Full corpus details hash mismatch")
        details_status = "Full corpus details SHA-256 verified against the fold manifest"
    cache = args.feature_cache or (FEATURE_CACHE if FEATURE_CACHE.is_file() else None)
    if cache is not None:
        require(digest(cache) == manifest["feature_cache_sha256"], "Feature cache hash mismatch")
        cache_status = "Full feature cache SHA-256 verified against the fold manifest"
    else:
        cache_status = "Not checked; full feature cache unavailable"
    return {"corpus_details": details_status, "feature_cache": cache_status}


def count_route(counts, tier, error, canonical, observed, label, confidence, cutoff):
    if tier == "none":
        counts["err_none_missed" if error else "match_none"] += 1
        return "none"
    if tier == "borderline" or label in (canonical, "err") or confidence < cutoff:
        counts["err_cautious" if error else "match_cautious"] += 1
        return "cautious"
    route = "basic_deletion" if label == DELETE else "articulatory"
    counts["total_specific_emitted"] += 1
    counts["deletion_emitted" if route == "basic_deletion" else "articulatory_emitted"] += 1
    if not error:
        counts["match_specific_fp"] += 1
    elif label == observed:
        counts["err_specific_correct"] += 1
        counts["valid_specific_correct"] += 1
    else:
        counts["err_specific_wrong"] += 1
    return route


def index_feedback(path):
    index = {}
    ids = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["speaker_id"], row["sample_id"], int(row["index"]))
            require(key not in index and row["item_id"] not in ids, f"Duplicate feedback target or item ID: {key}")
            index[key] = row
            ids.add(row["item_id"])
    require(len(index) == 120, "Expected all 120 historical feedback targets")
    return index


def evaluate_fold(path, fold, test, manifest, archived_cutoff, feedback, comparisons):
    counts = Counter()
    sensitivity = Counter()
    checked = set()
    threshold = fold["stage1_threshold"]
    cutoff = fold["p4b_threshold"]
    require(threshold in manifest["stage1"]["validation_f1_grid"], "Stage 1 threshold outside grid")
    require(cutoff in manifest["p4b"]["validation_selective_f1_grid"], "P4b threshold outside grid")
    require(digest(path) == fold["test_sha256"], f"Hash mismatch for {path}")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["speaker_id"], row["sample_id"], int(row["target_index"]))
            require(key in test and key not in checked, f"Missing, duplicate or misplaced target {key}")
            checked.add(key)
            error, canonical, observed = test[key]
            require((int(row["reference_error"]), row["canonical_phone"], row["reference_label"])
                    == (int(error), canonical, observed), f"Label mismatch for {key}")
            score = float(row["stage1_score"])
            confidence = float(row["stage2_score"])
            label = row["stage2_label"]
            require(0 <= score <= 1 and 0 <= confidence <= 1 and label, f"Invalid prediction for {key}")
            require((float(row["stage1_threshold"]), float(row["stage2_threshold"])) == (threshold, cutoff),
                    f"Threshold mismatch for {key}")
            flagged = score >= threshold
            require(flagged == int(row["stage1_prediction"]), f"Gate mismatch for {key}")
            counts[{(True, True): "tp", (False, True): "fp", (True, False): "fn", (False, False): "tn"}[error, flagged]] += 1
            counts["fixed_gate_exact"] += error and flagged and label == observed
            tier = "flagged" if flagged else "borderline"
            if score < threshold - manifest["p4b"]["borderline_delta"]:
                tier = "none"
            route = count_route(counts, tier, error, canonical, observed, label, confidence, cutoff)
            archived_cutoff_route = count_route(
                sensitivity, tier, error, canonical, observed, label, confidence, archived_cutoff,
            )
            require(route == row["p4b_route"], f"Route mismatch for {key}")
            if key in feedback:
                old = feedback[key]
                require((int(old["y_error"]), normalize_mdd_phone(old["canonical_target"]),
                         normalize_mdd_phone(old["human_ref_label"])) == (int(error), canonical, observed),
                        f"Feedback reference mismatch for {key}")
                old_flagged = bool(int(old["s1_flagged"]))
                historical_label = normalize_mdd_phone(old["s2_pred_label"]) if old_flagged else None
                historical_route = {"cautious_hint": "cautious"}.get(old["route_p4b"], old["route_p4b"])
                require(historical_route in ("none", "cautious", "basic_deletion", "articulatory"),
                        f"Unknown historical route for {key}")
                comparisons.append({
                    "item_id": old["item_id"], "speaker_id": key[0], "sample_id": key[1], "target_index": key[2],
                    "stage1_score_matches_4dp": round(score, 4) == float(old["s1_score"]),
                    "stage1_flag_matches": flagged == old_flagged,
                    "stage1_threshold_matches": threshold == float(old["fold_tf"]),
                    "historical_stage1_flagged": old_flagged,
                    "stage2_label_matches_on_historical_flags": historical_label == label if old_flagged else None,
                    "historical_cutoff": float(old["p4b_tau"]), "fresh_cutoff": cutoff,
                    "historical_route": historical_route, "fresh_route": route,
                    "fresh_with_archived_cutoff_route": archived_cutoff_route,
                })
    require(checked == test.keys(), f"Incomplete test fold {fold['test_speaker']}")
    return counts, sensitivity


def historic_row(path, predicate):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row, = [row for row in csv.DictReader(stream) if predicate(row)]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--details", type=Path, default=DETAILS)
    parser.add_argument("--esm-projection", action="store_true", help="Use the verified, reduced ESM corpus CSV.")
    parser.add_argument("--feature-cache", type=Path, help="Full feature cache to verify when held separately.")
    parser.add_argument("--feedback-manifest", type=Path, help="Override the historical 120-record manifest location.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.predictions / "fold_manifest.json").read_text(encoding="utf-8"))
    provenance = verify_inputs(args, manifest)
    corpus = records(args.details)
    feedback_path = args.feedback_manifest or args.tables / "audit_120_records_manifest.csv"
    if args.feedback_manifest is None and not feedback_path.is_file():
        feedback_path = ROOT / "feedback_audit/audit_120_records_manifest.csv"
    feedback = index_feedback(feedback_path)
    for filename, field in (("refit_lolo24_primary.py", "producer_sha256"),
                            ("run_revision_experiments.py", "trainer_sha256")):
        require(digest(ROOT / "code" / filename) == manifest[field], f"Source hash mismatch for {filename}")
    folds = manifest["folds"]
    by_speaker = {fold["test_speaker"]: fold for fold in folds}
    require(len(corpus) == len(folds) == len(by_speaker) == 24 and corpus.keys() == by_speaker.keys(), "Expected 24 distinct test speakers")
    groups = defaultdict(set)
    for fold in folds:
        groups[fold["language"]].add(fold["test_speaker"])
    require(len(groups) == 6 and all(len(group) == 4 for group in groups.values()), "Expected six language groups of four")
    with (args.tables / "all_selected_thresholds_complete.csv").open(encoding="utf-8-sig", newline="") as stream:
        cutoff_rows = [row for row in csv.DictReader(stream) if row["model"] == "P4b_S2_LR-Unw"]
    historical_p4b = {row["test_speaker"]: float(row["threshold"]) for row in cutoff_rows}
    require(len(cutoff_rows) == len(historical_p4b) == 24 and historical_p4b.keys() == by_speaker.keys(),
            "Incomplete or duplicate archived P4b cutoffs")
    require(all(value in manifest["p4b"]["validation_selective_f1_grid"] for value in historical_p4b.values()),
            "Archived P4b cutoff outside grid")
    declared = set()
    total = Counter()
    sensitivity_total = Counter()
    comparisons = []
    rows = []
    for fold in folds:
        speaker = fold["test_speaker"]
        val = fold["validation_speaker"]
        held_out = groups[fold["language"]]
        require(val in held_out and val != speaker, f"Invalid validation speaker for {speaker}")
        training = set(corpus) - held_out
        require(fold["training_speakers"] == sorted(training), f"Training speakers mismatch for {speaker}")
        require(membership(key for spk in training for key in corpus[spk]) == fold["stage1_training"], f"Training keys mismatch for {speaker}")
        require(membership(key for spk in training for key, data in corpus[spk].items() if data[0]) == fold["stage2_training"],
                f"Stage 2 error-only training keys mismatch for {speaker}")
        require(membership(corpus[val]) == fold["validation"] and membership(corpus[speaker]) == fold["test"],
                f"Validation/test keys mismatch for {speaker}")
        name = fold["test_file"]
        require(name == f"fold_{speaker}.csv.gz", f"Unexpected file {name}")
        declared.add(name)
        counts, sensitivity = evaluate_fold(
            args.predictions / name, fold, corpus[speaker], manifest, historical_p4b[speaker], feedback, comparisons,
        )
        total.update(counts)
        sensitivity_total.update(sensitivity)
        rows.append({"test_speaker": speaker, "validation_speaker": val,
                     **{name: counts[name] for name in (*GATE, "fixed_gate_exact", *ROUTING)},
                     **{f"archived_cutoffs_{name}": sensitivity[name] for name in ROUTING}})
    require({path.name for path in args.predictions.glob("fold_*.csv.gz")} == declared, "Unexpected prediction files")
    require(sum(total[key] for key in GATE) == 122311, "Unexpected pooled denominator")
    require(len(comparisons) == len(feedback), "Historical feedback targets missing from the refit")
    comparisons.sort(key=lambda row: row["item_id"])

    archived_gate = historic_row(args.tables / "lolo24_stage1_recomputed.csv",
                                 lambda row: row["scope"] == "all_target_phones" and row["model"] == "C3")
    with (args.tables / "lolo24_all_configs_stage1_by_speaker.csv").open(encoding="utf-8-sig", newline="") as stream:
        historical_folds = {row["test_speaker"]: row for row in csv.DictReader(stream)
                            if row["scope"] == "all_target_phones" and row["model"] == "C3"}
    require(historical_folds.keys() == by_speaker.keys(), "Incomplete archived fold summaries")
    for row in rows:
        speaker = row["test_speaker"]
        history = historical_folds[speaker]
        require(history["validation_speaker"] == row["validation_speaker"], f"Archived validation split differs for {speaker}")
        row["historical_stage1_threshold"] = float(history["threshold"])
        row["fresh_stage1_threshold"] = by_speaker[speaker]["stage1_threshold"]
        row["archived_p4b_threshold"] = historical_p4b[speaker]
        row["fresh_p4b_threshold"] = by_speaker[speaker]["p4b_threshold"]
        row.update({f"delta_{key}": row[key] - int(history[key]) for key in GATE})
    archived_routing_path = args.tables / "routing_policy_audit_lolo24.csv"
    routing = [historic_row(archived_routing_path, lambda row: row["gate_id"] == "G_LOLO_primary"
                            and row["stage2_model"] == "LR-Unw" and row["policy"].startswith(prefix))
               for prefix in ("P0:", "P4b:")]
    archived = {**{key: int(archived_gate[key]) for key in GATE}, "fixed_gate_exact": int(routing[0]["err_specific_correct"]),
                **{key: int(routing[1][key]) for key in ROUTING}}
    metrics = {name: {"historical": value, "fresh": total[name], "delta": total[name] - value} for name, value in archived.items()}
    tp, fp, fn, _ = (total[key] for key in GATE)
    valid = total["valid_specific_correct"]
    emitted = total["total_specific_emitted"]
    result = {
        "scope": "Fresh held-out predictions, historical full-corpus counts, and the separate historical feedback manifest",
        "test_records": sum(total[key] for key in GATE), "folds": len(folds), "count_comparison": metrics,
        "stage1_folds_matching_archived_confusion_counts": sum(not any(row[f"delta_{key}"] for key in GATE) for row in rows),
        "stage1_folds_matching_archived_threshold": sum(row["fresh_stage1_threshold"] == row["historical_stage1_threshold"] for row in rows),
        "p4b_folds_differing_from_archived_threshold_table": [row["test_speaker"] for row in rows
                                                              if row["fresh_p4b_threshold"] != row["archived_p4b_threshold"]],
        "fresh_percentages": {
            "stage1_pooled_f1": 200 * tp / (2 * tp + fp + fn),
            "fixed_gate_exact_accuracy": 100 * total["fixed_gate_exact"] / tp,
            "p4b_valid_precision": 100 * valid / emitted, "p4b_valid_coverage": 100 * valid / (tp + fn),
            "p4b_valid_f1": 200 * valid / (emitted + tp + fn),
        },
        "fresh_with_archived_cutoffs": {
            **{key: sensitivity_total[key] for key in ROUTING},
            "valid_precision_pct": 100 * sensitivity_total["valid_specific_correct"] / sensitivity_total["total_specific_emitted"],
        },
        "historical_feedback_comparison": {
            "rows": len(comparisons),
            "stage1_scores_matching_4dp": sum(row["stage1_score_matches_4dp"] for row in comparisons),
            "stage1_flags_matching": sum(row["stage1_flag_matches"] for row in comparisons),
            "stage1_thresholds_matching": sum(row["stage1_threshold_matches"] for row in comparisons),
            "historical_stage1_flagged": sum(row["historical_stage1_flagged"] for row in comparisons),
            "stage2_labels_matching_on_historical_flags": sum(
                row["stage2_label_matches_on_historical_flags"] is True for row in comparisons
            ),
            "routes_matching": sum(row["historical_route"] == row["fresh_route"] for row in comparisons),
            "changed_route_item_ids": [row["item_id"] for row in comparisons if row["historical_route"] != row["fresh_route"]],
        },
        "threshold_selection_evidence": "Grid membership verified; validation scores were not archived",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "primary_refit_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "primary_refit_by_speaker.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "historical_feedback_refit_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    for status in provenance.values():
        print(status)
    print(f"{len(folds)} folds; {result['test_records']} targets; {sum(bool(item['delta']) for item in metrics.values())} count differences")
    for name, comparison in metrics.items():
        print(name, comparison)


if __name__ == "__main__":
    main()
