"""Archive a fresh primary LOLO-24 refit from the frozen feature cache."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression

import run_revision_experiments as revision

DELTA = .05
STAGE1_GRID = tuple(x / 100 for x in range(20, 81, 5))
ROUTE_GRID = (.30, .40, .50, .60, .70)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_routing_threshold(score, threshold, error, canonical, reference, label, confidence):
    # This is the historical P4b validation objective and tie-breaking order.
    eligible = (score >= threshold) & (label != canonical) & (label != "err")
    correct = (error == 1) & (label == reference)
    n_errors = int(error.sum())
    best = (-1.0, ROUTE_GRID[0])
    for cutoff in ROUTE_GRID:
        predicted = eligible & (confidence >= cutoff)
        exact = int((predicted & correct).sum())
        total = int(predicted.sum())
        precision = exact / total if total else 0.0
        recall = exact / n_errors if n_errors else 0.0
        f1 = round(2 * precision * recall / (precision + recall), 6) if precision + recall else 0.0
        if f1 > best[0]:
            best = f1, cutoff
    return best[1]


def route(score, threshold, target, label, confidence, cutoff):
    if score < threshold - DELTA:
        return "none"
    if score < threshold or label in (target, "err") or confidence < cutoff:
        return "cautious"
    return "basic_deletion" if label == "<delete>" else "articulatory"


def fold_membership(keys):
    ordered = sorted(tuple(key) for key in keys)
    encoded = json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {"count": len(ordered), "sorted_keys_sha256": hashlib.sha256(encoded).hexdigest()}


def write_predictions(output, keys, y, canonical, reference, score, threshold, labels, confidence, cutoff):
    columns = (
        "speaker_id", "sample_id", "target_index", "reference_error", "canonical_phone", "reference_label",
        "stage1_score", "stage1_threshold", "stage1_prediction", "stage2_label", "stage2_score",
        "stage2_threshold", "p4b_route",
    )
    with gzip.open(output, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for key, err, target, observed, prob, label, conf in zip(keys, y, canonical, reference, score, labels, confidence, strict=True):
            writer.writerow((*key, int(err), target, observed, float(prob), threshold, int(prob >= threshold),
                             label, float(conf), cutoff, route(float(prob), threshold, target, label, conf, cutoff)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    config = revision.CONFIG_FLAGS["C3"]
    source = revision.PreloadedCorpus(revision.DETAILS_CSV, revision.CACHE_JSON)
    groups = revision.LOLO_PAIRS
    fold_results = []
    for language, folds in groups.items():
        source_speakers = sorted(set(source.speakers) - {speaker for speaker, _ in folds})
        stats = source.compute_train_stats(source_speakers)
        x_train, y_train, _, _, _, obs_train, _, train_keys = source.build_matrix(source_speakers, config, stats)
        train_errors = y_train == 1
        vocabulary = sorted(set(np.asarray(obs_train)[train_errors]))
        encoded = {label: i for i, label in enumerate(vocabulary)}
        train_phone_ids = [encoded[label] for label in np.asarray(obs_train)[train_errors]]
        train_membership = fold_membership(train_keys)
        error_membership = fold_membership([key for key, error in zip(train_keys, train_errors) if error])

        for test_speaker, val_speaker in folds:
            x_val, y_val, _, _, canonical_val, obs_val, _, val_keys = source.build_matrix([val_speaker], config, stats)
            x_test, y_test, _, _, canonical_test, obs_test, _, test_keys = source.build_matrix([test_speaker], config, stats)
            if val_speaker == test_speaker or {val_speaker, test_speaker}.intersection(source_speakers):
                raise ValueError("Overlapping speaker partitions")
            train_1, (val_1, test_1) = revision.standardize_splits(x_train, x_val, x_test)
            val_score, test_score = revision.train_stage1_mlp(
                train_1, y_train, val_1, test_1, device=device, weighted=True, epochs=80, seed=13,
            )
            threshold, _ = revision.choose_threshold(y_val, val_score, STAGE1_GRID)
            train_2, (val_2, test_2) = revision.standardize_splits(x_train[train_errors], x_val, x_test)
            model = LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=17, solver="lbfgs")
            model.fit(train_2, train_phone_ids)
            posterior = model.predict_proba(np.vstack([val_2, test_2]))
            label = np.asarray(vocabulary)[posterior.argmax(axis=1)]
            confidence = posterior.max(axis=1)
            n_val = len(y_val)
            cutoff = select_routing_threshold(
                val_score, threshold, y_val, np.asarray(canonical_val), np.asarray(obs_val),
                label[:n_val], confidence[:n_val],
            )
            file = args.output_dir / f"fold_{test_speaker}.csv.gz"
            write_predictions(file, test_keys, y_test, canonical_test, obs_test, test_score, threshold,
                              label[n_val:], confidence[n_val:], cutoff)
            fold_results.append({
                "language": language, "test_speaker": test_speaker, "validation_speaker": val_speaker,
                "training_speakers": source_speakers, "stage1_training": train_membership,
                "stage2_training": error_membership, "validation": fold_membership(val_keys),
                "test": fold_membership(test_keys), "stage1_threshold": threshold, "p4b_threshold": cutoff,
                "lr_iterations": int(model.n_iter_.max()), "test_file": file.name, "test_sha256": digest(file),
            })
            print(f"{test_speaker}: {len(y_test)} records, threshold {threshold}, P4b {cutoff}", flush=True)
    manifest = {
        "status": "fresh targeted refit; not the historical per-record predictions",
        "pipeline": "Protocol A / C3 MLP weighted Stage 1 / C3 LR-Unw Stage 2 / P4b",
        "stage1": {"epochs": 80, "seed": 13, "validation_f1_grid": STAGE1_GRID, "rounding_decimals": 4},
        "stage2": {"C": 1.0, "max_iter": 2000, "random_state": 17, "solver": "lbfgs", "class_weight": None},
        "p4b": {"borderline_delta": DELTA, "validation_selective_f1_grid": ROUTE_GRID, "rounding_decimals": 6},
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__, "cuda": torch.version.cuda},
        "details_sha256": digest(revision.DETAILS_CSV), "feature_cache_sha256": digest(revision.CACHE_JSON),
        "producer_sha256": digest(Path(__file__)), "trainer_sha256": digest(Path(revision.__file__)),
        "membership_encoding": "SHA-256 of compact UTF-8 JSON array of sorted [speaker_id,sample_id,target_index]",
        "stage2_export_note": "All rows have an offline Stage 2 prediction; rows below the Stage 1 gate do not emit a Stage 2 diagnosis.",
        "folds": fold_results,
    }
    (args.output_dir / "fold_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
