"""Replay validation for primary refit folds with different archived P4b cutoffs."""
import argparse
import csv
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import refit_lolo24_primary as primary
from audit_lolo24_primary_refit import digest, require


def compare_test_records(candidate, archive):
    score_columns = ("stage1_score", "stage2_score")
    max_difference = dict.fromkeys(score_columns, 0.0)
    unequal = {}
    with gzip.open(candidate, "rt", encoding="utf-8", newline="") as left, \
            gzip.open(archive, "rt", encoding="utf-8", newline="") as right:
        for replay, original in zip(csv.DictReader(left), csv.DictReader(right), strict=True):
            for column, value in replay.items():
                if column in score_columns:
                    difference = abs(float(value) - float(original[column]))
                    max_difference[column] = max(max_difference[column], difference)
                elif value != original[column]:
                    unequal[column] = unequal.get(column, 0) + 1
    return max_difference, unequal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("speakers", nargs="+", help="Test speakers whose validation selections should be replayed.")
    args = parser.parse_args()
    manifest = json.loads((args.predictions / "fold_manifest.json").read_text(encoding="utf-8"))
    revision = primary.revision
    for path, field in ((revision.DETAILS_CSV, "details_sha256"), (revision.CACHE_JSON, "feature_cache_sha256"),
                        (Path(primary.__file__), "producer_sha256"), (Path(revision.__file__), "trainer_sha256")):
        require(digest(path) == manifest[field], f"Original refit hash mismatch for {path}")
    require(torch.cuda.is_available(), "Original CUDA replay requires a compatible GPU")
    device = torch.device("cuda")
    folds = {fold["test_speaker"]: fold for fold in manifest["folds"]}
    require(len(set(args.speakers)) == len(args.speakers), "Duplicate test speaker")
    selected = [folds[speaker] for speaker in args.speakers]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = revision.PreloadedCorpus(revision.DETAILS_CSV, revision.CACHE_JSON)
    config = revision.CONFIG_FLAGS["C3"]
    results = []
    with tempfile.TemporaryDirectory(dir=args.output_dir) as temp:
        for fold in selected:
            test_speaker, val_speaker = fold["test_speaker"], fold["validation_speaker"]
            source_speakers = fold["training_speakers"]
            stats = source.compute_train_stats(source_speakers)
            x_train, y_train, _, _, _, obs_train, _, train_keys = source.build_matrix(source_speakers, config, stats)
            x_val, y_val, _, _, canonical_val, obs_val, _, val_keys = source.build_matrix([val_speaker], config, stats)
            x_test, y_test, _, _, canonical_test, obs_test, _, test_keys = source.build_matrix([test_speaker], config, stats)
            train_errors = y_train == 1
            keys_by_partition = {
                "stage1_training": train_keys, "stage2_training": [key for key, error in zip(train_keys, train_errors) if error],
                "validation": val_keys, "test": test_keys,
            }
            for partition, keys in keys_by_partition.items():
                require(primary.fold_membership(keys) == fold[partition], f"{test_speaker}: {partition} membership differs")
            train_1, (val_1, test_1) = revision.standardize_splits(x_train, x_val, x_test)
            val_score, test_score = revision.train_stage1_mlp(
                train_1, y_train, val_1, test_1, device=device, weighted=True,
                epochs=manifest["stage1"]["epochs"], seed=manifest["stage1"]["seed"],
            )
            threshold, _ = revision.choose_threshold(y_val, val_score, primary.STAGE1_GRID)
            train_2, (val_2, test_2) = revision.standardize_splits(x_train[train_errors], x_val, x_test)
            phone_labels = np.asarray(obs_train)[train_errors]
            vocabulary = sorted(set(phone_labels))
            encoded = {label: i for i, label in enumerate(vocabulary)}
            ids = [encoded[label] for label in phone_labels]
            model = LogisticRegression(**manifest["stage2"])
            model.fit(train_2, ids)
            posterior = model.predict_proba(np.vstack([val_2, test_2]))
            labels = np.asarray(vocabulary)[posterior.argmax(axis=1)]
            confidence = posterior.max(axis=1)
            n_val = len(y_val)
            cutoff = primary.select_routing_threshold(
                val_score, threshold, y_val, np.asarray(canonical_val), np.asarray(obs_val),
                labels[:n_val], confidence[:n_val],
            )
            candidate = Path(temp) / fold["test_file"]
            primary.write_predictions(candidate, test_keys, y_test, canonical_test, obs_test, test_score, threshold,
                                      labels[n_val:], confidence[n_val:], cutoff)
            archived = args.predictions / fold["test_file"]
            require(digest(archived) == fold["test_sha256"], f"Original prediction hash mismatch: {test_speaker}")
            exact_csv = gzip.decompress(candidate.read_bytes()) == gzip.decompress(archived.read_bytes())
            max_difference, unequal = compare_test_records(candidate, archived)
            agrees = not unequal and max(max_difference.values()) <= 1e-10
            print(f"{test_speaker}: Stage 2 iterations {model.n_iter_.max()} vs {fold['lr_iterations']}; "
                  f"cutoff {cutoff} vs {fold['p4b_threshold']}; test exact CSV={exact_csv}; "
                  f"max score differences={max_difference}; other differences={unequal}", flush=True)
            validation = args.output_dir / f"fold_{test_speaker}_validation.csv.gz"
            primary.write_predictions(validation, val_keys, y_val, canonical_val, obs_val, val_score, threshold,
                                      labels[:n_val], confidence[:n_val], cutoff)
            results.append({
                "test_speaker": test_speaker, "validation_speaker": val_speaker, "validation_file": validation.name,
                "validation_rows": n_val, "validation_sha256": digest(validation),
                "archived_fresh_test_sha256": fold["test_sha256"], "fresh_test_csv_byte_match": exact_csv,
                "fresh_test_max_score_difference": max_difference, "fresh_test_other_column_differences": unequal,
                "fresh_test_verified": agrees, "stage1_threshold": threshold, "p4b_threshold": cutoff,
                "replay_lr_iterations": int(model.n_iter_.max()),
            })
            print(f"{test_speaker}: {n_val} validation targets exported for this replay", flush=True)
    summary = {
        "scope": "Replay validation; evidence for the original fresh refit only when fresh_test_verified is true",
        "original_manifest_sha256": digest(args.predictions / "fold_manifest.json"), "replay_producer_sha256": digest(Path(__file__)),
        "device": torch.cuda.get_device_name(device),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "sklearn": primary.sklearn.__version__},
        "folds": results,
    }
    (args.output_dir / "validation_replay_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
