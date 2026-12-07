"""Verify the one recoverable original Stage 2 checkpoint on its original held-out fold."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


def load_legacy(path):
    spec = importlib.util.spec_from_file_location("legacy_stage2", path)
    if not spec or not spec.loader:
        raise RuntimeError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_checkpoint(path):
    safe = {
        "numpy.core.multiarray._reconstruct": np._core.multiarray._reconstruct,
        "numpy._core.multiarray._reconstruct": np._core.multiarray._reconstruct,
        "numpy.ndarray": np.ndarray,
        "numpy.dtype": np.dtype,
    }
    declared = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    if not declared.issubset(safe):
        raise ValueError(f"Unexpected checkpoint globals: {declared - set(safe)}")
    with torch.serialization.safe_globals(
        [(safe[name], name) for name in declared] + [type(np.dtype(np.float32)), type(np.dtype(np.float64))]
    ):
        return torch.load(path, map_location="cpu", weights_only=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-script", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--details", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--stage1-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    stage2 = load_legacy(a.legacy_script)
    stage1 = stage2.load_stage1_module()
    ck = load_checkpoint(a.checkpoint)
    report = ck["report"]
    if report["fold_id"] != "test_TLV":
        raise ValueError("Expected previously identified TLV checkpoint")
    test = stage1.collect_rows(stage1.load_details(a.details), report["test_speakers"])
    cache = stage1.load_json(a.cache)
    index = stage1.build_cache_index(cache)
    features, _, records = stage1.vectorize(
        test, cache, index, ck["phones"], ck["sa_attrs"], ck["feature_set"], ck["train_feature_stats"]
    )
    assert len(records) == 5161
    net = stage2.ObservedPhoneMLP(features.shape[1], len(ck["id_to_label"]))
    net.load_state_dict(ck["model"])
    predictions, probs = stage2.predict_labels(net, (features - ck["mean"]) / ck["std"], ck["id_to_label"])
    gold_indices = [i for i, row in enumerate(records) if row["human_op"] != "match"]
    expected = report["evaluation_modes"]["strict_all"]
    gates = stage2.load_stage1_predictions(
        a.stage1_root / report["fold_id"] / "source_only" / ck["feature_set"] / "test_predictions.csv"
    )
    assert set(gates) == {stage2.row_key(row) for row in records}
    oracle = stage2.oracle_metrics(
        [records[i] for i in gold_indices], [predictions[i] for i in gold_indices],
        probs[gold_indices], ck["label_to_id"]
    )
    cascade = stage2.end_to_end_counts(records, [gates[stage2.row_key(row)] for row in records], predictions)
    assert oracle == expected["oracle_on_true_error_segments"], (oracle, expected["oracle_on_true_error_segments"])
    assert cascade == expected["end_to_end_stage1_stage2"], (cascade, expected["end_to_end_stage1_stage2"])
    result = {
        "original_checkpoint": str(a.checkpoint),
        "torch": torch.__version__,
        "fold": report["fold_id"],
        "training": report["training"],
        "oracle": oracle,
        "end_to_end": cascade,
    }
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
