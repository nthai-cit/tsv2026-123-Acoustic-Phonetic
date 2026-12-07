"""Run the MTAP evaluations from the cached, original data in this package."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from compare_stage2_refits import CONFIGURATIONS

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
DATA = ROOT / "data"
GATES = DATA / "models"
DETAILS = DATA / "eval_l2arctic_raw_regenerated_details.csv"
CACHE = DATA / "meta_classifier_feature_cache.raw_v1.json"
PROTOCOL = DATA / "protocols/l2arctic_frozen_source_vietnamese_raw_cache_v1.json"
STAGE2_SOURCE = "26_train_stage2_observed_phone_classifier.py"


def run(script, *args):
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "3")
    env.setdefault("MKL_NUM_THREADS", "3")
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(
        [sys.executable, "-B", str(CODE / script), *map(str, args)],
        cwd=ROOT,
        env=env,
        check=True,
    )


def audit(output, refits):
    stage1 = output / "stage1"
    matched = output / "stage2"
    run("audit_stage1_predictions.py", DATA, stage1)
    run("paired_speaker_sensitivity.py", stage1 / "fold_metrics.csv", stage1 / "paired_speaker_sensitivity.csv")
    run("audit_matched_diagnosis.py", "--stage1-root", GATES, "--stage2-root", refits / "c3_refit", "--output-dir", matched)
    run("audit_target_prior.py", "--protocol", PROTOCOL, "--details", DETAILS, "--matched-dir", matched)
    run("operation_sensitivity.py", "--matched-dir", matched)
    run("compare_stage2_refits.py", "--stage2-audit", refits, "--matched-dir", matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=[
            "audit",
            "verify-tlv",
            "refit-stage1",
            "refit-stage2",
            "revision-diagnostics",
            "revision-experiments",
            "revision-upgrades",
            "p0-p1-experiments",
            "unweighted-stage2-control",
            "p0-p2-final-audit",
            "full-final-verification",
            "raw-mfa-7spk-audit",
            "p1-final-polishes",
            "final-routing-and-profiling",
            "p0-final-checks",
            "boundary-perturbation",
            "revision-figures",
        ],
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--feature", choices=[*CONFIGURATIONS, "all"], default="all")
    parser.add_argument("--fold", choices=["test_TLV", "test_HQTV", "test_THV", "test_PNV"])
    parser.add_argument("--refits", type=Path, help="Audit a completed refit directory containing c0_refit through c3_refit")
    args = parser.parse_args()
    if args.task == "revision-diagnostics":
        run("run_revision_diagnostics.py")
        return
    if args.task == "revision-experiments":
        run("run_revision_experiments.py")
        return
    if args.task == "revision-upgrades":
        run("run_revision_upgrades.py")
        return
    if args.task == "p0-p1-experiments":
        run("run_p0_p1_experiments.py")
        return
    if args.task == "unweighted-stage2-control":
        run("run_unweighted_stage2_check.py")
        return
    if args.task == "p0-p2-final-audit":
        run("run_p0_p2_final_audit.py")
        return
    if args.task == "full-final-verification":
        run("run_full_final_verification.py")
        return
    if args.task == "raw-mfa-7spk-audit":
        run("run_raw_mfa_train_test_audit.py")
        return
    if args.task == "p1-final-polishes":
        run("run_p1_final_polishes.py")
        return
    if args.task == "final-routing-and-profiling":
        run("run_final_routing_and_profiling.py")
        return
    if args.task == "p0-final-checks":
        run("run_p0_final_checks.py")
        return
    if args.task == "boundary-perturbation":
        run("run_boundary_perturbation.py")
        return
    if args.task == "revision-figures":
        run("generate_revision_figures.py")
        return
    target = args.output_dir or ROOT / "runs" / (args.task + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    target = target.resolve()
    if target.exists():
        parser.error(f"Choose a new output directory: {target}")
    target.mkdir(parents=True)
    if args.task == "audit":
        audit(target, args.refits.resolve() if args.refits else ROOT / "evidence/stage2")
    elif args.task == "verify-tlv":
        run("verify_original_tlv_checkpoint.py", "--legacy-script", CODE / STAGE2_SOURCE,
            "--checkpoint", DATA / "original_checkpoints/stage2_C3_TLV.pt",
            "--details", DETAILS, "--cache", CACHE, "--stage1-root", GATES,
            "--output", target / "original_tlv_checkpoint_check.json")
    elif args.task == "refit-stage1":
        protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        folds = {
            row["fold_id"]: row for row in protocol["run_table"]
            if row["variant"] == "source_only" and (not args.fold or row["fold_id"] == args.fold)
        }
        features = CONFIGURATIONS if args.feature == "all" else [args.feature]
        for fold, row in folds.items():
            for feature in features:
                name = CONFIGURATIONS[feature]
                run("25_train_meta_mdd_classifier.py", "--details-csv", DETAILS, "--feature-cache", CACHE,
                    "--train-speakers", row["train_speakers"], "--validation-speakers", row["validation_speakers"],
                    "--test-speakers", row["test_speakers"], "--feature-set", name,
                    "--output-dir", target / fold / "source_only" / name, "--epochs", 80, "--seed", 13)
    else:
        options = ["--fold-id", args.fold] if args.fold else []
        features = CONFIGURATIONS if args.feature == "all" else [args.feature]
        for feature in features:
            run(STAGE2_SOURCE, "--protocol", PROTOCOL, "--details-csv", DETAILS,
                "--feature-cache", CACHE, "--stage1-models-root", GATES,
                "--output-dir", target / f"{feature}_refit", "--feature-set", CONFIGURATIONS[feature],
                "--epochs", 120, "--seed", 17, *options)
    print(f"Output: {target}")


if __name__ == "__main__":
    main()
