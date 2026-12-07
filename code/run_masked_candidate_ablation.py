"""Replay the 40 archived cautious F-STR prompts with the CTC candidate list omitted."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from run_option_b_llm_audit import (
    HFLocalBackend, MODEL_ID, MODEL_REVISION, build_user_prompt, package_versions,
    read_jsonl, reject_reference_keys, sha256_text, write_atomically,
)

CONDITION = "C3_Structured_Evidence_P4b"


def masked_payload(original):
    payload = copy.deepcopy(original)
    candidates = payload["acoustic_phonetic_evidence"].pop("ctc_top3_posteriors")
    if not candidates or payload["routing_policy_p4b"] != "cautious_hint":
        raise ValueError("Expected a nonempty candidate list on a cautious route")
    reject_reference_keys(payload)
    return payload


def controls(args):
    archived = read_jsonl(args.baseline)
    if len(archived) != 360 or len({(r["condition"], r["item_id"]) for r in archived}) != 360:
        raise ValueError("Expected 360 unique archived pipeline-item responses")
    rows = [r for r in archived if r["condition"] == CONDITION and r["route_p4b"] == "cautious_hint"]
    if len(rows) != 40 or any(r["model_revision"] != MODEL_REVISION for r in rows):
        raise ValueError("Expected 40 cautious controls from the pinned snapshot")
    return rows


def generate(args, rows):
    import torch

    if args.masked.exists() or args.provenance.exists():
        raise FileExistsError("Use fresh output paths for the ablation")
    meta = json.loads(args.baseline_metadata.read_text(encoding="utf-8"))
    prompt = meta["system_prompt_verbatim"]
    if not (
        sha256_text(prompt) == meta["system_prompt_sha256"]
        and meta["requested_model"] == MODEL_ID
        and meta["model_revisions"] == [MODEL_REVISION]
        and meta["load_in_4bit"] is True
        and meta["quantization"] == "bitsandbytes_nf4_4bit_double_quant_bf16_compute"
        and meta["do_sample"] is False
        and meta["max_new_tokens"] == 260
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("The archived pinned NF4/BF16 greedy configuration is required")

    runner = HFLocalBackend(MODEL_ID, meta["max_new_tokens"], True, str(args.snapshot), MODEL_REVISION)
    for row in rows:
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": build_user_prompt(row["input_payload"])},
        ]
        serialized = runner.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokens = runner.tokenizer(serialized, return_tensors="pt").input_ids.shape[-1]
        if tokens != row["prompt_tokens"]:
            raise ValueError(f"Archived control prompt token count does not match: {row['item_id']}")

    generated = []
    for row in rows:
        payload = masked_payload(row["input_payload"])
        user_prompt = build_user_prompt(payload)
        response, output_meta = runner.generate(prompt, user_prompt)
        generated.append({
            "item_id": row["item_id"], "input_payload": payload, "raw_response": response,
            "user_prompt_sha256": sha256_text(user_prompt), **output_meta,
        })
        print(f"{row['item_id']}: {output_meta['completion_tokens']} completion tokens", flush=True)

    write_atomically(args.masked, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in generated))
    provenance = {
        "design": "Post-hoc exploratory, paired against the archived 40 F-STR cautious controls",
        "changed_field": "acoustic_phonetic_evidence.ctc_top3_posteriors (removed)",
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "baseline_metadata_sha256": hashlib.sha256(args.baseline_metadata.read_bytes()).hexdigest(),
        "masked_sha256": hashlib.sha256(args.masked.read_bytes()).hexdigest(),
        "system_prompt_sha256": meta["system_prompt_sha256"],
        "historical_control_prompt_token_counts_matched": len(rows),
        "model": MODEL_ID, "do_sample": False, "max_new_tokens": 260,
        "quantization": meta["quantization"],
        "package_versions": package_versions(("torch", "transformers", "bitsandbytes", "accelerate")),
        **runner.provenance,
    }
    write_atomically(args.provenance, json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")


def evaluate(args, rows):
    import numpy as np
    from evaluate_option_b_automated_audit import evaluate_record, mcnemar_exact, paired_bootstrap_ci_pp, write_csv

    masked = read_jsonl(args.masked)
    if len(masked) != 40 or {r["item_id"] for r in masked} != {r["item_id"] for r in rows}:
        raise ValueError("Masked results do not cover the exact cautious cohort")
    by_id = {r["item_id"]: r for r in masked}
    paired = []
    metrics = {
        "selected_route_lexical_or_structured_label_flag": "m7_rule_unsup_any",
        "joint_structured_and_selected_lexical_compliance": "m10b_joint_struct_lex_ok",
        "structured_field_routing_compliance": "m10a_struct_route_ok",
        "uncertainty_marker": "m12_hedge_present",
        "strict_json_validity": "m1_json",
    }
    for raw in rows:
        treatment = by_id[raw["item_id"]]
        if treatment["input_payload"] != masked_payload(raw["input_payload"]):
            raise ValueError(f"Unexpected payload difference: {raw['item_id']}")
        baseline = {**raw, "pipeline": "F-STR"}
        intervention = {**baseline, **treatment}
        a, b = evaluate_record(baseline), evaluate_record(intervention)
        paired.append({
            "item_id": raw["item_id"], "speaker_id": raw["speaker_id"], "stratum": raw["stratum"],
            **{f"archived_{label}": a[key] for label, key in metrics.items()},
            **{f"masked_{label}": b[key] for label, key in metrics.items()},
        })
    summary = []
    for label in metrics:
        a = np.array([r[f"archived_{label}"] for r in paired])
        b = np.array([r[f"masked_{label}"] for r in paired])
        n10, n01, p = mcnemar_exact(a, b)
        lo, hi = paired_bootstrap_ci_pp(b, a)
        clo, chi = paired_bootstrap_ci_pp(b, a, [r["speaker_id"] for r in paired])
        summary.append({
            "metric": label, "n_pairs": len(a), "archived_n": int(a.sum()), "masked_n": int(b.sum()),
            "archived_only_n": n10, "masked_only_n": n01, "masked_minus_archived_pp": round(100 * (b - a).mean(), 8),
            "paired_item_ci95_lo_pp": round(lo, 8), "paired_item_ci95_hi_pp": round(hi, 8),
            "paired_speaker_ci95_lo_pp": round(clo, 8), "paired_speaker_ci95_hi_pp": round(chi, 8),
            "exact_p_nominal": round(p, 12),
        })
    write_csv(args.results / "masked_candidate_pairs.csv", paired)
    write_csv(args.results / "masked_candidate_summary.csv", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--masked", type=Path, required=True)
    parser.add_argument("--baseline-metadata", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.snapshot:
        if not (args.provenance and args.baseline_metadata):
            parser.error("Generation requires --baseline-metadata and --provenance")
        generate(args, controls(args))
    if args.results:
        evaluate(args, controls(args))
    if not (args.results or args.snapshot):
        parser.error("Choose --snapshot for generation or --results for cached evaluation")


if __name__ == "__main__":
    main()
