"""Generate the prospective version of the 120-item feedback-audit outputs.

The three conditions use one pinned model and one output schema. The evidence
available to the model and the conditions that trigger an intervention vary by
pipeline. Historical payloads can be reconstructed for validation without
altering or regenerating the archived responses.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import time
from importlib.metadata import PackageNotFoundError, version
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "feedback_audit"
MANIFEST_CSV = AUDIT_DIR / "audit_120_records_manifest.csv"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
ARCHIVED_PAYLOAD_SCHEMA = "option-b-v2"
PAYLOAD_SCHEMA = "option-b-v3"
RUN_FORMAT = 1

CONDITIONS = (
    "C1_Transcript_Only",
    "C2_Raw_Phone_CTC",
    "C3_Structured_Evidence_P4b",
)

FORBIDDEN_PROMPT_KEYS = {
    "human_op",
    "human_ref_label",
    "y_error",
    "raw_textgrid_label",
    "stratum",
}

REQUIRED_JSON_KEYS = (
    "claimed_target_phone",
    "claimed_status",
    "claimed_observed_phone",
    "diagnosis",
    "correction_steps",
)

VALID_STATUSES = {"match", "substitution", "deletion", "uncertain"}

IPA_TO_READABLE = {
    "<delete>": "<delete> (omitted/unreleased)",
    "aj": "/aɪ/ (AY)", "aw": "/aʊ/ (AW)", "b": "/b/ (B)", "d": "/d/ (D)",
    "dʒ": "/dʒ/ (JH)", "ej": "/eɪ/ (EY)", "err": "generic distortion (err)",
    "f": "/f/ (F)", "g": "/g/ (G)", "h": "/h/ (HH)", "i": "/iː/ (IY)",
    "j": "/j/ (Y)", "k": "/k/ (K)", "l": "/l/ (L)", "m": "/m/ (M)",
    "n": "/n/ (N)", "ow": "/oʊ/ (OW)", "p": "/p/ (P)", "r": "/ɹ/ (R)",
    "s": "/s/ (S)", "t": "/t/ (T)", "tʃ": "/tʃ/ (CH)", "u": "/uː/ (UW)",
    "v": "/v/ (V)", "w": "/w/ (W)", "z": "/z/ (Z)", "æ": "/æ/ (AE)",
    "ð": "/ð/ (DH)", "ŋ": "/ŋ/ (NG)", "ɑ": "/ɑː/ (AA)", "ɔ": "/ɔː/ (AO)",
    "ɔj": "/ɔɪ/ (OY)", "ə": "/ə/ (AH/schwa)", "ɛ": "/ɛ/ (EH)", "ɪ": "/ɪ/ (IH)",
    "ɾ": "/ɾ/ (flap)", "ʃ": "/ʃ/ (SH)", "ʊ": "/ʊ/ (UH)", "ʒ": "/ʒ/ (ZH)",
    "θ": "/θ/ (TH)", "AX": "/ə/ (AX)", "ERR": "/ɝ/ (ER)",
}


def fmt_phone(sym: str) -> str:
    if not sym:
        return ""
    return IPA_TO_READABLE.get(sym, f"/{sym}/")


SYSTEM_PROMPT = """You are an English pronunciation feedback renderer operating in a controlled scientific audit.

Output contract (STRICT — return PURE JSON ONLY, no markdown fences, no text outside JSON):
{
  "claimed_target_phone": "<exact string from canonical_target_code>",
  "claimed_status": "match | substitution | deletion | uncertain",
  "claimed_observed_phone": "<exact normalized code from input, '<delete>', or null>",
  "diagnosis": "<1-2 concise plain-English sentences, <= 40 words>",
  "correction_steps": ["<short step <= 20 words>", "<short step <= 20 words>"]
}

Strict evidence-grounding rules (identical accountability across all modes):
1. Copy canonical_target_code verbatim into claimed_target_phone. NEVER invent numeric measurements or observed phone symbols absent from the JSON input.
2. Follow the provided input_mode strictly:
   - input_mode = "transcript_only": Only prompt text, target word, canonical target phone, and time span are provided (no acoustic evidence). Because learner audio is unavailable, do NOT fabricate an observed error phone; set claimed_status to "uncertain", claimed_observed_phone to null, state in diagnosis that acoustic verification is unavailable, and set correction_steps to [].
   - input_mode = "raw_phone_ctc": Rely strictly on raw_ctc_predicted_code, raw_ctc_mismatch_flag, and CTC posteriors:
       * If raw_ctc_mismatch_flag is false: set claimed_status to "match", claimed_observed_phone to null, give a brief no-issue confirmation in diagnosis, and set correction_steps to [].
       * If raw_ctc_mismatch_flag is true: set claimed_status to "substitution", set claimed_observed_phone to raw_ctc_predicted_code, explain the target-vs.-predicted contrast in diagnosis, and provide 2 concise correction_steps.
   - input_mode = "structured_evidence_p4b": Obey routing_policy_p4b strictly:
       * "none": set claimed_status to "match", claimed_observed_phone to null, give a brief no-issue confirmation in diagnosis, and set correction_steps to [].
       * "cautious_hint": set claimed_status to "uncertain", claimed_observed_phone to null (do NOT assert a specific substituted phone), explicitly state in diagnosis that acoustic evidence is borderline or uncertain, and provide 1-2 brief, gentle self-check correction_steps focused on the canonical target sound.
       * "basic_deletion": set claimed_status to "deletion", claimed_observed_phone to "<delete>", state in diagnosis that the target sound appears very brief, weak, or omitted, and provide 2 concise correction_steps to articulate and release the target sound clearly.
       * "articulatory": set claimed_status to "substitution", claimed_observed_phone to stage2_diagnosis.predicted_observed_code, explain the target-vs.-observed contrast grounded in the provided evidence in diagnosis, and provide 2 concise articulatory correction_steps."""


def build_condition_payload(
    row: dict[str, str], condition: str, *, schema: str = ARCHIVED_PAYLOAD_SCHEMA
) -> dict[str, Any]:
    """Rebuild the historical payload or construct the versioned prospective payload."""
    if schema not in (ARCHIVED_PAYLOAD_SCHEMA, PAYLOAD_SCHEMA):
        raise ValueError(f"Unknown payload schema: {schema}")
    base = {
        "prompt_sentence": row["prompt_text"],
        "target_word": row["word"],
        "canonical_target_code": row["canonical_target"],
        "canonical_target_display": fmt_phone(row["canonical_target"]),
        "segment_span_sec": f"{row['start_s']}-{row['end_s']}",
    }

    if condition == "C1_Transcript_Only":
        payload: dict[str, Any] = {
            "input_mode": "transcript_only",
            **base,
            "acoustic_evidence": None,
        }
    elif condition == "C2_Raw_Phone_CTC":
        payload = {
            "input_mode": "raw_phone_ctc",
            **base,
            "raw_ctc_predicted_code": row["raw_ctc_label"],
            "raw_ctc_predicted_display": fmt_phone(row["raw_ctc_label"]),
            "raw_ctc_mismatch_flag": bool(int(row["raw_ctc_flagged"])),
            "ctc_target_phone_posterior": float(row["ctc_target_prob"]),
            "ctc_top3_posteriors": row["ctc_top3_posteriors"],
        }
    elif condition == "C3_Structured_Evidence_P4b":
        route = row["route_p4b"]
        if route not in {"none", "cautious_hint", "basic_deletion", "articulatory"}:
            raise ValueError(f"Unknown P4b route: {route}")
        s1_score = float(row["s1_score"])
        tf = float(row["fold_tf"])
        s1_flagged = bool(int(row["s1_flagged"]))
        if route in ("articulatory", "basic_deletion"):
            if not s1_flagged:
                raise ValueError("A specific route requires Stage 1 to flag the record")
            s2_block: dict[str, Any] = {
                "invoked": True,
                "predicted_observed_code": row["s2_pred_label"],
                "predicted_observed_display": fmt_phone(row["s2_pred_label"]),
                "stage2_max_score": float(row["s2_max_score"]),
                "fold_stage2_threshold": float(row["p4b_tau"]),
            }
        elif route == "cautious_hint":
            reason = (
                "borderline_stage1_score"
                if not s1_flagged
                else "stage2_guard_diverted_low_confidence_or_ambiguous_label"
            )
            s2_block = {
                "invoked": s1_flagged,
                "predicted_observed_code": None,
                "guard_status": reason,
            }
        else:
            s2_block = {
                "invoked": False,
                "predicted_observed_code": None,
                "guard_status": "below_borderline_band_no_error_flagged",
            }

        payload = {
            "input_mode": "structured_evidence_p4b",
            **base,
            "acoustic_phonetic_evidence": {
                "duration_ms": float(row["duration_ms"]),
                "duration_utterance_ratio": float(row["duration_utt_ratio"]),
                "relative_energy_ratio": float(row["energy_ratio"]),
                "ctc_target_posterior": float(row["ctc_target_prob"]),
                "ctc_top3_posteriors": row["ctc_top3_posteriors"],
                "sa_expected_match_score": float(row["sa_expected_match"]),
                "top_speech_attributes": row["top_sa_attributes"],
            },
            "stage1_detection": {
                ("error_probability" if schema == ARCHIVED_PAYLOAD_SCHEMA else "uncalibrated_error_score"): s1_score,
                "fold_threshold_tf": tf,
                "stage1_flagged": s1_flagged,
            },
            "stage2_diagnosis": s2_block,
            "routing_policy_p4b": route,
        }
    else:
        raise ValueError(f"Unknown condition: {condition}")

    reject_reference_keys(payload)
    return payload


def build_user_prompt(payload: dict[str, Any]) -> str:
    return (
        "Generate structured pronunciation feedback strictly from the JSON input below. "
        "Return pure JSON with exact keys: claimed_target_phone, claimed_status, "
        "claimed_observed_phone, diagnosis, correction_steps.\n\n"
        f"INPUT_JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def reject_reference_keys(value: Any) -> None:
    """Check every serialized key, including objects nested inside lists."""
    if isinstance(value, dict):
        forbidden = FORBIDDEN_PROMPT_KEYS.intersection(value)
        if forbidden:
            raise ValueError(f"Reference keys in conditioning payload: {sorted(forbidden)}")
        for child in value.values():
            reject_reference_keys(child)
    elif isinstance(value, list):
        for child in value:
            reject_reference_keys(child)


def strict_json_loads(text: str) -> Any:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("Duplicate JSON object key")
        return value

    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-JSON constant: {value}")

    return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)


def parse_structured_response(raw_text: str) -> tuple[dict[str, Any], bool, bool]:
    """Return verbatim validated fields, strict JSON object validity, and schema validity."""
    empty = {
        "claimed_target_phone": None,
        "claimed_status": None,
        "claimed_observed_phone": None,
        "diagnosis": "",
        "correction_steps": [],
    }
    try:
        obj = strict_json_loads(raw_text)
    except (TypeError, ValueError):
        return empty, False, False
    if not isinstance(obj, dict):
        return empty, False, False

    schema_ok = (
        set(obj) == set(REQUIRED_JSON_KEYS)
        and isinstance(obj["claimed_target_phone"], str)
        and bool(obj["claimed_target_phone"].strip())
        and isinstance(obj["claimed_status"], str)
        and obj["claimed_status"] in VALID_STATUSES
        and (obj["claimed_observed_phone"] is None or isinstance(obj["claimed_observed_phone"], str))
        and isinstance(obj["diagnosis"], str)
        and isinstance(obj["correction_steps"], list)
        and all(isinstance(step, str) for step in obj["correction_steps"])
    )
    return (obj if schema_ok else empty), True, schema_ok


RECORD_TEXT_FIELDS = (
    "item_id", "stratum", "speaker_id", "l1", "sample_id", "word",
    "canonical_target", "human_op", "human_ref_label", "raw_ctc_label",
    "s2_pred_label", "route_p4b",
)
RECORD_INTEGER_FIELDS = ("index", "y_error", "raw_ctc_flagged", "s1_flagged")


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["item_id"]: row for row in rows}
    utterances = {(row["speaker_id"], row["sample_id"]) for row in rows}
    if len(rows) != 120 or len(by_id) != 120 or len(utterances) != 120:
        raise ValueError("Expected 120 unique audit items from 120 distinct utterances")
    return by_id


def audit_record_fields(row: dict[str, str]) -> dict[str, str | int]:
    return {
        **{key: row[key] for key in RECORD_TEXT_FIELDS},
        **{key: int(row[key]) for key in RECORD_INTEGER_FIELDS},
    }


def check_saved_record(
    record: dict[str, Any],
    manifest: dict[str, dict[str, str]],
    schema: str,
) -> tuple[str, str]:
    item, condition = record["item_id"], record["condition"]
    if item not in manifest or condition not in CONDITIONS:
        raise ValueError(f"Unknown item/condition: {(item, condition)}")
    row = manifest[item]
    payload = record["input_payload"]
    reject_reference_keys(payload)
    expected = build_condition_payload(row, condition, schema=schema)
    # Compare serialized JSON so bool/int or numeric/string substitutions cannot pass.
    if json.dumps(payload, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"Payload differs from manifest and condition contract: {(item, condition)}")
    for key, value in audit_record_fields(row).items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f"Archive field {key} differs from manifest: {(item, condition)}")
    return item, condition


def validate_record_set(
    records: list[dict[str, Any]],
    manifest: dict[str, dict[str, str]],
    schema: str,
    *,
    complete: bool,
) -> dict[tuple[str, str], dict[str, Any]]:
    seen = {}
    for record in records:
        key = check_saved_record(record, manifest, schema)
        if key in seen:
            raise ValueError(f"Duplicate item/condition pair: {key}")
        seen[key] = record
    if complete and len(seen) != len(manifest) * len(CONDITIONS):
        raise ValueError(f"Incomplete item/condition pairs: {len(seen)}")
    return seen


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as handle:
        return [strict_json_loads(line) for line in handle if line.strip()]


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_atomically(path: Path, content: str) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


class HFLocalBackend:
    """Frozen open-weights Hugging Face causal LM runner (deterministic greedy decoding)."""

    def __init__(
        self,
        model_id: str,
        max_new_tokens: int = 260,
        load_in_4bit: bool = False,
        local_snapshot: str | None = None,
        revision: str = MODEL_REVISION,
    ) -> None:
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else (
            torch.float16 if self.device == "cuda" else torch.float32
        )
        if load_in_4bit and self.device != "cuda":
            raise RuntimeError("The configured NF4 backend requires CUDA")
        source_path = local_snapshot if local_snapshot else model_id
        local_only = bool(local_snapshot)
        if local_snapshot and Path(local_snapshot).resolve().name.lower() != revision:
            raise ValueError("The local Hugging Face snapshot directory must name the pinned commit")
        download_revision = {} if local_only else {"revision": revision}
        prec_str = "bitsandbytes-nf4-4bit (bf16 compute)" if load_in_4bit else str(dtype)
        print(f"[HF Local] Loading frozen model '{model_id}' from '{source_path}' on {self.device} ({prec_str})...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            source_path, local_files_only=local_only, **download_revision
        )
        load_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "local_files_only": local_only,
            **download_revision,
        }
        if load_in_4bit and self.device == "cuda":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = {"": 0}
        else:
            load_kwargs["dtype"] = dtype

        self.model = AutoModelForCausalLM.from_pretrained(source_path, **load_kwargs)
        if not load_in_4bit:
            self.model.to(self.device)
        self.model.eval()
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.first_device = next(self.model.parameters()).device

        commit_hash = getattr(self.model.config, "_commit_hash", None)
        if not commit_hash and local_snapshot:
            cand = Path(local_snapshot).name
            if len(cand) == 40 and all(c in "0123456789abcdef" for c in cand.lower()):
                commit_hash = cand
        if commit_hash != revision:
            raise ValueError(f"Resolved model revision {commit_hash!r} differs from pinned revision {revision}")
        self.commit_hash = revision
        self.provenance = {
            "model_revision": self.commit_hash,
            "tokenizer_revision": revision,
            "tokenizer_class": type(self.tokenizer).__name__,
            "chat_template_sha256": sha256_text(json.dumps(self.tokenizer.chat_template, sort_keys=True)),
            "generation_config_sha256": sha256_text(self.model.generation_config.to_json_string()),
            "device": torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu",
            "cuda_version": torch.version.cuda,
            "compute_dtype": str(dtype),
        }
        vram_mb = round(torch.cuda.memory_allocated() / (1024 ** 2), 1) if self.device == "cuda" else 0.0
        print(f"[HF Local] Loaded! commit_hash={self.commit_hash} | precision={prec_str} | VRAM={vram_mb} MB", flush=True)

    def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_txt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_txt, return_tensors="pt").to(self.first_device)
        in_len = int(inputs["input_ids"].shape[-1])
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        gen_ids = out[0][in_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        meta = {
            "prompt_tokens": in_len,
            "completion_tokens": int(len(gen_ids)),
            "latency_ms": dt_ms,
            "resolved_model": self.model_id,
            "model_revision": self.commit_hash,
        }
        return text, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 120-record 3-condition frozen-LLM audit generator")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_CSV)
    parser.add_argument("--backend", choices=["dry_run", "hf_local"], default="hf_local")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=None, help="Pinned 40-character commit for a different model")
    parser.add_argument("--local-snapshot", default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=260)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-prefix", default="option_b_v3_120")
    parser.add_argument("--out-dir", type=Path, default=AUDIT_DIR)
    args = parser.parse_args()

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.out_prefix):
        parser.error("--out-prefix must be a filename prefix")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.revision is None and args.model == MODEL_ID:
        args.revision = MODEL_REVISION
    if args.backend == "hf_local" and not re.fullmatch(r"[a-f0-9]{40}", args.revision or ""):
        parser.error("--revision must be a pinned 40-character commit")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock = args.out_dir / f"{args.out_prefix}.lock"
    with lock.open("x"):
        pass
    try:
        generate_audit(args)
    finally:
        lock.unlink()


def package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def generate_audit(args: argparse.Namespace) -> None:
    manifest_bytes = args.manifest.read_bytes()
    manifest = read_manifest(args.manifest)
    if manifest_bytes != args.manifest.read_bytes():
        raise ValueError("Manifest changed during loading")
    jsonl_path = args.out_dir / f"{args.out_prefix}_outputs.jsonl"
    csv_path = args.out_dir / f"{args.out_prefix}_outputs.csv"
    meta_json = args.out_dir / f"{args.out_prefix}_run_metadata.json"

    if args.resume:
        if not meta_json.is_file():
            raise ValueError("Resume requires an existing versioned run metadata file")
    elif any(path.exists() for path in (jsonl_path, csv_path, meta_json)):
        raise FileExistsError("Output already exists. Use a new prefix or --resume for a matching versioned run")

    prompts = {
        (item, condition): build_condition_payload(row, condition, schema=PAYLOAD_SCHEMA)
        for item, row in manifest.items()
        for condition in CONDITIONS
    }
    serialized_messages = [
        [item, condition, SYSTEM_PROMPT, build_user_prompt(payload)]
        for (item, condition), payload in prompts.items()
    ]
    config = {
        "run_format": RUN_FORMAT,
        "payload_schema": PAYLOAD_SCHEMA,
        "backend": args.backend,
        "requested_model": args.model,
        "requested_revision": args.revision,
        "local_snapshot": str(Path(args.local_snapshot).resolve()) if args.local_snapshot else None,
        "load_in_4bit": args.load_in_4bit,
        "quantization": "bitsandbytes_nf4_4bit_double_quant" if args.load_in_4bit else "native_precision",
        "do_sample": False,
        "max_new_tokens": args.max_new_tokens,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "serialized_messages_sha256": sha256_text(json.dumps(serialized_messages, ensure_ascii=False)),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "packages": package_versions(("torch", "transformers", "tokenizers", "bitsandbytes", "accelerate")),
    }
    existing = {}
    metadata = None
    if args.resume:
        metadata = strict_json_loads(meta_json.read_text(encoding="utf-8"))
        if metadata.get("immutable_config") != config:
            raise ValueError("Resume configuration does not match the existing run")
        if jsonl_path.exists():
            existing = validate_record_set(
                read_jsonl(jsonl_path), manifest, PAYLOAD_SCHEMA, complete=False
            )
        print(f"[Resume] Loaded {len(existing)} entries", flush=True)

    runner = None
    if args.backend == "hf_local":
        runner = HFLocalBackend(
            args.model,
            max_new_tokens=args.max_new_tokens,
            load_in_4bit=args.load_in_4bit,
            local_snapshot=args.local_snapshot,
            revision=args.revision,
        )
    runtime = runner.provenance if runner else {"device": "dry_run", "model_revision": "none"}
    if metadata is None:
        metadata = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "immutable_config": config,
            "runtime": runtime,
            "system_prompt_verbatim": SYSTEM_PROMPT,
        }
        write_atomically(meta_json, json.dumps(metadata, ensure_ascii=False, indent=2))
    elif metadata["runtime"] != runtime:
        raise ValueError("Resume model, tokenizer, or runtime differs from the existing run")

    for rec in existing.values():
        resolved_model = args.model if runner else "dry_run"
        if rec.get("resolved_model") != resolved_model or rec.get("model_revision") != runtime["model_revision"]:
            raise ValueError("Saved output has a different model or model revision")
        if rec.get("payload_schema") != PAYLOAD_SCHEMA:
            raise ValueError("Saved output has a different payload schema")
        parsed, strict_ok, schema_ok = parse_structured_response(rec.get("raw_response"))
        if rec.get("strict_json_ok") != strict_ok or rec.get("schema_ok") != schema_ok or any(
            rec.get(key) != value for key, value in parsed.items()
        ):
            raise ValueError("Saved parsed fields differ from the raw response")

    manifest_rows = list(manifest.values())
    all_records: list[dict[str, Any]] = []
    total_calls = len(manifest_rows) * len(CONDITIONS)
    done = 0
    t0 = time.perf_counter()

    for mrow in manifest_rows:
        iid = mrow["item_id"]
        for cond in CONDITIONS:
            key = (iid, cond)
            payload = prompts[key]
            user_prompt = build_user_prompt(payload)
            if key in existing:
                rec = existing[key]
            else:
                if args.backend == "dry_run":
                    raw_text = json.dumps({
                        "claimed_target_phone": mrow["canonical_target"],
                        "claimed_status": "uncertain",
                        "claimed_observed_phone": None,
                        "diagnosis": "Dry run test.",
                        "correction_steps": [],
                    })
                    meta = {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0, "resolved_model": "dry_run", "model_revision": "none"}
                else:
                    assert runner is not None
                    raw_text, meta = runner.generate(SYSTEM_PROMPT, user_prompt)

                parsed, strict_ok, schema_ok = parse_structured_response(raw_text)
                rec = {
                    **audit_record_fields(mrow),
                    "condition": cond,
                    "payload_schema": PAYLOAD_SCHEMA,
                    "input_payload": payload,
                    "raw_response": raw_text,
                    "strict_json_ok": strict_ok,
                    "schema_ok": schema_ok,
                    **parsed,
                    **meta,
                }
                existing[key] = rec

            all_records.append(rec)
            done += 1
            if done % 6 == 0 or done == total_calls:
                write_atomically(jsonl_path, "".join(
                    json.dumps(existing[key], ensure_ascii=False) + "\n"
                    for key in prompts if key in existing
                ))
                el = time.perf_counter() - t0
                eta = (total_calls - done) / max(done / max(el, 1e-6), 1e-6) / 60.0
                print(
                    f"  Progress: {done:3d}/{total_calls} ({100.0*done/total_calls:5.1f}%) | "
                    f"elapsed {el/60.0:4.1f}m | ETA {eta:4.1f}m | last_ms={rec['latency_ms']} | "
                    f"json={rec['strict_json_ok']} schema={rec['schema_ok']} status={rec['claimed_status']}",
                    flush=True,
                )

    flat_fields = [
        "item_id", "stratum", "speaker_id", "l1", "sample_id", "index", "word",
        "canonical_target", "human_op", "human_ref_label", "y_error", "raw_ctc_label",
        "raw_ctc_flagged", "s1_flagged", "s2_pred_label", "route_p4b", "condition",
        "strict_json_ok", "schema_ok", "claimed_target_phone", "claimed_status",
        "claimed_observed_phone", "diagnosis", "correction_steps_joined",
        "prompt_tokens", "completion_tokens", "latency_ms", "resolved_model", "model_revision",
    ]
    pending_csv = csv_path.with_suffix(".csv.tmp")
    with pending_csv.open("w", encoding="utf-8", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=flat_fields)
        w.writeheader()
        for r in all_records:
            out = {k: r.get(k, "") for k in flat_fields if k != "correction_steps_joined"}
            out["correction_steps_joined"] = " | ".join(r["correction_steps"])
            w.writerow(out)

    pending_csv.replace(csv_path)
    metadata["total_generations"] = len(all_records)
    write_atomically(meta_json, json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"\nSUCCESS: Saved {len(all_records)} structured outputs to {jsonl_path} & {csv_path}")


if __name__ == "__main__":
    main()
