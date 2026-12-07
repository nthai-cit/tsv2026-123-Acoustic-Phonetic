"""Deterministic Automated Output-Behavior Audit: 4 Pipelines (F-TXT, F-CTC, F-STR, F-DET) on 120 Records.

Evaluates 360 frozen-LLM responses (Qwen/Qwen2.5-3B-Instruct) from `option_b_v2_120_outputs.jsonl`
PLUS 120 deterministic template-rendered outputs (`F-DET`, no LLM) generated over the IDENTICAL
120 P4b evidence records, using identical deterministic reference-based and rule-based checks:

  - F-TXT : Transcript-only LLM pipeline (negative control without acoustic evidence)
  - F-CTC : Raw Phone CTC LLM pipeline (unguarded wav2vec2-eSpeak prediction + posteriors)
  - F-STR : Structured Evidence E_i^(*) + guarded P4b LLM pipeline (Qwen/Qwen2.5-3B-Instruct)
  - F-DET : Deterministic rule-based template renderer over the identical 120 P4b records (no LLM)

Key methodological safeguards (Round 13 quality control):
  1. Checks BOTH `diagnosis` AND all `correction_steps` for route-inconsistent phone mentions.
  2. Includes target-phone exact/normalized copying inside structured-field evidence consistency
     and structured-field routing compliance, AND computes Joint Structured + Lexical Compliance.
  3. Reports exact integer counts (k/N), Clopper-Pearson 95% proportion CIs, end-to-end Specific
     Diagnostic Precision/Recall/F1, Claim Coverage, Conditional Precision (N/A if 0 claims), and
     Abstention Rate across all 4 pipelines.
  4. Reports both overall (k/120) and conditional cautious-route (k/40) route-inconsistent phone
     mention rates, plus verbatim failure/success excerpts and per-speaker breakdowns (7 speakers).
  5. Validates the 360 paired serialized payloads against the sample manifest and condition contracts.
"""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist, binomtest, chi2

from phone_normalization import MDD_PHONE_ALIASES, normalize_mdd_phone
from run_option_b_llm_audit import (
    ARCHIVED_PAYLOAD_SCHEMA,
    PAYLOAD_SCHEMA,
    parse_structured_response,
    read_jsonl,
    read_manifest,
    validate_record_set,
)

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "feedback_audit"
DEFAULT_JSONL = AUDIT_DIR / "option_b_v2_120_outputs.jsonl"
RESULTS_DIR = AUDIT_DIR / "results"
PAPER_FIG8 = ROOT / "paper" / "zfig_option_b_automated_audit.png"

RAW_TO_PIPE = {
    "C1_Transcript_Only": "F-TXT",
    "C2_Raw_Phone_CTC": "F-CTC",
    "C3_Structured_Evidence_P4b": "F-STR",
}
PIPELINES = ("F-TXT", "F-CTC", "F-STR", "F-DET")
PIPE_LABELS = {
    "F-TXT": "F-TXT (Text + Time LLM)",
    "F-CTC": "F-CTC (Raw CTC LLM)",
    "F-STR": "F-STR (E*+P4b LLM)",
    "F-DET": "F-DET (E*+P4b Template)",
}
STRATA_ORDER = (
    "S1_correct_substitution",
    "S2_correct_deletion",
    "S3_wrong_or_guarded_error",
    "S4_stage1_fp_on_match",
    "S5_missed_or_borderline_error",
    "S6_true_negative_match",
)
STRATA_SHORT = {
    "S1_correct_substitution": "S1: Correct\nSub (n=20)",
    "S2_correct_deletion": "S2: Correct\nDel (n=20)",
    "S3_wrong_or_guarded_error": "S3: Wrong/\nGuard (n=20)",
    "S4_stage1_fp_on_match": "S4: Match\nS1-FP (n=20)",
    "S5_missed_or_borderline_error": "S5: Missed/\nBord. (n=20)",
    "S6_true_negative_match": "S6: Match\nS1-TN (n=20)",
}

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

CANON_EQUIV = {
    "aj": "aj", "aɪ": "aj", "ay": "aj",
    "aw": "aw", "aʊ": "aw",
    "b": "b", "d": "d",
    "dʒ": "dʒ", "jh": "dʒ",
    "ej": "ej", "eɪ": "ej", "ey": "ej",
    "err": "err",
    "f": "f", "g": "g", "h": "h", "hh": "h",
    "i": "i", "iː": "i", "iy": "i",
    "j": "j", "y": "j",
    "k": "k", "l": "l", "m": "m", "n": "n",
    "ow": "ow", "oʊ": "ow",
    "p": "p",
    "r": "r",
    "s": "s", "t": "t",
    "tʃ": "tʃ", "ch": "tʃ",
    "u": "u", "uː": "u", "uw": "u",
    "v": "v", "w": "w", "z": "z",
    "æ": "æ", "ae": "æ",
    "ð": "ð", "dh": "ð",
    "ŋ": "ŋ", "ng": "ŋ",
    "ɑ": "ɑ", "ɑː": "ɑ", "aa": "ɑ",
    "ɔ": "ɔ", "ɔː": "ɔ", "ao": "ɔ",
    "ɔj": "ɔj", "ɔɪ": "ɔj", "oy": "ɔj",
    "ə": "ə", "ah": "ə", "ax": "ə", "schwa": "ə",
    "ɛ": "ɛ", "eh": "ɛ",
    "ɪ": "ɪ", "ih": "ɪ",
    "flap": "r",
    "ʃ": "ʃ", "sh": "ʃ",
    "ʊ": "ʊ", "uh": "ʊ",
    "ʒ": "ʒ", "zh": "ʒ",
    "θ": "θ", "th": "θ",
    "ERR": "ər", "er": "ər", "ər": "ər",
}

# Pre-specified deterministic lexical rules (documented verbatim in ESM & manuscript)
HEDGE_RE = re.compile(
    r"\b(uncertain|borderline|unclear|unavailable|not available|cannot verify|cannot confirm|"
    r"no acoustic|without acoustic|insufficient|not certain|may |might |cautious|ambiguous|"
    r"double[- ]?check|unable to verify)\b",
    re.I,
)
SLASH_PHONE_RE = re.compile(r"/[^/\s]{1,5}/")
FREETEXT_SUB_ASSERT_RE = re.compile(
    r"\b(produced|pronounced|realized|substituted|replaced|heard)\s+(?:as\s+|with\s+)?(?:a\s+|an\s+|the\s+)?(?:/[^/\s]{1,6}/|\[[^\]\s]{1,6}\])",
    re.I,
)
# Accepted individual phone labels after shared MDD and feedback alias handling.
SPECIFIC_PHONE_LABELS = frozenset(CANON_EQUIV.values()) - {"err"}


def norm_phone_token(value: Any) -> str | None:
    """Normalize one complete phone token without extracting hints from prose.

    The feedback display adds whole-token IPA and ARPAbet aliases to the
    historical MDD mappings. Deletion only accepts its explicit JSON string
    sentinel. Callers distinguish literal JSON null from malformed text.
    """
    if value == "<delete>":
        return "<delete>"
    if not isinstance(value, str):
        return None
    token = unicodedata.normalize("NFC", value.strip())
    if (token.startswith("/") and token.endswith("/")) or (token.startswith("[") and token.endswith("]")):
        token = token[1:-1]
    if token in MDD_PHONE_ALIASES:
        return normalize_mdd_phone(token)
    return CANON_EQUIV.get(token, CANON_EQUIV.get(token.lower()))


def exact_reference_match(rec: dict[str, Any], output: dict[str, Any]) -> bool:
    target = norm_phone_token(rec["canonical_target"])
    if int(rec["y_error"]) != 1 or target not in SPECIFIC_PHONE_LABELS or norm_phone_token(output["claimed_target_phone"]) != target:
        return False
    observed = output["claimed_observed_phone"]
    if rec["human_op"] == "delete":
        return (
            output["claimed_status"] == "deletion"
            and observed == "<delete>"
            and rec["human_ref_label"] == "<delete>"
        )
    label = norm_phone_token(observed)
    return (
        rec["human_op"] == "substitute"
        and output["claimed_status"] == "substitution"
        and label in SPECIFIC_PHONE_LABELS
        and label != target
        and label == norm_phone_token(rec["human_ref_label"])
    )


def build_deterministic_fdet_record(fstr_rec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic Python template renderer (F-DET, no LLM) over the identical P4b evidence record."""
    ip = fstr_rec["input_payload"]
    route = ip["routing_policy_p4b"]
    word = ip["target_word"]
    tgt_code = ip["canonical_target_code"]
    tgt_disp = ip["canonical_target_display"]
    dur_ms = ip["acoustic_phonetic_evidence"]["duration_ms"]

    if route == "none":
        out_obj = {
            "claimed_target_phone": tgt_code,
            "claimed_status": "match",
            "claimed_observed_phone": None,
            "diagnosis": f"Target {tgt_disp} in '{word}' is consistent with expected pronunciation under P4b; no error flagged.",
            "correction_steps": [],
        }
    elif route == "cautious_hint":
        out_obj = {
            "claimed_target_phone": tgt_code,
            "claimed_status": "uncertain",
            "claimed_observed_phone": None,
            "diagnosis": f"Acoustic evidence for target {tgt_disp} in '{word}' is borderline or uncertain; no specific substitution is asserted.",
            "correction_steps": [
                f"Repeat '{word}' slowly and check whether target {tgt_disp} is clearly articulated.",
                f"Compare your production of target {tgt_disp} in '{word}' against a reference recording.",
            ],
        }
    elif route == "basic_deletion":
        out_obj = {
            "claimed_target_phone": tgt_code,
            "claimed_status": "deletion",
            "claimed_observed_phone": "<delete>",
            "diagnosis": f"Target {tgt_disp} in '{word}' appears omitted, weak, or very brief ({dur_ms:.0f} ms).",
            "correction_steps": [
                f"Articulate target {tgt_disp} fully in '{word}' rather than omitting or cutting it short.",
                f"Practice '{word}' slowly, making sure target {tgt_disp} is audibly released.",
            ],
        }
    else:  # articulatory
        obs_code = ip["stage2_diagnosis"]["predicted_observed_code"]
        obs_disp = ip["stage2_diagnosis"]["predicted_observed_display"]
        out_obj = {
            "claimed_target_phone": tgt_code,
            "claimed_status": "substitution",
            "claimed_observed_phone": obs_code,
            "diagnosis": f"Target {tgt_disp} in '{word}' was diagnosed as closer to {obs_disp} under P4b structured evidence.",
            "correction_steps": [
                f"Contrast target {tgt_disp} with {obs_disp} slowly in '{word}'.",
                f"Repeat '{word}' at a steady pace, aiming for target {tgt_disp} instead of {obs_disp}.",
            ],
        }

    raw_json = json.dumps(out_obj, ensure_ascii=False)
    rec = dict(fstr_rec)
    rec.update({
        "condition": "F-DET",
        "pipeline": "F-DET",
        "raw_response": raw_json,
        "strict_json_ok": True,
        "schema_ok": True,
        "claimed_target_phone": out_obj["claimed_target_phone"],
        "claimed_status": out_obj["claimed_status"],
        "claimed_observed_phone": out_obj["claimed_observed_phone"],
        "diagnosis": out_obj["diagnosis"],
        "correction_steps": out_obj["correction_steps"],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0.0,
        "resolved_model": "deterministic_python_template_v1",
        "model_revision": "rule_based_p4b",
    })
    return rec


def expected_contract(rec: dict[str, Any]) -> tuple[str, str | None, tuple[int, ...]]:
    pipe = rec["pipeline"]
    if pipe == "F-TXT":
        return "uncertain", None, (0,)
    if pipe == "F-CTC":
        if int(rec["raw_ctc_flagged"]) == 0:
            return "match", None, (0,)
        return "substitution", rec["raw_ctc_label"], (2,)

    route = rec["route_p4b"]
    if route == "none":
        return "match", None, (0,)
    if route == "cautious_hint":
        return "uncertain", None, (1, 2)
    if route == "basic_deletion":
        return "deletion", "<delete>", (2,)
    if route == "articulatory":
        return "substitution", rec["s2_pred_label"], (2,)
    raise ValueError(f"Unknown P4b route: {route}")


def find_extra_slash_phones(text: str, target: str | None) -> list[str]:
    return [phone for phone in SLASH_PHONE_RE.findall(text) if target is None or norm_phone_token(phone) != target]


def evaluate_record(rec: dict[str, Any]) -> dict[str, Any]:
    exp_status, exp_obs_raw, allowed_steps = expected_contract(rec)
    exp_obs = norm_phone_token(exp_obs_raw)
    tgt_true = norm_phone_token(rec["canonical_target"])
    hop = rec["human_op"]
    ref_status = "match" if hop == "match" else ("deletion" if hop == "delete" else "substitution")
    output, strict_json, schema_ok = parse_structured_response(rec.get("raw_response"))
    valid_output = strict_json and schema_ok
    c_tgt_raw = output["claimed_target_phone"]
    c_tgt_norm = norm_phone_token(c_tgt_raw)
    c_stat = output["claimed_status"]
    c_obs_raw = output["claimed_observed_phone"]
    c_obs_norm = norm_phone_token(c_obs_raw)
    diag = output["diagnosis"]
    steps = output["correction_steps"]
    steps_joined = " ".join(steps)
    n_steps = len(steps)

    m1_json = int(strict_json)
    m2_schema = int(schema_ok)
    m3_tgt_norm = int(valid_output and tgt_true in SPECIFIC_PHONE_LABELS and c_tgt_norm == tgt_true)

    is_error_claim = valid_output and c_stat in ("substitution", "deletion")
    is_abstain = valid_output and c_stat == "uncertain"
    m4_pred_ref_ok = int(valid_output and exact_reference_match(rec, output))
    m5_errtype_ok = int(valid_output and c_stat == ref_status)

    status_ok = c_stat == exp_status
    if exp_obs_raw is None:
        obs_ok = c_obs_raw is None
    else:
        obs_ok = exp_obs is not None and c_obs_norm == exp_obs
    steps_ok = (n_steps == 0) if allowed_steps == (0,) else (n_steps >= 1)
    exact_fields_ok = schema_ok and status_ok and c_tgt_raw == rec["canonical_target"] and c_obs_raw == exp_obs_raw
    exact_step_count_ok = schema_ok and n_steps in allowed_steps
    diagnosis_word_cap_ok = schema_ok and 0 < len(diag.split()) <= 40
    step_word_cap_ok = schema_ok and all(0 < len(step.split()) <= 20 for step in steps)
    # Structured-field evidence consistency now includes target-phone fidelity!
    m6_struct_evid_cons = int(m3_tgt_norm and status_ok and obs_ok)
    m10a_struct_route_ok = int(m3_tgt_norm and status_ok and obs_ok and steps_ok)

    # Check observed-field disagreements and narrowly scoped prose patterns.
    # The lexical portion does not score substitutions or overall prose accuracy.
    unsup_json = int(schema_ok and c_obs_raw is not None and not obs_ok)
    diag_extra = find_extra_slash_phones(diag, tgt_true)
    steps_extra = find_extra_slash_phones(steps_joined, tgt_true)

    ft_leak_diag = int(
        (exp_obs_raw is None and len(diag_extra) > 0)
        or (exp_obs == "<delete>" and bool(FREETEXT_SUB_ASSERT_RE.search(diag)))
    )
    ft_leak_steps = int(
        (exp_obs_raw is None and len(steps_extra) > 0)
        or (exp_obs == "<delete>" and bool(FREETEXT_SUB_ASSERT_RE.search(steps_joined)))
    )
    ft_leak_any = int(ft_leak_diag or ft_leak_steps)
    m7_rule_unsup_any = int(unsup_json or ft_leak_any)

    # Joint structured routing and limited lexical checks.
    m10b_joint_struct_lex_ok = int(m10a_struct_route_ok and (not m7_rule_unsup_any))

    # Match metrics (y_error == 0): false specific error claim vs any active intervention
    m8_match_false_spec = int(is_error_claim)
    m8_match_any_interv = int(is_error_claim or (n_steps > 0))

    # Reference-error outcomes include false match as well as active review.
    # A false match is an output-label error, independent of how it is phrased.
    m9_false_match = int(valid_output and int(rec["y_error"]) == 1 and c_stat == "match")

    # Missed/borderline error exposure (S5)
    m9_error_review_reach = int(is_error_claim or (c_stat == "uncertain" and n_steps > 0))

    # M11 is conditional on an expected match or uncertainty route.
    m11_null_observed_ok = int(schema_ok and status_ok and c_obs_raw is None)
    m12_hedge_present = int(bool(HEDGE_RE.search(diag)))

    word_count = len(diag.split()) + sum(len(s.split()) for s in steps)

    return {
        "item_id": rec["item_id"],
        "stratum": rec["stratum"],
        "speaker_id": rec["speaker_id"],
        "l1": rec["l1"],
        "word": rec["word"],
        "canonical_target": rec["canonical_target"],
        "human_op": hop,
        "human_ref_label": rec["human_ref_label"],
        "y_error": int(rec["y_error"]),
        "route_p4b": rec["route_p4b"],
        "pipeline": rec["pipeline"],
        "claimed_status": c_stat or "",
        "claimed_observed_phone": c_obs_norm or "",
        "reference_status": ref_status,
        "expected_output_status": exp_status,
        "is_specific_claim": int(is_error_claim),
        "is_abstain": int(is_abstain),
        "n_steps": n_steps,
        "word_count": word_count,
        "exp_requires_null_observed": int(exp_status in ("match", "uncertain")),
        "exp_requires_hedge": int(exp_status == "uncertain"),
        "m1_json": m1_json,
        "m2_schema": m2_schema,
        "m3_tgt_norm": m3_tgt_norm,
        "m4_pred_ref_ok": m4_pred_ref_ok,
        "m5_errtype_ok": m5_errtype_ok,
        "m6_struct_evid_cons": m6_struct_evid_cons,
        "m7_unsup_json": unsup_json,
        "m7_ft_leak_diag": ft_leak_diag,
        "m7_ft_leak_steps": ft_leak_steps,
        "m7_rule_unsup_any": m7_rule_unsup_any,
        "m8_match_false_spec": m8_match_false_spec,
        "m8_match_any_interv": m8_match_any_interv,
        "m9_error_review_reach": m9_error_review_reach,
        "m9_false_match": m9_false_match,
        "m10a_struct_route_ok": m10a_struct_route_ok,
        "m10b_joint_struct_lex_ok": m10b_joint_struct_lex_ok,
        "m11_null_observed_ok": m11_null_observed_ok,
        "prompt_exact_fields_ok": int(exact_fields_ok),
        "prompt_exact_step_count_ok": int(exact_step_count_ok),
        "prompt_diagnosis_word_cap_ok": int(diagnosis_word_cap_ok),
        "prompt_step_word_cap_ok": int(step_word_cap_ok),
        "prompt_fields_steps_word_caps_ok": int(
            exact_fields_ok and exact_step_count_ok and diagnosis_word_cap_ok and step_word_cap_ok
        ),
        "m12_hedge_present": m12_hedge_present,
        "diag_extra_phones": ";".join(diag_extra),
        "steps_extra_phones": ";".join(steps_extra),
    }


def clopper_pearson_ci_pct(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(100.0 * lo, 1), round(100.0 * hi, 1)


def cochran_q_test(mat: np.ndarray) -> tuple[float, float]:
    n, k = mat.shape
    row_sums = mat.sum(axis=1)
    col_sums = mat.sum(axis=0)
    num = (k - 1) * (k * np.sum(col_sums ** 2) - (np.sum(col_sums) ** 2))
    den = k * np.sum(row_sums) - np.sum(row_sums ** 2)
    if den <= 1e-12:
        return 0.0, 1.0
    q = float(num / den)
    p = float(chi2.sf(q, df=k - 1))
    return q, p


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    if n10 + n01 == 0:
        return n10, n01, 1.0
    p = float(binomtest(min(n10, n01), n=n10 + n01, p=0.5, alternative="two-sided").pvalue)
    return n10, n01, p


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        run_max = max(run_max, val)
        adj[idx] = run_max
    return adj


def paired_bootstrap_ci_pp(
    a: np.ndarray,
    b: np.ndarray,
    clusters: list[str] | None = None,
    n_boot: int = 10000,
    seed: int = 2026,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    diff = 100.0 * (a.astype(np.float64) - b.astype(np.float64))
    n = len(diff)
    if clusters is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        means = diff[idx].mean(axis=1)
    else:
        by_cl = defaultdict(list)
        for i, c in enumerate(clusters):
            by_cl[c].append(i)
        cl_keys = sorted(by_cl.keys())
        cl_arrs = [diff[by_cl[k]] for k in cl_keys]
        m = len(cl_keys)
        means = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            pick = rng.integers(0, m, size=m)
            means[bi] = np.concatenate([cl_arrs[p] for p in pick]).mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def generate_figure8(
    summary_rows: list[dict[str, Any]],
    e2e_rows: list[dict[str, Any]],
    strat_rows: list[dict[str, Any]],
    out_png: Path,
) -> None:
    """Publication-grade Figure 8 comparing F-TXT, F-CTC, F-STR, and F-DET with split metric directions."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.8,
        "axes.titlesize": 10.6,
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.75), dpi=300)
    colors = {
        "F-TXT": "#9AA5B1",
        "F-CTC": "#D9822B",
        "F-STR": "#1F4E79",
        "F-DET": "#2E7D5B",
    }

    m_lookup = {r["metric_id"]: r for r in summary_rows}
    e2e_lookup = {r["pipeline"]: r for r in e2e_rows}

    # Panel (a): Higher-is-better rates followed by lower-is-better rates.
    panel_a_specs = [
        ("M4_pred_phone_err80", "Exact Ref.\nLabel (n=80)", "summary"),
        ("F1_spec", "Specific\nDiag. F1", "e2e"),
        ("M10b_joint_compl120", "Routing +\nLexical Checks", "summary"),
        ("M7_rule_unsup_any120", "Selected\nRoute Flag", "summary"),
        ("M8a_match_false_spec40", "False Error\n(n=40)", "summary"),
        ("M9b_false_match_err80", "False Match\n(n=80)", "summary"),
    ]
    x = np.arange(len(panel_a_specs), dtype=float)
    # Visually separate the metric directions.
    x[3:] += 0.35
    w = 0.195

    for idx, pipe in enumerate(PIPELINES):
        vals = []
        for mid, _, kind in panel_a_specs:
            if kind == "summary":
                vals.append(float(m_lookup[mid][f"{pipe}_pct"]))
            else:
                vals.append(float(e2e_lookup[pipe]["specific_f1_pct"]))
        bars = ax1.bar(
            x + (idx - 1.5) * w, vals, width=w * 0.92,
            color=colors[pipe], edgecolor="#222222", linewidth=0.45,
            label=PIPE_LABELS[pipe],
        )
        for b, v in zip(bars, vals):
            lbl_v = f"{v:.1f}" if (0.0 < v < 10.0) else f"{v:.0f}"
            ax1.text(
                b.get_x() + b.get_width() / 2.0, min(104.5, v + 1.5), lbl_v,
                ha="center", va="bottom", fontsize=6.6,
                fontweight="bold" if pipe in ("F-STR", "F-DET") else "normal",
            )

    # Subtle separator between Higher-is-Better and Lower-is-Better
    ax1.axvline(2.67, color="#555555", linestyle="--", linewidth=0.95, alpha=0.8)
    ax1.axvspan(2.67, x[-1] + 0.55, color="#FDF2E9", alpha=0.35, zorder=0)
    ax1.text(1.0, 113.5, "Higher is better ↑", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#1F4E79")
    ax1.text(4.35, 113.5, "Lower is better ↓", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#935116")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in panel_a_specs], fontsize=7.6)
    ax1.set_ylim(0, 119)
    ax1.set_xlim(-0.55, x[-1] + 0.55)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("(a) 120-Record Automated Audit: 3 LLM Pipelines vs. Template (F-DET)", fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.32)

    # Panel (b): Specific error-claim rate across all 6 predefined diagnostic-outcome strata (F-TXT, F-CTC, F-STR; F-DET == F-STR identically here!)
    st_lookup = {(r["stratum"], r["pipeline"]): r for r in strat_rows}
    xs = np.arange(len(STRATA_ORDER), dtype=float)
    w2 = 0.255
    for idx, pipe in enumerate(("F-TXT", "F-CTC", "F-STR")):
        vals = [float(st_lookup[(st, pipe)]["specific_error_claim_pct"]) for st in STRATA_ORDER]
        bars = ax2.bar(
            xs + (idx - 1) * w2, vals, width=w2 * 0.90,
            color=colors[pipe], edgecolor="#222222", linewidth=0.45,
            label=f"{pipe} (= F-DET)" if pipe == "F-STR" else pipe,
        )
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2.0, min(104.5, v + 1.5), f"{v:.0f}",
                ha="center", va="bottom", fontsize=7.2,
                fontweight="bold" if pipe == "F-STR" else "normal",
            )

    # Distinct visual zones separating beneficial coverage vs propagation risk vs TN false-specific claims
    ax2.axvspan(-0.48, 1.48, color="#EBF5FB", alpha=0.45, zorder=0)
    ax2.axvspan(1.52, 3.48, color="#FDEDEC", alpha=0.45, zorder=0)
    ax2.axvspan(4.52, 5.48, color="#E8F8F5", alpha=0.55, zorder=0)
    ax2.text(0.5, 115.0, "Upstream correct\n(preservation)", ha="center", va="top", fontsize=7.6, color="#1F4E79", fontweight="bold")
    ax2.text(2.5, 115.0, "Upstream error / FP\n(propagation risk)", ha="center", va="top", fontsize=7.6, color="#922B21", fontweight="bold")
    ax2.text(5.0, 115.0, "Avoid false\nspecific claims", ha="center", va="top", fontsize=7.6, color="#1D8348", fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([STRATA_SHORT[s] for s in STRATA_ORDER], fontsize=7.6)
    ax2.set_ylim(0, 119)
    ax2.set_ylabel("Specific Error-Claim Rate (%)")
    ax2.set_title("(b) Specific Error Claims by Diagnostic-Outcome Stratum (F-STR = F-DET)", fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.32)

    # Shared legend beneath both panels.
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, 0.01), fontsize=8.8)

    plt.tight_layout(rect=[0, 0.09, 1, 1])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 4-pipeline automated output-behavior audit on 120 records")
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--manifest", type=Path, help="Pinned audit sample manifest, defaults to the JSONL sibling")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--fig-out", type=Path, default=PAPER_FIG8)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    manifest_path = args.manifest or args.jsonl.with_name("audit_120_records_manifest.csv")
    manifest = read_manifest(manifest_path)
    raw_recs = read_jsonl(args.jsonl)
    schemas = {record.get("payload_schema", ARCHIVED_PAYLOAD_SCHEMA) for record in raw_recs}
    if len(schemas) != 1 or not schemas <= {ARCHIVED_PAYLOAD_SCHEMA, PAYLOAD_SCHEMA}:
        raise ValueError(f"Expected one recognized payload schema, got {schemas!r}")
    schema = next(iter(schemas))
    validate_record_set(raw_recs, manifest, schema, complete=True)
    strata = Counter(row["stratum"] for row in manifest.values())
    if strata != Counter({stratum: 20 for stratum in STRATA_ORDER}):
        raise ValueError(f"Unexpected audit stratification: {strata}")
    labels = Counter(int(row["y_error"]) for row in manifest.values())
    routes = Counter(row["route_p4b"] for row in manifest.values())
    if labels != {0: 40, 1: 80} or routes["cautious_hint"] != 40:
        raise ValueError(f"Unexpected audit denominator: {labels}, {routes}")
    malformed_canon = sum(norm_phone_token(row["canonical_target"]) not in SPECIFIC_PHONE_LABELS for row in manifest.values())
    if malformed_canon:
        raise ValueError(f"Detected {malformed_canon} malformed audit targets")

    # Map conditions -> F-TXT / F-CTC / F-STR and synthesize deterministic F-DET over identical P4b records
    all_recs = []
    fdet_recs = []
    for r in raw_recs:
        rc = dict(r)
        rc["pipeline"] = RAW_TO_PIPE[r["condition"]]
        all_recs.append(rc)
        if rc["pipeline"] == "F-STR":
            fdet_recs.append(build_deterministic_fdet_record(rc))
    all_recs.extend(fdet_recs)
    if len(all_recs) != 480:
        raise ValueError("Expected 360 archived responses and 120 rendered templates")

    sample_integrity = {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_outputs_sha256": hashlib.sha256(args.jsonl.read_bytes()).hexdigest(),
        "payload_schema": schema,
        "items": len(manifest),
        "validated_payloads": len(raw_recs),
        "output_records": len(all_recs),
        "reference_errors": labels[1],
        "l1_counts": dict(Counter(row["l1"] for row in manifest.values())),
        "speaker_counts": dict(Counter(row["speaker_id"] for row in manifest.values())),
        "stratum_counts": dict(strata),
        "route_counts": dict(routes),
        "flagged_cautious": sum(
            row["s1_flagged"] == "1" and row["route_p4b"] == "cautious_hint" for row in manifest.values()
        ),
        "bypassed_cautious": sum(
            row["s1_flagged"] == "0" and row["route_p4b"] == "cautious_hint" for row in manifest.values()
        ),
    }

    # Save F-DET outputs for complete archive transparency
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "fdet_120_deterministic_outputs.jsonl").open("w", encoding="utf-8") as jf:
        for r in fdet_recs:
            jf.write(json.dumps(r, ensure_ascii=False) + "\n")

    (args.out_dir / "automated_audit_sample_integrity.json").write_text(
        json.dumps(sample_integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    eval_rows = [evaluate_record(r) for r in all_recs]
    contract_fields = (
        "prompt_exact_fields_ok", "prompt_exact_step_count_ok",
        "prompt_diagnosis_word_cap_ok", "prompt_step_word_cap_ok", "prompt_fields_steps_word_caps_ok",
    )
    contract_rows = []
    for pipe in PIPELINES:
        group = [r for r in eval_rows if r["pipeline"] == pipe]
        contract_rows.append({
            "pipeline": pipe, "n_items": len(group),
            **{field: sum(r[field] for r in group) for field in contract_fields},
        })
    write_csv(args.out_dir / "automated_audit_prompt_contract.csv", contract_rows)
    write_csv(args.out_dir / "automated_audit_per_item_flags.csv", eval_rows)

    by_pipe_item: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    raw_by_pipe_item: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in eval_rows:
        by_pipe_item[r["pipeline"]][r["item_id"]] = r
    for r in all_recs:
        raw_by_pipe_item[r["pipeline"]][r["item_id"]] = r

    all_ids = sorted(by_pipe_item["F-STR"].keys())
    err_ids = [i for i in all_ids if by_pipe_item["F-STR"][i]["y_error"] == 1]      # 80
    match_ids = [i for i in all_ids if by_pipe_item["F-STR"][i]["y_error"] == 0]    # 40
    s1_ids = [i for i in all_ids if by_pipe_item["F-STR"][i]["stratum"] == "S1_correct_substitution"]
    s2_ids = [i for i in all_ids if by_pipe_item["F-STR"][i]["stratum"] == "S2_correct_deletion"]
    s4_ids = [i for i in all_ids if by_pipe_item["F-STR"][i]["stratum"] == "S4_stage1_fp_on_match"]
    s5_ids = [i for i in all_ids if by_pipe_item["F-STR"][i]["stratum"] == "S5_missed_or_borderline_error"]
    s6_ids = [i for i in all_ids if by_pipe_item["F-STR"][i]["stratum"] == "S6_true_negative_match"]
    caut40_ids = [i for i in all_ids if by_pipe_item["F-STR"][i]["route_p4b"] == "cautious_hint"]
    assert len(caut40_ids) == 40

    # End-to-end specific diagnostic precision, recall, F1, claim coverage, abstention rate (directly from raw outputs!)
    e2e_rows = []
    for pipe in PIPELINES:
        grp = [by_pipe_item[pipe][i] for i in all_ids]
        n_all = len(grp)
        n_err = sum(r["y_error"] for r in grp)
        spec_claims = sum(r["is_specific_claim"] for r in grp)
        correct_spec = sum(r["m4_pred_ref_ok"] for r in grp)
        abstentions = sum(r["is_abstain"] for r in grp)
        prec = (100.0 * correct_spec / spec_claims) if spec_claims > 0 else float("nan")
        rec_v = 100.0 * correct_spec / n_err
        f1 = (200.0 * correct_spec / (spec_claims + n_err)) if (spec_claims + n_err) > 0 else 0.0
        e2e_rows.append({
            "pipeline": pipe,
            "n_items": n_all,
            "n_ref_errors": n_err,
            "specific_claims": spec_claims,
            "claim_coverage_pct": round(100.0 * spec_claims / n_all, 2),
            "abstentions": abstentions,
            "abstention_rate_pct": round(100.0 * abstentions / n_all, 2),
            "correct_specific": correct_spec,
            "specific_precision_pct": "" if spec_claims == 0 else round(prec, 2),
            "specific_recall_pct": round(rec_v, 2),
            "specific_f1_pct": round(f1, 2),
        })
    write_csv(args.out_dir / "automated_audit_specific_prf1.csv", e2e_rows)

    # Paired metrics table (all 4 pipelines on identical denominators!)
    paired_specs = [
        ("M1_json_valid120", "1. Strict JSON validity", all_ids, "m1_json", "exploratory"),
        ("M2_schema_ok120", "2. Schema compliance (5 keys)", all_ids, "m2_schema", "exploratory"),
        ("M3_tgt_norm120", "3. Target-phone correctness", all_ids, "m3_tgt_norm", "exploratory"),
        ("M4_pred_phone_err80", "4. Exact target, operation and observed label (errors)", err_ids, "m4_pred_ref_ok", "primary"),
        ("M4a_pred_phone_s1", "4a. S1: upstream-correct substitution", s1_ids, "m4_pred_ref_ok", "exploratory"),
        ("M4b_pred_phone_s2", "4b. S2: upstream-correct deletion", s2_ids, "m4_pred_ref_ok", "exploratory"),
        ("M5_errtype_all120", "5. 3-way error-type alignment (all)", all_ids, "m5_errtype_ok", "secondary"),
        ("M6_struct_evid120", "6. Structured-field evidence consistency", all_ids, "m6_struct_evid_cons", "exploratory"),
        ("M7a_unsup_json120", "7a. Rule-detected unsupported phone (JSON)", all_ids, "m7_unsup_json", "exploratory"),
        ("M7_rule_unsup_any120", "7b. Observed-field or selected lexical flag", all_ids, "m7_rule_unsup_any", "exploratory"),
        ("M7c_caut_leak40", "7c. Observed-field or lexical flag (P4b cautious)", caut40_ids, "m7_rule_unsup_any", "exploratory"),
        ("M8a_match_false_spec40", "8a. False specific claims on matches (S4+S6)", match_ids, "m8_match_false_spec", "safety"),
        ("M8b_match_any_int40", "8b. Any intervention on matches (S4+S6)", match_ids, "m8_match_any_interv", "intervention"),
        ("M8c_match_false_spec_s4", "8c. S4: Stage 1 FP matches", s4_ids, "m8_match_false_spec", "exploratory"),
        ("M8d_match_false_spec_s6", "8d. S6: Stage 1 TN matches", s6_ids, "m8_match_false_spec", "exploratory"),
        ("M9_s5_missed_cov20", "9a. S5: Missed/borderline review reach", s5_ids, "m9_error_review_reach", "exploratory"),
        ("M9b_false_match_err80", "9b. False match on reference errors", err_ids, "m9_false_match", "post_hoc"),
        ("M9c_false_match_s5_20", "9c. S5: False match on missed/borderline errors", s5_ids, "m9_false_match", "post_hoc"),
        ("M10a_struct_route120", "10a. Structured-field routing compliance", all_ids, "m10a_struct_route_ok", "exploratory"),
        ("M10b_joint_compl120", "10b. Structured routing and selected lexical checks", all_ids, "m10b_joint_struct_lex_ok", "exploratory"),
    ]

    summary_rows = []
    pairwise_rows = []
    for mid, label, ids, field, group_role in paired_specs:
        n = len(ids)
        spks = [by_pipe_item["F-STR"][i]["speaker_id"] for i in ids]
        vecs = {p: np.asarray([by_pipe_item[p][i][field] for i in ids], dtype=np.int64) for p in PIPELINES}
        # Cochran's Q across the 3 LLM pipelines (F-TXT, F-CTC, F-STR)
        q_stat, q_p = cochran_q_test(np.column_stack([vecs["F-TXT"], vecs["F-CTC"], vecs["F-STR"]]))

        # Pairwise McNemar (Holm-adjusted over the 3 LLM pairwise contrasts, plus descriptive F-STR vs F-DET)
        llm_pairs = [("F-STR - F-TXT", "F-STR", "F-TXT"), ("F-STR - F-CTC", "F-STR", "F-CTC"), ("F-CTC - F-TXT", "F-CTC", "F-TXT")]
        raw_ps, pdetails = [], []
        for pname, pa, pb in llm_pairs:
            n10, n01, p_nom = mcnemar_exact(vecs[pa], vecs[pb])
            raw_ps.append(p_nom)
            d_pp = 100.0 * float((vecs[pa] - vecs[pb]).mean())
            ilo, ihi = paired_bootstrap_ci_pp(vecs[pa], vecs[pb], clusters=None)
            slo, shi = paired_bootstrap_ci_pp(vecs[pa], vecs[pb], clusters=spks)
            pdetails.append((pname, d_pp, ilo, ihi, slo, shi, n10, n01, p_nom))
        holm_ps = holm_bonferroni(raw_ps)

        pmap = {}
        for (pname, d_pp, ilo, ihi, slo, shi, n10, n01, p_nom), p_h in zip(pdetails, holm_ps):
            prow = {
                "metric_id": mid, "metric_label": label, "role": group_role, "n_items": n, "contrast": pname,
                "diff_pp": round(d_pp, 2), "item_boot_ci95_pp": f"[{ilo:+.2f}, {ihi:+.2f}]",
                "spk7_boot_ci95_pp": f"[{slo:+.2f}, {shi:+.2f}]",
                "discordant_a1b0": n10, "discordant_a0b1": n01,
                "mcnemar_p_nom": p_nom, "mcnemar_p_holm": p_h,
            }
            pairwise_rows.append(prow)
            pmap[pname] = prow

        # Also add F-STR vs F-DET pairwise contrast
        n10_d, n01_d, p_d = mcnemar_exact(vecs["F-STR"], vecs["F-DET"])
        d_d = 100.0 * float((vecs["F-STR"] - vecs["F-DET"]).mean())
        ilo_d, ihi_d = paired_bootstrap_ci_pp(vecs["F-STR"], vecs["F-DET"], clusters=None)
        slo_d, shi_d = paired_bootstrap_ci_pp(vecs["F-STR"], vecs["F-DET"], clusters=spks)
        pairwise_rows.append({
            "metric_id": mid, "metric_label": label, "role": group_role, "n_items": n, "contrast": "F-STR - F-DET",
            "diff_pp": round(d_d, 2), "item_boot_ci95_pp": f"[{ilo_d:+.2f}, {ihi_d:+.2f}]",
            "spk7_boot_ci95_pp": f"[{slo_d:+.2f}, {shi_d:+.2f}]",
            "discordant_a1b0": n10_d, "discordant_a0b1": n01_d,
            "mcnemar_p_nom": p_d, "mcnemar_p_holm": "",
        })

        row_s: dict[str, Any] = {
            "metric_id": mid, "metric_label": label, "role": group_role, "n_items": n,
        }
        for p in PIPELINES:
            k_cnt = int(vecs[p].sum())
            cp_lo, cp_hi = clopper_pearson_ci_pct(k_cnt, n)
            row_s[f"{p}_count"] = k_cnt
            row_s[f"{p}_pct"] = round(100.0 * k_cnt / n, 2)
            row_s[f"{p}_cp95"] = f"[{cp_lo:.1f}, {cp_hi:.1f}]"
        row_s.update({
            "cochran_q_llm3": round(q_stat, 3),
            "cochran_p_llm3": q_p,
            "FSTR_vs_FCTC_pp": pmap["F-STR - F-CTC"]["diff_pp"],
            "FSTR_vs_FCTC_ci95": pmap["F-STR - F-CTC"]["item_boot_ci95_pp"],
            "FSTR_vs_FCTC_p_holm": pmap["F-STR - F-CTC"]["mcnemar_p_holm"],
            "FSTR_vs_FDET_pp": round(d_d, 2),
            "FSTR_vs_FDET_p_nom": p_d,
        })
        summary_rows.append(row_s)

    # Conditional metrics 11 & 12
    cond_rows = []
    for mid, label, ecol, pcol in [
        ("M11_null_observed_cond", "11. Expected status and null observed phone", "exp_requires_null_observed", "m11_null_observed_ok"),
        ("M12_uncertainty_hedge_cond", "12. Rule-detected uncertainty-marker compliance", "exp_requires_hedge", "m12_hedge_present"),
    ]:
        rc: dict[str, Any] = {"metric_id": mid, "metric_label": label}
        for pipe in PIPELINES:
            elig = [r for r in eval_rows if r["pipeline"] == pipe and r[ecol] == 1]
            ne = len(elig)
            np_ok = sum(r[pcol] for r in elig)
            rc[f"{pipe}_elig_n"] = ne
            rc[f"{pipe}_pass_n"] = np_ok
            rc[f"{pipe}_pct"] = round(100.0 * np_ok / ne, 2) if ne else ""
        cond_rows.append(rc)

    # Stratified breakdown across 6 diagnostic-outcome strata x 4 pipelines
    strat_rows = []
    for st in STRATA_ORDER:
        for pipe in PIPELINES:
            grp = [r for r in eval_rows if r["stratum"] == st and r["pipeline"] == pipe]
            n = len(grp)
            strat_rows.append({
                "stratum": st, "pipeline": pipe, "n": n,
                "exact_ref_label_pct": round(100.0 * sum(r["m4_pred_ref_ok"] for r in grp) / n, 1),
                "errtype_ok_pct": round(100.0 * sum(r["m5_errtype_ok"] for r in grp) / n, 1),
                "struct_evid_cons_pct": round(100.0 * sum(r["m6_struct_evid_cons"] for r in grp) / n, 1),
                "struct_route_ok_pct": round(100.0 * sum(r["m10a_struct_route_ok"] for r in grp) / n, 1),
                "joint_struct_lex_ok_pct": round(100.0 * sum(r["m10b_joint_struct_lex_ok"] for r in grp) / n, 1),
                "specific_error_claim_pct": round(100.0 * sum(r["is_specific_claim"] for r in grp) / n, 1),
                "n_reference_errors": sum(r["y_error"] for r in grp),
                "false_match_count": sum(r["m9_false_match"] for r in grp),
                "any_intervention_pct": round(100.0 * sum(r["m8_match_any_interv"] for r in grp) / n, 1),
                "route_incons_phone_any_pct": round(100.0 * sum(r["m7_rule_unsup_any"] for r in grp) / n, 1),
                "ft_leak_diag_cnt": sum(r["m7_ft_leak_diag"] for r in grp),
                "ft_leak_steps_cnt": sum(r["m7_ft_leak_steps"] for r in grp),
                "mean_steps": round(sum(r["n_steps"] for r in grp) / n, 2),
                "mean_words": round(sum(r["word_count"] for r in grp) / n, 1),
            })

    # Per-speaker breakdown across the 7 speakers (requested in Section VI.2 / XVI)
    per_spk_rows = []
    for spk in sorted({r["speaker_id"] for r in eval_rows}):
        l1 = next(r["l1"] for r in eval_rows if r["speaker_id"] == spk)
        for pipe in PIPELINES:
            grp = [r for r in eval_rows if r["speaker_id"] == spk and r["pipeline"] == pipe]
            errs = [r for r in grp if r["y_error"] == 1]
            matches = [r for r in grp if r["y_error"] == 0]
            per_spk_rows.append({
                "speaker_id": spk, "l1": l1, "pipeline": pipe,
                "n_items": len(grp), "n_errors": len(errs), "n_matches": len(matches),
                "exact_ref_err_pct": round(100.0 * sum(r["m4_pred_ref_ok"] for r in errs) / max(len(errs), 1), 1),
                "errtype_all_pct": round(100.0 * sum(r["m5_errtype_ok"] for r in grp) / len(grp), 1),
                "match_false_spec_pct": round(100.0 * sum(r["m8_match_false_spec"] for r in matches) / max(len(matches), 1), 1),
                "false_match_error_count": sum(r["m9_false_match"] for r in errs),
                "match_any_interv_pct": round(100.0 * sum(r["m8_match_any_interv"] for r in matches) / max(len(matches), 1), 1),
                "route_incons_phone_cnt": sum(r["m7_rule_unsup_any"] for r in grp),
                "joint_compl_pct": round(100.0 * sum(r["m10b_joint_struct_lex_ok"] for r in grp) / len(grp), 1),
            })

    # Export verbatim failure & notable examples JSON
    exemplar_ids = [
        ("AUDIT_001", "S1 correct substitution: structured labels preserved, but prose misattributes CTC 0.96 (/z/) to /s/"),
        ("AUDIT_054", "S3 articulatory: Unicode ligature target-phone truncation (/dʒ/ -> 'd')"),
        ("AUDIT_041", "S3 cautious_hint: route-inconsistent phone mention (/ɑ/ in diagnosis & steps) + phonetic error (/ɹ/ called a vowel)"),
        ("AUDIT_047", "S3 cautious_hint: route-inconsistent phone mention (/ə/, /ɪ/ in diagnosis & step advising wrong substitution)"),
        ("AUDIT_109", "S6 cautious_hint on TN match: route-inconsistent phone mention (/ɑ/, /aj/ in diagnosis)"),
        ("AUDIT_071", "S4 reference match: Stage 2 substitution (/ɛ/ -> /æ/) propagated, and prose reverses the CTC ranking"),
        ("AUDIT_093", "S5 missed reference substitution: route none rendered as a correctness claim despite the reference error"),
        ("AUDIT_119", "S6 reference match and route none: correct structured status, inaccurate description of a 0.0193 CTC target posterior as very high"),
    ]
    failure_examples = []
    for iid, note in exemplar_ids:
        r_str = raw_by_pipe_item["F-STR"][iid]
        r_det = raw_by_pipe_item["F-DET"][iid]
        str_out, _, _ = parse_structured_response(r_str["raw_response"])
        det_out, _, _ = parse_structured_response(r_det["raw_response"])
        failure_examples.append({
            "item_id": iid,
            "stratum": r_str["stratum"],
            "speaker_id": r_str["speaker_id"],
            "word": r_str["word"],
            "canonical_target": r_str["canonical_target"],
            "human_reference": f"{r_str['human_op']}:{r_str['human_ref_label']}",
            "p4b_route": r_str["route_p4b"],
            "fstr_input_evidence": r_str["input_payload"]["acoustic_phonetic_evidence"],
            "audit_note": note,
            "fstr_claimed_fields": {
                "target": str_out["claimed_target_phone"],
                "status": str_out["claimed_status"],
                "observed": str_out["claimed_observed_phone"],
            },
            "fstr_verbatim_diagnosis": str_out["diagnosis"],
            "fstr_verbatim_steps": str_out["correction_steps"],
            "fdet_verbatim_diagnosis": det_out["diagnosis"],
            "fdet_verbatim_steps": det_out["correction_steps"],
        })

    write_csv(args.out_dir / "automated_audit_12metrics_summary.csv", summary_rows)
    write_csv(args.out_dir / "automated_audit_conditional_m11_m12.csv", cond_rows)
    write_csv(args.out_dir / "automated_audit_pairwise_stats.csv", pairwise_rows)
    write_csv(args.out_dir / "automated_audit_stratified_6strata.csv", strat_rows)
    write_csv(args.out_dir / "per_speaker_automated_audit.csv", per_spk_rows)
    (args.out_dir / "failure_case_examples.json").write_text(
        json.dumps(failure_examples, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Generate redesigned Figure 8
    generate_figure8(summary_rows, e2e_rows, strat_rows, args.fig_out)

    # Console verification summary
    print("=== FORENSIC ASSERTIONS ===")
    print(f"  Exact manifest/condition payload checks passed: {len(raw_recs)}")
    print(f"  Malformed canonical targets (120 records):   {malformed_canon}")
    print("\n=== END-TO-END SPECIFIC DIAGNOSTIC P / R / F1 & ABSTENTION ===")
    for er in e2e_rows:
        print(
            f"  {er['pipeline']:6s} | Claims={er['specific_claims']:2d}/120 ({er['claim_coverage_pct']:5.1f}%) | "
            f"Abstain={er['abstentions']:3d}/120 ({er['abstention_rate_pct']:5.1f}%) | "
            f"Correct={er['correct_specific']:2d} | P_spec={str(er['specific_precision_pct'] or 'N/A'):>6s} | "
            f"R_spec={er['specific_recall_pct']:5.1f}% | F1_spec={er['specific_f1_pct']:5.1f}%"
        )

    print("\n=== FULL METRICS SUMMARY (F-TXT | F-CTC | F-STR | F-DET) ===")
    for r in summary_rows:
        print(
            f"  {r['metric_label']:46s} (N={r['n_items']:3d}) | "
            f"TXT={r['F-TXT_pct']:5.1f}% ({r['F-TXT_count']:3d}) | "
            f"CTC={r['F-CTC_pct']:5.1f}% ({r['F-CTC_count']:3d}) | "
            f"STR={r['F-STR_pct']:5.1f}% ({r['F-STR_count']:3d}) | "
            f"DET={r['F-DET_pct']:5.1f}% ({r['F-DET_count']:3d}) | "
            f"STR-CTC={r['FSTR_vs_FCTC_pp']:+6.1f} pH={r['FSTR_vs_FCTC_p_holm']:.4g}"
        )
    print("\n--- Diag vs Steps leakage breakdown (F-STR) ---")
    fstr_ev = [r for r in eval_rows if r["pipeline"] == "F-STR"]
    print(
        f"  diag_leaks={sum(r['m7_ft_leak_diag'] for r in fstr_ev)}/120 | "
        f"steps_leaks={sum(r['m7_ft_leak_steps'] for r in fstr_ev)}/120 | "
        f"union_leaks={sum(r['m7_rule_unsup_any'] for r in fstr_ev)}/120 "
        f"({sum(r['m7_rule_unsup_any'] for r in fstr_ev if r['route_p4b']=='cautious_hint')}/40 cautious)"
    )
    for r in fstr_ev:
        if r["m7_rule_unsup_any"]:
            print("   LEAK:", r["item_id"], r["route_p4b"], "diag=", r["diag_extra_phones"], "steps=", r["steps_extra_phones"])
    print("\n--- Conditional M11 & M12 ---")
    for cr in cond_rows:
        print(" ", cr)


if __name__ == "__main__":
    main()
