from __future__ import annotations

import argparse
import os
import csv
import importlib.util
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from transformers import AutoModel, AutoModelForCTC, Wav2Vec2FeatureExtractor

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from phone_normalization import normalize_mdd_phone as normalize_phone_stage2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "evidence" / "revision_experiments"
TARGET_SR = 16000
SILENCE = {"", "sil", "sp", "spn", "<sil>", "<eps>"}
VIET_SPEAKERS = ["HQTV", "PNV", "THV", "TLV"]
DELETE_LABEL = "<delete>"

PHONE_INVENTORY = [
    "AX", "ERR", "aj", "aw", "b", "d", "d\u0292", "ej", "err", "f", "g", "h",
    "i", "j", "k", "l", "m", "n", "ow", "p", "r", "s", "t", "t\u0283", "u",
    "v", "w", "z", "\u00e6", "\u00f0", "\u014b", "\u0251", "\u0254", "\u0254j",
    "\u0259", "\u025b", "\u026a", "\u027e", "\u0283", "\u028a", "\u0292", "\u03b8",
]

ARPABET_TO_COMPARE = {
    "AA": ["\u0251"], "AE": ["\u00e6"], "AH": ["\u0259"], "AO": ["\u0254"],
    "AW": ["aw"], "AY": ["aj"], "B": ["b"], "CH": ["t\u0283"], "D": ["d"],
    "DH": ["\u00f0"], "EH": ["\u025b"], "ER": ["\u0259", "r"], "EY": ["ej"],
    "F": ["f"], "G": ["g"], "HH": ["h"], "IH": ["\u026a"], "IY": ["i"],
    "JH": ["d\u0292"], "K": ["k"], "L": ["l"], "M": ["m"], "N": ["n"],
    "NG": ["\u014b"], "OW": ["ow"], "OY": ["\u0254j"], "P": ["p"], "R": ["r"],
    "S": ["s"], "SH": ["\u0283"], "T": ["t"], "TH": ["\u03b8"], "UH": ["\u028a"],
    "UW": ["u"], "V": ["v"], "W": ["w"], "Y": ["j"], "Z": ["z"], "ZH": ["\u0292"],
}

RAW_PHONE_MAP = {
    "\u0261": "g", "\u0279": "r", "\u027b": "r", "\u025a": "\u0259 r",
    "\u025d": "\u0259 r", "\u0251\u02d0": "\u0251", "\u0254\u02d0": "\u0254",
    "a\u026a": "aj", "a\u028a": "aw", "e\u026a": "ej", "o\u028a": "ow",
    "\u0254\u026a": "\u0254j", "t\u0361\u0283": "t\u0283", "d\u0361\u0292": "d\u0292",
    "\u02a7": "t\u0283", "\u02a4": "d\u0292", "th": "\u03b8", "dh": "\u00f0",
    "ax": "\u0259", "er": "\u0259 r",
}

EXPECTED_FEATURES = {
    "p": {"consonant", "bilabial", "labial", "plosive"},
    "b": {"consonant", "bilabial", "labial", "plosive", "voiced"},
    "m": {"consonant", "bilabial", "labial", "nasal", "voiced"},
    "f": {"consonant", "labiodental", "labial", "fricative"},
    "v": {"consonant", "labiodental", "labial", "fricative", "voiced"},
    "\u03b8": {"consonant", "dental", "fricative"},
    "\u00f0": {"consonant", "dental", "fricative", "voiced"},
    "t": {"consonant", "alveolar", "plosive"},
    "d": {"consonant", "alveolar", "plosive", "voiced"},
    "s": {"consonant", "alveolar", "fricative"},
    "z": {"consonant", "alveolar", "fricative", "voiced"},
    "n": {"consonant", "alveolar", "nasal", "voiced"},
    "l": {"consonant", "alveolar", "approximant", "voiced"},
    "r": {"consonant", "alveolar", "approximant", "rhotic", "voiced"},
    "\u027e": {"consonant", "alveolar", "voiced"},
    "\u0283": {"consonant", "postalveolar", "fricative"},
    "\u0292": {"consonant", "postalveolar", "fricative", "voiced"},
    "t\u0283": {"consonant", "postalveolar", "affricates"},
    "d\u0292": {"consonant", "postalveolar", "affricates", "voiced"},
    "k": {"consonant", "velar", "plosive"},
    "g": {"consonant", "velar", "plosive", "voiced"},
    "\u014b": {"consonant", "velar", "nasal", "voiced"},
    "h": {"consonant", "glotal", "fricative"},
    "w": {"consonant", "approximant", "semivowel", "labial", "voiced", "round"},
    "j": {"consonant", "approximant", "semivowel", "palatal", "voiced"},
    "i": {"vowel", "high", "front", "monophthong", "voiced"},
    "\u026a": {"vowel", "high", "front", "monophthong", "short", "voiced"},
    "\u025b": {"vowel", "mid", "front", "monophthong", "voiced"},
    "\u00e6": {"vowel", "low", "front", "monophthong", "voiced"},
    "\u0259": {"vowel", "mid", "central", "monophthong", "voiced"},
    "\u0251": {"vowel", "low", "back", "monophthong", "voiced"},
    "\u0254": {"vowel", "mid", "back", "round", "monophthong", "voiced"},
    "\u028a": {"vowel", "high", "back", "round", "monophthong", "short", "voiced"},
    "u": {"vowel", "high", "back", "round", "monophthong", "voiced"},
    "ej": {"vowel", "front", "diphthong", "voiced"},
    "aj": {"vowel", "low", "front", "diphthong", "voiced"},
    "aw": {"vowel", "low", "back", "diphthong", "voiced"},
    "ow": {"vowel", "back", "round", "diphthong", "voiced"},
    "\u0254j": {"vowel", "back", "round", "diphthong", "voiced"},
}

CONSONANTS = {
    "b", "d", "d\u0292", "f", "g", "\u0261", "h", "j", "k", "l", "m", "n",
    "\u014b", "p", "r", "\u0279", "\u027e", "s", "\u0283", "t", "t\u0283",
    "v", "w", "z", "\u00f0", "\u03b8", "\u0292",
}


class Stage1MLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 96),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Linear(48, 2),
        )

    def forward(self, x):
        return self.net(x)


class Stage2MLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        hidden = max(64, min(256, input_dim * 2))
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, 96),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(96, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def observed_label(row: dict) -> str:
    if str(row.get("human_op") or "") == "delete":
        return DELETE_LABEL
    lab = normalize_phone_stage2(row.get("human_observed"))
    return lab or DELETE_LABEL


def normalize_phone_token(raw: str | None) -> list[str]:
    token = str(raw or "").strip().strip('"').strip().replace("*", "")
    token = re.sub(r"\d+", "", token)
    if not token or token.lower() in SILENCE:
        return []
    upper = token.upper()
    if upper in ARPABET_TO_COMPARE:
        return ARPABET_TO_COMPARE[upper]
    token = token.lower()
    mapped = RAW_PHONE_MAP.get(token, token)
    return [part for part in mapped.split() if part and part not in SILENCE]


def normalize_model_token(raw: str | None) -> str | None:
    token = str(raw or "").strip()
    if not token or token.startswith("<"):
        return None
    token = re.sub(r"\d+$", "", token)
    mapped = RAW_PHONE_MAP.get(token, RAW_PHONE_MAP.get(token.lower(), token))
    if mapped in PHONE_INVENTORY:
        return mapped
    return None


from textgrid_intervals import parse_textgrid_intervals


def read_audio16(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32, copy=False)
    if sr == TARGET_SR:
        return audio, sr
    duration = len(audio) / float(sr)
    target_len = max(1, int(round(duration * TARGET_SR)))
    old_x = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    new_x = np.linspace(0.0, duration, num=target_len, endpoint=False)
    return np.interp(new_x, old_x, audio).astype(np.float32), TARGET_SR


def clip_audio(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    s = max(0, int(round(start * TARGET_SR)))
    e = min(len(audio), int(round(end * TARGET_SR)))
    if e <= s:
        return np.zeros(max(1, int(0.02 * TARGET_SR)), dtype=np.float32)
    return audio[s:e].astype(np.float32, copy=False)


def rms(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x.astype(np.float32))) + 1e-12))


def expected_match_score(expected: str, probs: dict[str, float]) -> float:
    attrs = EXPECTED_FEATURES.get(expected)
    if not attrs:
        return 0.5
    values = [float(probs.get(attr, 0.5)) for attr in attrs]
    return float(sum(values) / len(values)) if values else 0.5


def entropy_vec(p: np.ndarray) -> float:
    mask = p > 1e-12
    return float(-np.sum(p[mask] * np.log(p[mask])))


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (tn + fp) if (tn + fp) else 0.0
    bal = 0.5 * (rec + spec)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1,
        "specificity": spec, "fpr": fpr, "balanced_accuracy": bal, "mcc": mcc,
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def audit_and_map_mfa_boundaries(corpus_root: Path, details_by_utt: dict[tuple[str, str], list[dict]]) -> tuple[dict[tuple[str, str, int], tuple[float, float]], list[dict]]:
    """Compare raw automatic MFA textgrid/ vs human-corrected annotation/ on Vietnamese utterances.

    Returns:
      mfa_bounds: mapping (speaker, sample, index) -> (mfa_start, mfa_end) for exact-sequence-matched utterances.
      audit_rows: summary rows for mfa_vs_annotation_boundary_audit.csv
    """
    mfa_bounds: dict[tuple[str, str, int], tuple[float, float]] = {}
    shifts_by_op: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    insertion_counts = Counter()
    utt_total = 0
    utt_exact_match = 0

    for spk in VIET_SPEAKERS:
        for ann_path in sorted((corpus_root / spk / "annotation").glob("*.TextGrid")):
            sample_id = ann_path.stem
            utt_rows = details_by_utt.get((spk, sample_id))
            if not utt_rows:
                continue
            utt_total += 1
            auto_path = corpus_root / spk / "textgrid" / ann_path.name
            ann_phones = parse_textgrid_intervals(ann_path).get("phones", [])
            auto_phones = parse_textgrid_intervals(auto_path).get("phones", [])

            # Count human insertions ('a') in annotation
            ann_expanded = []
            for s, e, txt in ann_phones:
                parts = [p.strip() for p in str(txt or "").split(",")]
                if len(parts) >= 3 and parts[2].strip().lower() == "a":
                    insertion_counts[spk] += 1
                    continue
                if not parts or parts[0].lower() in SILENCE:
                    continue
                exp_list = normalize_phone_token(parts[0])
                for exp in exp_list:
                    ann_expanded.append((float(s), float(e), exp))

            auto_expanded = []
            for s, e, txt in auto_phones:
                exp_list = normalize_phone_token(txt)
                for exp in exp_list:
                    auto_expanded.append((float(s), float(e), exp))

            assert len(ann_expanded) == len(utt_rows), f"Length mismatch on {spk}/{sample_id}"
            if len(ann_expanded) == len(auto_expanded) and all(a[2] == b[2] for a, b in zip(ann_expanded, auto_expanded)):
                utt_exact_match += 1
                for row, (as_, ae, _), (ms, me, _) in zip(utt_rows, ann_expanded, auto_expanded):
                    key = (spk, sample_id, int(row["index"]))
                    mfa_bounds[key] = (ms, me)
                    ds = abs(as_ - ms) * 1000.0
                    de = abs(ae - me) * 1000.0
                    dmax = max(ds, de)
                    dmid = abs(0.5 * (as_ + ae) - 0.5 * (ms + me)) * 1000.0
                    shifts_by_op[row["human_op"]].append((ds, de, dmax, dmid))
                    shifts_by_op["all"].append((ds, de, dmax, dmid))

    audit_rows = []
    for op in ["all", "match", "substitute", "delete"]:
        arr = np.asarray(shifts_by_op[op], dtype=np.float64)
        ds, de, dmax, dmid = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        audit_rows.append({
            "operation": op,
            "matched_utterances": utt_exact_match,
            "total_utterances": utt_total,
            "segments": len(arr),
            "unchanged_lt_0_5ms_pct": round(float(100.0 * np.mean(dmax < 0.5)), 2),
            "mean_max_shift_ms": round(float(np.mean(dmax)), 2),
            "median_max_shift_ms": round(float(np.median(dmax)), 2),
            "p90_max_shift_ms": round(float(np.percentile(dmax, 90)), 2),
            "mean_midpoint_shift_ms": round(float(np.mean(dmid)), 2),
            "gt_10ms_pct": round(float(100.0 * np.mean(dmax > 10.0)), 2),
            "gt_20ms_pct": round(float(100.0 * np.mean(dmax > 20.0)), 2),
            "gt_40ms_pct": round(float(100.0 * np.mean(dmax > 40.0)), 2),
            "total_viet_insertion_tags": sum(insertion_counts.values()),
        })
    return mfa_bounds, audit_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Waveform-level boundary perturbation and uncorrected MFA sensitivity analysis.")
    parser.add_argument("--corpus-root", default=os.environ.get("L2ARCTIC_ROOT", PROJECT_ROOT / "data/external/l2arctic"))
    parser.add_argument("--pretrained-root", default=os.environ.get("MTAP_PRETRAINED_ROOT", PROJECT_ROOT / "data/external/pretrained"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", default="42,43,44,45,46")
    args = parser.parse_args()

    t0 = time.time()
    corpus_root = Path(args.corpus_root)
    pretrained_root = Path(args.pretrained_root)
    for input_path in (corpus_root, pretrained_root):
        if not input_path.is_dir():
            parser.error(f"Required directory is missing: {input_path}")
    device = args.device
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Vietnamese details rows
    details_path = PROJECT_ROOT / "data" / "eval_l2arctic_raw_regenerated_details.csv"
    viet_rows = []
    details_by_utt: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with details_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["speaker_id"] in VIET_SPEAKERS:
                row["index"] = int(row["index"])
                row["start_f"] = float(row["start"])
                row["end_f"] = float(row["end"])
                row["y_error"] = 0 if row["human_op"] == "match" else 1
                row["obs_label"] = observed_label(row)
                viet_rows.append(row)
                details_by_utt[(row["speaker_id"], row["sample_id"])].append(row)
    for k in details_by_utt:
        details_by_utt[k].sort(key=lambda r: r["index"])
    print(f"Loaded {len(viet_rows)} Vietnamese segments across {len(details_by_utt)} utterances.")

    # 2. Audit real raw MFA textgrid/ vs human annotation/
    mfa_bounds, audit_rows = audit_and_map_mfa_boundaries(corpus_root, details_by_utt)
    write_csv(OUT_DIR / "mfa_vs_annotation_boundary_audit.csv", audit_rows, list(audit_rows[0].keys()))
    print("MFA vs human annotation audit:")
    for r in audit_rows:
        print(" ", r)

    # 3. Load frozen Stage 1 C3 and Stage 2 C3 checkpoints for each Vietnamese speaker
    s1_ckpts = {}
    s2_ckpts = {}
    for spk in VIET_SPEAKERS:
        s1_path = PROJECT_ROOT / "data" / "models" / f"test_{spk}" / "source_only" / "posterior_canonical_duration_energy_wavlm_sa" / "meta_mdd_classifier.pt"
        s2_path = PROJECT_ROOT / "evidence" / "stage2" / "c3_refit" / f"test_{spk}" / "source_only" / "posterior_canonical_duration_energy_wavlm_sa" / "stage2_observed_phone_classifier.pt"
        s1_d = torch.load(s1_path, map_location="cpu", weights_only=False)
        s2_d = torch.load(s2_path, map_location="cpu", weights_only=False)

        m1 = Stage1MLP(len(s1_d["feature_names"]))
        m1.load_state_dict(s1_d["model"])
        m1.eval()
        s1_ckpts[spk] = {
            "model": m1,
            "mean": np.asarray(s1_d["mean"], dtype=np.float32),
            "std": np.asarray(s1_d["std"], dtype=np.float32),
            "phones": list(s1_d["phones"]),
            "sa_attrs": list(s1_d["sa_attrs"]),
            "train_stats": s1_d["train_feature_stats"],
            "threshold": float(s1_d["threshold"]),
        }

        raw_i2l = s2_d["id_to_label"]
        id_to_label = {i: v for i, v in enumerate(raw_i2l)} if isinstance(raw_i2l, list) else {int(k): v for k, v in raw_i2l.items()}
        m2 = Stage2MLP(len(s2_d["feature_names"]), len(id_to_label))
        m2.load_state_dict(s2_d["model"])
        m2.eval()
        s2_ckpts[spk] = {
            "model": m2,
            "mean": np.asarray(s2_d["mean"], dtype=np.float32),
            "std": np.asarray(s2_d["std"], dtype=np.float32),
            "phones": list(s2_d["phones"]),
            "sa_attrs": list(s2_d["sa_attrs"]),
            "train_stats": s2_d["train_feature_stats"],
            "id_to_label": id_to_label,
        }

    # Verify schema consistency
    phones = s1_ckpts["TLV"]["phones"]
    sa_attrs = s1_ckpts["TLV"]["sa_attrs"]
    phone_to_idx = {p: i for i, p in enumerate(phones)}
    sa_to_idx = {a: i for i, a in enumerate(sa_attrs)}

    # 4. Run the 3 frozen pretrained encoders sequentially (low peak VRAM) ONCE per utterance (600 WAVs)
    print(f"Preloading audio for {len(details_by_utt)} Vietnamese utterances...")
    t_enc = time.time()
    w2v_dir = pretrained_root / "facebook-wav2vec2-lv-60-espeak-cv-ft"
    sa_dir = pretrained_root / "mostafaashahin-SA_US_Adult"
    wavlm_dir = pretrained_root / "microsoft-wavlm-large"

    exp_attr_indices = {
        ph: [sa_to_idx[a] for a in attrs if a in sa_to_idx]
        for ph, attrs in EXPECTED_FEATURES.items()
    }

    utt_cache = {}
    utt_keys = sorted(details_by_utt.keys())
    for spk, sample_id in utt_keys:
        wav_path = corpus_root / spk / "wav" / f"{sample_id}.wav"
        audio, sr = read_audio16(wav_path)
        utt_cache[(spk, sample_id)] = {
            "audio": audio,
            "duration": len(audio) / float(sr),
            "utt_rms": rms(audio),
        }

    # 4a. Wav2Vec2-eSpeak CTC
    print(f"[1/3] Encoding Wav2Vec2-eSpeak on {device}...")
    w2v_ext = Wav2Vec2FeatureExtractor.from_pretrained(str(w2v_dir), local_files_only=True)
    w2v_mod = AutoModelForCTC.from_pretrained(str(w2v_dir), local_files_only=True).to(device).eval()
    w2v_vocab = json.loads((w2v_dir / "vocab.json").read_text(encoding="utf-8"))
    V_w2v = max(w2v_vocab.values()) + 1
    w2v_proj = np.zeros((V_w2v, len(phones)), dtype=np.float32)
    for tok, idx in w2v_vocab.items():
        norm_tok = normalize_model_token(tok)
        if norm_tok in phone_to_idx:
            w2v_proj[int(idx), phone_to_idx[norm_tok]] = 1.0
    with torch.inference_mode():
        for i, k in enumerate(utt_keys):
            inp = w2v_ext(utt_cache[k]["audio"], sampling_rate=TARGET_SR, return_tensors="pt", padding=False)
            probs_v = torch.softmax(w2v_mod(inp.input_values.to(device)).logits[0], dim=-1).cpu().numpy()
            utt_cache[k]["w2v42"] = (probs_v @ w2v_proj).astype(np.float32)
            if (i + 1) % 200 == 0 or (i + 1) == len(utt_keys):
                print(f"  Wav2Vec2 {i+1}/{len(utt_keys)} ({time.time() - t_enc:.1f}s)")
    del w2v_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4b. Speech Attribute CTC
    print(f"[2/3] Encoding SA_US_Adult on {device}...")
    sa_ext = Wav2Vec2FeatureExtractor.from_pretrained(str(sa_dir), local_files_only=True)
    sa_mod = AutoModelForCTC.from_pretrained(str(sa_dir), local_files_only=True).to(device).eval()
    sa_vocab = json.loads((sa_dir / "vocab.json").read_text(encoding="utf-8"))
    sa_p_ids = np.array([int(sa_vocab[f"p_{a}"]) for a in sa_attrs], dtype=np.int64)
    sa_n_ids = np.array([int(sa_vocab[f"n_{a}"]) for a in sa_attrs], dtype=np.int64)
    with torch.inference_mode():
        for i, k in enumerate(utt_keys):
            audio = utt_cache[k]["audio"]
            a_in = audio if len(audio) >= 8 else np.pad(audio, (0, 8 - len(audio)))
            inp_sa = sa_ext(a_in, sampling_rate=TARGET_SR, return_tensors="pt", padding=False)
            sa_probs_v = torch.softmax(sa_mod(inp_sa.input_values.to(device)).logits[0], dim=-1).cpu().numpy()
            utt_cache[k]["sa_p"] = sa_probs_v[:, sa_p_ids].astype(np.float32)
            utt_cache[k]["sa_n"] = sa_probs_v[:, sa_n_ids].astype(np.float32)
            if (i + 1) % 200 == 0 or (i + 1) == len(utt_keys):
                print(f"  SA {i+1}/{len(utt_keys)} ({time.time() - t_enc:.1f}s)")
    del sa_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4c. WavLM-Large
    print(f"[3/3] Encoding WavLM-Large on {device}...")
    wavlm_ext = Wav2Vec2FeatureExtractor.from_pretrained(str(wavlm_dir), local_files_only=True)
    wavlm_mod = AutoModel.from_pretrained(str(wavlm_dir), local_files_only=True).to(device).eval()
    with torch.inference_mode():
        for i, k in enumerate(utt_keys):
            inp_wl = wavlm_ext(utt_cache[k]["audio"], sampling_rate=TARGET_SR, return_tensors="pt", padding=False)
            hidden = wavlm_mod(inp_wl.input_values.to(device)).last_hidden_state[0]
            wl_norms = torch.linalg.norm(hidden, dim=1).cpu().numpy().astype(np.float32)
            utt_cache[k]["wl_norms"] = wl_norms
            utt_cache[k]["wl_utt_mean"] = float(wl_norms.mean()) + 1e-8
            if (i + 1) % 200 == 0 or (i + 1) == len(utt_keys):
                print(f"  WavLM {i+1}/{len(utt_keys)} ({time.time() - t_enc:.1f}s)")
    del wavlm_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def pool_and_evaluate(interval_override: dict[tuple[str, str, int], tuple[float, float]] | None,
                          subset_keys: set[tuple[str, str, int]] | None = None) -> dict:
        """Re-pool all features under given intervals and evaluate frozen Stage 1 C3 & Stage 2 C3."""
        y_true_all, s1_pred_all, op_all = [], [], []
        s2_true_all, s2_pred_all, raw_pred_all = [], [], []
        # Group by speaker for vectorized inference with each speaker's frozen checkpoint
        for spk in VIET_SPEAKERS:
            c1 = s1_ckpts[spk]
            c2 = s2_ckpts[spk]
            st1 = c1["train_stats"]
            st2 = c2["train_stats"]
            # Assemble X1 (using S1 train_feature_stats) and X2 (using S2 train_feature_stats)
            g_dur = max(float(st1["global_duration_mean"]), 1e-6)
            g_eng = max(float(st1["global_energy_mean"]), 1e-6)
            p_dur = st1["phone_duration_mean"]
            p_eng = st1["phone_energy_mean"]
            g_dur2 = max(float(st2["global_duration_mean"]), 1e-6)
            g_eng2 = max(float(st2["global_energy_mean"]), 1e-6)
            p_dur2 = st2["phone_duration_mean"]
            p_eng2 = st2["phone_energy_mean"]

            spk_rows = [r for r in viet_rows if r["speaker_id"] == spk]
            if subset_keys is not None:
                spk_rows = [r for r in spk_rows if (r["speaker_id"], r["sample_id"], r["index"]) in subset_keys]

            X1_raw = np.zeros((len(spk_rows), 130), dtype=np.float32)
            X2_raw = np.zeros((len(spk_rows), 130), dtype=np.float32)
            raw_preds = []
            for idx_r, row in enumerate(spk_rows):
                u = utt_cache[(spk, row["sample_id"])]
                key = (spk, row["sample_id"], row["index"])
                if interval_override is not None and key in interval_override:
                    st, en = interval_override[key]
                else:
                    st, en = row["start_f"], row["end_f"]
                dur = u["duration"]
                seg_dur = max(0.0, en - st)

                # 1. Wav2Vec2 42-phone posterior
                w2v = u["w2v42"]
                T1 = w2v.shape[0]
                fs1 = min(max(int(math.floor(max(0.0, st) / max(dur, 1e-6) * T1)), 0), T1 - 1)
                fe1 = min(max(int(math.ceil(max(0.0, en) / max(dur, 1e-6) * T1)), fs1 + 1), T1)
                p42 = w2v[fs1:fe1].mean(axis=0).astype(np.float64)
                tot = float(p42.sum())
                if tot > 1e-12:
                    p42 = p42 / tot
                order = np.argsort(-p42, kind="stable")
                top_idx = int(order[0])
                top_p = float(p42[top_idx])
                sec_p = float(p42[int(order[1])]) if len(order) > 1 else 0.0
                raw_preds.append(normalize_phone_stage2(phones[top_idx]))

                exp_ph = row["expected"]
                exp_idx = phone_to_idx.get(exp_ph, -1)
                exp_p = float(p42[exp_idx]) if exp_idx >= 0 else 0.0

                # 2. Energy ratio
                clip = clip_audio(u["audio"], st, en)
                eng_ratio = rms(clip) / max(u["utt_rms"], 1e-8)

                # 3. WavLM presence score
                wl = u["wl_norms"]
                T3 = wl.shape[0]
                fs3 = min(max(int(math.floor(max(0.0, st) / max(dur, 1e-6) * T3)), 0), T3 - 1)
                fe3 = min(max(int(math.ceil(max(0.0, en) / max(dur, 1e-6) * T3)), fs3 + 1), T3)
                wl_score = float(wl[fs3:fe3].mean()) / u["wl_utt_mean"]

                # 4. Speech Attribute 30 positive probs
                sap, san = u["sa_p"], u["sa_n"]
                T2 = sap.shape[0]
                fs2 = min(max(int(math.floor(max(0.0, st) / max(dur, 1e-6) * T2)), 0), T2 - 1)
                fe2 = min(max(int(math.ceil(max(0.0, en) / max(dur, 1e-6) * T2)), fs2 + 1), T2)
                avg_p = sap[fs2:fe2].mean(axis=0)
                avg_n = san[fs2:fe2].mean(axis=0)
                denom = avg_p + avg_n
                sa30 = np.where(denom > 1e-12, avg_p / np.maximum(denom, 1e-12), 0.5)
                a_idxs = exp_attr_indices.get(exp_ph)
                sa_match = float(sa30[a_idxs].mean()) if a_idxs else 0.5

                # Assemble exact 130-d vector matching 25_train_meta_mdd_classifier.py
                X1_raw[idx_r, 0:42] = p42
                if exp_idx >= 0:
                    X1_raw[idx_r, 42 + exp_idx] = 1.0
                X1_raw[idx_r, 84] = exp_p
                X1_raw[idx_r, 85] = top_p
                X1_raw[idx_r, 86] = sec_p
                X1_raw[idx_r, 87] = top_p / max(sec_p, 1e-6)
                X1_raw[idx_r, 88] = top_p - sec_p
                X1_raw[idx_r, 89] = entropy_vec(p42)
                X1_raw[idx_r, 90] = seg_dur
                X1_raw[idx_r, 91] = math.log(max(seg_dur, 1e-6))
                X1_raw[idx_r, 92] = seg_dur / max(dur, 1e-6)
                X1_raw[idx_r, 96] = eng_ratio
                X1_raw[idx_r, 98] = wl_score
                X1_raw[idx_r, 99] = sa_match
                X1_raw[idx_r, 100:130] = sa30
                X2_raw[idx_r] = X1_raw[idx_r]

                pd_mean1 = max(float(p_dur.get(exp_ph, g_dur)), 1e-6)
                pd_ratio1 = seg_dur / pd_mean1
                X1_raw[idx_r, 93] = seg_dur / g_dur
                X1_raw[idx_r, 94] = pd_ratio1
                X1_raw[idx_r, 95] = math.log(max(pd_ratio1, 1e-6))
                pe_mean1 = max(float(p_eng.get(exp_ph, g_eng)), 1e-6)
                X1_raw[idx_r, 97] = eng_ratio / pe_mean1

                pd_mean2 = max(float(p_dur2.get(exp_ph, g_dur2)), 1e-6)
                pd_ratio2 = seg_dur / pd_mean2
                X2_raw[idx_r, 93] = seg_dur / g_dur2
                X2_raw[idx_r, 94] = pd_ratio2
                X2_raw[idx_r, 95] = math.log(max(pd_ratio2, 1e-6))
                pe_mean2 = max(float(p_eng2.get(exp_ph, g_eng2)), 1e-6)
                X2_raw[idx_r, 97] = eng_ratio / pe_mean2

            # Stage 1 inference
            X1 = (X1_raw - c1["mean"]) / c1["std"]
            with torch.no_grad():
                p1 = torch.softmax(c1["model"](torch.from_numpy(X1)), dim=-1)[:, 1].numpy()
            pred1 = (p1 >= c1["threshold"]).astype(np.int64)

            # Stage 2 inference
            X2 = (X2_raw - c2["mean"]) / c2["std"]
            with torch.no_grad():
                logits2 = c2["model"](torch.from_numpy(X2))
                pred2_ids = torch.argmax(logits2, dim=-1).numpy()
            pred2_labels = [c2["id_to_label"][int(i)] for i in pred2_ids]

            y_true_all.extend(r["y_error"] for r in spk_rows)
            s1_pred_all.extend(pred1.tolist())
            op_all.extend(r["human_op"] for r in spk_rows)
            s2_true_all.extend(r["obs_label"] for r in spk_rows)
            s2_pred_all.extend(pred2_labels)
            raw_pred_all.extend(raw_preds)

        y_t = np.asarray(y_true_all, dtype=np.int64)
        p_1 = np.asarray(s1_pred_all, dtype=np.int64)
        ops = np.asarray(op_all)
        bm = binary_metrics(y_t, p_1)

        # Stage 2 metrics: overall, sub, del (oracle, gated on THIS condition's S1 flags, and end-to-end)
        def s2_stats(mask: np.ndarray) -> dict[str, float]:
            n_err = int(mask.sum())
            if n_err == 0:
                return {"n": 0, "s1_rec": 0.0, "s2_oracle": 0.0, "s2_gated": 0.0, "s2_e2e": 0.0, "raw_gated": 0.0}
            idxs = np.where(mask)[0]
            flagged = [i for i in idxs if p_1[i] == 1]
            s1_rec = len(flagged) / n_err
            oracle_c = sum(1 for i in idxs if s2_pred_all[i] == s2_true_all[i])
            gated_c = sum(1 for i in flagged if s2_pred_all[i] == s2_true_all[i])
            raw_gated_c = sum(1 for i in flagged if raw_pred_all[i] == s2_true_all[i])
            return {
                "n": n_err,
                "flagged": len(flagged),
                "s1_rec": s1_rec,
                "s2_oracle": oracle_c / n_err,
                "s2_gated": gated_c / len(flagged) if flagged else 0.0,
                "s2_e2e": gated_c / n_err,
                "raw_gated": raw_gated_c / len(flagged) if flagged else 0.0,
            }

        err_mask = (ops != "match")
        sub_mask = (ops == "substitute")
        del_mask = (ops == "delete")
        match_mask = (ops == "match")
        match_fpr = float(np.mean(p_1[match_mask] == 1)) if match_mask.sum() else 0.0

        return {
            "n_total": len(y_t),
            "n_match": int(match_mask.sum()),
            "n_err": int(err_mask.sum()),
            "n_sub": int(sub_mask.sum()),
            "n_del": int(del_mask.sum()),
            "s1_precision": bm["precision"],
            "s1_recall": bm["recall"],
            "s1_f1": bm["f1"],
            "s1_mcc": bm["mcc"],
            "s1_specificity": bm["specificity"],
            "s1_fpr": match_fpr,
            "s1_bal_acc": bm["balanced_accuracy"],
            "all_err": s2_stats(err_mask),
            "sub": s2_stats(sub_mask),
            "del": s2_stats(del_mask),
        }

    def perturb_intervals(mode: str, max_ms: float, seed: int) -> dict[tuple[str, str, int], tuple[float, float]]:
        """Perturb parent intervals consistently (shared-anchor ER rows share the same parent interval shift)."""
        rng = np.random.default_rng(seed)
        out = {}
        delta_s = max_ms / 1000.0
        for (spk, sample_id), rows in details_by_utt.items():
            utt_dur = utt_cache[(spk, sample_id)]["duration"]
            # Group by original (start, end) so ER shared-anchor rows move together physically
            parent_map: dict[tuple[float, float], tuple[float, float]] = {}
            for r in rows:
                orig = (r["start_f"], r["end_f"])
                if orig not in parent_map:
                    st, en = orig
                    if mode == "jitter":
                        ds = float(rng.uniform(-delta_s, delta_s))
                        de = float(rng.uniform(-delta_s, delta_s))
                        nst = max(0.0, min(utt_dur - 0.005, st + ds))
                        nen = max(0.005, min(utt_dur, en + de))
                        if nen - nst < 0.005:
                            mid = max(0.0025, min(utt_dur - 0.0025, 0.5 * (nst + nen)))
                            nst, nen = mid - 0.0025, mid + 0.0025
                    elif mode == "shift":
                        sh = float(rng.uniform(-delta_s, delta_s))
                        dur_seg = max(0.005, en - st)
                        nst = max(0.0, min(utt_dur - dur_seg, st + sh))
                        nen = min(utt_dur, nst + dur_seg)
                    else:
                        raise ValueError(mode)
                    parent_map[orig] = (nst, nen)
                out[(spk, sample_id, r["index"])] = parent_map[orig]
        return out

    # 5. Evaluate 0ms reproduction + synthetic perturbations across all 20,646 segments
    overall_rows = []
    by_op_rows = []

    def record_condition(name: str, scope: str, runs: list[dict]) -> None:
        def agg(fn):
            vals = [fn(r) for r in runs]
            return float(np.mean(vals)), float(np.std(vals, ddof=0))

        f1_m, f1_s = agg(lambda r: 100.0 * r["s1_f1"])
        mcc_m, mcc_s = agg(lambda r: r["s1_mcc"])
        rec_m, rec_s = agg(lambda r: 100.0 * r["s1_recall"])
        fpr_m, fpr_s = agg(lambda r: 100.0 * r["s1_fpr"])
        prec_m, _ = agg(lambda r: 100.0 * r["s1_precision"])
        s2g_m, s2g_s = agg(lambda r: 100.0 * r["all_err"]["s2_gated"])
        s2o_m, _ = agg(lambda r: 100.0 * r["all_err"]["s2_oracle"])
        e2e_m, e2e_s = agg(lambda r: 100.0 * r["all_err"]["s2_e2e"])
        sub_rec_m, _ = agg(lambda r: 100.0 * r["sub"]["s1_rec"])
        sub_s2g_m, _ = agg(lambda r: 100.0 * r["sub"]["s2_gated"])
        sub_e2e_m, _ = agg(lambda r: 100.0 * r["sub"]["s2_e2e"])
        del_rec_m, _ = agg(lambda r: 100.0 * r["del"]["s1_rec"])
        del_s2g_m, _ = agg(lambda r: 100.0 * r["del"]["s2_gated"])
        del_e2e_m, _ = agg(lambda r: 100.0 * r["del"]["s2_e2e"])

        row = {
            "condition": name,
            "scope": scope,
            "n_seeds": len(runs),
            "n_segments": runs[0]["n_total"],
            "n_errors": runs[0]["n_err"],
            "s1_precision_pct": round(prec_m, 2),
            "s1_recall_pct": round(rec_m, 2),
            "s1_recall_sd": round(rec_s, 2),
            "s1_fpr_pct": round(fpr_m, 2),
            "s1_fpr_sd": round(fpr_s, 2),
            "s1_f1_pct": round(f1_m, 2),
            "s1_f1_sd": round(f1_s, 2),
            "s1_mcc": round(mcc_m, 4),
            "s1_mcc_sd": round(mcc_s, 4),
            "s2_oracle_pct": round(s2o_m, 2),
            "s2_gated_pct": round(s2g_m, 2),
            "s2_gated_sd": round(s2g_s, 2),
            "s2_e2e_pct": round(e2e_m, 2),
            "s2_e2e_sd": round(e2e_s, 2),
            "sub_s1_rec_pct": round(sub_rec_m, 2),
            "sub_s2_gated_pct": round(sub_s2g_m, 2),
            "sub_e2e_pct": round(sub_e2e_m, 2),
            "del_s1_rec_pct": round(del_rec_m, 2),
            "del_s2_gated_pct": round(del_s2g_m, 2),
            "del_e2e_pct": round(del_e2e_m, 2),
        }
        overall_rows.append(row)
        print(f"  {name:28s} [{scope:14s}] S1 F1={f1_m:.2f}±{f1_s:.2f}% MCC={mcc_m:.4f} FPR={fpr_m:.2f}% | "
              f"S2Gate={s2g_m:.2f}% E2E={e2e_m:.2f}% | "
              f"Sub(Rec={sub_rec_m:.2f}%,S2={sub_s2g_m:.2f}%,E2E={sub_e2e_m:.2f}%) | "
              f"Del(Rec={del_rec_m:.2f}%,S2={del_s2g_m:.2f}%,E2E={del_e2e_m:.2f}%)")

        for op_name in ["substitute", "delete"]:
            key_op = "sub" if op_name == "substitute" else "del"
            by_op_rows.append({
                "condition": name,
                "scope": scope,
                "operation": op_name,
                "n_errors": runs[0][key_op]["n"],
                "s1_recall_pct": round(agg(lambda r: 100.0 * r[key_op]["s1_rec"])[0], 2),
                "s2_oracle_pct": round(agg(lambda r: 100.0 * r[key_op]["s2_oracle"])[0], 2),
                "s2_gated_pct": round(agg(lambda r: 100.0 * r[key_op]["s2_gated"])[0], 2),
                "s2_e2e_pct": round(agg(lambda r: 100.0 * r[key_op]["s2_e2e"])[0], 2),
            })

    print("\n=== FULL VIETNAMESE (600 utts, 20,646 segments): 0ms Reproduction & Synthetic Perturbation ===")
    res_0ms = pool_and_evaluate(None, None)
    record_condition("0ms_annotation_reproduced", "full_600_utts", [res_0ms])

    for ms in [10.0, 20.0, 40.0]:
        runs = [pool_and_evaluate(perturb_intervals("jitter", ms, sd), None) for sd in seeds]
        record_condition(f"jitter_pm_{int(ms)}ms", "full_600_utts", runs)

    runs_sh20 = [pool_and_evaluate(perturb_intervals("shift", 20.0, sd), None) for sd in seeds]
    record_condition("shift_pm_20ms", "full_600_utts", runs_sh20)

    n_mfa_utts = int(audit_rows[0]["matched_utterances"])
    print(f"\n=== REAL UNCORRECTED MFA vs HUMAN ANNOTATION ({n_mfa_utts} exact-sequence utterances) ===")
    mfa_subset = set(mfa_bounds.keys())
    res_ann_sub = pool_and_evaluate(None, mfa_subset)
    res_mfa_sub = pool_and_evaluate(mfa_bounds, mfa_subset)
    record_condition(f"human_annotation_{n_mfa_utts}utts", f"matched_{n_mfa_utts}", [res_ann_sub])
    record_condition(f"raw_mfa_textgrid_{n_mfa_utts}utts", f"matched_{n_mfa_utts}", [res_mfa_sub])

    write_csv(OUT_DIR / "boundary_perturbation_overall.csv", overall_rows, list(overall_rows[0].keys()))
    write_csv(OUT_DIR / "boundary_perturbation_by_op.csv", by_op_rows, list(by_op_rows[0].keys()))
    print(f"\nCompleted in {time.time() - t0:.1f}s. Saved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
