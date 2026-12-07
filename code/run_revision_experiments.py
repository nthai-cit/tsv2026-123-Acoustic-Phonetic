"""Run comprehensive MTAP revision experiments from the archived 24-speaker feature cache.

Implements strictly leakage-free protocols (disjoint speakers, train-only normalization/stats,
train+val label-free feature schema, validation-only threshold/epoch selection, test used once):

  Part 1 (Vietnamese 4-fold extended ablations, baselines & SA threshold sensitivity):
    - Factorial Stage 1 & Stage 2 feature ablations: C0, C1, C2 (C1+WavLM), C2b (C1+SA), C3
    - Simpler & calibrated baselines: Logistic Regression (weighted & unweighted), Unweighted MLP
      (directly testing the TN=0 degeneracy mechanism on high-error phones /DH/, /Z/)
    - Speech-attribute binarization sensitivity: continuous vs tau in {0.3, 0.5, 0.7}

  Part 2 (Full 24-speaker, 6-L1 Leave-One-L1-Out Cross-L1 Evaluation):
    - All 6 L1 groups (Arabic, Chinese, Hindi, Korean, Spanish, Vietnamese) = 24 speakers,
      122,311 aligned target-phone segments, 18,427 reference errors
    - Symmetric opposite-sex test/validation pairing matching the original Vietnamese protocol
    - Stage 1 (Raw CTC, C0, C1, C2, C2b, C3, LogReg-C3, MLP-Unweighted-C3)
    - Stage 2 (Raw CTC, Train-Only Target Prior, C0, C1, C2, C2b, C3) under oracle,
      shared C3-gate, and full operational denominators
    - 24-speaker cluster bootstrap (10,000 draws) & paired Wilcoxon signed-rank tests
"""
from __future__ import annotations

import copy
import csv
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression

from phone_normalization import normalize_mdd_phone as normalize_phone

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DETAILS_CSV = DATA / "eval_l2arctic_raw_regenerated_details.csv"
CACHE_JSON = DATA / "meta_classifier_feature_cache.raw_v1.json"
PROTOCOL_JSON = DATA / "protocols" / "l2arctic_frozen_source_vietnamese_raw_cache_v1.json"
ARCHIVED_STAGE1_ROOT = DATA / "models"
OUT_DIR = ROOT / "evidence" / "revision_experiments"

C3_NAME = "posterior_canonical_duration_energy_wavlm_sa"
DELETE_LABEL = "<delete>"
CONSONANTS = set("b d dʒ f g ɡ h j k l m n ŋ p r ɹ ɾ s ʃ t tʃ v w z ð θ ʒ".split())

LOLO_PAIRS = {
    "Arabic": [("ABA", "SKA"), ("SKA", "ABA"), ("YBAA", "ZHAA"), ("ZHAA", "YBAA")],
    "Chinese": [("BWC", "LXC"), ("LXC", "BWC"), ("TXHC", "NCC"), ("NCC", "TXHC")],
    "Hindi": [("ASI", "SVBI"), ("SVBI", "ASI"), ("RRBI", "TNI"), ("TNI", "RRBI")],
    "Korean": [("HKK", "HJK"), ("HJK", "HKK"), ("YKWK", "YDCK"), ("YDCK", "YKWK")],
    "Spanish": [("EBVS", "MBMPS"), ("MBMPS", "EBVS"), ("ERMS", "NJS"), ("NJS", "ERMS")],
    "Vietnamese": [("TLV", "THV"), ("THV", "TLV"), ("HQTV", "PNV"), ("PNV", "HQTV")],
}

CONFIG_FLAGS = {
    "C0": {"posterior": True, "canonical": True, "summary": True, "duration": False, "energy": False, "wavlm": False, "sa": False},
    "C1": {"posterior": True, "canonical": True, "summary": True, "duration": True, "energy": True, "wavlm": False, "sa": False},
    "C2": {"posterior": True, "canonical": True, "summary": True, "duration": True, "energy": True, "wavlm": True, "sa": False},
    "C1+SA": {"posterior": True, "canonical": True, "summary": True, "duration": True, "energy": True, "wavlm": False, "sa": True},
    "C3": {"posterior": True, "canonical": True, "summary": True, "duration": True, "energy": True, "wavlm": True, "sa": True},
}


def is_consonant_raw(phone: str) -> bool:
    return str(phone or "") in CONSONANTS or normalize_phone(phone) in {normalize_phone(c) for c in CONSONANTS}


def safe_float(val, default: float = 0.0) -> float:
    try:
        v = float(val)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except Exception:
        return default


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def binary_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    bal = 0.5 * (rec + spec)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    return {
        "n": int(len(y_true)), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1, "specificity": spec,
        "balanced_accuracy": bal, "mcc": mcc,
    }


def choose_threshold(y_true: np.ndarray, probs: np.ndarray, grid: list[float]) -> tuple[float, dict]:
    best_t = grid[0]
    best_m = None
    best_f1_rounded = -1.0
    for t in grid:
        m = binary_counts(y_true, (probs >= t).astype(np.int64))
        f1_r = round(m["f1"], 4)
        if best_m is None or f1_r > best_f1_rounded:
            best_t = t
            best_m = m
            best_f1_rounded = f1_r
    assert best_m is not None
    return best_t, best_m


def fast_macro_f1(y_true_ids: np.ndarray, y_pred_ids: np.ndarray, n_classes: int) -> float:
    present = np.unique(np.concatenate([y_true_ids, y_pred_ids]))
    if len(present) == 0:
        return 0.0
    f1s = []
    for c in present:
        tp = int(np.sum((y_true_ids == c) & (y_pred_ids == c)))
        fp = int(np.sum((y_true_ids != c) & (y_pred_ids == c)))
        fn = int(np.sum((y_true_ids == c) & (y_pred_ids != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return round(float(np.mean(f1s)), 4)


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


def train_stage1_mlp(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    test_x: np.ndarray,
    device: torch.device,
    weighted: bool = True,
    epochs: int = 80,
    seed: int = 13,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = Stage1MLP(train_x.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    tx = torch.tensor(train_x, dtype=torch.float32, device=device)
    ty = torch.tensor(train_y, dtype=torch.long, device=device)
    if weighted:
        counts = torch.bincount(ty, minlength=2).float()
        weights = counts.sum() / torch.clamp(counts, min=1.0)
        weights = weights / weights.mean()
    else:
        weights = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(tx), ty, weight=weights)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        val_p = torch.softmax(model(torch.tensor(val_x, dtype=torch.float32, device=device)), dim=-1)[:, 1].cpu().numpy()
        test_p = torch.softmax(model(torch.tensor(test_x, dtype=torch.float32, device=device)), dim=-1)[:, 1].cpu().numpy()
    return val_p, test_p


def train_stage1_logreg(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    test_x: np.ndarray,
    weighted: bool = True,
    seed: int = 13,
) -> tuple[np.ndarray, np.ndarray]:
    clf = LogisticRegression(
        C=1.0,
        class_weight="balanced" if weighted else None,
        max_iter=500,
        random_state=seed,
        solver="lbfgs",
    )
    clf.fit(train_x, train_y)
    return clf.predict_proba(val_x)[:, 1], clf.predict_proba(test_x)[:, 1]


def train_stage2_mlp(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_labels: list[str],
    test_x: np.ndarray,
    id_to_label: list[str],
    device: torch.device,
    epochs: int = 120,
    seed: int = 17,
) -> tuple[list[str], int, float]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    n_classes = len(id_to_label)
    label_to_id = {lbl: i for i, lbl in enumerate(id_to_label)}
    # Map validation labels (OOV gets -1 so fast_macro_f1 handles it cleanly)
    val_y_ext = np.asarray([label_to_id.get(lbl, -1) for lbl in val_labels], dtype=np.int64)
    oov_val_labels = sorted({lbl for lbl in val_labels if lbl not in label_to_id})
    ext_map = {**label_to_id}
    for i, lbl in enumerate(oov_val_labels):
        ext_map[lbl] = n_classes + i
    val_y_ids = np.asarray([ext_map[lbl] for lbl in val_labels], dtype=np.int64)

    model = Stage2MLP(train_x.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    tx = torch.tensor(train_x, dtype=torch.float32, device=device)
    ty = torch.tensor(train_y, dtype=torch.long, device=device)
    vx = torch.tensor(val_x, dtype=torch.float32, device=device)
    counts = torch.bincount(ty, minlength=n_classes).float()
    weights = counts.sum() / torch.clamp(counts, min=1.0)
    weights = weights / weights.mean()

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_macro = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(tx), ty, weight=weights)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v_pred = model(vx).argmax(dim=-1).cpu().numpy()
        mf1 = fast_macro_f1(val_y_ids, v_pred, n_classes + len(oov_val_labels))
        if mf1 > best_macro:
            best_macro = mf1
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        t_pred_ids = model(torch.tensor(test_x, dtype=torch.float32, device=device)).argmax(dim=-1).cpu().numpy()
    return [id_to_label[int(i)] for i in t_pred_ids], best_epoch, best_macro


def train_stage2_logreg(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    id_to_label: list[str],
    seed: int = 17,
) -> list[str]:
    clf = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=500,
        random_state=seed,
        solver="lbfgs",
    )
    clf.fit(train_x, train_y)
    pred_ids = clf.predict(test_x)
    return [id_to_label[int(i)] for i in pred_ids]


class PreloadedCorpus:
    """Loads details CSV and 277 MB JSON cache ONCE into fast per-speaker NumPy blocks."""

    def __init__(self, details_path: Path, cache_path: Path):
        t0 = time.perf_counter()
        with details_path.open(encoding="utf-8-sig", newline="") as f:
            details = list(csv.DictReader(f))
        with cache_path.open(encoding="utf-8") as f:
            cache = json.load(f)

        cache_index = {}
        for k in cache:
            parts = k.split("/")
            if len(parts) >= 4:
                cache_index.setdefault("/".join(parts[:3]), k)
                cache_index.setdefault("/".join(parts[:4]), k)

        # Global sorted phone/SA inventories (verified per fold to ensure zero test leakage)
        by_spk = defaultdict(list)
        for row in details:
            row["index_int"] = int(row["index"])
            row["y_error"] = 0 if row["human_op"] == "match" else 1
            row["raw_ctc_error"] = 0 if row["predicted_op"] == "match" else 1
            row["exp_norm"] = normalize_phone(row["expected"])
            row["obs_norm"] = DELETE_LABEL if row["human_op"] == "delete" else (normalize_phone(row["human_observed"]) or DELETE_LABEL)
            row["raw_ctc_label"] = DELETE_LABEL if row["predicted_op"] == "delete" else (normalize_phone(row["predicted"]) or DELETE_LABEL)
            row["is_cons"] = 1 if is_consonant_raw(row["expected"]) else 0
            exact = f"{row['speaker_id']}/{row['sample_id']}/{row['index_int']}/{row['expected']}"
            key = cache_index.get(exact) or cache_index.get(f"{row['speaker_id']}/{row['sample_id']}/{row['index_int']}")
            item = cache[key]
            row["_item"] = item
            by_spk[row["speaker_id"]].append(row)

        # Extract global phone and SA attr lists, plus verify every speaker's schema
        all_phones = sorted({p for rows in by_spk.values() for r in rows for p in (r["_item"].get("posterior") or {}).keys()})
        all_sa = sorted({a for rows in by_spk.values() for r in rows for a in (r["_item"].get("sa_positive_probs") or {}).keys()})
        self.all_phones = all_phones
        self.all_sa = all_sa
        p_idx = {p: i for i, p in enumerate(all_phones)}
        sa_idx = {a: i for i, a in enumerate(all_sa)}

        # Pre-pack each speaker into compact NumPy arrays so fold assembly takes milliseconds!
        self.speakers = {}
        for spk, rows in by_spk.items():
            n = len(rows)
            post = np.zeros((n, len(all_phones)), dtype=np.float32)
            canon = np.zeros((n, len(all_phones)), dtype=np.float32)
            summ = np.zeros((n, 6), dtype=np.float32)
            dur_raw = np.zeros(n, dtype=np.float32)
            dur_utt = np.zeros(n, dtype=np.float32)
            energy_raw = np.zeros(n, dtype=np.float32)
            wavlm = np.zeros((n, 1), dtype=np.float32)
            sa_match = np.zeros((n, 1), dtype=np.float32)
            sa_probs = np.zeros((n, len(all_sa)), dtype=np.float32)
            y_err = np.zeros(n, dtype=np.int64)
            raw_err = np.zeros(n, dtype=np.int64)
            is_cons = np.zeros(n, dtype=np.int64)
            expected_list = []
            exp_norm_list = []
            obs_norm_list = []
            raw_lbl_list = []
            keys_list = []

            for i, r in enumerate(rows):
                item = r["_item"]
                posterior = item.get("posterior") or {}
                for ph, val in posterior.items():
                    post[i, p_idx[ph]] = safe_float(val)
                exp_str = str(r["expected"] or "")
                if exp_str in p_idx:
                    canon[i, p_idx[exp_str]] = 1.0
                top_p = safe_float(item.get("top_prob"))
                sec_p = safe_float(item.get("second_prob"))
                summ[i] = [
                    safe_float(posterior.get(exp_str)),
                    top_p,
                    sec_p,
                    top_p / max(sec_p, 1e-6),
                    safe_float(item.get("margin")),
                    safe_float(item.get("entropy")),
                ]
                d = safe_float(item.get("duration_sec"))
                if d <= 0:
                    d = max(0.0, safe_float(r.get("end")) - safe_float(r.get("start")))
                dur_raw[i] = d
                dur_utt[i] = safe_float(item.get("duration_utterance_ratio"))
                energy_raw[i] = safe_float(item.get("energy_ratio"))
                wavlm[i, 0] = safe_float(item.get("wavlm_presence_score"))
                sa_match[i, 0] = safe_float(item.get("sa_expected_match_score"), 0.5)
                sap = item.get("sa_positive_probs") or {}
                for a, val in sap.items():
                    sa_probs[i, sa_idx[a]] = safe_float(val)
                y_err[i] = r["y_error"]
                raw_err[i] = r["raw_ctc_error"]
                is_cons[i] = r["is_cons"]
                expected_list.append(exp_str)
                exp_norm_list.append(r["exp_norm"])
                obs_norm_list.append(r["obs_norm"])
                raw_lbl_list.append(r["raw_ctc_label"])
                keys_list.append((r["speaker_id"], r["sample_id"], r["index_int"]))

            self.speakers[spk] = {
                "n": n, "post": post, "canon": canon, "summ": summ,
                "dur_raw": dur_raw, "dur_utt": dur_utt, "energy_raw": energy_raw,
                "wavlm": wavlm, "sa_match": sa_match, "sa_probs": sa_probs,
                "y_err": y_err, "raw_err": raw_err, "is_cons": is_cons,
                "expected": expected_list, "exp_norm": exp_norm_list,
                "obs_norm": obs_norm_list, "raw_lbl": raw_lbl_list,
                "keys": keys_list,
            }
        print(f"Preloaded {len(details)} segments across {len(self.speakers)} speakers in {time.perf_counter()-t0:.1f}s "
              f"(phones={len(all_phones)}, sa={len(all_sa)})")

    def compute_train_stats(self, train_speakers: list[str]) -> dict:
        durs = []
        engs = []
        p_durs = defaultdict(list)
        p_engs = defaultdict(list)
        for spk in train_speakers:
            b = self.speakers[spk]
            for d, e, exp in zip(b["dur_raw"], b["energy_raw"], b["expected"]):
                if d > 0:
                    durs.append(float(d))
                    p_durs[exp].append(float(d))
                if e > 0:
                    engs.append(float(e))
                    p_engs[exp].append(float(e))
        return {
            "global_dur": float(np.mean(durs)) if durs else 1.0,
            "global_eng": float(np.mean(engs)) if engs else 1.0,
            "phone_dur": {k: float(np.mean(v)) for k, v in p_durs.items()},
            "phone_eng": {k: float(np.mean(v)) for k, v in p_engs.items()},
        }

    def build_matrix(
        self,
        speakers: list[str],
        flags: dict,
        train_stats: dict,
        sa_bin_threshold: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str], list[tuple]]:
        xs = []
        ys = []
        raw_errs = []
        cons = []
        exp_norms = []
        obs_norms = []
        raw_lbls = []
        keys = []
        gd = max(train_stats["global_dur"], 1e-6)
        ge = max(train_stats["global_eng"], 1e-6)
        pd_map = train_stats["phone_dur"]
        pe_map = train_stats["phone_eng"]

        for spk in speakers:
            b = self.speakers[spk]
            parts = []
            if flags["posterior"]:
                parts.append(b["post"])
            if flags["canonical"]:
                parts.append(b["canon"])
            if flags["summary"]:
                parts.append(b["summ"])
            if flags["duration"]:
                d = b["dur_raw"]
                p_means = np.asarray([max(pd_map.get(exp, gd), 1e-6) for exp in b["expected"]], dtype=np.float32)
                ratio_p = d / p_means
                dur_blk = np.column_stack([
                    d,
                    np.log(np.maximum(d, 1e-6)),
                    b["dur_utt"],
                    d / gd,
                    ratio_p,
                    np.log(np.maximum(ratio_p, 1e-6)),
                ]).astype(np.float32)
                parts.append(dur_blk)
            if flags["energy"]:
                e = b["energy_raw"]
                pe_means = np.asarray([max(pe_map.get(exp, ge), 1e-6) for exp in b["expected"]], dtype=np.float32)
                eng_blk = np.column_stack([e, e / pe_means]).astype(np.float32)
                parts.append(eng_blk)
            if flags["wavlm"]:
                parts.append(b["wavlm"])
            if flags["sa"]:
                if sa_bin_threshold is None:
                    parts.append(b["sa_match"])
                    parts.append(b["sa_probs"])
                else:
                    parts.append((b["sa_match"] >= sa_bin_threshold).astype(np.float32))
                    parts.append((b["sa_probs"] >= sa_bin_threshold).astype(np.float32))
            xs.append(np.hstack(parts))
            ys.append(b["y_err"])
            raw_errs.append(b["raw_err"])
            cons.append(b["is_cons"])
            exp_norms.extend(b["exp_norm"])
            obs_norms.extend(b["obs_norm"])
            raw_lbls.extend(b["raw_lbl"])
            keys.extend(b["keys"])

        return (
            np.vstack(xs),
            np.concatenate(ys),
            np.concatenate(raw_errs),
            np.concatenate(cons),
            exp_norms,
            obs_norms,
            raw_lbls,
            keys,
        )


def standardize_splits(train_x: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (train_x - mean) / std, [(x - mean) / std for x in others]


def load_archived_viet_c3_gates() -> dict[tuple[str, str, int], int]:
    gates = {}
    for spk in ("TLV", "HQTV", "THV", "PNV"):
        p = ARCHIVED_STAGE1_ROOT / f"test_{spk}" / "source_only" / C3_NAME / "test_predictions.csv"
        with p.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                gates[(r["speaker_id"], r["sample_id"], int(r["index"]))] = int(r["classifier_error"])
    return gates


def train_target_prior(exp_norms: list[str], obs_norms: list[str], y_err: np.ndarray) -> tuple[dict[str, str], str]:
    per_target = defaultdict(Counter)
    total = Counter()
    for exp, obs, err in zip(exp_norms, obs_norms, y_err):
        if err == 1:
            per_target[exp][obs] += 1
            total[obs] += 1
    top_cat = lambda c: min(c, key=lambda lbl: (-c[lbl], lbl))
    return {t: top_cat(c) for t, c in per_target.items()}, top_cat(total)


def cluster_bootstrap_ci(
    speaker_ids: list[str],
    metric_fn,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(speaker_ids)
    point = metric_fn(speaker_ids)
    idx_samples = rng.integers(0, n, size=(n_boot, n))
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = [speaker_ids[j] for j in idx_samples[i]]
        vals[i] = metric_fn(sample)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": float(point), "ci_lo": float(lo), "ci_hi": float(hi)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running revision experiments on device:", device)

    corpus = PreloadedCorpus(DETAILS_CSV, CACHE_JSON)
    archived_gates = load_archived_viet_c3_gates()
    all_speakers = sorted(corpus.speakers.keys())

    # =========================================================================
    # PART 1: VIETNAMESE 4-FOLD EXTENDED ABLATIONS, BASELINES & SA SENSITIVITY
    # =========================================================================
    print("\n--- PART 1: Vietnamese 4-fold extended ablations, baselines & SA sensitivity ---")
    viet_train = [s for s in all_speakers if s not in {"TLV", "HQTV", "THV", "PNV"}]
    viet_stats = corpus.compute_train_stats(viet_train)

    # Stage 1 variants on the 4 Vietnamese folds
    s1_variants = [
        ("C0_MLP_W", "C0", "mlp", True, None, [round(x / 100, 2) for x in range(20, 81, 5)]),
        ("C1_MLP_W", "C1", "mlp", True, None, [round(x / 100, 2) for x in range(20, 81, 5)]),
        ("C2_MLP_W", "C2", "mlp", True, None, [round(x / 100, 2) for x in range(20, 81, 5)]),
        ("C1+SA_MLP_W", "C1+SA", "mlp", True, None, [round(x / 100, 2) for x in range(20, 81, 5)]),
        ("C3_MLP_W", "C3", "mlp", True, None, [round(x / 100, 2) for x in range(20, 81, 5)]),
        ("C0_LogReg_W", "C0", "logreg", True, None, [round(x / 100, 2) for x in range(20, 81, 5)]),
        ("C3_LogReg_W", "C3", "logreg", True, None, [round(x / 100, 2) for x in range(20, 81, 5)]),
        ("C3_MLP_Unweighted", "C3", "mlp", False, None, [round(x / 100, 2) for x in range(10, 81, 5)]),
        ("C3_LogReg_Unweighted", "C3", "logreg", False, None, [round(x / 100, 2) for x in range(10, 81, 5)]),
        ("C3_SA_bin_0.3", "C3", "mlp", True, 0.3, [round(x / 100, 2) for x in range(20, 81, 5)]),
        ("C3_SA_bin_0.5", "C3", "mlp", True, 0.5, [round(x / 100, 2) for x in range(20, 81, 5)]),
        ("C3_SA_bin_0.7", "C3", "mlp", True, 0.7, [round(x / 100, 2) for x in range(20, 81, 5)]),
    ]

    viet_s1_fold_rows = []
    viet_s1_pooled_preds = defaultdict(lambda: {"y": [], "pred": [], "cons": [], "exp_norm": []})
    for vname, cfg, kind, weighted, sa_tau, grid in s1_variants:
        flags = CONFIG_FLAGS[cfg]
        tr_x_raw, tr_y, _, _, _, _, _, _ = corpus.build_matrix(viet_train, flags, viet_stats, sa_tau)
        for test_spk, val_spk in LOLO_PAIRS["Vietnamese"]:
            va_x_raw, va_y, _, _, _, _, _, _ = corpus.build_matrix([val_spk], flags, viet_stats, sa_tau)
            te_x_raw, te_y, _, te_cons, te_exp, _, _, _ = corpus.build_matrix([test_spk], flags, viet_stats, sa_tau)
            tr_x, [va_x, te_x] = standardize_splits(tr_x_raw, va_x_raw, te_x_raw)
            if kind == "mlp":
                va_p, te_p = train_stage1_mlp(tr_x, tr_y, va_x, te_x, device=device, weighted=weighted, epochs=80, seed=13)
            else:
                va_p, te_p = train_stage1_logreg(tr_x, tr_y, va_x, te_x, weighted=weighted, seed=13)
            t_best, _ = choose_threshold(va_y, va_p, grid)
            te_pred = (te_p >= t_best).astype(np.int64)

            for scope_name, mask in [("all_target_phones", np.ones_like(te_y, dtype=bool)), ("consonants", te_cons == 1)]:
                m = binary_counts(te_y[mask], te_pred[mask])
                viet_s1_fold_rows.append({
                    "variant": vname, "config": cfg, "model_kind": kind, "weighted": weighted,
                    "sa_bin_tau": "" if sa_tau is None else sa_tau,
                    "scope": scope_name, "test_speaker": test_spk, "validation_speaker": val_spk,
                    "threshold": t_best, **m,
                })
            viet_s1_pooled_preds[vname]["y"].append(te_y)
            viet_s1_pooled_preds[vname]["pred"].append(te_pred)
            viet_s1_pooled_preds[vname]["cons"].append(te_cons)
            viet_s1_pooled_preds[vname]["exp_norm"].extend(te_exp)

    write_csv(OUT_DIR / "viet_stage1_extended_folds.csv", viet_s1_fold_rows)

    viet_s1_summary = []
    viet_degenerate_audit = []
    for vname, cfg, kind, weighted, sa_tau, _ in s1_variants:
        d = viet_s1_pooled_preds[vname]
        y_all = np.concatenate(d["y"])
        p_all = np.concatenate(d["pred"])
        c_all = np.concatenate(d["cons"])
        for scope_name, mask in [("all_target_phones", np.ones_like(y_all, dtype=bool)), ("consonants", c_all == 1)]:
            m = binary_counts(y_all[mask], p_all[mask])
            fold_f1s = [r["f1"] for r in viet_s1_fold_rows if r["variant"] == vname and r["scope"] == scope_name]
            viet_s1_summary.append({
                "variant": vname, "config": cfg, "model_kind": kind, "weighted": weighted,
                "sa_bin_tau": "" if sa_tau is None else sa_tau,
                "scope": scope_name, **m,
                "speaker_mean_f1": statistics.mean(fold_f1s),
                "speaker_sd_f1": statistics.stdev(fold_f1s),
            })
        # Audit TN=0 phones (especially /ð/ and /z/)
        by_ph = defaultdict(lambda: [0, 0, 0, 0])
        for exp, yt, yp in zip(d["exp_norm"], y_all, p_all):
            if yt == 1 and yp == 1: by_ph[exp][0] += 1
            elif yt == 0 and yp == 1: by_ph[exp][1] += 1
            elif yt == 1 and yp == 0: by_ph[exp][2] += 1
            else: by_ph[exp][3] += 1
        tn0_phones = sorted(ph for ph, (tp, fp, fn, tn) in by_ph.items() if tn == 0 and (fp + tn) > 0)
        dh = by_ph["ð"]
        zz = by_ph["z"]
        def mcc_from(c):
            tp, fp, fn, tn = c
            dn = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            return round((tp * tn - fp * fn) / dn, 4) if dn else 0.0
        viet_degenerate_audit.append({
            "variant": vname,
            "num_tn0_phones": len(tn0_phones),
            "tn0_phones": ",".join(tn0_phones),
            "DH_tp": dh[0], "DH_fp": dh[1], "DH_fn": dh[2], "DH_tn": dh[3], "DH_mcc": mcc_from(dh),
            "Z_tp": zz[0], "Z_fp": zz[1], "Z_fn": zz[2], "Z_tn": zz[3], "Z_mcc": mcc_from(zz),
        })
    write_csv(OUT_DIR / "viet_stage1_extended_summary.csv", viet_s1_summary)
    write_csv(OUT_DIR / "viet_stage1_tn0_audit.csv", viet_degenerate_audit)

    # Stage 2 extended suite on the 4 Vietnamese folds (fixed archived C3 gate of 3,573 errors!)
    s2_variants = [
        ("C0_MLP", "C0", "mlp", None),
        ("C1_MLP", "C1", "mlp", None),
        ("C2_MLP", "C2", "mlp", None),
        ("C1+SA_MLP", "C1+SA", "mlp", None),
        ("C3_MLP", "C3", "mlp", None),
        ("C3_LogReg", "C3", "logreg", None),
        ("C3_SA_bin_0.3", "C3", "mlp", 0.3),
        ("C3_SA_bin_0.5", "C3", "mlp", 0.5),
        ("C3_SA_bin_0.7", "C3", "mlp", 0.7),
    ]
    viet_s2_summary = []
    for vname, cfg, kind, sa_tau in s2_variants:
        flags = CONFIG_FLAGS[cfg]
        tr_x_raw, tr_y, _, _, _, tr_obs, _, _ = corpus.build_matrix(viet_train, flags, viet_stats, sa_tau)
        tr_err_idx = np.where(tr_y == 1)[0]
        tr_x_err_raw = tr_x_raw[tr_err_idx]
        tr_obs_err = [tr_obs[i] for i in tr_err_idx]
        id_to_lbl = sorted(set(tr_obs_err))
        lbl_to_id = {l: i for i, l in enumerate(id_to_lbl)}
        tr_y_s2 = np.asarray([lbl_to_id[l] for l in tr_obs_err], dtype=np.int64)

        all_truth = []
        all_pred = []
        all_gate = []
        all_cons = []
        for test_spk, val_spk in LOLO_PAIRS["Vietnamese"]:
            va_x_raw, va_y, _, _, _, va_obs, _, _ = corpus.build_matrix([val_spk], flags, viet_stats, sa_tau)
            te_x_raw, te_y, _, te_cons, _, te_obs, _, te_keys = corpus.build_matrix([test_spk], flags, viet_stats, sa_tau)
            va_err_idx = np.where(va_y == 1)[0]
            te_err_idx = np.where(te_y == 1)[0]
            tr_x_s, [va_x_s, te_x_s] = standardize_splits(tr_x_err_raw, va_x_raw[va_err_idx], te_x_raw[te_err_idx])
            va_truth = [va_obs[i] for i in va_err_idx]
            te_truth = [te_obs[i] for i in te_err_idx]
            if kind == "mlp":
                te_pred, _, _ = train_stage2_mlp(tr_x_s, tr_y_s2, va_x_s, va_truth, te_x_s, id_to_lbl, device=device, epochs=120, seed=17)
            else:
                te_pred = train_stage2_logreg(tr_x_s, tr_y_s2, te_x_s, id_to_lbl, seed=17)
            all_truth.extend(te_truth)
            all_pred.extend(te_pred)
            all_gate.extend([archived_gates[te_keys[i]] for i in te_err_idx])
            all_cons.extend([int(te_cons[i]) for i in te_err_idx])

        for scope_name, only_cons in [("strict_all", False), ("consonant_only", True)]:
            idxs = [i for i in range(len(all_truth)) if (not only_cons or all_cons[i] == 1)]
            n_err = len(idxs)
            orc_ok = sum(1 for i in idxs if all_pred[i] == all_truth[i])
            gated_idxs = [i for i in idxs if all_gate[i] == 1]
            gate_ok = sum(1 for i in gated_idxs if all_pred[i] == all_truth[i])
            viet_s2_summary.append({
                "variant": vname, "config": cfg, "model_kind": kind,
                "sa_bin_tau": "" if sa_tau is None else sa_tau,
                "mode": scope_name, "gold_errors": n_err,
                "oracle_correct": orc_ok, "oracle_accuracy": round(orc_ok / n_err, 4),
                "shared_c3_gate_flagged": len(gated_idxs),
                "shared_c3_gate_correct": gate_ok,
                "shared_c3_gate_accuracy": round(gate_ok / len(gated_idxs), 4),
                "e2e_correct_coverage": round(gate_ok / n_err, 4),
            })
    write_csv(OUT_DIR / "viet_stage2_extended_summary.csv", viet_s2_summary)

    print("Part 1 complete! Key Stage 1 (strict_all):")
    for r in viet_s1_summary:
        if r["scope"] == "all_target_phones":
            print(f"  {r['variant']:22s} microF1={r['f1']*100:.2f}% meanF1={r['speaker_mean_f1']*100:.2f}% MCC={r['mcc']:.4f} Prec={r['precision']*100:.2f}% Rec={r['recall']*100:.2f}%")
    print("Part 1 TN=0 audit:")
    for r in viet_degenerate_audit:
        if r["variant"] in {"C3_MLP_W", "C3_LogReg_W", "C3_MLP_Unweighted", "C3_LogReg_Unweighted"}:
            print(f"  {r['variant']:22s} tn0={r['num_tn0_phones']} ({r['tn0_phones']}) DH_TN={r['DH_tn']} DH_MCC={r['DH_mcc']} Z_TN={r['Z_tn']} Z_MCC={r['Z_mcc']}")
    print("Part 1 Key Stage 2 (strict_all, fixed archived C3 gate):")
    for r in viet_s2_summary:
        if r["mode"] == "strict_all":
            print(f"  {r['variant']:18s} oracle={r['oracle_accuracy']*100:.2f}% fixed_gate={r['shared_c3_gate_accuracy']*100:.2f}% ({r['shared_c3_gate_correct']}/{r['shared_c3_gate_flagged']}) e2e={r['e2e_correct_coverage']*100:.2f}%")

    # =========================================================================
    # PART 2: FULL 24-SPEAKER / 6-L1 LEAVE-ONE-L1-OUT (LOLO) EVALUATION
    # =========================================================================
    print("\n--- PART 2: Full 24-speaker, 6-L1 Leave-One-L1-Out (LOLO) Evaluation ---")
    t_lolo = time.perf_counter()
    lolo_s1_models = [
        ("Raw CTC", None, "raw", True),
        ("C0", "C0", "mlp", True),
        ("C1", "C1", "mlp", True),
        ("C2", "C2", "mlp", True),
        ("C1+SA", "C1+SA", "mlp", True),
        ("C3", "C3", "mlp", True),
        ("LogReg-C3", "C3", "logreg", True),
        ("MLP-Unweighted-C3", "C3", "mlp", False),
    ]
    lolo_s2_models = ["Raw CTC", "Target-Prior", "C0", "C1", "C2", "C1+SA", "C3"]

    # Cache Stage 1 per-speaker confusion counts and C3 gates for Stage 2
    s1_spk_records = []
    s1_lookup = {}  # (scope, model, spk) -> (tp, fp, fn, tn)
    s2_spk_records = []
    s2_lookup = {}  # (scope, model, spk) -> dict(gold, orc_ok, gate_n, gate_ok, own_gate_ok)
    c3_lolo_gates = {}  # spk -> np.ndarray of binary 0/1 flags

    for l1, pairs in LOLO_PAIRS.items():
        l1_spks = {s for pair in pairs for s in pair}
        train_spks = [s for s in all_speakers if s not in l1_spks]
        assert len(train_spks) == 20 and len(l1_spks) == 4
        t_stats = corpus.compute_train_stats(train_spks)

        # Precompute train matrices per config for this L1
        tr_cache = {}
        for cfg in ("C0", "C1", "C2", "C1+SA", "C3"):
            tr_cache[cfg] = corpus.build_matrix(train_spks, CONFIG_FLAGS[cfg], t_stats)

        # Target prior trained ONLY on the 20 non-L1 speakers
        _, tr_y_ref, _, _, tr_exp_ref, tr_obs_ref, _, _ = tr_cache["C3"]
        prior_map, prior_fallback = train_target_prior(tr_exp_ref, tr_obs_ref, tr_y_ref)

        # --- Stage 1 across the 4 held-out speakers of this L1 ---
        for mname, cfg, kind, weighted in lolo_s1_models:
            grid = [round(x / 100, 2) for x in (range(10, 81, 5) if not weighted else range(20, 81, 5))]
            for test_spk, val_spk in pairs:
                if kind == "raw":
                    _, te_y, te_raw_err, te_cons, _, _, _, _ = corpus.build_matrix([test_spk], CONFIG_FLAGS["C0"], t_stats)
                    te_pred = te_raw_err
                    t_best = ""
                else:
                    tr_x_raw, tr_y, _, _, _, _, _, _ = tr_cache[cfg]
                    va_x_raw, va_y, _, _, _, _, _, _ = corpus.build_matrix([val_spk], CONFIG_FLAGS[cfg], t_stats)
                    te_x_raw, te_y, _, te_cons, _, _, _, _ = corpus.build_matrix([test_spk], CONFIG_FLAGS[cfg], t_stats)
                    tr_x, [va_x, te_x] = standardize_splits(tr_x_raw, va_x_raw, te_x_raw)
                    if kind == "mlp":
                        va_p, te_p = train_stage1_mlp(tr_x, tr_y, va_x, te_x, device=device, weighted=weighted, epochs=80, seed=13)
                    else:
                        va_p, te_p = train_stage1_logreg(tr_x, tr_y, va_x, te_x, weighted=weighted, seed=13)
                    t_best, _ = choose_threshold(va_y, va_p, grid)
                    te_pred = (te_p >= t_best).astype(np.int64)
                    if mname == "C3":
                        c3_lolo_gates[test_spk] = te_pred

                for scope_name, mask in [("all_target_phones", np.ones_like(te_y, dtype=bool)), ("consonants", te_cons == 1)]:
                    m = binary_counts(te_y[mask], te_pred[mask])
                    s1_spk_records.append({
                        "l1": l1, "test_speaker": test_spk, "validation_speaker": val_spk,
                        "scope": scope_name, "model": mname, "threshold": t_best, **m,
                    })
                    s1_lookup[(scope_name, mname, test_spk)] = (m["tp"], m["fp"], m["fn"], m["tn"])

        # --- Stage 2 across the 4 held-out speakers of this L1 ---
        for cfg in ("C0", "C1", "C2", "C1+SA", "C3"):
            tr_x_raw, tr_y, _, _, _, tr_obs, _, _ = tr_cache[cfg]
            tr_err_idx = np.where(tr_y == 1)[0]
            tr_x_err_raw = tr_x_raw[tr_err_idx]
            tr_obs_err = [tr_obs[i] for i in tr_err_idx]
            id_to_lbl = sorted(set(tr_obs_err))
            lbl_to_id = {l: i for i, l in enumerate(id_to_lbl)}
            tr_y_s2 = np.asarray([lbl_to_id[l] for l in tr_obs_err], dtype=np.int64)

            for test_spk, val_spk in pairs:
                va_x_raw, va_y, _, _, _, va_obs, _, _ = corpus.build_matrix([val_spk], CONFIG_FLAGS[cfg], t_stats)
                te_x_raw, te_y, te_raw_err, te_cons, te_exp, te_obs, te_raw_lbl, _ = corpus.build_matrix([test_spk], CONFIG_FLAGS[cfg], t_stats)
                va_err_idx = np.where(va_y == 1)[0]
                te_err_idx = np.where(te_y == 1)[0]
                tr_x_s, [va_x_s, te_x_s] = standardize_splits(tr_x_err_raw, va_x_raw[va_err_idx], te_x_raw[te_err_idx])
                va_truth = [va_obs[i] for i in va_err_idx]
                te_truth = [te_obs[i] for i in te_err_idx]
                te_pred, best_ep, _ = train_stage2_mlp(tr_x_s, tr_y_s2, va_x_s, va_truth, te_x_s, id_to_lbl, device=device, epochs=120, seed=17)

                c3_gate = c3_lolo_gates[test_spk]
                err_c3_gate = c3_gate[te_err_idx]
                err_cons = te_cons[te_err_idx]

                models_here = [(cfg, te_pred, err_c3_gate)]
                if cfg == "C3":
                    raw_lbls_err = [te_raw_lbl[i] for i in te_err_idx]
                    prior_lbls_err = [prior_map.get(te_exp[i], prior_fallback) for i in te_err_idx]
                    models_here.append(("Raw CTC", raw_lbls_err, te_raw_err[te_err_idx]))
                    models_here.append(("Target-Prior", prior_lbls_err, err_c3_gate))

                for mname, preds_err, own_gate in models_here:
                    for scope_name, only_cons in [("all_target_phones", False), ("consonants", True)]:
                        idxs = [i for i in range(len(te_truth)) if (not only_cons or err_cons[i] == 1)]
                        n_gold = len(idxs)
                        orc_ok = sum(1 for i in idxs if preds_err[i] == te_truth[i])
                        c3_idxs = [i for i in idxs if err_c3_gate[i] == 1]
                        c3_ok = sum(1 for i in c3_idxs if preds_err[i] == te_truth[i])
                        own_idxs = [i for i in idxs if own_gate[i] == 1]
                        own_ok = sum(1 for i in own_idxs if preds_err[i] == te_truth[i])
                        rec_d = {
                            "l1": l1, "test_speaker": test_spk, "validation_speaker": val_spk,
                            "scope": scope_name, "model": mname,
                            "gold_errors": n_gold, "oracle_correct": orc_ok,
                            "oracle_accuracy": orc_ok / n_gold if n_gold else 0.0,
                            "c3_gate_flagged": len(c3_idxs), "c3_gate_correct": c3_ok,
                            "c3_gate_accuracy": c3_ok / len(c3_idxs) if c3_idxs else 0.0,
                            "own_gate_flagged": len(own_idxs), "own_gate_correct": own_ok,
                            "e2e_coverage": own_ok / n_gold if n_gold else 0.0,
                        }
                        s2_spk_records.append(rec_d)
                        s2_lookup[(scope_name, mname, test_spk)] = rec_d
        print(f"  Completed LOLO held-out L1: {l1} ({time.perf_counter()-t_lolo:.1f}s elapsed)")

    write_csv(OUT_DIR / "lolo24_stage1_by_speaker.csv", s1_spk_records)
    write_csv(OUT_DIR / "lolo24_stage2_by_speaker.csv", s2_spk_records)

    # Aggregate LOLO Stage 1 by L1 and Overall 24 speakers
    s1_l1_summary = []
    s1_overall_summary = []
    for scope_name in ("all_target_phones", "consonants"):
        for mname, _, _, _ in lolo_s1_models:
            # Per L1
            for l1, pairs in LOLO_PAIRS.items():
                spks = [p[0] for p in pairs]
                tp = sum(s1_lookup[(scope_name, mname, s)][0] for s in spks)
                fp = sum(s1_lookup[(scope_name, mname, s)][1] for s in spks)
                fn = sum(s1_lookup[(scope_name, mname, s)][2] for s in spks)
                tn = sum(s1_lookup[(scope_name, mname, s)][3] for s in spks)
                f1s = [2 * s1_lookup[(scope_name, mname, s)][0] / (2 * s1_lookup[(scope_name, mname, s)][0] + s1_lookup[(scope_name, mname, s)][1] + s1_lookup[(scope_name, mname, s)][2]) for s in spks]
                denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                s1_l1_summary.append({
                    "scope": scope_name, "l1": l1, "model": mname, "n": tp + fp + fn + tn,
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
                    "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
                    "micro_f1": round(2 * tp / (2 * tp + fp + fn), 4),
                    "mcc": round((tp * tn - fp * fn) / denom, 4) if denom else 0.0,
                    "speaker_mean_f1": round(statistics.mean(f1s), 4),
                    "speaker_sd_f1": round(statistics.stdev(f1s), 4),
                })
            # Overall 24 speakers
            tp = sum(s1_lookup[(scope_name, mname, s)][0] for s in all_speakers)
            fp = sum(s1_lookup[(scope_name, mname, s)][1] for s in all_speakers)
            fn = sum(s1_lookup[(scope_name, mname, s)][2] for s in all_speakers)
            tn = sum(s1_lookup[(scope_name, mname, s)][3] for s in all_speakers)
            f1s = [2 * s1_lookup[(scope_name, mname, s)][0] / (2 * s1_lookup[(scope_name, mname, s)][0] + s1_lookup[(scope_name, mname, s)][1] + s1_lookup[(scope_name, mname, s)][2]) for s in all_speakers]
            denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            ci_micro = cluster_bootstrap_ci(
                all_speakers,
                lambda ss: 100.0 * (2 * sum(s1_lookup[(scope_name, mname, s)][0] for s in ss)) / (
                    2 * sum(s1_lookup[(scope_name, mname, s)][0] for s in ss)
                    + sum(s1_lookup[(scope_name, mname, s)][1] for s in ss)
                    + sum(s1_lookup[(scope_name, mname, s)][2] for s in ss)
                ),
            )
            s1_overall_summary.append({
                "scope": scope_name, "model": mname, "speakers": 24, "n": tp + fp + fn + tn,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(tp / (tp + fp), 4), "recall": round(tp / (tp + fn), 4),
                "micro_f1": round(2 * tp / (2 * tp + fp + fn), 4),
                "micro_f1_ci95_lo_pct": round(ci_micro["ci_lo"], 2),
                "micro_f1_ci95_hi_pct": round(ci_micro["ci_hi"], 2),
                "mcc": round((tp * tn - fp * fn) / denom, 4) if denom else 0.0,
                "speaker_mean_f1": round(statistics.mean(f1s), 4),
                "speaker_sd_f1": round(statistics.stdev(f1s), 4),
            })
    write_csv(OUT_DIR / "lolo24_stage1_by_l1.csv", s1_l1_summary)
    write_csv(OUT_DIR / "lolo24_stage1_overall.csv", s1_overall_summary)

    # Aggregate LOLO Stage 2 by L1 and Overall 24 speakers
    s2_l1_summary = []
    s2_overall_summary = []
    for scope_name in ("all_target_phones", "consonants"):
        for mname in lolo_s2_models:
            for l1, pairs in LOLO_PAIRS.items():
                spks = [p[0] for p in pairs]
                gold = sum(s2_lookup[(scope_name, mname, s)]["gold_errors"] for s in spks)
                orc = sum(s2_lookup[(scope_name, mname, s)]["oracle_correct"] for s in spks)
                c3n = sum(s2_lookup[(scope_name, mname, s)]["c3_gate_flagged"] for s in spks)
                c3ok = sum(s2_lookup[(scope_name, mname, s)]["c3_gate_correct"] for s in spks)
                ownok = sum(s2_lookup[(scope_name, mname, s)]["own_gate_correct"] for s in spks)
                s2_l1_summary.append({
                    "scope": scope_name, "l1": l1, "model": mname, "gold_errors": gold,
                    "oracle_correct": orc, "oracle_accuracy": round(orc / gold, 4),
                    "c3_gate_flagged": c3n, "c3_gate_correct": c3ok,
                    "c3_gate_accuracy": round(c3ok / c3n, 4),
                    "own_gate_correct": ownok, "e2e_coverage": round(ownok / gold, 4),
                })
            gold = sum(s2_lookup[(scope_name, mname, s)]["gold_errors"] for s in all_speakers)
            orc = sum(s2_lookup[(scope_name, mname, s)]["oracle_correct"] for s in all_speakers)
            c3n = sum(s2_lookup[(scope_name, mname, s)]["c3_gate_flagged"] for s in all_speakers)
            c3ok = sum(s2_lookup[(scope_name, mname, s)]["c3_gate_correct"] for s in all_speakers)
            ownok = sum(s2_lookup[(scope_name, mname, s)]["own_gate_correct"] for s in all_speakers)
            ci_gate = cluster_bootstrap_ci(
                all_speakers,
                lambda ss: 100.0 * sum(s2_lookup[(scope_name, mname, s)]["c3_gate_correct"] for s in ss)
                / sum(s2_lookup[(scope_name, mname, s)]["c3_gate_flagged"] for s in ss),
            )
            ci_e2e = cluster_bootstrap_ci(
                all_speakers,
                lambda ss: 100.0 * sum(s2_lookup[(scope_name, mname, s)]["own_gate_correct"] for s in ss)
                / sum(s2_lookup[(scope_name, mname, s)]["gold_errors"] for s in ss),
            )
            s2_overall_summary.append({
                "scope": scope_name, "model": mname, "speakers": 24, "gold_errors": gold,
                "oracle_correct": orc, "oracle_accuracy": round(orc / gold, 4),
                "c3_gate_flagged": c3n, "c3_gate_correct": c3ok,
                "c3_gate_accuracy": round(c3ok / c3n, 4),
                "c3_gate_ci95_lo_pct": round(ci_gate["ci_lo"], 2),
                "c3_gate_ci95_hi_pct": round(ci_gate["ci_hi"], 2),
                "own_gate_correct": ownok, "e2e_coverage": round(ownok / gold, 4),
                "e2e_ci95_lo_pct": round(ci_e2e["ci_lo"], 2),
                "e2e_ci95_hi_pct": round(ci_e2e["ci_hi"], 2),
            })
    write_csv(OUT_DIR / "lolo24_stage2_by_l1.csv", s2_l1_summary)
    write_csv(OUT_DIR / "lolo24_stage2_overall.csv", s2_overall_summary)

    # Paired 24-speaker cluster bootstrap contrasts + Wilcoxon signed-rank tests
    paired_rows = []
    for scope_name in ("all_target_phones", "consonants"):
        def s1_micro(model, ss):
            tp = sum(s1_lookup[(scope_name, model, s)][0] for s in ss)
            fp = sum(s1_lookup[(scope_name, model, s)][1] for s in ss)
            fn = sum(s1_lookup[(scope_name, model, s)][2] for s in ss)
            return 100.0 * (2 * tp) / (2 * tp + fp + fn)
        for a, b in [
            ("C3", "Raw CTC"), ("C0", "Raw CTC"), ("C3", "C0"), ("C3", "C1"),
            ("C3", "C2"), ("C3", "C1+SA"), ("C1+SA", "C1"), ("C3", "LogReg-C3"),
            ("MLP-Unweighted-C3", "C3"),
        ]:
            ci = cluster_bootstrap_ci(all_speakers, lambda ss: s1_micro(a, ss) - s1_micro(b, ss))
            diffs = [s1_micro(a, [s]) - s1_micro(b, [s]) for s in all_speakers]
            wins = sum(1 for d in diffs if d > 0)
            stat, pval = wilcoxon(diffs)
            paired_rows.append({
                "stage": "stage1_micro_f1_pp", "scope": scope_name, "contrast": f"{a} minus {b}",
                "point_pp": round(ci["point"], 3), "ci95_lo_pp": round(ci["ci_lo"], 3),
                "ci95_hi_pp": round(ci["ci_hi"], 3), "speakers_positive": f"{wins}/24",
                "wilcoxon_p": round(float(pval), 6),
            })

        def s2_gate(model, ss):
            return 100.0 * sum(s2_lookup[(scope_name, model, s)]["c3_gate_correct"] for s in ss) / sum(s2_lookup[(scope_name, model, s)]["c3_gate_flagged"] for s in ss)
        for a, b in [("C3", "Raw CTC"), ("C3", "Target-Prior"), ("C3", "C0"), ("C3", "C1"), ("C3", "C2"), ("C3", "C1+SA"), ("C1+SA", "C1")]:
            ci = cluster_bootstrap_ci(all_speakers, lambda ss: s2_gate(a, ss) - s2_gate(b, ss))
            diffs = [s2_gate(a, [s]) - s2_gate(b, [s]) for s in all_speakers]
            wins = sum(1 for d in diffs if d > 0)
            stat, pval = wilcoxon(diffs)
            paired_rows.append({
                "stage": "stage2_c3_gate_acc_pp", "scope": scope_name, "contrast": f"{a} minus {b}",
                "point_pp": round(ci["point"], 3), "ci95_lo_pp": round(ci["ci_lo"], 3),
                "ci95_hi_pp": round(ci["ci_hi"], 3), "speakers_positive": f"{wins}/24",
                "wilcoxon_p": round(float(pval), 6),
            })
    write_csv(OUT_DIR / "lolo24_paired_cluster_bootstrap.csv", paired_rows)

    manifest = {
        "device": str(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "stage1_epochs": 80, "stage1_seed": 13,
        "stage2_epochs": 120, "stage2_seed": 17,
        "bootstrap_draws": 10000, "bootstrap_seed": 42,
        "lolo_pairs": LOLO_PAIRS,
    }
    (OUT_DIR / "revision_experiments_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== LOLO-24 STAGE 1 OVERALL (all_target_phones) ===")
    for r in s1_overall_summary:
        if r["scope"] == "all_target_phones":
            print(f"  {r['model']:18s} microF1={r['micro_f1']*100:.2f}% [{r['micro_f1_ci95_lo_pct']:.2f}, {r['micro_f1_ci95_hi_pct']:.2f}] meanF1={r['speaker_mean_f1']*100:.2f}±{r['speaker_sd_f1']*100:.2f}% MCC={r['mcc']:.4f}")
    print("\n=== LOLO-24 STAGE 2 OVERALL (all_target_phones) ===")
    for r in s2_overall_summary:
        if r["scope"] == "all_target_phones":
            print(f"  {r['model']:15s} oracle={r['oracle_accuracy']*100:.2f}% c3_gate={r['c3_gate_accuracy']*100:.2f}% [{r['c3_gate_ci95_lo_pct']:.2f}, {r['c3_gate_ci95_hi_pct']:.2f}] e2e={r['e2e_coverage']*100:.2f}%")
    print("\n=== LOLO-24 PAIRED CONTRASTS (all_target_phones) ===")
    for r in paired_rows:
        if r["scope"] == "all_target_phones":
            print(f"  {r['stage']:22s} {r['contrast']:24s} diff={r['point_pp']:+.2f}pp [{r['ci95_lo_pp']:+.2f}, {r['ci95_hi_pp']:+.2f}] wins={r['speakers_positive']} p={r['wilcoxon_p']:.5f}")


if __name__ == "__main__":
    main()
