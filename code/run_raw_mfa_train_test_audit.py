"""Speaker-disjoint Automatic-MFA vs. Human-Annotation Train-and-Test Audit (7 L2-ARCTIC speakers, 3 L1s).

Upgraded with full matched-denominator comparisons (Oracle 5,922 errors, Common-Gate G_H & G_M,
Full End-to-End cascade P_diag/R_diag/F1_diag + E2E deletion F1, per-speaker TP/FP/FN/TN confusion
counts, 7-speaker cluster bootstrap 95% CIs + Wilcoxon tests, and 924-included vs. 126-excluded
selection-bias audit).

Label usage note:
  - Human error and observed-phone annotations serve as supervised training targets and
    validation/test reference labels (never accessed on test speakers during training or
    threshold/checkpoint selection).
  - In the automatic-MFA regime (Train_RawMFA -> Test_RawMFA), ZERO human-corrected interval
    boundaries enter feature extraction in training, validation, or testing; all segment intervals
    come exclusively from L2-ARCTIC v5.0 untouched automatic MFA v1.0.0 textgrid/ files.
"""
from __future__ import annotations

import csv
import os
import importlib.util
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
OUT_REV = ROOT / "evidence" / "revision_experiments"
SUPP_DIR = ROOT / "supplementary"
CORPUS_ROOT = Path(os.environ.get("L2ARCTIC_ROOT", ROOT / "data/external/l2arctic"))
PRETRAINED_ROOT = Path(os.environ.get("MTAP_PRETRAINED_ROOT", ROOT / "data/external/pretrained"))
DETAILS_CSV = ROOT / "data" / "eval_l2arctic_raw_regenerated_details.csv"
SPEAKERS_7 = ["HQTV", "PNV", "THV", "TLV", "TXHC", "YDCK", "YKWK"]
L1_MAP_7 = {
    "HQTV": "Vietnamese", "PNV": "Vietnamese", "THV": "Vietnamese", "TLV": "Vietnamese",
    "TXHC": "Chinese", "YDCK": "Korean", "YKWK": "Korean",
}
# Deterministic speaker-disjoint validation pairing (test_spk -> val_spk; remaining 5 = train)
LOSO_VAL_PAIR = {
    "TLV": "THV", "THV": "TLV",
    "HQTV": "PNV", "PNV": "HQTV",
    "TXHC": "YKWK", "YKWK": "YDCK", "YDCK": "YKWK",
}
DELETE_LABEL = "<delete>"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def paired_cluster_bootstrap_7(diffs: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nz = arr[np.abs(arr) > 1e-12]
    p_val = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else 1.0
    return float(arr.mean()), float(lo), float(hi), p_val


def main() -> None:
    for input_path in (CORPUS_ROOT, PRETRAINED_ROOT,):
        if not input_path.is_dir():
            raise SystemExit(f"Required directory is missing: {input_path}")
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 7-SPEAKER AUTOMATIC-MFA TRAIN+TEST AUDIT (FULL MATCHED DENOMINATORS) ON {device} ===")

    bp = load_module("bp_mod", ROOT / "code" / "run_boundary_perturbation.py")
    rev = load_module("rev_mod", ROOT / "code" / "run_revision_experiments.py")

    # 1. Load details rows for the 7 speakers
    details_by_utt: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with DETAILS_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["speaker_id"] in SPEAKERS_7:
                row["index"] = int(row["index"])
                row["start_f"] = float(row["start"])
                row["end_f"] = float(row["end"])
                row["y_error"] = 0 if row["human_op"] == "match" else 1
                row["obs_label"] = bp.observed_label(row)
                details_by_utt[(row["speaker_id"], row["sample_id"])].append(row)
    for k in details_by_utt:
        details_by_utt[k].sort(key=lambda r: r["index"])

    # 2. Match exact-sequence utterances AND record 924-included vs. 126-excluded selection-bias audit
    mfa_bounds: dict[tuple[str, str, int], tuple[float, float]] = {}
    matched_utts: list[tuple[str, str]] = []
    matched_rows_by_spk: dict[str, list[dict]] = defaultdict(list)
    excluded_rows_by_spk: dict[str, list[dict]] = defaultdict(list)
    matched_utt_cnt = Counter()
    excluded_utt_cnt = Counter()
    excl_reason_by_spk = defaultdict(Counter)
    dur_stats = defaultdict(lambda: {"human": [], "mfa": []})

    for spk in SPEAKERS_7:
        for ann_path in sorted((CORPUS_ROOT / spk / "annotation").glob("*.TextGrid")):
            sample_id = ann_path.stem
            utt_rows = details_by_utt.get((spk, sample_id))
            if not utt_rows:
                continue
            auto_path = CORPUS_ROOT / spk / "textgrid" / ann_path.name
            ann_phones = bp.parse_textgrid_intervals(ann_path).get("phones", [])
            auto_phones = bp.parse_textgrid_intervals(auto_path).get("phones", [])

            ann_exp = []
            for s, e, txt in ann_phones:
                parts = [p.strip() for p in str(txt or "").split(",")]
                if len(parts) >= 3 and parts[2].strip().lower() == "a":
                    continue
                if not parts or parts[0].lower() in bp.SILENCE:
                    continue
                for ph in bp.normalize_phone_token(parts[0]):
                    ann_exp.append((float(s), float(e), ph))

            auto_exp = []
            for s, e, txt in auto_phones:
                for ph in bp.normalize_phone_token(txt):
                    auto_exp.append((float(s), float(e), ph))

            ok_det = len(ann_exp) == len(utt_rows)
            ok_len = len(ann_exp) == len(auto_exp)
            ok_seq = ok_len and all(a[2] == b[2] for a, b in zip(ann_exp, auto_exp))

            if ok_det and ok_seq:
                matched_utt_cnt[spk] += 1
                matched_utts.append((spk, sample_id))
                for row, (as_, ae, _), (ms, me, _) in zip(utt_rows, ann_exp, auto_exp):
                    key = (spk, sample_id, row["index"])
                    mfa_bounds[key] = (ms, me)
                    matched_rows_by_spk[spk].append(row)
                    dur_stats[row["human_op"]]["human"].append((ae - as_) * 1000.0)
                    dur_stats[row["human_op"]]["mfa"].append((me - ms) * 1000.0)
            else:
                excluded_utt_cnt[spk] += 1
                excluded_rows_by_spk[spk].extend(utt_rows)
                if not ok_det:
                    excl_reason_by_spk[spk]["ann_vs_details_len_mismatch"] += 1
                elif not ok_len:
                    excl_reason_by_spk[spk]["ann_vs_mfa_len_mismatch"] += 1
                else:
                    excl_reason_by_spk[spk]["ann_vs_mfa_symbol_variant"] += 1

    # Save selection bias CSV
    sel_rows = []
    for spk in SPEAKERS_7:
        for grp, ucnt, rlist in [
            ("included_exact_seq", matched_utt_cnt[spk], matched_rows_by_spk[spk]),
            ("excluded_seq_mismatch", excluded_utt_cnt[spk], excluded_rows_by_spk[spk]),
        ]:
            n = len(rlist)
            ns = sum(1 for r in rlist if r["human_op"] == "substitute")
            nd = sum(1 for r in rlist if r["human_op"] == "delete")
            ne = ns + nd
            sel_rows.append({
                "scope": spk, "l1": L1_MAP_7[spk], "group": grp,
                "n_utterances": ucnt, "n_segments": n,
                "mean_segs_per_utt": round(n / ucnt, 2) if ucnt else 0.0,
                "n_errors": ne, "error_rate_pct": round(100 * ne / n, 2) if n else 0.0,
                "n_substitutions": ns, "sub_rate_pct": round(100 * ns / n, 2) if n else 0.0,
                "n_deletions": nd, "del_rate_pct": round(100 * nd / n, 2) if n else 0.0,
                "del_share_of_err_pct": round(100 * nd / ne, 2) if ne else 0.0,
                "excl_len_mismatch_utts": excl_reason_by_spk[spk]["ann_vs_mfa_len_mismatch"] if grp.startswith("excl") else 0,
                "excl_symbol_variant_utts": excl_reason_by_spk[spk]["ann_vs_mfa_symbol_variant"] if grp.startswith("excl") else 0,
            })
    for grp, u_tot, all_r in [
        ("included_exact_seq", sum(matched_utt_cnt.values()), [r for s in SPEAKERS_7 for r in matched_rows_by_spk[s]]),
        ("excluded_seq_mismatch", sum(excluded_utt_cnt.values()), [r for s in SPEAKERS_7 for r in excluded_rows_by_spk[s]]),
    ]:
        n = len(all_r)
        ns = sum(1 for r in all_r if r["human_op"] == "substitute")
        nd = sum(1 for r in all_r if r["human_op"] == "delete")
        ne = ns + nd
        sel_rows.append({
            "scope": "ALL_7_SPEAKERS", "l1": "3_L1s", "group": grp,
            "n_utterances": u_tot, "n_segments": n,
            "mean_segs_per_utt": round(n / u_tot, 2) if u_tot else 0.0,
            "n_errors": ne, "error_rate_pct": round(100 * ne / n, 2) if n else 0.0,
            "n_substitutions": ns, "sub_rate_pct": round(100 * ns / n, 2) if n else 0.0,
            "n_deletions": nd, "del_rate_pct": round(100 * nd / n, 2) if n else 0.0,
            "del_share_of_err_pct": round(100 * nd / ne, 2) if ne else 0.0,
            "excl_len_mismatch_utts": sum(excl_reason_by_spk[s]["ann_vs_mfa_len_mismatch"] for s in SPEAKERS_7) if grp.startswith("excl") else 0,
            "excl_symbol_variant_utts": sum(excl_reason_by_spk[s]["ann_vs_mfa_symbol_variant"] for s in SPEAKERS_7) if grp.startswith("excl") else 0,
        })
    write_csv(OUT_REV / "p1_raw_mfa_7spk_selection_bias_audit.csv", sel_rows)
    write_csv(SUPP_DIR / "raw_mfa_7spk_selection_bias_audit.csv", sel_rows)

    total_matched_segs = sum(len(v) for v in matched_rows_by_spk.values())
    total_matched_errs = sum(r["y_error"] for v in matched_rows_by_spk.values() for r in v)
    print(f"Matched {len(matched_utts)} utterances ({total_matched_segs} segments, {total_matched_errs} errors) across 7 speakers.")
    dur_summary = []
    for op in ("match", "substitute", "delete"):
        hd = np.asarray(dur_stats[op]["human"])
        md = np.asarray(dur_stats[op]["mfa"])
        row = {
            "operation": op, "n": len(hd),
            "human_median_ms": round(float(np.median(hd)), 1), "human_mean_ms": round(float(np.mean(hd)), 1),
            "human_lt40ms_pct": round(float(100 * np.mean(hd < 40.0)), 2),
            "mfa_median_ms": round(float(np.median(md)), 1), "mfa_mean_ms": round(float(np.mean(md)), 1),
            "mfa_lt40ms_pct": round(float(100 * np.mean(md < 40.0)), 2),
        }
        dur_summary.append(row)
        print(f"  Duration [{op:10s}] n={len(hd):5d}: Human med={row['human_median_ms']}ms (<40ms: {row['human_lt40ms_pct']}%) | Raw MFA med={row['mfa_median_ms']}ms (<40ms: {row['mfa_lt40ms_pct']}%)")
    write_csv(OUT_REV / "p1_raw_mfa_7spk_duration_audit.csv", dur_summary)
    write_csv(SUPP_DIR / "raw_mfa_7spk_duration_audit.csv", dur_summary)

    # 3. Run the 3 frozen encoders ONCE on all 924 matched utterances (CUDA)
    from transformers import AutoModel, AutoModelForCTC, Wav2Vec2FeatureExtractor
    phones = list(bp.PHONE_INVENTORY)
    phone_to_idx = {p: i for i, p in enumerate(phones)}
    ckpt_ref = torch.load(ROOT / "data/models/test_TLV/source_only/posterior_canonical_duration_energy_wavlm_sa/meta_mdd_classifier.pt", map_location="cpu", weights_only=False)
    sa_attrs = list(ckpt_ref["sa_attrs"])
    sa_to_idx = {a: i for i, a in enumerate(sa_attrs)}
    exp_attr_indices = {ph: [sa_to_idx[a] for a in attrs if a in sa_to_idx] for ph, attrs in bp.EXPECTED_FEATURES.items()}

    utt_cache = {}
    for spk, sample_id in sorted(matched_utts):
        audio, sr = bp.read_audio16(CORPUS_ROOT / spk / "wav" / f"{sample_id}.wav")
        utt_cache[(spk, sample_id)] = {"audio": audio, "duration": len(audio) / float(sr), "utt_rms": bp.rms(audio)}
    utt_keys = sorted(utt_cache.keys())

    print(f"[1/3] Encoding Wav2Vec2-eSpeak on {len(utt_keys)} WAVs...")
    w2v_dir = PRETRAINED_ROOT / "facebook-wav2vec2-lv-60-espeak-cv-ft"
    w2v_ext = Wav2Vec2FeatureExtractor.from_pretrained(str(w2v_dir), local_files_only=True)
    w2v_mod = AutoModelForCTC.from_pretrained(str(w2v_dir), local_files_only=True).to(device).eval()
    w2v_vocab = json.loads((w2v_dir / "vocab.json").read_text(encoding="utf-8"))
    V_w2v = max(w2v_vocab.values()) + 1
    w2v_proj = np.zeros((V_w2v, len(phones)), dtype=np.float32)
    for tok, idx in w2v_vocab.items():
        nt = bp.normalize_model_token(tok)
        if nt in phone_to_idx:
            w2v_proj[int(idx), phone_to_idx[nt]] = 1.0
    with torch.inference_mode():
        for k in utt_keys:
            inp = w2v_ext(utt_cache[k]["audio"], sampling_rate=bp.TARGET_SR, return_tensors="pt", padding=False)
            pv = torch.softmax(w2v_mod(inp.input_values.to(device)).logits[0], dim=-1).cpu().numpy()
            utt_cache[k]["w2v42"] = (pv @ w2v_proj).astype(np.float32)
    del w2v_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[2/3] Encoding SA_US_Adult on {len(utt_keys)} WAVs...")
    sa_dir = PRETRAINED_ROOT / "mostafaashahin-SA_US_Adult"
    sa_ext = Wav2Vec2FeatureExtractor.from_pretrained(str(sa_dir), local_files_only=True)
    sa_mod = AutoModelForCTC.from_pretrained(str(sa_dir), local_files_only=True).to(device).eval()
    sa_vocab = json.loads((sa_dir / "vocab.json").read_text(encoding="utf-8"))
    sa_p_ids = np.array([int(sa_vocab[f"p_{a}"]) for a in sa_attrs], dtype=np.int64)
    sa_n_ids = np.array([int(sa_vocab[f"n_{a}"]) for a in sa_attrs], dtype=np.int64)
    with torch.inference_mode():
        for k in utt_keys:
            a = utt_cache[k]["audio"]
            a_in = a if len(a) >= 8 else np.pad(a, (0, 8 - len(a)))
            inp_sa = sa_ext(a_in, sampling_rate=bp.TARGET_SR, return_tensors="pt", padding=False)
            spv = torch.softmax(sa_mod(inp_sa.input_values.to(device)).logits[0], dim=-1).cpu().numpy()
            utt_cache[k]["sa_p"] = spv[:, sa_p_ids].astype(np.float32)
            utt_cache[k]["sa_n"] = spv[:, sa_n_ids].astype(np.float32)
    del sa_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[3/3] Encoding WavLM-Large on {len(utt_keys)} WAVs...")
    wl_dir = PRETRAINED_ROOT / "microsoft-wavlm-large"
    wl_ext = Wav2Vec2FeatureExtractor.from_pretrained(str(wl_dir), local_files_only=True)
    wl_mod = AutoModel.from_pretrained(str(wl_dir), local_files_only=True).to(device).eval()
    with torch.inference_mode():
        for k in utt_keys:
            inp_wl = wl_ext(utt_cache[k]["audio"], sampling_rate=bp.TARGET_SR, return_tensors="pt", padding=False)
            h = wl_mod(inp_wl.input_values.to(device)).last_hidden_state[0]
            wn = torch.linalg.norm(h, dim=1).cpu().numpy().astype(np.float32)
            utt_cache[k]["wl_norms"] = wn
            utt_cache[k]["wl_utt_mean"] = float(wn.mean()) + 1e-8
    del wl_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Encoded all 3 models in {time.perf_counter()-t0:.1f}s.")

    # 4. Pool per-speaker raw feature blocks under BOTH Human ('H') and Raw MFA ('M') intervals
    def pool_speaker_blocks(use_mfa: bool) -> dict[str, dict]:
        out = {}
        for spk in SPEAKERS_7:
            rows = matched_rows_by_spk[spk]
            n = len(rows)
            post = np.zeros((n, 42), dtype=np.float32)
            canon = np.zeros((n, 42), dtype=np.float32)
            summ = np.zeros((n, 6), dtype=np.float32)
            dur_raw = np.zeros(n, dtype=np.float32)
            dur_utt = np.zeros(n, dtype=np.float32)
            eng_raw = np.zeros(n, dtype=np.float32)
            wavlm = np.zeros((n, 1), dtype=np.float32)
            sa_match = np.zeros((n, 1), dtype=np.float32)
            sa_probs = np.zeros((n, 30), dtype=np.float32)
            y_err = np.zeros(n, dtype=np.int64)
            exps, obs = [], []
            for i, row in enumerate(rows):
                u = utt_cache[(spk, row["sample_id"])]
                st, en = mfa_bounds[(spk, row["sample_id"], row["index"])] if use_mfa else (row["start_f"], row["end_f"])
                dur = u["duration"]
                seg_dur = max(0.0, en - st)

                w2v = u["w2v42"]; T1 = w2v.shape[0]
                fs1 = min(max(int(math.floor(max(0.0, st) / max(dur, 1e-6) * T1)), 0), T1 - 1)
                fe1 = min(max(int(math.ceil(max(0.0, en) / max(dur, 1e-6) * T1)), fs1 + 1), T1)
                p42 = w2v[fs1:fe1].mean(axis=0).astype(np.float64)
                tot = float(p42.sum())
                if tot > 1e-12:
                    p42 /= tot
                order = np.argsort(-p42, kind="stable")
                top_p = float(p42[int(order[0])])
                sec_p = float(p42[int(order[1])]) if len(order) > 1 else 0.0
                exp_ph = row["expected"]
                exp_idx = phone_to_idx.get(exp_ph, -1)
                exp_p = float(p42[exp_idx]) if exp_idx >= 0 else 0.0
                post[i] = p42
                if exp_idx >= 0:
                    canon[i, exp_idx] = 1.0
                summ[i] = [exp_p, top_p, sec_p, top_p / max(sec_p, 1e-6), top_p - sec_p, bp.entropy_vec(p42)]

                dur_raw[i] = seg_dur
                dur_utt[i] = seg_dur / max(dur, 1e-6)
                eng_raw[i] = bp.rms(bp.clip_audio(u["audio"], st, en)) / max(u["utt_rms"], 1e-8)

                wl = u["wl_norms"]; T3 = wl.shape[0]
                fs3 = min(max(int(math.floor(max(0.0, st) / max(dur, 1e-6) * T3)), 0), T3 - 1)
                fe3 = min(max(int(math.ceil(max(0.0, en) / max(dur, 1e-6) * T3)), fs3 + 1), T3)
                wavlm[i, 0] = float(wl[fs3:fe3].mean()) / u["wl_utt_mean"]

                sap, san = u["sa_p"], u["sa_n"]; T2 = sap.shape[0]
                fs2 = min(max(int(math.floor(max(0.0, st) / max(dur, 1e-6) * T2)), 0), T2 - 1)
                fe2 = min(max(int(math.ceil(max(0.0, en) / max(dur, 1e-6) * T2)), fs2 + 1), T2)
                ap = sap[fs2:fe2].mean(axis=0); an = san[fs2:fe2].mean(axis=0)
                den = ap + an
                sa30 = np.where(den > 1e-12, ap / np.maximum(den, 1e-12), 0.5)
                sa_probs[i] = sa30
                a_idxs = exp_attr_indices.get(exp_ph)
                sa_match[i, 0] = float(sa30[a_idxs].mean()) if a_idxs else 0.5

                y_err[i] = row["y_error"]
                exps.append(exp_ph)
                obs.append(row["obs_label"])
            out[spk] = {
                "post": post, "canon": canon, "summ": summ, "dur_raw": dur_raw, "dur_utt": dur_utt,
                "eng_raw": eng_raw, "wavlm": wavlm, "sa_match": sa_match, "sa_probs": sa_probs,
                "y_err": y_err, "exp": exps, "obs": obs,
            }
        return out

    blocks_H = pool_speaker_blocks(use_mfa=False)
    blocks_M = pool_speaker_blocks(use_mfa=True)

    def compute_stats(blocks: dict, spks: list[str]) -> dict:
        durs = np.concatenate([blocks[s]["dur_raw"] for s in spks])
        engs = np.concatenate([blocks[s]["eng_raw"] for s in spks])
        exps = [e for s in spks for e in blocks[s]["exp"]]
        pd_map = defaultdict(list); pe_map = defaultdict(list)
        for e, d, g in zip(exps, durs, engs):
            pd_map[e].append(float(d)); pe_map[e].append(float(g))
        return {
            "g_dur": max(float(np.mean(durs)), 1e-6), "g_eng": max(float(np.mean(engs)), 1e-6),
            "p_dur": {k: max(float(np.mean(v)), 1e-6) for k, v in pd_map.items()},
            "p_eng": {k: max(float(np.mean(v)), 1e-6) for k, v in pe_map.items()},
        }

    def build_X(blocks: dict, spks: list[str], cfg: str, stats: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
        flags = rev.CONFIG_FLAGS[cfg]
        xs, ys, obs = [], [], []
        for s in spks:
            b = blocks[s]
            parts = [b["post"], b["canon"], b["summ"]]
            if flags["duration"]:
                d = b["dur_raw"]
                pd_m = np.array([stats["p_dur"].get(e, stats["g_dur"]) for e in b["exp"]], dtype=np.float32)
                dr = d / pd_m
                parts.append(np.column_stack([d, np.log(np.maximum(d, 1e-6)), b["dur_utt"], d / stats["g_dur"], dr, np.log(np.maximum(dr, 1e-6))]).astype(np.float32))
            if flags["energy"]:
                g = b["eng_raw"]
                pe_m = np.array([stats["p_eng"].get(e, stats["g_eng"]) for e in b["exp"]], dtype=np.float32)
                parts.append(np.column_stack([g, g / pe_m]).astype(np.float32))
            if flags["wavlm"]:
                parts.append(b["wavlm"])
            if flags["sa"]:
                parts.extend([b["sa_match"], b["sa_probs"]])
            xs.append(np.hstack(parts))
            ys.append(b["y_err"])
            obs.extend(b["obs"])
        return np.vstack(xs), np.concatenate(ys), obs

    # 5. Train & cache predictions across all 3 regimes x 4 configs x 7 speakers
    grid_std = [round(x / 100, 2) for x in range(20, 81, 5)]
    regimes = [
        ("Train_Human -> Test_Human", blocks_H, blocks_H),
        ("Train_RawMFA -> Test_RawMFA", blocks_M, blocks_M),
        ("Train_Human -> Test_RawMFA", blocks_H, blocks_M),
    ]
    preds_store: dict[tuple[str, str, str], dict] = {}
    c3_gates_by_regime: dict[str, dict[str, np.ndarray]] = defaultdict(dict)

    for regime_name, tr_blocks, te_blocks in regimes:
        for cfg in ("C3", "C0", "C1", "C1+SA"):
            for test_spk in SPEAKERS_7:
                val_spk = LOSO_VAL_PAIR[test_spk]
                tr_spks = [s for s in SPEAKERS_7 if s not in {test_spk, val_spk}]
                stats = compute_stats(tr_blocks, tr_spks)
                tr_x, tr_y, tr_obs = build_X(tr_blocks, tr_spks, cfg, stats)
                va_x, va_y, va_obs = build_X(tr_blocks, [val_spk], cfg, stats)
                te_x, te_y, te_obs = build_X(te_blocks, [test_spk], cfg, stats)

                tr_s, [va_s, te_s] = rev.standardize_splits(tr_x, va_x, te_x)
                va_p, te_p = rev.train_stage1_mlp(tr_s, tr_y, va_s, te_s, device=device, weighted=True, epochs=80, seed=13)
                tb, _ = rev.choose_threshold(va_y, va_p, grid_std)
                pred1 = (te_p >= tb).astype(np.int64)
                if cfg == "C3":
                    c3_gates_by_regime[regime_name][test_spk] = pred1

                tr_ei = np.where(tr_y == 1)[0]
                va_ei = np.where(va_y == 1)[0]
                te_ei = np.where(te_y == 1)[0]
                id2l = sorted({tr_obs[i] for i in tr_ei})
                l2id = {l: i for i, l in enumerate(id2l)}
                tr_ys2 = np.asarray([l2id[tr_obs[i]] for i in tr_ei], dtype=np.int64)
                # Standardize Stage 2 on training errors; score on ALL test segments so E2E deletion P/R/F1 is exact!
                tr_s2, [va_s2, te_s2_all] = rev.standardize_splits(tr_x[tr_ei], va_x[va_ei], te_x)
                te_s2_err = te_s2_all[te_ei]

                # Score Stage 2 MLP on both all-test and error-only (combine into single pass)
                mlp_all_p, _, _ = rev.train_stage2_mlp(tr_s2, tr_ys2, va_s2, [va_obs[i] for i in va_ei], te_s2_all, id2l, device=device, epochs=120, seed=17)
                lr_bal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=17, solver="lbfgs").fit(tr_s2, tr_ys2)
                lr_unw = LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=17, solver="lbfgs").fit(tr_s2, tr_ys2)
                lrb_all_p = [id2l[int(i)] for i in lr_bal.predict(te_s2_all)]
                lru_all_p = [id2l[int(i)] for i in lr_unw.predict(te_s2_all)]

                preds_store[(regime_name, cfg, test_spk)] = {
                    "val_spk": val_spk, "tr_spks": ",".join(tr_spks), "threshold": tb,
                    "te_y": te_y, "te_obs": te_obs, "te_ei": te_ei, "pred1": pred1,
                    "mlp_all": mlp_all_p, "lrb_all": lrb_all_p, "lru_all": lru_all_p,
                }

    # 6. Compute FULL matched-denominator summary (Oracle 5,922 + Common-Gate G_H 3,996 + Common-Gate G_M 3,898 + Own-Gate + E2E!)
    gates_H = c3_gates_by_regime["Train_Human -> Test_Human"]
    gates_M = c3_gates_by_regime["Train_RawMFA -> Test_RawMFA"]

    summary_rows = []
    by_spk_rows = []
    per_spk_metrics: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)

    for regime_name, _, _ in regimes:
        own_gates = c3_gates_by_regime[regime_name]
        for cfg in ("C3", "C0", "C1", "C1+SA"):
            agg = Counter()
            for test_spk in SPEAKERS_7:
                d = preds_store[(regime_name, cfg, test_spk)]
                te_y = d["te_y"]; te_obs = d["te_obs"]; te_ei = d["te_ei"]; pred1 = d["pred1"]
                bm = rev.binary_counts(te_y, pred1)
                g_own = own_gates[test_spk]
                g_h = gates_H[test_spk]
                g_m = gates_M[test_spk]

                n_err = len(te_ei)
                te_truth_err = [te_obs[i] for i in te_ei]
                mlp_err = [d["mlp_all"][i] for i in te_ei]
                lrb_err = [d["lrb_all"][i] for i in te_ei]
                lru_err = [d["lru_all"][i] for i in te_ei]

                # Oracle (all 5,922 errors)
                orac_mlp = sum(p == t for p, t in zip(mlp_err, te_truth_err))
                orac_lrb = sum(p == t for p, t in zip(lrb_err, te_truth_err))
                orac_lru = sum(p == t for p, t in zip(lru_err, te_truth_err))
                orac_del_n = sum(t == DELETE_LABEL for t in te_truth_err)
                orac_del_lru = sum(p == DELETE_LABEL and t == DELETE_LABEL for p, t in zip(lru_err, te_truth_err))

                # Helper for any gate
                def gate_stats(gate_arr):
                    eg = gate_arr[te_ei]
                    idxs = [k for k in range(n_err) if eg[k] == 1]
                    m_ok = sum(mlp_err[k] == te_truth_err[k] for k in idxs)
                    lb_ok = sum(lrb_err[k] == te_truth_err[k] for k in idxs)
                    lu_ok = sum(lru_err[k] == te_truth_err[k] for k in idxs)
                    d_idxs = [k for k in idxs if te_truth_err[k] == DELETE_LABEL]
                    db_ok = sum(lrb_err[k] == DELETE_LABEL for k in d_idxs)
                    du_ok = sum(lru_err[k] == DELETE_LABEL for k in d_idxs)
                    return len(idxs), m_ok, lb_ok, lu_ok, len(d_idxs), db_ok, du_ok

                gn_own, gm_own, glb_own, glu_own, gdn_own, gdb_own, gdu_own = gate_stats(g_own)
                gn_h, gm_h, glb_h, glu_h, _, _, _ = gate_stats(g_h)
                gn_m, gm_m, glb_m, glu_m, _, _, _ = gate_stats(g_m)

                # Full E2E using THIS regime's own Stage 1 C3 gate (flags across ALL segments, including FP matches!)
                own_flags_all = int(g_own.sum())
                # E2E deletion precision/recall/F1 on ALL segments for C3-gate + LR-Unw
                e2e_del_pred = sum(1 for i in range(len(te_y)) if g_own[i] == 1 and d["lru_all"][i] == DELETE_LABEL)
                e2e_del_tp = sum(1 for i in range(len(te_y)) if g_own[i] == 1 and te_y[i] == 1 and te_obs[i] == DELETE_LABEL and d["lru_all"][i] == DELETE_LABEL)

                for k_name, v in [
                    ("tp", bm["tp"]), ("fp", bm["fp"]), ("fn", bm["fn"]), ("tn", bm["tn"]),
                    ("n_err", n_err), ("orac_mlp", orac_mlp), ("orac_lrb", orac_lrb), ("orac_lru", orac_lru),
                    ("orac_del_n", orac_del_n), ("orac_del_lru", orac_del_lru),
                    ("gn_own", gn_own), ("gm_own", gm_own), ("glb_own", glb_own), ("glu_own", glu_own),
                    ("gdn_own", gdn_own), ("gdb_own", gdb_own), ("gdu_own", gdu_own),
                    ("gn_h", gn_h), ("gm_h", gm_h), ("glb_h", glb_h), ("glu_h", glu_h),
                    ("gn_m", gn_m), ("gm_m", gm_m), ("glb_m", glb_m), ("glu_m", glu_m),
                    ("own_flags_all", own_flags_all), ("e2e_del_pred", e2e_del_pred), ("e2e_del_tp", e2e_del_tp),
                ]:
                    agg[k_name] += v

                p_diag_u = 100 * glu_own / own_flags_all if own_flags_all else 0.0
                r_diag_u = 100 * glu_own / n_err if n_err else 0.0
                f1_diag_u = 2 * p_diag_u * r_diag_u / (p_diag_u + r_diag_u) if (p_diag_u + r_diag_u) else 0.0
                p_diag_m = 100 * gm_own / own_flags_all if own_flags_all else 0.0
                r_diag_m = 100 * gm_own / n_err if n_err else 0.0
                f1_diag_m = 2 * p_diag_m * r_diag_m / (p_diag_m + r_diag_m) if (p_diag_m + r_diag_m) else 0.0

                spk_rec = {
                    "regime": regime_name, "config": cfg, "test_speaker": test_spk, "l1": L1_MAP_7[test_spk],
                    "val_speaker": d["val_spk"], "train_speakers": d["tr_spks"], "threshold": d["threshold"],
                    "n_utterances": matched_utt_cnt[test_spk], "n_segments": len(te_y), "n_errors": n_err,
                    "tp": bm["tp"], "fp": bm["fp"], "fn": bm["fn"], "tn": bm["tn"],
                    "s1_f1_pct": round(100 * bm["f1"], 2), "s1_mcc": round(bm["mcc"], 4),
                    "orac_mlp_bal_pct": round(100 * orac_mlp / n_err, 2),
                    "orac_lr_bal_pct": round(100 * orac_lrb / n_err, 2),
                    "orac_lr_unw_pct": round(100 * orac_lru / n_err, 2),
                    "gh_gate_n": gn_h, "gh_gate_lr_unw_pct": round(100 * glu_h / gn_h, 2) if gn_h else 0.0,
                    "gm_gate_n": gn_m, "gm_gate_mlp_bal_pct": round(100 * gm_m / gn_m, 2) if gn_m else 0.0,
                    "gm_gate_lr_unw_pct": round(100 * glu_m / gn_m, 2) if gn_m else 0.0,
                    "own_gate_n": gn_own, "own_gate_mlp_bal_pct": round(100 * gm_own / gn_own, 2) if gn_own else 0.0,
                    "own_gate_lr_unw_pct": round(100 * glu_own / gn_own, 2) if gn_own else 0.0,
                    "e2e_f1_diag_mlp_bal_pct": round(f1_diag_m, 2),
                    "e2e_f1_diag_lr_unw_pct": round(f1_diag_u, 2),
                }
                by_spk_rows.append(spk_rec)
                per_spk_metrics[(regime_name, cfg)][test_spk] = spk_rec

            tp, fp, fn, tn = agg["tp"], agg["fp"], agg["fn"], agg["tn"]
            s1_p = 100 * tp / (tp + fp) if (tp + fp) else 0.0
            s1_r = 100 * tp / (tp + fn) if (tp + fn) else 0.0
            s1_f1 = 100 * 2 * tp / (2 * tp + fp + fn)
            dn = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            s1_mcc = (tp * tn - fp * fn) / dn if dn else 0.0

            p_diag_u = 100 * agg["glu_own"] / agg["own_flags_all"]
            r_diag_u = 100 * agg["glu_own"] / agg["n_err"]
            f1_diag_u = 2 * p_diag_u * r_diag_u / (p_diag_u + r_diag_u)
            p_diag_m = 100 * agg["gm_own"] / agg["own_flags_all"]
            r_diag_m = 100 * agg["gm_own"] / agg["n_err"]
            f1_diag_m = 2 * p_diag_m * r_diag_m / (p_diag_m + r_diag_m)

            ed_p = 100 * agg["e2e_del_tp"] / agg["e2e_del_pred"] if agg["e2e_del_pred"] else 0.0
            ed_r = 100 * agg["e2e_del_tp"] / agg["orac_del_n"] if agg["orac_del_n"] else 0.0
            ed_f1 = 2 * ed_p * ed_r / (ed_p + ed_r) if (ed_p + ed_r) else 0.0

            row = {
                "regime": regime_name, "config": cfg,
                "n_utterances": len(matched_utts), "n_segments": total_matched_segs, "n_errors": agg["n_err"],
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "s1_prec_pct": round(s1_p, 2), "s1_rec_pct": round(s1_r, 2),
                "s1_f1_pct": round(s1_f1, 2), "s1_mcc": round(s1_mcc, 4),
                "orac_mlp_bal_pct": round(100 * agg["orac_mlp"] / agg["n_err"], 2),
                "orac_lr_bal_pct": round(100 * agg["orac_lrb"] / agg["n_err"], 2),
                "orac_lr_unw_pct": round(100 * agg["orac_lru"] / agg["n_err"], 2),
                "orac_del_rec_lr_unw_pct": round(100 * agg["orac_del_lru"] / agg["orac_del_n"], 2),
                "gh_gate_n": agg["gn_h"],
                "gh_gate_mlp_bal_pct": round(100 * agg["gm_h"] / agg["gn_h"], 2),
                "gh_gate_lr_bal_pct": round(100 * agg["glb_h"] / agg["gn_h"], 2),
                "gh_gate_lr_unw_pct": round(100 * agg["glu_h"] / agg["gn_h"], 2),
                "gm_gate_n": agg["gn_m"],
                "gm_gate_mlp_bal_pct": round(100 * agg["gm_m"] / agg["gn_m"], 2),
                "gm_gate_lr_bal_pct": round(100 * agg["glb_m"] / agg["gn_m"], 2),
                "gm_gate_lr_unw_pct": round(100 * agg["glu_m"] / agg["gn_m"], 2),
                "own_gate_flagged": agg["gn_own"],
                "own_gate_mlp_bal_pct": round(100 * agg["gm_own"] / agg["gn_own"], 2),
                "own_gate_lr_bal_pct": round(100 * agg["glb_own"] / agg["gn_own"], 2),
                "own_gate_lr_unw_pct": round(100 * agg["glu_own"] / agg["gn_own"], 2),
                "own_gate_del_rec_lr_bal_pct": round(100 * agg["gdb_own"] / agg["gdn_own"], 2),
                "own_gate_del_rec_lr_unw_pct": round(100 * agg["gdu_own"] / agg["gdn_own"], 2),
                "e2e_p_diag_lr_unw_pct": round(p_diag_u, 2),
                "e2e_r_diag_lr_unw_pct": round(r_diag_u, 2),
                "e2e_f1_diag_lr_unw_pct": round(f1_diag_u, 2),
                "e2e_f1_diag_mlp_bal_pct": round(f1_diag_m, 2),
                "e2e_del_p_lr_unw_pct": round(ed_p, 2),
                "e2e_del_r_lr_unw_pct": round(ed_r, 2),
                "e2e_del_f1_lr_unw_pct": round(ed_f1, 2),
            }
            summary_rows.append(row)
            print(
                f"  [{regime_name:27s}] {cfg:5s}: S1_F1={row['s1_f1_pct']:5.2f}% MCC={row['s1_mcc']:.4f} | "
                f"Orac(5922)={row['orac_lr_unw_pct']:5.2f}% (MLP_B={row['orac_mlp_bal_pct']:5.2f}%) | "
                f"G_H(3996)={row['gh_gate_lr_unw_pct']:5.2f}% | Own={row['own_gate_lr_unw_pct']:5.2f}% | "
                f"E2E_F1d={row['e2e_f1_diag_lr_unw_pct']:5.2f}% E2E_DelF1={row['e2e_del_f1_lr_unw_pct']:5.2f}%"
            )

    # 7. Paired 7-speaker cluster bootstrap CIs & Wilcoxon tests
    paired_stats = []
    comparisons = [
        ("RawMFA_vs_Human_C3_S1_F1", ("Train_RawMFA -> Test_RawMFA", "C3"), ("Train_Human -> Test_Human", "C3"), "s1_f1_pct"),
        ("RawMFA_vs_Human_C3_Orac_LR_Unw", ("Train_RawMFA -> Test_RawMFA", "C3"), ("Train_Human -> Test_Human", "C3"), "orac_lr_unw_pct"),
        ("RawMFA_vs_Human_C3_CommonGate_GH_LR_Unw", ("Train_RawMFA -> Test_RawMFA", "C3"), ("Train_Human -> Test_Human", "C3"), "gh_gate_lr_unw_pct"),
        ("RawMFA_vs_Human_C3_E2E_F1_diag_LR_Unw", ("Train_RawMFA -> Test_RawMFA", "C3"), ("Train_Human -> Test_Human", "C3"), "e2e_f1_diag_lr_unw_pct"),
        ("RawMFA_C1_vs_C0_S1_F1", ("Train_RawMFA -> Test_RawMFA", "C1"), ("Train_RawMFA -> Test_RawMFA", "C0"), "s1_f1_pct"),
        ("RawMFA_C1_vs_C0_Orac_MLP_Bal", ("Train_RawMFA -> Test_RawMFA", "C1"), ("Train_RawMFA -> Test_RawMFA", "C0"), "orac_mlp_bal_pct"),
        ("RawMFA_C1_vs_C0_Orac_LR_Bal", ("Train_RawMFA -> Test_RawMFA", "C1"), ("Train_RawMFA -> Test_RawMFA", "C0"), "orac_lr_bal_pct"),
        ("RawMFA_C1_vs_C0_Orac_LR_Unw", ("Train_RawMFA -> Test_RawMFA", "C1"), ("Train_RawMFA -> Test_RawMFA", "C0"), "orac_lr_unw_pct"),
        ("RawMFA_C1SA_vs_C1_Orac_MLP_Bal", ("Train_RawMFA -> Test_RawMFA", "C1+SA"), ("Train_RawMFA -> Test_RawMFA", "C1"), "orac_mlp_bal_pct"),
        ("RawMFA_C1SA_vs_C1_Orac_LR_Bal", ("Train_RawMFA -> Test_RawMFA", "C1+SA"), ("Train_RawMFA -> Test_RawMFA", "C1"), "orac_lr_bal_pct"),
        ("RawMFA_C1SA_vs_C1_S1_F1", ("Train_RawMFA -> Test_RawMFA", "C1+SA"), ("Train_RawMFA -> Test_RawMFA", "C1"), "s1_f1_pct"),
    ]
    print("\n=== 7-SPEAKER PAIRED BOOTSTRAP CIs (10,000 draws, seed 42) ===")
    for cname, key_a, key_b, col in comparisons:
        diffs = [per_spk_metrics[key_a][s][col] - per_spk_metrics[key_b][s][col] for s in SPEAKERS_7]
        m, lo, hi, pv = paired_cluster_bootstrap_7(diffs)
        pos = sum(1 for d in diffs if d > 0)
        rec = {
            "comparison": cname, "metric": col, "mean_diff_pp": round(m, 2),
            "ci95_lo_pp": round(lo, 2), "ci95_hi_pp": round(hi, 2),
            "wilcoxon_p": round(pv, 4), "speakers_positive": f"{pos}/7",
        }
        paired_stats.append(rec)
        print(f"  {cname:42s}: {m:+6.2f} pp (95% CI [{lo:+6.2f}, {hi:+6.2f}], p={pv:.4f}, {pos}/7)")

    write_csv(OUT_REV / "p1_raw_mfa_7spk_loso_summary.csv", summary_rows)
    write_csv(SUPP_DIR / "raw_mfa_7spk_loso_summary.csv", summary_rows)
    write_csv(SUPP_DIR / "raw_mfa_7spk_loso_by_speaker.csv", by_spk_rows)
    write_csv(SUPP_DIR / "raw_mfa_7spk_paired_stats.csv", paired_stats)
    print(f"\nDONE 7-speaker Automatic-MFA Train+Test Audit in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
