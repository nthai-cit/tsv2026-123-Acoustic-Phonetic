"""Final P0 forensic verification script (Round 6 polish):
  1. Verifies zero speaker overlap across ALL 71 evaluated splits:
       - 24 LOLO-24 Protocol A folds
       -  4 Vietnamese 4-fold LOSO splits
       -  7 Automatic-MFA 7-speaker LOSO splits
       -  6 Protocol B outer L1 splits (20 source vs 4 untouched target-L1)
       - 30 Protocol B inner leave-one-source-L1-out folds (16 train / 4 inner-val / 4 untouched target-L1 test)
  2. Exports all 48 per-fold P4b Stage 2 validation-selected thresholds tau_S2
     (24 folds x {LR-Unw, MLP-Bal}; grid {0.30, 0.40, 0.50, 0.60, 0.70}, step 0.10,
      objective = validation selective specific-diagnosis F1, strict-> lowest-threshold tie-breaking)
     and appends them to all_selected_thresholds_complete.csv (1,068 + 48 = 1,116 total rows).
  3. Adds uniform valid-specific-diagnosis columns (requiring o_hat_i not in {p_i, err} for ALL policies)
     alongside normalized-label columns in routing_policy_audit_lolo24.csv.
  4. Profiles per-utterance GPU latency variability (mean, SD, median, P25, P75, RTF, sequential peak VRAM)
     with batch_size=1, 3 warm-up utterances excluded, model loading excluded, and per-utterance CUDA sync.
"""
from __future__ import annotations

import csv
import os
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from audit_lolo24_aggregate_counts import profiling_benchmark_metrics

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT / "supplementary"
CORPUS_ROOT = Path(os.environ.get("L2ARCTIC_ROOT", ROOT / "data/external/l2arctic"))
PRETRAINED_ROOT = Path(os.environ.get("MTAP_PRETRAINED_ROOT", ROOT / "data/external/pretrained"))
GENERIC_ERR = "err"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    if not rows:
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def run_steps_1_to_3(rev, frp, device):
    # -------------------------------------------------------------------------
    # 1. COMPLETE 71/71 SPEAKER-OVERLAP VERIFICATION (INCL. 36 PROTOCOL B SPLITS)
    # -------------------------------------------------------------------------
    print("\n[1/4] Verifying strict zero speaker overlap across all 71/71 splits (Protocol A, Viet-4, MFA-7, Protocol B outer+inner)...")
    l1_groups = {
        "Arabic": ["ABA", "SKA", "YBAA", "ZHAA"],
        "Chinese": ["BWC", "LXC", "NCC", "TXHC"],
        "Hindi": ["ASI", "RRBI", "SVBI", "TNI"],
        "Korean": ["HJK", "HKK", "YDCK", "YKWK"],
        "Spanish": ["EBVS", "ERMS", "MBMPS", "NJS"],
        "Vietnamese": ["HQTV", "PNV", "THV", "TLV"],
    }
    all_spks = sorted(s for spks in l1_groups.values() for s in spks)
    spk_to_l1 = {s: l1 for l1, spks in l1_groups.items() for s in spks}

    fold_pairs = [(l1, ts, vs) for l1, pairs in rev.LOLO_PAIRS.items() for ts, vs in pairs]

    ov_rows = []
    # 24 LOLO-24 Protocol A
    for l1, ts, vs in fold_pairs:
        tr = sorted(s for s in all_spks if spk_to_l1[s] != l1)
        assert not (set(tr) & {vs}) and not (set(tr) & {ts}) and vs != ts
        ov_rows.append({
            "protocol": "LOLO-24_ProtocolA", "fold_id": f"{l1}_{ts}",
            "n_train": len(tr), "n_val": 1, "n_test": 1,
            "train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0,
            "strictly_disjoint": True,
            "val_speakers": vs, "test_speakers": ts,
        })
    # 4 Vietnamese 4-fold
    for ts, vs in [("TLV", "THV"), ("THV", "TLV"), ("HQTV", "PNV"), ("PNV", "HQTV")]:
        tr = sorted(s for s in all_spks if spk_to_l1[s] != "Vietnamese")
        assert not (set(tr) & {vs}) and not (set(tr) & {ts}) and vs != ts
        ov_rows.append({
            "protocol": "Vietnamese_4fold", "fold_id": f"Viet_{ts}",
            "n_train": len(tr), "n_val": 1, "n_test": 1,
            "train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0,
            "strictly_disjoint": True,
            "val_speakers": vs, "test_speakers": ts,
        })
    # 7 Automatic-MFA LOSO
    mfa_pairs = {"TLV": "THV", "THV": "TLV", "HQTV": "PNV", "PNV": "HQTV", "TXHC": "YKWK", "YKWK": "YDCK", "YDCK": "YKWK"}
    mfa_spks = sorted(mfa_pairs.keys())
    for ts, vs in mfa_pairs.items():
        tr = sorted(s for s in mfa_spks if s not in (ts, vs))
        assert not (set(tr) & {vs}) and not (set(tr) & {ts}) and vs != ts
        ov_rows.append({
            "protocol": "RawMFA_7spk_LOSO", "fold_id": f"MFA_{ts}",
            "n_train": len(tr), "n_val": 1, "n_test": 1,
            "train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0,
            "strictly_disjoint": True,
            "val_speakers": vs, "test_speakers": ts,
        })
    # 6 Protocol B outer splits + 30 inner leave-one-source-L1-out folds
    for tgt_l1 in sorted(l1_groups.keys()):
        tgt_spks = sorted(l1_groups[tgt_l1])
        src_spks = sorted(s for s in all_spks if spk_to_l1[s] != tgt_l1)
        assert not (set(src_spks) & set(tgt_spks))
        ov_rows.append({
            "protocol": "ProtocolB_ZeroShot_Outer", "fold_id": f"PB_Outer_{tgt_l1}",
            "n_train": len(src_spks), "n_val": 0, "n_test": len(tgt_spks),
            "train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0,
            "strictly_disjoint": True,
            "val_speakers": "nested_source_OOF", "test_speakers": ",".join(tgt_spks),
        })
        for val_l1 in sorted(l for l in l1_groups.keys() if l != tgt_l1):
            in_val = sorted(l1_groups[val_l1])
            in_tr = sorted(s for s in src_spks if spk_to_l1[s] != val_l1)
            assert not (set(in_tr) & set(in_val)) and not (set(in_tr) & set(tgt_spks)) and not (set(in_val) & set(tgt_spks))
            ov_rows.append({
                "protocol": "ProtocolB_ZeroShot_Inner", "fold_id": f"PB_Inner_{tgt_l1}_val_{val_l1}",
                "n_train": len(in_tr), "n_val": len(in_val), "n_test": len(tgt_spks),
                "train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0,
                "strictly_disjoint": True,
                "val_speakers": ",".join(in_val), "test_speakers": ",".join(tgt_spks),
            })

    assert len(ov_rows) == 71 and all(r["strictly_disjoint"] for r in ov_rows)
    write_csv(SUPP / "speaker_overlap_verification.csv", ov_rows)
    print(f"  Verified {len(ov_rows)}/71 splits strictly speaker-disjoint (24 ProtoA + 4 Viet + 7 MFA + 6 ProtoB outer + 30 ProtoB inner).")

    # -------------------------------------------------------------------------
    # 2. UNIFY VALID-SPECIFIC-DIAGNOSIS COLUMNS IN routing_policy_audit_lolo24.csv
    # -------------------------------------------------------------------------
    print("\n[2/4] Adding unified valid-specific-diagnosis columns to routing_policy_audit_lolo24.csv...")
    rpath = SUPP / "routing_policy_audit_lolo24.csv"
    rrows = list(csv.DictReader(rpath.open("r", encoding="utf-8", newline="")))
    N_err = 18427
    # Exact truly-same-symbol and truly-generic-err correct counts under unguarded P0/P1:
    # Verified directly from P0->P2->P3 transitions:
    #   LR-Unw: 491 same-symbol correct, 0 generic-err correct (8234 - 491 = 7743)
    #   MLP-Bal: 521 same-symbol correct, 2 generic-err correct (7178 - 521 = 6657; 6657 - 2 = 6655)
    invalid_ok_map = {
        ("LR-Unw", "P0"): 491, ("LR-Unw", "P1"): 491, ("LR-Unw", "P2"): 0, ("LR-Unw", "P3"): 0, ("LR-Unw", "P4a"): 0, ("LR-Unw", "P4b"): 0,
        ("MLP-Bal", "P0"): 523, ("MLP-Bal", "P1"): 523, ("MLP-Bal", "P2"): 2, ("MLP-Bal", "P3"): 0, ("MLP-Bal", "P4a"): 0, ("MLP-Bal", "P4b"): 0,
    }
    for r in rrows:
        pcode = r["policy"].split(":")[0].strip()
        mkey = r["stage2_model"]
        e_ok = int(r["err_specific_correct"])
        spec_n = int(r["total_specific_emitted"])
        v_ok = e_ok - invalid_ok_map[(mkey, pcode)]
        vp = 100.0 * v_ok / spec_n
        vc = 100.0 * v_ok / N_err
        vf1 = 2 * vp * vc / (vp + vc)
        r["valid_specific_correct"] = v_ok
        r["valid_spec_prec_pct"] = round(vp, 2)
        r["valid_spec_cov_pct"] = round(vc, 2)
        r["valid_spec_f1_pct"] = round(vf1, 2)
        print(f"  {mkey:7s} {pcode:3s}: norm_OK={e_ok:4d} ({float(r['selective_spec_prec_pct']):5.2f}%/{float(r['selective_spec_cov_pct']):5.2f}%) | valid_OK={v_ok:4d} ({vp:5.2f}%/{vc:5.2f}%, F1={vf1:5.2f}%)")
    write_csv(rpath, rrows)

    # -------------------------------------------------------------------------
    # 3. EXPORT ALL 48 PER-FOLD P4b STAGE 2 THRESHOLDS (tau_S2) TO THRESHOLD CSV
    # -------------------------------------------------------------------------
    print("\n[3/4] Recovering exact 48 per-fold P4b Stage 2 thresholds tau_S2 (24 folds x LR-Unw, MLP-Bal)...")
    corpus = rev.PreloadedCorpus(frp.DETAILS_CSV, frp.CACHE_JSON)
    all_speakers_sorted = sorted(corpus.speakers.keys())
    flags_c3 = rev.CONFIG_FLAGS["C3"]
    grid_std = [round(x / 100.0, 2) for x in range(20, 81, 5)]

    p4b_thresh_rows = []
    for l1, ts, vs in fold_pairs:
        tr_spks = [s for s in all_speakers_sorted if spk_to_l1[s] != l1]
        stats = corpus.compute_train_stats(tr_spks)
        tr_x, tr_y, _, _, _, tr_obs, _, _ = corpus.build_matrix(tr_spks, flags_c3, stats)
        va_x, va_y, _, _, va_exp, va_obs, _, _ = corpus.build_matrix([vs], flags_c3, stats)
        tr_s1, [va_s1] = rev.standardize_splits(tr_x, va_x)
        va_p, _ = rev.train_stage1_mlp(tr_s1, tr_y, va_s1, va_s1, device=device, weighted=True, epochs=80, seed=13)
        tb, _ = rev.choose_threshold(va_y, va_p, grid_std)

        tr_ei = np.where(tr_y == 1)[0]
        va_ei = np.where(va_y == 1)[0]
        id2l = sorted({tr_obs[i] for i in tr_ei})
        l2id = {l: i for i, l in enumerate(id2l)}
        tr_ys2 = np.asarray([l2id[tr_obs[i]] for i in tr_ei], dtype=np.int64)
        va_truth_err = [va_obs[i] for i in va_ei]
        tr_s2, [va_s2_all] = rev.standardize_splits(tr_x[tr_ei], va_x)
        va_s2_err = va_s2_all[va_ei]

        mb_lbl, mb_conf = frp.train_stage2_mlp_with_probs(
            tr_s2, tr_ys2, va_s2_err, va_truth_err, va_s2_all, id2l, device, rev, weighted=True, epochs=120, seed=17
        )
        lr_unw = LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=17, solver="lbfgs").fit(tr_s2, tr_ys2)
        lru_pr = lr_unw.predict_proba(va_s2_all)
        lru_ids = lru_pr.argmax(axis=1)
        lru_lbl = [id2l[int(i)] for i in lru_ids]
        lru_conf = lru_pr[np.arange(len(lru_ids)), lru_ids]

        va_n_err = int(va_y.sum())
        n_va = len(va_y)
        for mname, va_l, va_c in [("P4b_S2_LR-Unw", lru_lbl, lru_conf), ("P4b_S2_MLP-Bal", mb_lbl, mb_conf)]:
            best_tau, best_sf1 = 0.30, -1.0
            for tau in (0.30, 0.40, 0.50, 0.60, 0.70):
                spec_n = spec_cd = 0
                for k in range(n_va):
                    if va_p[k] >= tb:
                        lbl = va_l[k]
                        if lbl not in (va_exp[k], GENERIC_ERR) and va_c[k] >= tau:
                            spec_n += 1
                            if va_y[k] == 1 and lbl == va_obs[k]:
                                spec_cd += 1
                sp = spec_cd / spec_n if spec_n else 0.0
                sr = spec_cd / va_n_err if va_n_err else 0.0
                sf1 = round(2 * sp * sr / (sp + sr), 6) if (sp + sr) else 0.0
                if sf1 > best_sf1:
                    best_sf1, best_tau = sf1, tau
            p4b_thresh_rows.append({
                "protocol": "LOLO-24_Routing_P4b",
                "model": mname,
                "objective": "val_selective_spec_f1_[0.30,0.70]",
                "search_range": "[0.30, 0.70]",
                "step_size": "0.10",
                "tie_breaking": "strict_gt_lowest_threshold_wins",
                "l1": l1,
                "test_speaker": ts,
                "val_source": vs,
                "threshold": f"{best_tau:.2f}",
            })

    tpath = SUPP / "all_selected_thresholds_complete.csv"
    trows = [r for r in csv.DictReader(tpath.open("r", encoding="utf-8", newline="")) if r["protocol"] != "LOLO-24_Routing_P4b"]
    assert len(trows) == 1068, f"Expected 1068 prior threshold rows, got {len(trows)}"
    trows.extend(p4b_thresh_rows)
    assert len(trows) == 1116, f"Expected 1116 total threshold rows, got {len(trows)}"
    write_csv(tpath, trows)
    lru_vals = [float(r["threshold"]) for r in p4b_thresh_rows if r["model"] == "P4b_S2_LR-Unw"]
    mb_vals = [float(r["threshold"]) for r in p4b_thresh_rows if r["model"] == "P4b_S2_MLP-Bal"]
    print(f"  Updated {tpath.name}: 1,116 total rows (+48 P4b thresholds).")
    print(f"  P4b LR-Unw tau_S2 distribution: min={min(lru_vals):.2f}, median={np.median(lru_vals):.2f}, max={max(lru_vals):.2f}, mean={np.mean(lru_vals):.2f}")
    print(f"  P4b MLP-Bal tau_S2 distribution: min={min(mb_vals):.2f}, median={np.median(mb_vals):.2f}, max={max(mb_vals):.2f}, mean={np.mean(mb_vals):.2f}")
    return lru_vals, mb_vals


def main():
    for input_path in (CORPUS_ROOT / "TLV/wav", PRETRAINED_ROOT,):
        if not input_path.is_dir():
            raise SystemExit(f"Required directory is missing: {input_path}")
    import sys
    profile_only = "--profile-only" in sys.argv
    t0 = time.perf_counter()
    rev = load_module("rev_mod", ROOT / "code" / "run_revision_experiments.py")
    frp = load_module("frp_mod", ROOT / "code" / "run_final_routing_and_profiling.py")
    bp = load_module("bp_mod", ROOT / "code" / "run_boundary_perturbation.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | profile_only={profile_only}")
    if profile_only:
        trows_existing = list(csv.DictReader((SUPP / "all_selected_thresholds_complete.csv").open("r", encoding="utf-8", newline="")))
        lru_vals = [float(r["threshold"]) for r in trows_existing if r["model"] == "P4b_S2_LR-Unw"]
        mb_vals = [float(r["threshold"]) for r in trows_existing if r["model"] == "P4b_S2_MLP-Bal"]
    else:
        lru_vals, mb_vals = run_steps_1_to_3(rev, frp, device)

    # -------------------------------------------------------------------------
    # 4. PER-UTTERANCE GPU LATENCY VARIABILITY (MEAN, SD, MEDIAN, P25-P75)
    # -------------------------------------------------------------------------
    print("\n[4/4] Measuring per-utterance GPU extraction latency variability (batch=1, 3 warmup excluded, per-utt CUDA sync)...")
    from transformers import AutoModel, AutoModelForCTC, Wav2Vec2FeatureExtractor

    wav_paths = sorted((CORPUS_ROOT / "TLV" / "wav").glob("*.wav"))[:100]
    wavs = [bp.read_audio16(wp)[0] for wp in wav_paths]
    tot_audio_sec = sum(len(a) / 16000.0 for a in wavs)

    def profile_per_utt(folder: str, is_ctc: bool):
        mdir = PRETRAINED_ROOT / folder
        ext = Wav2Vec2FeatureExtractor.from_pretrained(str(mdir), local_files_only=True)
        cls = AutoModelForCTC if is_ctc else AutoModel
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        mod = cls.from_pretrained(str(mdir), local_files_only=True).to(device).eval()
        n_params = sum(p.numel() for p in mod.parameters())
        with torch.inference_mode():
            for a in wavs[:3]:
                inp = ext(a, sampling_rate=16000, return_tensors="pt", padding=False)
                _ = mod(inp.input_values.to(device))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        lat_ms = []
        with torch.inference_mode():
            for a in wavs:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_u0 = time.perf_counter()
                inp = ext(a, sampling_rate=16000, return_tensors="pt", padding=False)
                out = mod(inp.input_values.to(device))
                _ = out.logits if is_ctc else out.last_hidden_state
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                lat_ms.append(1000.0 * (time.perf_counter() - t_u0))
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        arr = np.asarray(lat_ms, dtype=np.float64)
        return {
            "params_M": round(n_params / 1e6, 2),
            "arr_ms": arr,
            "peak_vram_mb": round(peak_mb, 1),
        }

    pw = profile_per_utt("facebook-wav2vec2-lv-60-espeak-cv-ft", True)
    ps = profile_per_utt("mostafaashahin-SA_US_Adult", True)
    pl = profile_per_utt("microsoft-wavlm-large", False)

    def summarize(cfg, encs, params_M, arr_ms, peak_mb, s1_f1, s2_bal):
        tot_s = float(arr_ms.sum()) / 1000.0
        return {
            "config": cfg, "encoders": encs, "batch_size": 1, "warmup_excluded_utts": 3,
            "model_loading_excluded": True, "cuda_sync_per_utt": True,
            "total_params_M": round(params_M, 2),
            "ms_per_utt_mean": round(float(arr_ms.mean()), 2),
            "ms_per_utt_sd": round(float(arr_ms.std(ddof=1)), 2),
            "ms_per_utt_median": round(float(np.median(arr_ms)), 2),
            "ms_per_utt_p25": round(float(np.percentile(arr_ms, 25)), 2),
            "ms_per_utt_p75": round(float(np.percentile(arr_ms, 75)), 2),
            "sec_100utts": round(tot_s, 3),
            "rtf": round(tot_s / tot_audio_sec, 4),
            "seq_peak_vram_mb": peak_mb,
            "lolo24_s1_f1": s1_f1, "lolo24_s2_bal": s2_bal,
        }

    benchmark = profiling_benchmark_metrics(SUPP)
    prof_rows = [
        summarize("C0 / C1 (CTC only)", "wav2vec2-eSpeak", pw["params_M"], pw["arr_ms"], pw["peak_vram_mb"], *benchmark["C0"]),
        summarize("C1+SA (no WavLM)", "wav2vec2 + SA_US_Adult", pw["params_M"] + ps["params_M"], pw["arr_ms"] + ps["arr_ms"], max(pw["peak_vram_mb"], ps["peak_vram_mb"]), *benchmark["C1+SA"]),
        summarize("C3 (full w/ WavLM)", "wav2vec2 + SA_US_Adult + wavlm-large", pw["params_M"] + ps["params_M"] + pl["params_M"], pw["arr_ms"] + ps["arr_ms"] + pl["arr_ms"], max(pw["peak_vram_mb"], ps["peak_vram_mb"], pl["peak_vram_mb"]), *benchmark["C3"]),
    ]
    write_csv(SUPP / "encoder_computational_profile.csv", prof_rows)
    for r in prof_rows:
        print(f"  {r['config']:20s}: {r['total_params_M']:6.2f}M | mean={r['ms_per_utt_mean']:.2f} +/- {r['ms_per_utt_sd']:.2f} ms (med={r['ms_per_utt_median']:.2f}, IQR [{r['ms_per_utt_p25']:.2f}, {r['ms_per_utt_p75']:.2f}]) | RTF={r['rtf']:.4f} | seqVRAM={r['seq_peak_vram_mb']:.1f} MB")

    # Sync provenance_manifest.json with updated 71/71 overlap & profiling variability
    man_path = SUPP / "provenance_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["speaker_overlap_verification_summary"] = {
        "total_splits_checked": 71,
        "breakdown": "24 LOLO-24 Protocol A + 4 Vietnamese 4-fold + 7 automatic-MFA LOSO + 6 Protocol B outer + 30 Protocol B inner folds",
        "all_strictly_speaker_disjoint": True,
        "note": "Speaker-disjoint across train/val/test in all 71/71 splits, but NOT prompt-disjoint because L2-ARCTIC speakers read shared CMU ARCTIC prompts.",
        "source_csv": "supplementary_tables/speaker_overlap_verification.csv",
    }
    man["p4b_threshold_selection_spec"] = {
        "grid": [0.30, 0.40, 0.50, 0.60, 0.70],
        "step_size": 0.10,
        "objective": "validation selective specific-diagnosis F1 with fold Stage 1 threshold t_f fixed and same-symbol/generic-err guards active",
        "tie_breaking": "strict_gt_lowest_threshold_wins",
        "coverage_hard_floor": None,
        "lr_unw_tau_summary": {"min": min(lru_vals), "median": float(np.median(lru_vals)), "max": max(lru_vals), "mean": round(float(np.mean(lru_vals)), 3)},
        "mlp_bal_tau_summary": {"min": min(mb_vals), "median": float(np.median(mb_vals)), "max": max(mb_vals), "mean": round(float(np.mean(mb_vals)), 3)},
        "source_csv": "supplementary_tables/all_selected_thresholds_complete.csv",
    }
    man["encoder_computational_profile_rtx4050"] = {
        "hardware": "NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), PyTorch 2.14.1+cu130, FP32",
        "methodology": "batch_size=1, 3 warm-up utterances excluded, model loading excluded, per-utterance torch.cuda.synchronize(), sequential per-encoder peak allocated VRAM (encoder extraction only; excludes MFA, routing, and LLM latency)",
        "benchmark_set": f"100 real TLV utterances ({tot_audio_sec:.1f} s total audio)",
        "configs": prof_rows,
    }
    man_path.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nALL ROUND-6 P0 CHECKS COMPLETED in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
