"""Audit the 6 malformed canonical labels inside G_LOLO_primary routing AND
build the deterministic 100-record stratified sample with real L2-ARCTIC transcripts,
TextGrid word spans, and complete E_i^(*) evidence for Option B controlled LLM feedback audit."""
from __future__ import annotations

import csv
import os
import importlib.util
import json
import pathlib
import re
from collections import Counter, defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_ROOT = pathlib.Path(os.environ.get("L2ARCTIC_ROOT", ROOT / "data/external/l2arctic"))
DETAILS_CSV = ROOT / "data" / "eval_l2arctic_raw_regenerated_details.csv"
CACHE_JSON = ROOT / "data" / "meta_classifier_feature_cache.raw_v1.json"
OUT_DIR = ROOT / "feedback_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DELETE_LABEL = "<delete>"
GENERIC_ERR = "err"
LOCAL_7_SPEAKERS = {"HQTV", "PNV", "THV", "TLV", "TXHC", "YDCK", "YKWK"}

MALFORMED_KEYS = {
    ("ABA", "arctic_a0025", 21),
    ("BWC", "arctic_a0434", 29),
    ("ERMS", "arctic_a0097", 3),
    ("HJK", "arctic_a0104", 4),
    ("TXHC", "arctic_b0418", 37),
    ("TXHC", "arctic_b0488", 38),
}


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_word_tier(tg_path: pathlib.Path) -> list[tuple[float, float, str]]:
    """Extract word intervals from L2-ARCTIC TextGrid 'words' tier."""
    if not tg_path.exists():
        return []
    txt = tg_path.read_text(encoding="utf-8", errors="replace")
    # Locate 'words' tier block
    m = re.search(r'name\s*=\s*"words"(.*?)(?:item\s*\[\d+\]:|\Z)', txt, flags=re.S | re.I)
    if not m:
        return []
    block = m.group(1)
    words = []
    for im in re.finditer(r'xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*"([^"]*)"', block):
        w = im.group(3).strip()
        if w:
            words.append((float(im.group(1)), float(im.group(2)), w))
    return words


def find_word_for_span(words: list[tuple[float, float, str]], st: float, en: float) -> str:
    mid = 0.5 * (st + en)
    best_w, best_ov = "", -1.0
    for ws, we, w in words:
        if ws <= mid <= we:
            return w
        ov = min(en, we) - max(st, ws)
        if ov > best_ov:
            best_ov, best_w = ov, w
    return best_w


def main() -> None:
    for input_path in (CORPUS_ROOT,):
        if not input_path.is_dir():
            raise SystemExit(f"Required directory is missing: {input_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Refitting G_LOLO_primary for aggregate comparison on {device}...")
    rev = load_module("rev_mod", ROOT / "code" / "run_revision_experiments.py")
    corpus = rev.PreloadedCorpus(DETAILS_CSV, CACHE_JSON)

    # Load raw details CSV keyed by (speaker_id, sample_id, index)
    raw_by_key: dict[tuple[str, str, int], dict] = {}
    with DETAILS_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            raw_by_key[(r["speaker_id"], r["sample_id"], int(r["index"]))] = r

    # Preload transcripts & TextGrid word tiers for the 7 local speakers
    word_tiers: dict[tuple[str, str], list[tuple[float, float, str]]] = {}
    transcripts: dict[tuple[str, str], str] = {}
    for spk in sorted(LOCAL_7_SPEAKERS):
        ann_dir = CORPUS_ROOT / spk / "annotation"
        tr_dir = CORPUS_ROOT / spk / "transcript"
        if ann_dir.exists():
            for tg in ann_dir.glob("*.TextGrid"):
                sid = tg.stem
                word_tiers[(spk, sid)] = parse_word_tier(tg)
                tp = tr_dir / f"{sid}.txt"
                if tp.exists():
                    transcripts[(spk, sid)] = tp.read_text(encoding="utf-8", errors="replace").strip()

    # Load P4b LR-Unw thresholds per speaker
    p4b_tau = {}
    with (ROOT / "supplementary" / "all_selected_thresholds_complete.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["model"] == "P4b_S2_LR-Unw":
                p4b_tau[r["test_speaker"]] = float(r["threshold"])

    # Load cache records for top SA attributes / duration ratio / energy ratio / CTC posterior enrichment
    cache_raw = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    cache_by_key = {}
    for ck, item in cache_raw.items():
        parts = ck.split("/")
        if len(parts) >= 3 and parts[0] in LOCAL_7_SPEAKERS:
            cache_by_key[(parts[0], parts[1], int(parts[2]))] = item
    del cache_raw

    all_speakers_sorted = sorted(corpus.speakers.keys())
    spk_to_l1 = {s: l1 for l1, pairs in rev.LOLO_PAIRS.items() for s, _ in pairs}
    fold_pairs = [(l1, ts, vs) for l1, pairs in rev.LOLO_PAIRS.items() for ts, vs in pairs]
    grid_std = [round(x / 100.0, 2) for x in range(20, 81, 5)]
    flags_c3 = rev.CONFIG_FLAGS["C3"]

    local_records = []
    malformed_audit = []
    total_flags = 0
    total_tp = 0
    l1_lr_cache = {}
    l1_tr_cache = {}

    for l1, test_spk, val_spk in fold_pairs:
        if l1 not in l1_tr_cache:
            tr_spks = [s for s in all_speakers_sorted if spk_to_l1[s] != l1]
            stats = corpus.compute_train_stats(tr_spks)
            tr_x, tr_y, _, _, _, tr_obs, _, _ = corpus.build_matrix(tr_spks, flags_c3, stats)
            tr_ei = np.where(tr_y == 1)[0]
            id2l = sorted({tr_obs[i] for i in tr_ei})
            l2id = {l: i for i, l in enumerate(id2l)}
            tr_ys2 = np.asarray([l2id[tr_obs[i]] for i in tr_ei], dtype=np.int64)
            m_s2 = tr_x[tr_ei].mean(axis=0, keepdims=True)
            sd_s2 = tr_x[tr_ei].std(axis=0, keepdims=True)
            sd_s2[sd_s2 < 1e-6] = 1.0
            tr_s2 = (tr_x[tr_ei] - m_s2) / sd_s2
            lr_unw = LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=17, solver="lbfgs").fit(tr_s2, tr_ys2)
            l1_tr_cache[l1] = (stats, tr_x, tr_y, id2l, m_s2, sd_s2, lr_unw)
            print(f"  Fitted shared L1={l1} Stage 2 LR-Unw (classes={len(id2l)})", flush=True)
        stats, tr_x, tr_y, id2l, m_s2, sd_s2, lr_unw = l1_tr_cache[l1]
        va_x, va_y, _, _, _, _, _, _ = corpus.build_matrix([val_spk], flags_c3, stats)
        te_x, te_y, te_raw_err, _, te_exp, te_obs, te_raw_lbl, te_keys = corpus.build_matrix([test_spk], flags_c3, stats)

        tr_s, [va_s, te_s] = rev.standardize_splits(tr_x, va_x, te_x)
        va_p, te_p = rev.train_stage1_mlp(tr_s, tr_y, va_s, te_s, device=device, weighted=True, epochs=80, seed=13)
        tf, _ = rev.choose_threshold(va_y, va_p, grid_std)
        pred1 = (te_p >= tf).astype(np.int64)
        total_flags += int(pred1.sum())
        total_tp += int(((pred1 == 1) & (te_y == 1)).sum())

        te_s2_all = (te_x - m_s2) / sd_s2
        probs2 = lr_unw.predict_proba(te_s2_all)
        p2_ids = probs2.argmax(axis=1)
        p2_conf = probs2[np.arange(len(p2_ids)), p2_ids]
        p2_lbls = [id2l[int(i)] for i in p2_ids]
        tau_p4b = p4b_tau[test_spk]

        for idx in range(len(te_y)):
            key = te_keys[idx]
            rd = raw_by_key.get(key, {})
            s1 = float(te_p[idx])
            y_true = int(te_y[idx])
            exp_ph = te_exp[idx]
            obs_true = te_obs[idx]
            raw_ctc = str(te_raw_lbl[idx]) if te_raw_lbl is not None else rd.get("predicted", "")
            human_op = rd.get("human_op", "match" if y_true == 0 else ("delete" if obs_true == DELETE_LABEL else "substitute"))
            s2_lbl = p2_lbls[idx]
            s2_cf = float(p2_conf[idx])

            def get_route(delta: float, use_ss: bool, use_err: bool, tau_s2: float | None) -> str:
                if s1 < tf - delta:
                    return "none"
                if s1 < tf:
                    return "cautious_hint"
                if s2_lbl == DELETE_LABEL:
                    if tau_s2 is not None and s2_cf < tau_s2:
                        return "cautious_hint"
                    return "basic_deletion"
                if use_ss and s2_lbl == exp_ph:
                    return "cautious_hint"
                if use_err and s2_lbl == GENERIC_ERR:
                    return "cautious_hint"
                if tau_s2 is not None and s2_cf < tau_s2:
                    return "cautious_hint"
                return "articulatory"

            r_p0 = get_route(0.0, False, False, None)
            r_p3 = get_route(0.05, True, True, None)
            r_p4a = get_route(0.05, True, True, 0.50)
            r_p4b = get_route(0.05, True, True, tau_p4b)

            if key in MALFORMED_KEYS:
                malformed_audit.append({
                    "speaker_id": test_spk, "l1": l1, "sample_id": key[1], "index": int(key[2]),
                    "exp_norm": exp_ph, "human_op": human_op, "s1_score": round(s1, 4), "fold_tf": tf,
                    "s1_flagged": int(s1 >= tf), "s2_lr_unw_label": s2_lbl, "s2_lr_unw_conf": round(s2_cf, 4),
                    "p4b_tau": tau_p4b, "route_p0": r_p0, "route_p3": r_p3, "route_p4a": r_p4a, "route_p4b": r_p4b,
                })

            if test_spk in LOCAL_7_SPEAKERS and key not in MALFORMED_KEYS:
                st_f = float(rd.get("start", 0.0))
                en_f = float(rd.get("end", 0.0))
                word = find_word_for_span(word_tiers.get((test_spk, key[1]), []), st_f, en_f)
                tr_txt = transcripts.get((test_spk, key[1]), "")
                if not word or not tr_txt:
                    continue
                crec = cache_by_key.get(key, {})
                sa_map = crec.get("sa_positive_probs") or {}
                top_sa = sorted(sa_map.items(), key=lambda kv: -float(kv[1]))[:5] if isinstance(sa_map, dict) else []
                top_sa_str = "; ".join(f"{k}={float(v):.2f}" for k, v in top_sa)
                post_map = crec.get("posterior") or {}
                top_ctc_pairs = sorted(post_map.items(), key=lambda kv: -float(kv[1]))[:3] if isinstance(post_map, dict) else []
                top_ctc_str = "; ".join(f"{k}:{float(v):.2f}" for k, v in top_ctc_pairs)
                pi_target = float(post_map.get(exp_ph, 0.0)) if isinstance(post_map, dict) else 0.0
                dur_ms = round((en_f - st_f) * 1000.0, 1)
                local_records.append({
                    "speaker_id": test_spk, "l1": l1, "sample_id": key[1], "index": int(key[2]),
                    "prompt_text": tr_txt,
                    "word": word,
                    "start_s": round(st_f, 3), "end_s": round(en_f, 3), "duration_ms": dur_ms,
                    "duration_utt_ratio": round(float(crec.get("duration_utterance_ratio", 0.0)), 4) if crec else 0.0,
                    "energy_ratio": round(float(crec.get("energy_ratio", 0.0)), 3) if crec else 0.0,
                    "wavlm_norm_ratio": round(float(crec.get("wavlm_presence_score", 0.0)), 3) if crec else 0.0,
                    "ctc_target_prob": round(pi_target, 4),
                    "ctc_top3_posteriors": top_ctc_str,
                    "ctc_margin": round(float(crec.get("margin", 0.0)), 4) if crec else 0.0,
                    "ctc_entropy": round(float(crec.get("entropy", 0.0)), 4) if crec else 0.0,
                    "sa_expected_match": round(float(crec.get("sa_expected_match_score", 0.5)), 3) if crec else 0.5,
                    "top_sa_attributes": top_sa_str,
                    "canonical_target": exp_ph,
                    "raw_textgrid_label": rd.get("raw_text", ""),
                    "human_op": human_op,
                    "human_ref_label": obs_true,
                    "y_error": y_true,
                    "raw_ctc_label": raw_ctc,
                    "raw_ctc_flagged": int(te_raw_err[idx]),
                    "s1_score": round(s1, 4),
                    "fold_tf": tf,
                    "s1_flagged": int(s1 >= tf),
                    "s2_pred_label": s2_lbl if s1 >= tf else "",
                    "s2_max_score": round(s2_cf, 4) if s1 >= tf else "",
                    "p4b_tau": tau_p4b,
                    "route_p0": r_p0,
                    "route_p4b": r_p4b,
                })

    print(f"Verified G_LOLO_primary: flags={total_flags} (26283), TP={total_tp} (11189)")
    assert total_flags == 26283 and total_tp == 11189
    print(f"Eligible local 7-speaker records with real transcripts & word spans: {len(local_records)}")

    with (ROOT / "supplementary" / "malformed_labels_routing_audit.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(malformed_audit[0].keys()))
        w.writeheader()
        w.writerows(malformed_audit)

    # 5 clinically critical strata x 20 records = 100 real held-out records (distinct utterances, balanced across L1s/speakers)
    strata_pools = {
        "S1_correct_substitution": [
            r for r in local_records
            if r["y_error"] == 1 and r["human_op"] == "substitute"
            and r["route_p4b"] == "articulatory" and r["s2_pred_label"] == r["human_ref_label"]
            and r["s2_pred_label"] not in (r["canonical_target"], GENERIC_ERR, DELETE_LABEL)
        ],
        "S2_correct_deletion": [
            r for r in local_records
            if r["y_error"] == 1 and r["human_op"] == "delete"
            and r["route_p4b"] == "basic_deletion" and r["s2_pred_label"] == DELETE_LABEL
        ],
        "S3_wrong_or_guarded_error": [
            r for r in local_records
            if r["y_error"] == 1 and r["s1_flagged"] == 1
            and (r["route_p4b"] == "cautious_hint" or (r["route_p4b"] in ("articulatory", "basic_deletion") and r["s2_pred_label"] != r["human_ref_label"]))
        ],
        "S4_stage1_fp_on_match": [
            r for r in local_records
            if r["y_error"] == 0 and r["s1_flagged"] == 1
        ],
        "S5_missed_or_borderline_error": [
            r for r in local_records
            if r["y_error"] == 1 and r["s1_flagged"] == 0
        ],
        "S6_true_negative_match": [
            r for r in local_records
            if r["y_error"] == 0 and r["s1_flagged"] == 0
        ],
    }

    rng = np.random.default_rng(2026)
    used_utts = set()
    sampled = []

    def pick_balanced(pool: list[dict], target_n: int) -> list[dict]:
        by_spk = defaultdict(list)
        for r in pool:
            by_spk[r["speaker_id"]].append(r)
        spks = sorted(by_spk.keys())
        for s in spks:
            perm = rng.permutation(len(by_spk[s]))
            by_spk[s] = [by_spk[s][int(i)] for i in perm]
        ptr = {s: 0 for s in spks}
        out = []
        while len(out) < target_n:
            progressed = False
            for s in spks:
                if len(out) >= target_n:
                    break
                while ptr[s] < len(by_spk[s]):
                    cand = by_spk[s][ptr[s]]
                    ptr[s] += 1
                    uk = (cand["speaker_id"], cand["sample_id"])
                    if uk not in used_utts:
                        used_utts.add(uk)
                        out.append(cand)
                        progressed = True
                        break
            if not progressed:
                break
        return out

    print("\n=== OPTION B: 120-RECORD STRATIFIED MANIFEST (6 STRATA x 20, SEED=2026, 7 SPEAKERS / 3 L1s) ===")
    for sname, pool in strata_pools.items():
        if sname == "S3_wrong_or_guarded_error":
            c_sub = pick_balanced([r for r in pool if r["route_p4b"] == "cautious_hint"], 10)
            w_sub = pick_balanced([r for r in pool if r["route_p4b"] in ("articulatory", "basic_deletion") and r["s2_pred_label"] != r["human_ref_label"]], 10)
            chosen = c_sub + w_sub
        elif sname == "S4_stage1_fp_on_match":
            c_sub = pick_balanced([r for r in pool if r["route_p4b"] == "cautious_hint"], 10)
            s_sub = pick_balanced([r for r in pool if r["route_p4b"] in ("articulatory", "basic_deletion")], 10)
            chosen = c_sub + s_sub
        elif sname in ("S5_missed_or_borderline_error", "S6_true_negative_match"):
            b_sub = pick_balanced([r for r in pool if r["route_p4b"] == "cautious_hint"], 10)
            n_sub = pick_balanced([r for r in pool if r["route_p4b"] == "none"], 10)
            chosen = b_sub + n_sub
        else:
            chosen = pick_balanced(pool, 20)

        for r in chosen:
            rec = dict(r)
            rec["stratum"] = sname
            sampled.append(rec)
        print(f"  {sname:32s}: pool={len(pool):5d} | n={len(chosen):2d} | L1s={dict(Counter(r['l1'] for r in chosen))} | P4b={dict(Counter(r['route_p4b'] for r in chosen))}")

    assert len(sampled) == 120, f"Expected 120 items, got {len(sampled)}"
    for idx, rec in enumerate(sampled, 1):
        rec["item_id"] = f"AUDIT_{idx:03d}"

    out_csv = OUT_DIR / "audit_120_records_manifest.csv"
    fieldnames = ["item_id", "stratum"] + [k for k in sampled[0].keys() if k not in ("item_id", "stratum")]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sampled)
    print(f"\nSUCCESS: Wrote {len(sampled)} real held-out stratified records to {out_csv}")


if __name__ == "__main__":
    main()
