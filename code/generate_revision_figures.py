"""Generate all unified, Q1-journal-grade figures synchronized in Times New Roman.

Typography & geometry are tuned specifically for Springer Nature's single-column width
(~11.8 cm / 4.65 in) so every figure renders at a harmonious 8--9 pt Times New Roman
matching the manuscript body, tables, and captions seamlessly.

Main manuscript figures (7 files written to paper/):
  Fig. 1: paper/zfig_method_overview.jpg
  Fig. 2: paper/zfig_mfa_alignment.JPG
  Fig. 3: paper/zfig_lolo24_cross_l1.png
  Fig. 4: paper/zfig_baselines_and_cascade.png
  Fig. 5: paper/zfig_shahin_style_substitution_far_bars.png
  Fig. 6: paper/zfig_calibration_and_boundary.png
  Fig. 7: paper/zfig_linguistic_and_routing.png

Supplementary figures (3 files written to supplementary/supplementary_figures/):
  Fig. S1: supplementary/supplementary_figures/SFig1_input_preprocessing.jpg
  Fig. S2: supplementary/supplementary_figures/SFig2_feature_dimensions.png
  Fig. S3: supplementary/supplementary_figures/SFig3_viet_fold_boxplots.png
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.transforms import offset_copy
import numpy as np

from draw_method_figure import save_method_figure
from textgrid_intervals import parse_textgrid_intervals

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SUPP_FIGS = ROOT / "supplementary" / "supplementary_figures"
EVID = ROOT / "evidence"
REV = EVID / "revision_experiments"
_l2_root = os.environ.get("L2ARCTIC_ROOT", ROOT / "data/external/l2arctic")
REAL_WAV = Path(_l2_root) / "TLV" / "wav" / "arctic_a0108.wav"

# Refined Q1 Academic Palette (IEEE TASLP / Speech Communication / Springer MTAP style)
C_NAVY = "#1D3557"
C_STEEL = "#457B9D"
C_ICE = "#9BBAD1"
C_TEAL = "#266B5E"
C_OCHRE = "#C6862B"
C_BRICK = "#A63429"
C_PLUM = "#5E4F87"
C_GRAY = "#7D8792"
C_INK = "#111827"
C_MUTED = "#374151"
C_GRID = "#D4DBE3"
C_AXIS = "#334155"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.0,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.labelcolor": C_INK,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "legend.fontsize": 8.6,
    "axes.edgecolor": C_AXIS,
    "axes.linewidth": 0.85,
    "savefig.facecolor": "white",
})


def fmt1(val: float) -> str:
    """Consistent round-half-up to 1 decimal place (avoids 50.05 -> 50.0 banker's rounding)."""
    return f"{math.floor(val * 10.0 + 0.500001) / 10.0:.1f}"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def style_axes(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_AXIS)
    ax.spines["bottom"].set_color(C_AXIS)
    ax.tick_params(direction="out", length=3.5, width=0.8)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.65, color=C_GRID, alpha=0.85)
    ax.set_axisbelow(True)


def legend_below(ax, **kwargs):
    """Place the legend below tick labels and the x-axis title with a point gap."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    labels = ax.xaxis.get_tightbbox(renderer)
    offset = (labels.y0 - ax.bbox.y0) * 72 / fig.dpi
    anchor = offset_copy(ax.transAxes, fig=fig, y=offset - 5, units="points")
    return ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), bbox_transform=anchor,
                     borderaxespad=0, frameon=True, facecolor="white", edgecolor="#CBD5E1", **kwargs)


def save_fig(fig, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    is_jpg = out_path.suffix.lower() in (".jpg", ".jpeg")
    kwargs = {"dpi": 720 if is_jpg else 400, "bbox_inches": "tight", "facecolor": "white", "pad_inches": 0.06}
    if is_jpg:
        kwargs["pil_kwargs"] = {"quality": 96, "subsampling": 0}
    fig.savefig(out_path, **kwargs)
    plt.close(fig)
    print("Wrote:", out_path)


def load_real_audio_segment(t0: float, t1: float) -> tuple[np.ndarray, np.ndarray] | None:
    if REAL_WAV.exists():
        import soundfile as sf
        audio, sr = sf.read(str(REAL_WAV), always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        s = max(0, int(round(t0 * sr)))
        e = min(len(audio), int(round(t1 * sr)))
        seg = audio[s:e].astype(np.float32)
        seg = seg / (np.max(np.abs(seg)) + 1e-8)
        t = np.linspace(t0, t0 + len(seg) / float(sr), len(seg), endpoint=False)
        return t, seg
    return None


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec=C_NAVY,
             lw=1.1, ls="-", title_size=9.8, sub_size=8.5, title_color=C_INK, title_y=0.72, sub_y=0.30):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.09",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(rect)
    if subtitle:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, linespacing=1.12, zorder=4)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center",
                fontsize=sub_size, color=C_MUTED, linespacing=1.18, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, linespacing=1.15, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=C_INK, ls="-", lw=1.25,
               start_gap=2.4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.19,head_length=0.26",
                        color=color, lw=lw, linestyle=ls, shrinkA=start_gap, shrinkB=3.8),
        zorder=5,
    )


def make_method_overview() -> None:
    """Regenerate the cached JPEG from the same source as the vector figure."""
    save_method_figure(PAPER / "zfig_method_overview.jpg")


def make_input_preprocessing() -> None:
    """Supplementary Figure S1: Input preprocessing pipeline."""
    fig, ax = plt.subplots(figsize=(8.0, 3.55), dpi=350)
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    draw_box(ax, 0.14, 2.94, 2.00, 1.46, "Learner Audio",
             "Raw recording\n(WAV / mono-mix)",
             fc="#FBF4E4", ec=C_OCHRE, title_size=9.3, sub_size=8.2)
    draw_arrow(ax, 2.14, 3.67, 2.54, 3.67, color=C_NAVY)

    draw_box(ax, 2.54, 2.82, 3.32, 1.70, "Audio Preprocessing",
             "Mix channels to mono\nResample to 16 kHz",
             fc="#EEF6F4", ec=C_TEAL, title_size=9.3, sub_size=8.2)

    draw_arrow(ax, 5.86, 3.67, 6.26, 3.67, color=C_NAVY)

    draw_box(ax, 6.26, 2.94, 2.38, 1.46, "Prepared Waveform",
             "$A = (a_1, a_2, \\ldots, a_L)$\n($f_s = 16$ kHz, float32)",
             fc="#FFFFFF", ec=C_NAVY, title_size=9.0, sub_size=8.1)

    draw_box(ax, 0.14, 0.34, 2.00, 1.46, "Prompt Text $T$",
             "Known read-aloud\nsentence prompt",
             fc="#FBF4E4", ec=C_OCHRE, title_size=9.3, sub_size=8.2)
    draw_arrow(ax, 2.14, 1.07, 2.54, 1.07, color=C_NAVY)

    draw_box(ax, 2.54, 0.34, 3.32, 1.46, "Tokenization & Lexicon",
             "$T = (w_1, \\ldots, w_M) \\rightarrow$ CMUdict / G2P\n42-phone inventory + ER split",
             fc="#EEF6F4", ec=C_TEAL, title_size=9.2, sub_size=8.1)
    draw_arrow(ax, 5.86, 1.07, 6.26, 1.07, color=C_NAVY)

    draw_box(ax, 6.26, 0.34, 2.38, 1.46, "Canonical Phones",
             "$\\mathbf{p} = (p_1, p_2, \\ldots, p_N)$\n(stress & '*' stripped)",
             fc="#FFFFFF", ec=C_NAVY, title_size=9.2, sub_size=8.1)

    draw_box(ax, 9.13, 0.88, 1.59, 2.96, "Downstream\nModules",
             "MFA\nwav2vec 2.0\nWavLM\nSA Model",
             fc="#EDF3F8", ec=C_STEEL, lw=1.15, title_size=9.1, sub_size=8.3)

    ax.plot([8.64, 8.78], [3.67, 3.67], color=C_NAVY, lw=1.2, zorder=4)
    ax.plot([8.64, 8.78], [1.07, 1.07], color=C_NAVY, lw=1.2, zorder=4)
    ax.plot([8.78, 8.78], [1.07, 3.67], color=C_NAVY, lw=1.2, zorder=4)
    draw_arrow(ax, 8.78, 2.36, 9.13, 2.36, color=C_NAVY, start_gap=0)

    ax.text(4.20, 2.44, "Acoustic preprocessing stream", ha="center", va="center",
            fontsize=8.3, style="italic", color=C_MUTED)
    ax.text(4.20, 2.08, "Canonical phonetic preprocessing stream", ha="center", va="center",
            fontsize=8.3, style="italic", color=C_MUTED)

    save_fig(fig, SUPP_FIGS / "SFig1_input_preprocessing.jpg")


def make_mfa_alignment() -> None:
    """Figure 2: Real L2-ARCTIC Vietnamese utterance (TLV arctic_a0108) with generous ARPAbet cell padding."""
    t0, t1 = 2.22, 3.07
    loaded = load_real_audio_segment(t0, t1)
    if loaded is None:
        print("Skipping Fig. 2 (real L2-ARCTIC WAV not found; set L2ARCTIC_ROOT to regenerate):", REAL_WAV)
        return
    t, sig = loaded

    annotation = REAL_WAV.parent.parent / "annotation" / REAL_WAV.with_suffix(".TextGrid").name
    tiers = parse_textgrid_intervals(annotation)
    words = [(start, end, label) for start, end, label in tiers["words"]
             if t0 <= start < end <= t1 and label]
    phones = []
    for start, end, label in tiers["phones"]:
        if not (t0 <= start < end <= t1 and label):
            continue
        tokens = label.split(",")
        anchor = tokens[0].rstrip("012")
        if len(tokens) == 1:
            phones.append((start, end, anchor, anchor, "match"))
        elif len(tokens) == 3 and tokens[2] == "s":
            phones.append((start, end, anchor, tokens[1].rstrip("012"), "substitute"))
        elif len(tokens) == 3 and tokens[2] == "d":
            phones.append((start, end, anchor, "del", "delete"))
        else:
            raise ValueError(f"Unexpected annotation in Figure 2 clip: {label}")
    if not words or not phones:
        raise ValueError(f"No complete word/phone intervals in Figure 2 clip: {annotation}")

    fig = plt.figure(figsize=(6.7, 3.95), dpi=350)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.55, 0.62, 0.74, 0.76], hspace=0.16)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]

    ax0 = axes[0]
    step = max(1, len(sig) // 1600)
    ax0.plot(t[::step], sig[::step], color=C_NAVY, lw=0.72)
    ax0.fill_between(t[::step], sig[::step], 0, color=C_ICE, alpha=0.35)
    ax0.set_xlim(t0, t1)
    ax0.set_ylim(-1.12, 1.12)
    ax0.set_yticks([])
    ax0.set_ylabel("Normalized\namplitude", rotation=0, ha="right", va="center", labelpad=8, fontsize=9.1, fontweight="bold")
    ax0.set_title("Real L2-ARCTIC Utterance Excerpt (Speaker TLV, arctic_a0108: \"...of the water...\")",
                  fontsize=10.1, fontweight="bold", color=C_INK, pad=6)
    for sp in ["top", "right", "left"]:
        ax0.spines[sp].set_visible(False)
    ax0.spines["bottom"].set_color(C_AXIS)
    ax0.tick_params(axis="x", labelbottom=False, length=0)

    boundaries = sorted(set([p[0] for p in phones] + [p[1] for p in phones]))
    for ax in axes:
        ax.set_xlim(t0, t1)
        for b in boundaries:
            ax.axvline(b, color="#CBD5E1", lw=0.65, ls="--", zorder=1)

    ax1 = axes[1]
    ax1.set_ylim(0, 1); ax1.set_yticks([])
    ax1.set_ylabel("Prompt\nwords $T$", rotation=0, ha="right", va="center", labelpad=8, fontsize=9.3, fontweight="bold")
    for s, e, wtxt in words:
        ax1.add_patch(patches.Rectangle((s, 0.08), e - s, 0.84, facecolor="#F5F7FA", edgecolor=C_NAVY, lw=0.95, zorder=2))
        ax1.text(0.5 * (s + e), 0.5, f"\"{wtxt}\"", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_INK, zorder=3)
    for sp in ["top", "right", "left", "bottom"]:
        ax1.spines[sp].set_visible(False)
    ax1.tick_params(axis="x", labelbottom=False, length=0)

    ax2 = axes[2]
    ax2.set_ylim(0, 1); ax2.set_yticks([])
    ax2.set_ylabel("Canonical\nspans $S$", rotation=0, ha="right", va="center", labelpad=8, fontsize=9.3, fontweight="bold")
    for s, e, canon, obs, op in phones:
        fc = "#EDF3F8" if canon != "ER" else "#F2EEF8"
        ec = C_STEEL if canon != "ER" else C_PLUM
        ax2.add_patch(patches.Rectangle((s, 0.08), e - s, 0.84, facecolor=fc, edgecolor=ec, lw=0.95, zorder=2))
        # Use clean ARPAbet labels without slashes inside narrow boxes so DH (40 ms) and T (50 ms) have generous padding
        lbl = canon if canon != "ER" else "ER → AX+R"
        dur = e - s
        fs = 8.4 if dur < 0.055 else 9.3
        ax2.text(0.5 * (s + e), 0.5, lbl, ha="center", va="center", fontsize=fs, fontweight="bold", color=C_INK, zorder=3)
    for sp in ["top", "right", "left", "bottom"]:
        ax2.spines[sp].set_visible(False)
    ax2.tick_params(axis="x", labelbottom=False, length=0)

    ax3 = axes[3]
    ax3.set_ylim(0, 1); ax3.set_yticks([])
    ax3.set_ylabel("Reference\nlabel", rotation=0, ha="right", va="center", labelpad=8, fontsize=9.3, fontweight="bold")
    ax3.set_xlabel("Utterance Time (s)  [ARPAbet-style symbols; interval boundaries from reference TextGrid]", fontsize=8.9)
    op_colors = {"match": ("#EEF6F4", C_TEAL), "substitute": ("#FAECE9", C_BRICK), "delete": ("#FBF4E4", C_OCHRE)}
    for s, e, canon, obs, op in phones:
        fc, ec = op_colors[op]
        ax3.add_patch(patches.Rectangle((s, 0.08), e - s, 0.84, facecolor=fc, edgecolor=ec, lw=0.95, zorder=2))
        dur = e - s
        if op == "match":
            lbl = "match" if dur >= 0.085 else "="
        elif op == "substitute":
            lbl = obs if dur < 0.055 else f"{canon}→{obs}"
        else:
            lbl = "del"
        fs = 8.4 if dur < 0.055 else 8.8
        ax3.text(0.5 * (s + e), 0.5, lbl, ha="center", va="center", fontsize=fs, fontweight="bold", color=ec, zorder=3)
    for sp in ["top", "right", "left"]:
        ax3.spines[sp].set_visible(False)
    ax3.spines["bottom"].set_color(C_AXIS)

    substitutions = "; ".join(
        f"{target}→{observed}, {1000 * (end - start):.0f} ms"
        for start, end, target, observed, op in phones if op == "substitute"
    )
    deletions = "; ".join(
        f"{target}, {1000 * (end - start):.0f} ms"
        for start, end, target, _, op in phones if op == "delete"
    )
    handles = [
        patches.Patch(facecolor="#EEF6F4", edgecolor=C_TEAL, lw=0.9, label="Match (=)"),
        patches.Patch(facecolor="#FAECE9", edgecolor=C_BRICK, lw=0.9, label=f"Substitution ({substitutions})"),
        patches.Patch(facecolor="#FBF4E4", edgecolor=C_OCHRE, lw=0.9, label=f"Deletion ({deletions})"),
        patches.Patch(facecolor="#F2EEF8", edgecolor=C_PLUM, lw=0.9, label="Shared-anchor ER split (AX+R)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, -0.17),
               ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1)

    save_fig(fig, PAPER / "zfig_mfa_alignment.JPG")


def make_feature_dimensions_chart() -> None:
    """Supplementary Figure S2: Stacked feature dimensionality."""
    configs = ["C0\n(CTC+Canon)", "C1\n(+Dur/Eng)", "C2\n(+WavLM)", "C1+SA\n(+SA only)", "C3\n(+WavLM+SA)"]
    base = np.array([90, 90, 90, 90, 90])
    dur_eng = np.array([0, 8, 8, 8, 8])
    wavlm = np.array([0, 0, 1, 0, 1])
    sa = np.array([0, 0, 0, 31, 31])
    totals = base + dur_eng + wavlm + sa

    x = np.arange(len(configs))
    w = 0.52
    fig, ax = plt.subplots(figsize=(6.0, 3.25), dpi=400)
    ax.bar(x, base, width=w, color=C_NAVY, edgecolor="white", lw=0.5, label="CTC posteriors + canonical one-hot + stats (90)")
    ax.bar(x, dur_eng, width=w, bottom=base, color=C_TEAL, edgecolor="white", lw=0.5, label="Duration & energy normalization (+8)")
    ax.bar(x, wavlm, width=w, bottom=base + dur_eng, color=C_BRICK, edgecolor="white", lw=0.5, label="WavLM interval norm ratio (+1)")
    ax.bar(x, sa, width=w, bottom=base + dur_eng + wavlm, color=C_PLUM, edgecolor="white", lw=0.5, label="Speech-attribute ratios & match score (+31)")

    for xi, tot in zip(x, totals):
        ax.text(xi, tot + 2.8, f"{tot} dims", ha="center", va="bottom",
                fontsize=9.4, fontweight="bold", color=C_INK)

    ax.set_ylabel("Input Feature Dimensionality")
    ax.set_ylim(0, 154)
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=9.1)
    style_axes(ax, "y")
    legend_below(ax, ncol=2, fontsize=8.3)
    fig.tight_layout()
    save_fig(fig, SUPP_FIGS / "SFig2_feature_dimensions.png")


def make_fold_boxplots() -> None:
    """Supplementary Figure S3: Vietnamese 4-fold Precision/Recall/F1 boxplots."""
    rows = read_csv(EVID / "stage1" / "fold_metrics.csv")
    data = defaultdict(list)
    raw_means = defaultdict(list)
    for r in rows:
        sc, cfg, spk = r["scope"], r["configuration"], r["test_speaker"]
        for mkey, col in [("Precision", "error_precision"), ("Recall", "error_recall"), ("F1", "error_f1")]:
            val = float(r[col]) * 100.0
            if cfg == "Raw CTC":
                raw_means[(mkey, sc)].append(val)
            else:
                data[(mkey, sc, cfg)].append((spk, val))

    cfgs = ["C0", "C1", "C2", "C3"]
    scopes = [("all_target_phones", "All target", C_NAVY, "#DCE7F0"), ("consonants", "Consonants", C_TEAL, "#DAEBE7")]
    spk_markers = {"TLV": ("o", C_NAVY), "HQTV": ("s", C_BRICK), "THV": ("^", C_TEAL), "PNV": ("D", C_OCHRE)}

    fig, axes = plt.subplots(1, 3, figsize=(6.4, 3.35), dpi=400, sharey=True)
    positions = [0, 1, 2, 3, 4.4, 5.4, 6.4, 7.4]
    xlabels = ["C0", "C1", "C2", "C3", "C0", "C1", "C2", "C3"]

    for ax, metric in zip(axes, ["Precision", "Recall", "F1"]):
        ax.axvspan(3.7, 8.0, color="#F6FAF9", alpha=0.9, zorder=0)
        ax.axvline(3.7, color="#CBD5E1", lw=0.8, ls="--", zorder=1)

        all_vals, colors_edge, colors_fill, spk_series = [], [], [], []
        for sc, _, ec, fc in scopes:
            for c in cfgs:
                pts = data[(metric, sc, c)]
                all_vals.append([v for _, v in pts])
                colors_edge.append(ec)
                colors_fill.append(fc)
                spk_series.append(pts)

        bp = ax.boxplot(
            all_vals, positions=positions, widths=0.58, patch_artist=True, showfliers=False, zorder=2,
            medianprops=dict(color=C_INK, lw=1.3),
            whiskerprops=dict(color=C_AXIS, lw=0.9),
            capprops=dict(color=C_AXIS, lw=0.9),
        )
        for patch, fc, ec in zip(bp["boxes"], colors_fill, colors_edge):
            patch.set_facecolor(fc); patch.set_edgecolor(ec); patch.set_linewidth(1.0)

        jitter = {"TLV": -0.14, "HQTV": -0.05, "THV": 0.05, "PNV": 0.14}
        for pos, pts in zip(positions, spk_series):
            for spk, val in pts:
                mk, col = spk_markers[spk]
                ax.scatter(pos + jitter[spk], val, marker=mk, s=19, color=col,
                           edgecolors="white", linewidths=0.4, zorder=4)

        rm_all = float(np.mean(raw_means[(metric, "all_target_phones")]))
        rm_cons = float(np.mean(raw_means[(metric, "consonants")]))
        ax.plot([-0.45, 3.45], [rm_all, rm_all], color=C_GRAY, lw=1.2, ls=":", zorder=3)
        ax.plot([3.95, 7.85], [rm_cons, rm_cons], color=C_GRAY, lw=1.2, ls=":", zorder=3)

        ax.set_title(metric, fontsize=10.5, fontweight="bold", color=C_INK, pad=5)
        ax.set_xticks(positions)
        ax.set_xticklabels(xlabels, fontsize=8.4, rotation=45, ha="right")
        ax.set_xlim(-0.6, 8.0)
        ax.set_ylim(38, 96)
        style_axes(ax, "y")

        ax.text(1.5, 93.0, "All target", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_NAVY)
        ax.text(5.9, 93.0, "Consonants", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_TEAL)

    axes[0].set_ylabel("Error-Class Metric (%)")

    handles = [
        plt.Line2D([0], [0], marker=mk, color="w", markerfacecolor=col, markeredgecolor="white",
                   markersize=6.0, label=spk)
        for spk, (mk, col) in spk_markers.items()
    ] + [plt.Line2D([0], [0], color=C_GRAY, lw=1.35, ls=":", label="Raw CTC mean")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.01),
               ncol=5, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.55)
    save_fig(fig, SUPP_FIGS / "SFig3_viet_fold_boxplots.png")


def make_lolo24_figure() -> None:
    """Figure 3: Vertical 2x1 LOLO-24 Stage 1 & Balanced Stage 2 Normalized Diagnostic-Label Accuracy."""
    s1_l1 = read_csv(REV / "lolo24_stage1_by_l1.csv")
    s1_all = read_csv(REV / "lolo24_stage1_overall.csv")
    s2_l1 = read_csv(REV / "lolo24_stage2_by_l1.csv")
    s2_all = read_csv(REV / "lolo24_stage2_overall.csv")
    lr_l1 = read_csv(REV / "lolo24_stage2_logreg_by_l1.csv")
    lr_all = read_csv(REV / "lolo24_stage2_logreg_overall.csv")

    groups = ["Arabic", "Chinese", "Hindi", "Korean", "Spanish", "Vietnamese", "All 24"]
    s1_models = [("Raw CTC", C_GRAY), ("C0", C_ICE), ("C1+SA", C_STEEL), ("C3", C_NAVY)]
    s2_models = [
        ("Raw CTC", C_GRAY, "Raw CTC"),
        ("Target-Prior", C_OCHRE, "Target-Prior"),
        ("C1", C_ICE, "C1 MLP (bal.)"),
        ("C3", C_NAVY, "C3 MLP (bal.)"),
        ("LogReg-C3", C_TEAL, "LR-C3 (bal.)"),
    ]

    s1_map = {(r["l1"], r["model"]): float(r["micro_f1"]) * 100.0 for r in s1_l1 if r["scope"] == "all_target_phones"}
    for r in s1_all:
        if r["scope"] == "all_target_phones":
            s1_map[("All 24", r["model"])] = float(r["micro_f1"]) * 100.0

    s2_map = {(r["l1"], r["model"]): float(r["c3_gate_accuracy"]) * 100.0 for r in s2_l1 if r["scope"] == "all_target_phones"}
    for r in s2_all:
        if r["scope"] == "all_target_phones":
            s2_map[("All 24", r["model"])] = float(r["c3_gate_accuracy"]) * 100.0
    for r in lr_l1:
        if r["scope"] == "all_target_phones":
            s2_map[(r["l1"], "LogReg-C3")] = float(r["c3_gate_accuracy"]) * 100.0
    for r in lr_all:
        if r["scope"] == "all_target_phones":
            s2_map[("All 24", "LogReg-C3")] = float(r["c3_gate_accuracy"]) * 100.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 5.65), dpi=400)
    x = np.arange(len(groups))

    w1 = 0.19
    ax1.axvspan(5.52, 6.55, color="#F3F5F8", alpha=0.9, zorder=0)
    for idx, (m, col) in enumerate(s1_models):
        vals = [s1_map[(g, m)] for g in groups]
        bars = ax1.bar(x + (idx - 1.5) * w1, vals, width=w1, color=col, edgecolor="white", lw=0.45, label=m)
        if m == "C3":
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.3, fmt1(v),
                         ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_NAVY)
    ax1.axvline(5.52, color=C_AXIS, linestyle=":", lw=0.9)
    ax1.set_title("(a) Stage 1 Error Detection Pooled F1 Across Six L1 Groups (Protocol A)", fontsize=10.3)
    ax1.set_ylabel("Pooled F1 (%)")
    ax1.set_ylim(0, 78)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.3)
    style_axes(ax1, "y")
    legend_below(ax1, ncol=4, fontsize=8.4)

    w2 = 0.155
    ax2.axvspan(5.52, 6.55, color="#F3F5F8", alpha=0.9, zorder=0)
    for idx, (m, col, lbl) in enumerate(s2_models):
        vals = [s2_map[(g, m)] for g in groups]
        bars = ax2.bar(x + (idx - 2.0) * w2, vals, width=w2, color=col, edgecolor="white", lw=0.45, label=lbl)
        if m == "LogReg-C3":
            for g, b, v in zip(groups, bars, vals):
                # Ensure label sits cleanly above both C3 MLP and LR-C3 without colliding with adjacent bar
                y_top = max(v, s2_map[(g, "C3")]) + 1.6
                dx = 0.04 if s2_map[(g, "C3")] > v else 0.0
                ax2.text(b.get_x() + b.get_width() / 2 + dx, y_top, fmt1(v),
                         ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_TEAL)
    ax2.axvline(5.52, color=C_AXIS, linestyle=":", lw=0.9)
    ax2.set_title("(b) Stage 2 Normalized Diagnostic-Label Accuracy on Fixed C3 Gate (Balanced)", fontsize=10.0)
    ax2.set_ylabel("Fixed-Gate Acc. (%)")
    ax2.set_ylim(0, 100)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=9.3)
    style_axes(ax2, "y")
    legend_below(ax2, ncol=5, fontsize=7.3, columnspacing=0.65, handlelength=1.15)

    fig.tight_layout(h_pad=1.30)
    save_fig(fig, PAPER / "zfig_lolo24_cross_l1.png")


def make_substitution_miss_rate_bars() -> None:
    """Figure 5: Top-14 substitution miss rates with corrected Fig. 6a cross-reference."""
    rows = read_csv(EVID / "stage1" / "reference_error_pairs.csv")
    by_pair = defaultdict(dict)
    for r in rows:
        if r["reference_operation"] == "substitute" and r["configuration"] in ("Raw CTC", "C3"):
            if r["target"] == r["reference_observed"]:
                continue
            by_pair[(r["target"], r["reference_observed"], int(r["n_errors"]))][r["configuration"]] = r

    arpa = {
        "ð": "DH", "d": "D", "r": "R", "ə": "AX", "ɪ": "IH", "i": "IY",
        "z": "Z", "s": "S", "l": "L", "w": "W", "t": "T", "æ": "AE",
        "ɛ": "EH", "ɔ": "AO", "p": "P", "b": "B", "ʊ": "UH", "ɑ": "AA",
        "ʃ": "SH", "v": "V", "θ": "TH",
    }
    degenerate_targets = {"ð", "z"}

    top14 = sorted(by_pair.items(), key=lambda x: -x[0][2])[:14]
    labels, counts, raw_miss, c3_miss = [], [], [], []
    for (t, o, n), d in top14:
        star = "*" if t in degenerate_targets else ""
        labels.append(f"{arpa.get(t, t)}→{arpa.get(o, o)}{star}")
        counts.append(n)
        raw_miss.append(100.0 * int(d["Raw CTC"]["missed"]) / n)
        c3_miss.append(100.0 * int(d["C3"]["missed"]) / n)

    x = np.arange(len(labels))
    w = 0.39
    fig, ax = plt.subplots(figsize=(6.5, 3.95), dpi=400)

    for xi, (t, _, _) in enumerate([k for k, _ in top14]):
        if t in degenerate_targets:
            ax.axvspan(xi - 0.48, xi + 0.48, color="#F9ECE9", alpha=0.78, zorder=0)

    b1 = ax.bar(x - w / 2, raw_miss, width=w, color=C_NAVY, edgecolor="white", lw=0.4, label="Raw CTC baseline")
    b2 = ax.bar(x + w / 2, c3_miss, width=w, color=C_OCHRE, edgecolor="white", lw=0.4, label="C3 Stage 1 detector")

    for idx, (r1, r2, v1, v2) in enumerate(zip(b1, b2, raw_miss, c3_miss)):
        # Subtle outward nudge when both bars have identical heights (e.g., T->S: 13 vs 13)
        nudge = 0.04 if abs(v1 - v2) < 2.0 else 0.0
        ax.text(r1.get_x() + r1.get_width() / 2 - nudge, v1 + 1.6, f"{v1:.0f}",
                ha="center", va="bottom", fontsize=7.9, color=C_NAVY, fontweight="bold")
        ax.text(r2.get_x() + r2.get_width() / 2 + nudge, v2 + 1.6, f"{v2:.0f}",
                ha="center", va="bottom", fontsize=7.9, color="#8A5610", fontweight="bold")

    ax.set_ylabel("Miss Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n(n={n})" for lbl, n in zip(labels, counts)], rotation=38, ha="right", fontsize=8.2)
    style_axes(ax, "y")
    legend_below(ax, ncol=2,
              fontsize=9.0)
    fig.tight_layout()
    save_fig(fig, PAPER / "zfig_shahin_style_substitution_far_bars.png")


def make_calibration_and_boundary_figure() -> None:
    """Figure 6: (a) All 6 low-specificity phones incl. /ZH/; (b) Strictly separated 528-utt matched vs 600-utt sweep."""
    cal_rows = read_csv(REV / "viet_archived_c3_calibration_by_phone.csv")
    bnd_rows = read_csv(REV / "boundary_perturbation_overall.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.35, 6.45), dpi=400)

    # --- Panel (a): All 6 low-specificity phones including /ZH/ ---
    phones_order = [("ð", "/DH/"), ("z", "/Z/"), ("θ", "/TH/"), ("dʒ", "/JH/"), ("ow", "/OW/"), ("ʒ", "/ZH/")]
    cal_map = {(r["calibration"], r["phone"]): r for r in cal_rows}
    x = np.arange(len(phones_order))
    w = 0.30

    spec_before = [float(cal_map[("Global_ValF1_Archived", p)]["specificity"]) * 100.0 for p, _ in phones_order]
    spec_after = [float(cal_map[("PerPhone_ValMCC_All", p)]["specificity"]) * 100.0 for p, _ in phones_order]
    mcc_before = [float(cal_map[("Global_ValF1_Archived", p)]["mcc"]) * 100.0 for p, _ in phones_order]
    mcc_after = [float(cal_map[("PerPhone_ValMCC_All", p)]["mcc"]) * 100.0 for p, _ in phones_order]
    aucs = [float(cal_map[("Global_ValF1_Archived", p)]["auc"]) for p, _ in phones_order]

    ax1.bar(x - 0.55 * w, spec_before, width=w * 0.9, color="#E4B8B2", edgecolor=C_BRICK, lw=0.85,
            label="Specificity: Global Val-F1")
    ax1.bar(x + 0.55 * w, spec_after, width=w * 0.9, color="#8DC4B9", edgecolor=C_TEAL, lw=0.85,
            label="Specificity: Per-Phone Val-MCC")
    ax1.scatter(x - 0.55 * w, mcc_before, marker="o", s=40, color=C_BRICK, edgecolors="white", lw=0.6, zorder=5,
                label="MCC ×100: Global Val-F1")
    ax1.scatter(x + 0.55 * w, mcc_after, marker="D", s=42, color=C_NAVY, edgecolors="white", lw=0.6, zorder=5,
                label="MCC ×100: Per-Phone Val-MCC")
    for xi, mb, ma in zip(x, mcc_before, mcc_after):
        if abs(ma - mb) > 1.0:
            ax1.annotate("", xy=(xi + 0.55 * w, ma), xytext=(xi - 0.55 * w, mb),
                         arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.15, ls="--"), zorder=4)
    for xi, (p, _), sa, auc in zip(x, phones_order, spec_after, aucs):
        y_badge = max(sa + 4.5, 26.5)
        ax1.text(xi, y_badge, f"AUC={auc:.2f}", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color=C_INK,
                 bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))
        if p == "ʒ":
            ax1.text(xi, 7.5, "n=24\n(TN=0)", ha="center", va="bottom",
                     fontsize=7.4, style="italic", color=C_MUTED)

    ax1.set_title("(a) Validation-Only Per-Phone MCC Threshold Optimization (Vietnamese Folds)", fontsize=10.1)
    ax1.set_ylabel("Specificity (%) / MCC × 100")
    ax1.set_ylim(-5, 134)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in phones_order], fontsize=9.4, fontweight="bold")
    style_axes(ax1, "y")
    legend_below(ax1, ncol=2, fontsize=7.9)

    # --- Panel (b): STRICTLY SEPARATED 528-utt Matched Comparison vs 600-utt Jitter Sweep vs Isolated Shift ---
    bnd_map = {r["condition"]: r for r in bnd_rows}
    conds_528 = [
        ("human_annotation_528utts", "Human\n(528 utt.)"),
        ("raw_mfa_textgrid_528utts", "Raw MFA\n(528 utt.)"),
    ]
    conds_jit = [
        ("0ms_annotation_reproduced", "0 ms\n(600 utt.)"),
        ("jitter_pm_10ms", "Jitter\n±10 ms"),
        ("jitter_pm_20ms", "Jitter\n±20 ms"),
        ("jitter_pm_40ms", "Jitter\n±40 ms"),
    ]
    conds_shift = [
        ("shift_pm_20ms", "Shift\n±20 ms"),
    ]
    x528 = np.array([0.0, 1.0])
    xjit = np.array([2.20, 3.20, 4.20, 5.20])
    xsh = np.array([6.35])

    def extract_series(cond_list):
        return (
            [float(bnd_map[c]["s1_f1_pct"]) for c, _ in cond_list],
            [float(bnd_map[c]["sub_s2_gated_pct"]) for c, _ in cond_list],
            [float(bnd_map[c]["del_s2_gated_pct"]) for c, _ in cond_list],
            [float(bnd_map[c]["s1_fpr_pct"]) for c, _ in cond_list],
        )

    s1_5, sub_5, del_5, fpr_5 = extract_series(conds_528)
    s1_j, sub_j, del_j, fpr_j = extract_series(conds_jit)
    s1_s, sub_s, del_s, fpr_s = extract_series(conds_shift)

    # Shaded matched-528 panel + isolated Shift panel (ZERO line crosses either divider!)
    ax2.axvspan(-0.45, 1.60, color="#F3F6FA", alpha=0.95, zorder=0)
    ax2.axvline(1.60, color=C_AXIS, linestyle="--", lw=1.05, zorder=2)
    ax2.axvspan(5.78, 6.82, color="#FBF8F3", alpha=0.95, zorder=0)
    ax2.axvline(5.78, color=C_AXIS, linestyle=":", lw=0.95, zorder=2)

    # Plot 528-utt matched segment (with legend handles)
    ax2.plot(x528, s1_5, "o-", lw=2.0, ms=5.6, color=C_NAVY, label="Stage 1 Pooled F1 (%)")
    ax2.plot(x528, sub_5, "s-", lw=1.9, ms=5.3, color=C_OCHRE, label="Substitution Cond. S2 Acc. (%)")
    ax2.plot(x528, del_5, "^--", lw=1.8, ms=5.6, color=C_TEAL, label="Deletion Cond. S2 Acc. (%)")
    ax2.plot(x528, fpr_5, "D:", lw=1.8, ms=5.3, color=C_BRICK, label="Match False-Positive Rate (%)")

    # Plot 600-utt symmetric jitter dose-response curve independently (0 -> ±10 -> ±20 -> ±40 ms)
    ax2.plot(xjit, s1_j, "o-", lw=2.0, ms=5.6, color=C_NAVY)
    ax2.plot(xjit, sub_j, "s-", lw=1.9, ms=5.3, color=C_OCHRE)
    ax2.plot(xjit, del_j, "^--", lw=1.8, ms=5.6, color=C_TEAL)
    ax2.plot(xjit, fpr_j, "D:", lw=1.8, ms=5.3, color=C_BRICK)

    # Plot uniform shift ±20 ms as standalone markers (NOT connected to the jitter curve!)
    ax2.plot(xsh, s1_s, "o", ms=6.2, color=C_NAVY, markeredgecolor="white", markeredgewidth=0.6, zorder=5)
    ax2.plot(xsh, sub_s, "s", ms=5.9, color=C_OCHRE, markeredgecolor="white", markeredgewidth=0.6, zorder=5)
    ax2.plot(xsh, del_s, "^", ms=6.2, color=C_TEAL, markeredgecolor="white", markeredgewidth=0.6, zorder=5)
    ax2.plot(xsh, fpr_s, "D", ms=5.8, color=C_BRICK, markeredgecolor="white", markeredgewidth=0.6, zorder=5)

    # Clean non-overlapping value labels for ALL three groups
    for xi, v1, v2, v3, v4 in zip(x528, s1_5, sub_5, del_5, fpr_5):
        ax2.annotate(fmt1(v1), (xi, v1), textcoords="offset points", xytext=(0, 7.5), ha="center", fontsize=8.0, fontweight="bold", color=C_NAVY)
        ax2.annotate(fmt1(v2), (xi, v2), textcoords="offset points", xytext=(0, -13.5), ha="center", fontsize=8.0, fontweight="bold", color="#8A5610")
        ax2.annotate(fmt1(v3), (xi, v3), textcoords="offset points", xytext=(0, 7.0), ha="center", fontsize=8.0, color=C_TEAL)
        ax2.annotate(fmt1(v4), (xi, v4), textcoords="offset points", xytext=(0, 7.0), ha="center", fontsize=8.0, fontweight="bold", color=C_BRICK)

    for idx_i, (xi, v1, v2, v3, v4) in enumerate(zip(xjit, s1_j, sub_j, del_j, fpr_j)):
        ax2.annotate(fmt1(v1), (xi, v1), textcoords="offset points", xytext=(0, 7.5), ha="center", fontsize=8.0, fontweight="bold", color=C_NAVY)
        dy_sub = -13.5
        dy_del = 7.0 if idx_i < 3 else -13.5
        dy_fpr = 7.0 if idx_i < 3 else -13.5
        ax2.annotate(fmt1(v2), (xi, v2), textcoords="offset points", xytext=(0, dy_sub), ha="center", fontsize=8.0, fontweight="bold", color="#8A5610")
        ax2.annotate(fmt1(v3), (xi, v3), textcoords="offset points", xytext=(0, dy_del), ha="center", fontsize=8.0, color=C_TEAL)
        ax2.annotate(fmt1(v4), (xi, v4), textcoords="offset points", xytext=(0, dy_fpr), ha="center", fontsize=8.0, fontweight="bold", color=C_BRICK)

    for xi, v1, v2, v3, v4 in zip(xsh, s1_s, sub_s, del_s, fpr_s):
        ax2.annotate(fmt1(v1), (xi, v1), textcoords="offset points", xytext=(0, 7.5), ha="center", fontsize=8.0, fontweight="bold", color=C_NAVY)
        ax2.annotate(fmt1(v2), (xi, v2), textcoords="offset points", xytext=(0, -13.5), ha="center", fontsize=8.0, fontweight="bold", color="#8A5610")
        ax2.annotate(fmt1(v3), (xi, v3), textcoords="offset points", xytext=(0, 7.0), ha="center", fontsize=8.0, color=C_TEAL)
        ax2.annotate(fmt1(v4), (xi, v4), textcoords="offset points", xytext=(0, 7.0), ha="center", fontsize=8.0, fontweight="bold", color=C_BRICK)

    ax2.text(0.50, 74.0, "Matched Subset\n(528 utt.)", ha="center", va="center",
             fontsize=8.1, fontweight="bold", color=C_NAVY)
    ax2.text(3.70, 74.0, "Full Vietnamese-Subset Jitter Sweep\n(600 utt., 5 seeds)", ha="center", va="center",
             fontsize=7.9, fontstyle="italic", color=C_MUTED)
    ax2.text(6.32, 74.0, "Uniform\nShift", ha="center", va="center",
             fontsize=7.9, fontstyle="italic", color="#8A5610")

    ax2.set_title("(b) Matched Automatic-MFA Audit & Interval-Boundary Perturbation Sensitivity", fontsize=10.0)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_xlim(-0.45, 6.82)
    ax2.set_ylim(10, 81)
    ax2.set_yticks([10, 20, 30, 40, 50, 60, 70, 80])
    all_x = np.concatenate([x528, xjit, xsh])
    all_lbl = [lbl for _, lbl in conds_528] + [lbl for _, lbl in conds_jit] + [lbl for _, lbl in conds_shift]
    ax2.set_xticks(all_x)
    ax2.set_xticklabels(all_lbl, fontsize=8.3)
    style_axes(ax2, "both")
    legend_below(ax2, ncol=2,
               fontsize=7.9)

    fig.tight_layout(h_pad=1.65)
    save_fig(fig, PAPER / "zfig_calibration_and_boundary.png")


def make_linguistic_and_routing_figure() -> None:
    """Figure 7: (a) Cross-L1 Error Profile; (b) Score-Band Routing Trade-Off (Y capped at 100%, zero collisions)."""
    ling = read_csv(REV / "l1_linguistic_error_profile.csv")
    rout = read_csv(REV / "uncertainty_routing_tradeoff.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.25, 6.20), dpi=400)

    # --- Panel (a) ---
    l1s = [r["l1"] for r in ling]
    x = np.arange(len(l1s))
    w = 0.25
    b_all = ax1.bar(x - w, [float(r["error_rate_pct"]) for r in ling], width=w, color=C_NAVY, edgecolor="white", lw=0.45, label="Overall error rate")
    b_den = ax1.bar(x, [float(r["dental_error_rate_pct"]) for r in ling], width=w, color=C_BRICK, edgecolor="white", lw=0.45, label="Dental fricative error")
    b_cls = ax1.bar(x + w, [float(r["cluster_del_rate_pct"]) for r in ling], width=w, color=C_TEAL, edgecolor="white", lw=0.45, label="Cluster consonant deletion")

    for bar, col, dx in [(b_all[-1], C_NAVY, -0.10), (b_den[-1], C_BRICK, 0.0), (b_cls[-1], C_TEAL, 0.10)]:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2 + dx, v + 1.8, f"{fmt1(v)}%",
                 ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=col)

    ax1.set_title("(a) Reference Error Profile Across All Six L1 Groups in L2-ARCTIC", fontsize=10.2)
    ax1.set_ylabel("Reference Rate (%)")
    ax1.set_ylim(0, 88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(l1s, fontsize=9.3)
    style_axes(ax1, "y")
    legend_below(ax1, ncol=3, fontsize=8.2)

    # --- Panel (b): Routing trade-off ---
    deltas = [float(r["margin_delta"]) for r in rout]
    reach = [float(r["total_error_reach_pct"]) for r in rout]
    fn_rec = [float(r["fn_recovery_pct"]) for r in rout]
    extra_m = [float(r["extra_cautious_rate_on_matches_pct"]) for r in rout]

    ax2.plot(deltas, reach, marker="o", ms=5.8, lw=2.0, color=C_NAVY,
             label="Total reference-error reach (% of 5,061 errors)")
    ax2.plot(deltas, fn_rec, marker="s", ms=5.5, lw=1.9, ls="--", color=C_TEAL,
             label="Missed errors routed to cautious review (% of 1,488 FN)")
    ax2.plot(deltas, extra_m, marker="^", ms=5.8, lw=1.9, ls=":", color=C_BRICK,
             label="Extra cautious hints on reference matches (% of 15,585 matches)")

    for d, r_v, f_v, m_v in zip(deltas, reach, fn_rec, extra_m):
        ax2.annotate(f"{fmt1(r_v)}%", (d, r_v), textcoords="offset points", xytext=(0, 7.5),
                     ha="center", fontsize=8.1, fontweight="bold", color=C_NAVY)
        if d > 0:
            ax2.annotate(f"{fmt1(f_v)}%", (d, f_v), textcoords="offset points", xytext=(0, 7.0),
                         ha="center", fontsize=7.9, fontweight="bold", color=C_TEAL)
            # Put red match labels ABOVE markers (plenty of room between 4-24% and 18-70%, NEVER touching x-axis!)
            ax2.annotate(f"{fmt1(m_v)}%", (d, m_v), textcoords="offset points", xytext=(0, 7.5),
                         ha="center", fontsize=8.0, fontweight="bold", color=C_BRICK)

    ax2.set_title("(b) Three-Tier Score-Band Routing Trade-Off (Vietnamese Folds)", fontsize=10.2)
    ax2.set_xlabel(r"Score Margin $\delta$ Below Fold Threshold ($t_f - \delta \leq s_i < t_f$)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_xticks(deltas)
    ax2.set_xlim(-0.015, 0.265)
    ax2.set_ylim(-3, 105)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    style_axes(ax2, "both")
    legend_below(ax2, ncol=1, fontsize=8.0)

    fig.tight_layout(h_pad=1.55)
    save_fig(fig, PAPER / "zfig_linguistic_and_routing.png")


def make_baselines_and_cascade_figure() -> None:
    """Figure 4: (a) Target-indexed vs canonical/target-free controls; (b) Uniform 2S vs SS (Detection-F1 points)."""
    base_rows = read_csv(REV / "p0_canonical_ctc_baselines.csv")
    ss_rows = read_csv(REV / "p0_single_stage_vs_cascade.csv")
    ts_rows = read_csv(REV / "p0_two_stage_unweighted_control.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 6.00), dpi=400)

    # Panel (a): Canonical-only & Target-Free Acoustic vs Target-Indexed C0/C3 (LOLO-24)
    bmap = {r["model"]: r for r in base_rows if r["benchmark"] == "LOLO-24" and r["scope"] == "all_target_phones"}
    order_a = [
        ("Raw CTC", "Raw CTC\n(42d)"),
        ("Canonical-only", "Canonical\nOnly (42d)"),
        ("Acoustic-CTC-only", "Target-Free\nCTC (47d)"),
        ("Acoustic-Full-TF", "Target-Free\nFull (82d)"),
        ("C0", "C0\n(90d)"),
        ("C3", "C3 Full\n(130d)"),
    ]
    xa = np.arange(len(order_a))
    w = 0.34
    s1_vals = [float(bmap[k]["s1_f1_pct"]) for k, _ in order_a]
    s2_vals = [float(bmap[k]["s2_c3gate_pct"]) for k, _ in order_a]

    bars1 = ax1.bar(xa - w / 2, s1_vals, width=w, color=C_NAVY, edgecolor="white", lw=0.5, label="Stage 1 Pooled F1 (%)")
    bars2 = ax1.bar(xa + w / 2, s2_vals, width=w, color=C_TEAL, edgecolor="white", lw=0.5, label="Stage 2 Fixed C3-Gate Acc. (%)")
    for b, v in zip(bars1, s1_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, fmt1(v), ha="center", va="bottom",
                 fontsize=8.1, fontweight="bold", color=C_NAVY)
    for b, v in zip(bars2, s2_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, fmt1(v), ha="center", va="bottom",
                 fontsize=8.1, fontweight="bold", color=C_TEAL)

    ax1.plot([3.5, 3.5], [0, 74.5], color=C_AXIS, linestyle=":", lw=0.95)
    ax1.text(1.5, 68.5, "Baseline and Feature-Ablation Controls", ha="center", va="center",
             fontsize=8.1, fontstyle="italic", color=C_MUTED)
    ax1.text(4.5, 72.5, "Target-Indexed", ha="center", va="center",
             fontsize=8.3, fontweight="bold", color=C_NAVY)
    ax1.set_title("(a) Target-Indexed Evidence vs. Canonical-Only & Target-Free Acoustics (LOLO-24)", fontsize=10.0)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 92)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for _, lbl in order_a], fontsize=8.3)
    style_axes(ax1, "y")
    legend_below(ax1, ncol=2, fontsize=8.1)

    # Panel (b): Two-Stage (2S) vs 41-Class Single-Stage (SS) — uniform legend colors + explicit Detection-F1 note!
    ssmap = {r["variant"]: r for r in ss_rows if r["benchmark"] == "LOLO-24" and r["scope"] == "all_target_phones"}
    tsmap = {r["model"]: r for r in ts_rows if r["benchmark"] == "LOLO-24" and r["scope"] == "all_target_phones"}

    models_b = [
        ("SS-MLP\n(Native)", float(ssmap["SS-MLP-Unw_native"]["c3_gate_acc_pct"]), float(ssmap["SS-MLP-Unw_native"]["f1_diag_pct"])),
        ("SS-LR\n(Native)", float(ssmap["SS-LogReg-Unw_native"]["c3_gate_acc_pct"]), float(ssmap["SS-LogReg-Unw_native"]["f1_diag_pct"])),
        ("SS-MLP\n(Unw, Thr)", float(ssmap["SS-MLP-Unw_val_s1f1"]["c3_gate_acc_pct"]), float(ssmap["SS-MLP-Unw_val_s1f1"]["f1_diag_pct"])),
        ("2S-MLP\n(Unw S2)", float(tsmap["TwoStage-C3MLP+MLPUnw"]["c3_gate_acc_pct"]), float(tsmap["TwoStage-C3MLP+MLPUnw"]["f1_diag_pct"])),
        ("2S-LR\n(Bal S2)", float(tsmap["TwoStage-C3MLP+LogRegBal"]["c3_gate_acc_pct"]), float(tsmap["TwoStage-C3MLP+LogRegBal"]["f1_diag_pct"])),
        ("2S-LR\n(Unw S2)", float(tsmap["TwoStage-C3MLP+LogRegUnw"]["c3_gate_acc_pct"]), float(tsmap["TwoStage-C3MLP+LogRegUnw"]["f1_diag_pct"])),
        ("SS-LR\n(Unw, Thr)", float(ssmap["SS-LogReg-Unw_val_s1f1"]["c3_gate_acc_pct"]), float(ssmap["SS-LogReg-Unw_val_s1f1"]["f1_diag_pct"])),
    ]
    xb = np.arange(len(models_b))
    w2 = 0.34
    g_vals = [m[1] for m in models_b]
    f1d_vals = [m[2] for m in models_b]

    bg = ax2.bar(xb - w2 / 2, g_vals, width=w2, color="#B9C9DA", edgecolor=C_NAVY, lw=0.75, label="Fixed C3-Gate Label Acc. (%)")
    bf = ax2.bar(xb + w2 / 2, f1d_vals, width=w2, color=C_NAVY, edgecolor="white", lw=0.5, label=r"End-to-End Diagnostic $F1_{\mathrm{diag}}$ (%)")

    for b, v in zip(bg, g_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.3, fmt1(v), ha="center", va="bottom",
                 fontsize=7.9, color=C_INK)
    for b, v in zip(bf, f1d_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.3, fmt1(v), ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color=C_NAVY)

    ax2.plot([1.5, 1.5], [0, 81.0], color=C_AXIS, linestyle=":", lw=0.95)
    ax2.text(3.9, 84.5, "Thresholded models use validation detection-F1 operating points (see Table 14 for diagnostic-F1)",
             ha="center", va="center", fontsize=7.6, fontstyle="italic", color=C_MUTED)
    ax2.set_title("(b) Exploratory Two-Stage (2S) vs. 41-Class Single-Stage (SS) Comparison (LOLO-24)", fontsize=9.9)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 105)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xticks(xb)
    ax2.set_xticklabels([m[0] for m in models_b], fontsize=8.0)
    style_axes(ax2, "y")
    legend_below(ax2, ncol=2, fontsize=8.1)

    fig.tight_layout(h_pad=1.40)
    save_fig(fig, PAPER / "zfig_baselines_and_cascade.png")


def main() -> None:
    global PAPER, SUPP_FIGS
    parser = argparse.ArgumentParser(description="Generate MTAP figures from archived tables and optional audio.")
    parser.add_argument("--output-dir", type=Path, help="Write into paper/ and supplementary_figures/ under this directory.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cached-only", action="store_true", help="Regenerate non-audio figures from archived sources.")
    mode.add_argument("--waveform-only", action="store_true", help="Regenerate manuscript Figure 3 from the corpus WAV and TextGrid.")
    args = parser.parse_args()
    if args.output_dir:
        PAPER = args.output_dir / "paper"
        SUPP_FIGS = args.output_dir / "supplementary_figures"

    if args.waveform_only:
        if not REAL_WAV.is_file():
            parser.error(f"Figure 3 requires the L2-ARCTIC recording: {REAL_WAV}")
        make_mfa_alignment()
        return

    make_method_overview()
    if not args.cached_only:
        make_mfa_alignment()
    make_lolo24_figure()
    make_baselines_and_cascade_figure()
    make_substitution_miss_rate_bars()
    make_calibration_and_boundary_figure()
    make_linguistic_and_routing_figure()
    make_input_preprocessing()
    make_feature_dimensions_chart()
    make_fold_boxplots()


if __name__ == "__main__":
    main()
