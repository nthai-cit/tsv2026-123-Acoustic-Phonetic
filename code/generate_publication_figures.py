"""Rebuild the manuscript's statistical figures from the archived experiment tables."""
import argparse
from ast import literal_eval
import csv
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "evidence/revision_experiments"
STAGE1 = ROOT / "evidence/stage1"
TABLES = ROOT / ("supplementary_tables" if (ROOT / "supplementary_tables").is_dir() else "supplementary")
FEEDBACK = TABLES if TABLES.name == "supplementary_tables" else ROOT / "feedback_audit/results"
L1 = ("Arabic", "Chinese", "Hindi", "Korean", "Spanish", "Vietnamese")
COLORS = ("#4C78A8", "#C67635", "#59855D", "#87679A")
HATCH = ("", "//", "..", "xx")
PIPELINES = ("F-TXT", "F-CTC", "F-STR", "F-DET")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def new(width, height):
    return plt.figure(figsize=(width, height), facecolor="white")


def title(ax, label):
    ax.set_title(label, loc="left", pad=6, fontsize=9, fontweight="bold")


def grid(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#e2e5e8", linewidth=.45)


def legend(ax, handles, ncol=2):
    ax.axis("off")
    ax.legend(handles=handles, loc="center", ncol=ncol, frameon=False, fontsize=8,
              columnspacing=1.15, handletextpad=.55, handlelength=1.8)


def heat(ax, array, row_names, columns, vmin=0, vmax=100):
    levels = matplotlib.colormaps["Blues"].resampled(6)
    mesh = ax.pcolormesh(np.asarray(array), cmap=levels, vmin=vmin, vmax=vmax,
                         edgecolors="white", linewidth=.65)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(columns)) + .5, labels=columns)
    ax.set_yticks(np.arange(len(row_names)) + .5, labels=row_names)
    ax.tick_params(length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), value in np.ndenumerate(np.asarray(array)):
        label = Decimal(str(round(float(value), 8))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        ax.text(j + .5, i + .5, str(label), ha="center", va="center", fontsize=8.2,
                color="white" if mesh.norm(value) >= .60 else "#151d25")
    return mesh


def lolo():
    s1 = [("lolo24_stage1", None)]
    s2 = [("lolo24_stage2", None), ("lolo24_stage2_logreg", "LR-C3")]
    groups = (*L1, "All 24")

    def matrix(sources, metric, models):
        lookup = {}
        for prefix, model in sources:
            for suffix in ("by_l1", "overall"):
                for row in read(REV / f"{prefix}_{suffix}.csv"):
                    if row["scope"] == "all_target_phones":
                        key = (model or row["model"], row["l1"] if suffix == "by_l1" else "All 24")
                        lookup[key] = 100 * float(row[metric])
        return [[lookup[model, group] for group in groups] for model in models]

    fig = new(4.65, 3.45)
    spec = fig.add_gridspec(3, 1, left=.17, right=.966, top=.92, bottom=.135,
                           height_ratios=[4, 5, .25], hspace=.42)
    models1 = ("Raw CTC", "C0", "C1+SA", "C3")
    models2 = ("Raw CTC", "Target-Prior", "C1", "C3", "LR-C3")
    ax1, ax2 = (fig.add_subplot(spec[i]) for i in (0, 1))
    short = ("Ara.", "Chi.", "Hin.", "Kor.", "Spa.", "Vie.", "Pooled")
    heat(ax1, matrix(s1, "micro_f1", models1), models1, short)
    ax1.tick_params(axis="x", labelbottom=False)
    mesh = heat(ax2, matrix(s2, "c3_gate_accuracy", models2), models2, short)
    for ax in (ax1, ax2):
        ax.axvline(len(L1), color="#535e6a", linewidth=.7)
    title(ax1, "(a) Stage 1 pooled error F1")
    title(ax2, "(b) Stage 2 label accuracy on the fixed C3 gate")
    fig.colorbar(mesh, cax=fig.add_subplot(spec[2]), orientation="horizontal", ticks=[0, 25, 50, 75, 100], label="Percent")
    return fig


def paired_barh(ax, names, first, second, unit="Percent", cap=80):
    y = np.arange(len(names))
    ax.barh(y - .18, first, height=.32, color=COLORS[0], edgecolor="#355C7D", linewidth=.35)
    ax.barh(y + .18, second, height=.32, color="#edc6a0", edgecolor="#895021", linewidth=.4, hatch="//")
    ax.set_yticks(y, labels=names)
    ax.invert_yaxis()
    ax.set_xlim(0, cap)
    ax.set_xlabel(unit)
    grid(ax, "x")


def bar_keys(first, second):
    return [Patch(facecolor=COLORS[0], label=first),
            Patch(facecolor="#edc6a0", edgecolor="#895021", hatch="//", label=second)]


def architecture():
    def table(file, key):
        return {r[key]: r for r in read(REV / file)
                if r["benchmark"] == "LOLO-24" and r["scope"] == "all_target_phones"}

    base = table("p0_canonical_ctc_baselines.csv", "model")
    ss = table("p0_single_stage_vs_cascade.csv", "variant")
    ts = table("p0_two_stage_unweighted_control.csv", "model")
    a = (("Raw CTC", "Raw CTC"), ("Canonical-only", "Canonical only (42d)"),
         ("Acoustic-CTC-only", "Target-free CTC (47d)"), ("Acoustic-Full-TF", "Target-free full (82d)"),
         ("C0", "C0 (90d)"), ("C3", "C3 (130d)"))
    b = ((ss, "SS-MLP-Unw_native", "SS-MLP unw., native"), (ss, "SS-LogReg-Unw_native", "SS-LR unw., native"),
         (ss, "SS-MLP-Unw_val_s1f1", "SS-MLP unw., threshold"), (ss, "SS-LogReg-Unw_val_s1f1", "SS-LR unw., threshold"),
         (ts, "TwoStage-C3MLP+MLPUnw", "2S-MLP, unweighted"), (ts, "TwoStage-C3MLP+LogRegBal", "2S-LR, balanced"),
         (ts, "TwoStage-C3MLP+LogRegUnw", "2S-LR, unweighted"))
    fig = new(4.65, 4.94)
    spec = fig.add_gridspec(4, 1, left=.36, right=.98, top=.94, bottom=.04,
                           height_ratios=[6, .85, 7, .85], hspace=.49)
    ax1, ax2 = (fig.add_subplot(spec[i]) for i in (0, 2))
    paired_barh(ax1, [label for _, label in a], [float(base[k]["s1_f1_pct"]) for k, _ in a],
                [float(base[k]["s2_c3gate_pct"]) for k, _ in a])
    paired_barh(ax2, [label for _, _, label in b], [float(src[k]["c3_gate_acc_pct"]) for src, k, _ in b],
                [float(src[k]["f1_diag_pct"]) for src, k, _ in b])
    title(ax1, "(a) Acoustic and target-indexed controls")
    title(ax2, "(b) Single-stage and two-stage models")
    legend(fig.add_subplot(spec[1]), bar_keys("Stage 1 pooled F1", "Stage 2 fixed-gate accuracy"))
    legend(fig.add_subplot(spec[3]), bar_keys("Fixed-gate accuracy", "End-to-end diagnostic F1"))
    return fig


def substitution():
    by_pair = defaultdict(dict)
    for row in read(STAGE1 / "reference_error_pairs.csv"):
        a, b, model = row["target"], row["reference_observed"], row["configuration"]
        if a != b and row["reference_operation"] == "substitute" and model in ("Raw CTC", "C3"):
            by_pair[a, b, int(row["n_errors"])][model] = int(row["missed"])
    arpa = dict(zip("ð d r ə ɪ i z s l w t æ ɛ ɔ p b ʊ ɑ ʃ v θ".split(),
                    "DH D R AX IH IY Z S L W T AE EH AO P B UH AA SH V TH".split(), strict=True))
    pairs = sorted(by_pair, key=lambda key: -key[2])[:14]
    labels = [f"{arpa.get(a, a)} → {arpa.get(b, b)}{'*' if a in ('ð', 'z') else ''}  ({n})" for a, b, n in pairs]
    rates = [[100 * by_pair[key][model] / key[2] for key in pairs] for model in ("Raw CTC", "C3")]
    fig = new(4.65, 4.32)
    gs = fig.add_gridspec(2, 1, left=.32, right=.96, top=.975, bottom=.04, height_ratios=[14, .9], hspace=.42)
    ax = fig.add_subplot(gs[0])
    paired_barh(ax, labels, *rates, unit="Miss rate (%)", cap=100)
    for idx, rate in enumerate(rates[1]):
        if rate == 0:
            ax.text(1.2, idx + .18, "0", va="center", fontsize=7, color="#895021")
    legend(fig.add_subplot(gs[1]), bar_keys("Raw CTC", "C3 detector"))
    return fig


def boundary():
    phones = ("ð", "z", "θ", "dʒ", "ow", "ʒ")
    cal = {(r["calibration"], r["phone"]): r for r in read(REV / "viet_archived_c3_calibration_by_phone.csv")}
    cal_rows = [(group, key) for key in ("specificity", "mcc")
                for group in ("Global_ValF1_Archived", "PerPhone_ValMCC_All")]
    panel_a = [[100 * float(cal[group, phone][key]) for phone in phones] for group, key in cal_rows]
    panel_a.append([100 * float(cal["Global_ValF1_Archived", phone]["auc"]) for phone in phones])
    bnd = {r["condition"]: r for r in read(REV / "boundary_perturbation_overall.csv")}
    keys = ("s1_f1_pct", "sub_s2_gated_pct", "del_s2_gated_pct", "s1_fpr_pct")
    names = ("Stage 1 F1", "Substitution accuracy", "Deletion accuracy", "Match false positives")
    sd_keys = {"s1_f1_pct": "s1_f1_sd", "s1_fpr_pct": "s1_fpr_sd"}
    marks = ("o", "s", "^", "D")

    fig = new(4.65, 4.25)
    gs = fig.add_gridspec(3, 1, left=.29, right=.932, top=.93, bottom=.04,
                          height_ratios=[2.0, 2.75, .6], hspace=.57)
    cal_grid = gs[0].subgridspec(1, 2, width_ratios=[22, .65], wspace=.12)
    ax = fig.add_subplot(cal_grid[0, 0])
    mesh = heat(ax, panel_a, ("Global spec. (%)", "Per-phone spec. (%)", "Global MCC × 100", "Per-phone MCC × 100", "AUC × 100"),
                ("DH", "Z", "TH", "JH", "OW", "ZH"))
    title(ax, "(a) Phone-level threshold optimization")
    bar = fig.colorbar(mesh, cax=fig.add_subplot(cal_grid[0, 1]), ticks=[0, 50, 100])
    bar.ax.tick_params(length=1.6, labelsize=7, pad=1)
    panels = gs[1].subgridspec(1, 3, width_ratios=[1.18, 2.0, .68], wspace=.23)
    matched = fig.add_subplot(panels[0, 0])
    jitter = fig.add_subplot(panels[0, 1], sharey=matched)
    shift = fig.add_subplot(panels[0, 2], sharey=matched)
    title(matched, "(b) Boundary sensitivity")
    jitter_conditions = ("0ms_annotation_reproduced", "jitter_pm_10ms", "jitter_pm_20ms", "jitter_pm_40ms")
    for i, key in enumerate(keys):
        opts = dict(color=COLORS[i], edgecolor=COLORS[i], hatch=HATCH[i], linewidth=.32)
        x = np.arange(2) + (i - 1.5) * .19
        matched.bar(x, [float(bnd[c][key]) for c in ("human_annotation_528utts", "raw_mfa_textgrid_528utts")], width=.18, **opts)
        vals = [float(bnd[c][key]) for c in jitter_conditions]
        sd = [float(bnd[c][sd_keys[key]]) for c in jitter_conditions] if key in sd_keys else None
        jitter.errorbar([0, 10, 20, 40], vals, yerr=sd, color=COLORS[i], marker=marks[i], markersize=3.5,
                        linestyle=("-", "--", "-.", ":")[i], linewidth=1.2, elinewidth=.6, capsize=1.8)
        shift_row = bnd["shift_pm_20ms"]
        shift.bar((i - 1.5)*.19, float(shift_row[key]), width=.18,
                  yerr=float(shift_row[sd_keys[key]]) if key in sd_keys else None,
                  error_kw={"elinewidth": .6, "capsize": 1.8}, **opts)
    matched.set_xticks([0, 1], labels=["Human", "MFA"])
    matched.set_ylabel("Percent")
    jitter.set_xticks([0, 10, 20, 40])
    jitter.set_xlabel("Jitter (ms)", labelpad=2)
    shift.set_xticks([0], labels=["±20 ms"])
    shift.set_xlabel("Shift", labelpad=2)
    for ax in (matched, jitter, shift):
        ax.set_ylim(0, 75)
        ax.set_yticks([0, 25, 50, 75])
        grid(ax, "y")
    for ax in (jitter, shift):
        ax.tick_params(axis="y", labelleft=False, left=False)
        ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], color=col, marker=m, markersize=3.8, label=name)
               for col, m, name in zip(COLORS, marks, names, strict=True)]
    legend(fig.add_subplot(gs[2]), handles)
    return fig


def routing():
    ling = read(REV / "l1_linguistic_error_profile.csv")
    rout = sorted(read(REV / "uncertainty_routing_tradeoff.csv"), key=lambda row: float(row["margin_delta"]))
    fig = new(4.65, 4.5)
    gs = fig.add_gridspec(4, 1, left=.12, right=.975, top=.93, bottom=.055,
                          height_ratios=[2.3, .65, 2.4, .83], hspace=.36)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[2])
    bar_keys_l1 = ("error_rate_pct", "dental_error_rate_pct", "cluster_del_rate_pct")
    l1_names = ("Overall", "Dental fricative", "Cluster deletion")
    for i, k in enumerate(bar_keys_l1):
        ax1.bar(np.arange(len(ling)) + (i - 1) * .24, [float(r[k]) for r in ling], width=.23,
                color=COLORS[i], edgecolor="#43494e", hatch=HATCH[i], linewidth=.32)
    ax1.set_xticks(np.arange(len(ling)), labels=[r["l1"] for r in ling])
    ax1.set_ylim(0, 75)
    ax1.set_ylabel("Reference rate (%)")
    title(ax1, "(a) Reference error profile by L1")
    grid(ax1, "y")
    legend(fig.add_subplot(gs[1]), [Patch(facecolor=COLORS[i], edgecolor="#43494e", hatch=HATCH[i],
                                         label=name) for i, name in enumerate(l1_names)], ncol=3)
    margins = [float(r["margin_delta"]) for r in rout]
    for i, (key, label) in enumerate((("total_error_reach_pct", "Review reach (5,061 errors)"),
                                      ("fn_recovery_pct", "Cautious review (1,488 missed errors)"),
                                      ("extra_cautious_rate_on_matches_pct", "Extra hints (15,585 matches)"))):
        ax2.plot(margins, [float(r[key]) for r in rout], color=COLORS[i], marker=("o", "s", "^" )[i],
                 linestyle=("-", "--", "-.")[i], markersize=3.8, linewidth=1.2, label=label)
    ax2.set_xticks(margins)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Rate (%)")
    ax2.set_xlabel("Score margin δ", labelpad=2)
    title(ax2, "(b) Routing review reach and extra hints (Viet-4)")
    grid(ax2, "y")
    legend(fig.add_subplot(gs[3]), ax2.get_legend_handles_labels()[0], ncol=2)
    return fig


def audit():
    metrics = {r["metric_id"]: r for r in read(FEEDBACK / "automated_audit_12metrics_summary.csv")}
    e2e = {r["pipeline"]: r for r in read(FEEDBACK / "automated_audit_specific_prf1.csv")}
    strata = read(FEEDBACK / "automated_audit_stratified_6strata.csv")
    lookup = {(r["stratum"].split("_")[0], r["pipeline"]): r for r in strata}
    keys = ("M4_pred_phone_err80", None, "M10b_joint_compl120", "M7_rule_unsup_any120",
            "M8a_match_false_spec40", "M9b_false_match_err80")
    names = ("Exact reference label ↑", "Specific diagnosis F1 ↑", "Routing + lexical checks ↑",
             "Selected route flag ↓", "False specific claim ↓", "False match on errors ↓")
    values = [[float(metrics[key][f"{p}_pct"] if key else e2e[p]["specific_f1_pct"])
               for p in PIPELINES] for key in keys]
    strata_rows = [f"S{i}" for i in range(1, 7)]
    bvals = [[float(lookup[s, p]["specific_error_claim_pct"]) for p in PIPELINES] for s in strata_rows]
    fig = new(4.65, 4.38)
    gs = fig.add_gridspec(3, 1, left=.34, right=.975, top=.93, bottom=.105,
                          height_ratios=[6, 6, .34], hspace=.36)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    heat(ax1, values, names, PIPELINES)
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.axhline(3, color="#727c86", linewidth=.65)
    mesh = heat(ax2, bvals, strata_rows, PIPELINES)
    title(ax1, "(a) Audit outcomes")
    title(ax2, "(b) Specific claims by stratum")
    fig.colorbar(mesh, cax=fig.add_subplot(gs[2]), orientation="horizontal", ticks=[0, 25, 50, 75, 100], label="Percent")
    return fig


def dimensions():
    # Feature block counts from manuscript Table 4 and the archived S2 plot.
    blocks = np.array([[90, 90, 90, 90, 90], [0, 8, 8, 8, 8], [0, 0, 1, 0, 1], [0, 0, 0, 31, 31]])
    labels = ("CTC, canonical and summaries", "Duration and energy", "WavLM norm", "Speech attributes")
    fig = new(4.65, 2.75)
    gs = fig.add_gridspec(2, 1, left=.13, right=.975, top=.94, bottom=.055, height_ratios=[4.5, .9], hspace=.37)
    ax = fig.add_subplot(gs[0])
    for i, values in enumerate(blocks):
        ax.bar(np.arange(5), values, bottom=blocks[:i].sum(axis=0), width=.52,
               color=COLORS[i], edgecolor="#404850", hatch=HATCH[i], linewidth=.4)
    for i, total in enumerate(blocks.sum(axis=0)):
        ax.text(i, total + 2, str(total), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(5), labels=("C0", "C1", "C2", "C1+SA", "C3"))
    ax.set_ylabel("Feature dimensions")
    ax.set_ylim(0, 145)
    grid(ax, "y")
    legend(fig.add_subplot(gs[1]), [Patch(facecolor=COLORS[i], hatch=HATCH[i], edgecolor="#404850", label=l)
                                    for i, l in enumerate(labels)])
    return fig


def folds():
    records = {(r["scope"], r["configuration"], r["test_speaker"]): r for r in read(STAGE1 / "fold_metrics.csv")}
    speakers = ("TLV", "HQTV", "THV", "PNV")
    cfgs = ("Raw CTC", "C0", "C1", "C2", "C3")
    marks = ("o", "s", "^", "D")
    fig = new(4.65, 6.1)
    gs = fig.add_gridspec(4, 2, left=.12, right=.97, top=.95, bottom=.035,
                          height_ratios=[2, 2, 2, .33], hspace=.43, wspace=.27)
    for i, (metric, key) in enumerate((("Precision", "error_precision"), ("Recall", "error_recall"), ("F1", "error_f1"))):
        for j, (scope, label) in enumerate((("all_target_phones", "All targets"), ("consonants", "Consonants"))):
            ax = fig.add_subplot(gs[i, j])
            values = np.asarray([[100 * float(records[scope, c, s][key]) for s in speakers] for c in cfgs])
            ax.boxplot(values.T, positions=np.arange(5), widths=.49, patch_artist=True, showfliers=False,
                       boxprops={"facecolor": "#dce7ef", "edgecolor": "#55748b", "linewidth": .75},
                       medianprops={"color": "#233b50", "linewidth": 1.1})
            for k, marker in enumerate(marks):
                ax.scatter(np.arange(5) + (k - 1.5) * .085, values[:, k], s=9, color=COLORS[k],
                           linewidths=.2, edgecolors="white", marker=marker, alpha=.88, zorder=3)
            ax.set_xticks(np.arange(5), labels=("CTC", *cfgs[1:]))
            ax.set_ylim(0, 102)
            ax.set_yticks([0, 50, 100])
            if j == 0:
                ax.set_ylabel(f"{metric} (%)")
            if i == 0:
                title(ax, label)
            grid(ax, "y")
    legend(fig.add_subplot(gs[3, :]), [Line2D([], [], color=COLORS[i], marker=marks[i], linestyle="none",
                                             label=name, markersize=4) for i, name in enumerate(speakers)], ncol=4)
    return fig


def effects():
    benchmark = {(r["metric"], r["contrast"]): r for r in read(TABLES / "statistical_hypothesis_families.csv")}
    feedback = {(r["metric_id"], r["contrast"]): r for r in read(FEEDBACK / "automated_audit_pairwise_stats.csv")}
    selected = [
        ("C3 − Raw CTC (S1 F1)", benchmark["Stage 1 Pooled F1", "C3 minus Raw CTC"]),
        ("C3 − C0 (S1 F1)", benchmark["Stage 1 Pooled F1", "C3 minus C0"]),
        ("C3 − C1+SA (S1 F1)", benchmark["Stage 1 Pooled F1", "C3 minus C1+SA"]),
        ("2S − SS LR-Unw (diagnostic F1)", benchmark["f1_diag", "TwoStage-C3MLP+LogRegUnw minus SS-LogReg-Unw_val_s1f1"]),
    ]
    selected_feedback = [
        ("Exact label: F-STR − F-CTC", feedback["M4_pred_phone_err80", "F-STR - F-CTC"]),
        ("False match: F-STR − F-CTC", feedback["M9b_false_match_err80", "F-STR - F-CTC"]),
        ("False match: F-STR − F-TXT", feedback["M9b_false_match_err80", "F-STR - F-TXT"]),
        ("Joint rules: F-STR − F-DET", feedback["M10b_joint_compl120", "F-STR - F-DET"]),
    ]
    fig = new(4.65, 3.45)
    gs = fig.add_gridspec(2, 1, left=.47, right=.975, top=.92, bottom=.15, hspace=.74)
    for i, (items, point, ci, panel) in enumerate(((selected, "point_diff_pp", "ci95_24spk_pp", "(a) LOLO-24"),
            (selected_feedback, "diff_pp", "spk7_boot_ci95_pp", "(b) Automated feedback"))):
        ax = fig.add_subplot(gs[i])
        delta = np.asarray([float(r[point]) for _, r in items])
        limits = np.asarray([literal_eval(r[ci]) for _, r in items])
        y = np.arange(len(items))
        ax.barh(y, delta, height=.52, color="#9db7ce", edgecolor="#496d8d", linewidth=.5)
        ax.errorbar(delta, y, xerr=np.vstack((delta-limits[:, 0], limits[:, 1]-delta)), fmt="none",
                    ecolor="#202a35", linewidth=.85, capsize=2.4)
        ax.axvline(0, color="#515d68", linewidth=.65)
        ax.set_yticks(y, labels=[label for label, _ in items], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Difference (percentage points)")
        title(ax, panel)
        grid(ax, "x")
    return fig


FIGURES = {"Fig3": lolo, "Fig4": architecture, "Fig5": substitution, "Fig6": boundary,
           "Fig7": routing, "Fig8": audit, "SFig2": dimensions, "SFig3": folds, "SFig4": effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures_redesigned")
    parser.add_argument("--font-family", default="Times New Roman", help="Figure font family.")
    args = parser.parse_args()
    font_manager.findfont(args.font_family, fallback_to_default=False)
    plt.rcParams.update({"font.family": args.font_family, "pdf.fonttype": 42, "font.size": 8.5,
                         "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .65, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "xtick.major.width": .65, "ytick.major.width": .65,
                         "hatch.linewidth": .45, "savefig.facecolor": "white"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, build in FIGURES.items():
        fig = build()
        fig.savefig(args.output_dir / f"{filename}.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(args.output_dir / f"{filename}.png", dpi=600)
        plt.close(fig)
        print(f"{filename}: PDF + PNG (600 dpi)")


if __name__ == "__main__":
    main()
