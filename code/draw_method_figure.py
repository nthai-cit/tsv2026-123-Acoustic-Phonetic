"""Draw Figure 1 as a new vector layout using manuscript notation."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path as PlotPath


ROOT = Path(__file__).resolve().parents[1]
INK = "#253644"
LINE = "#476273"
BOX_EDGE = "#6A808E"
BOX_BORDER = 1.2
GOLD = "#A46920"
WHITE = "#FFFFFF"
BLUE = "#F1F5F8"
GREEN = "#F0F5F2"
CREAM = "#FBF5E9"
METHOD_STYLE = {
    "font.family": "Times New Roman", "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
}
FONT_FAMILIES = ("Times New Roman", "Liberation Serif", "DejaVu Serif")


def resolve_font(font_family=None):
    for family in (font_family,) if font_family else FONT_FAMILIES:
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    raise ValueError(f"Figure 1 font unavailable: {font_family or ', '.join(FONT_FAMILIES)}")


def method_style(family):
    return METHOD_STYLE | {
        "font.family": family, "mathtext.rm": family,
        "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold",
    }


def method_figure(font_family=None):
    family = resolve_font(font_family)
    width, height = 335, 468
    with plt.rc_context(method_style(family)):
        fig = plt.figure(figsize=(width / 72, height / 72), facecolor=WHITE)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0), frameon=False)
        ax.axis("off")
        labels = []
        headings = []

        def box(x, y, w, h, title, body=(), *, fill=BLUE, roomy=False):
            # A filled band gives each edge the same inset and avoids thin-stroke rendering.
            border = Rectangle((x, y), w, h, facecolor=BOX_EDGE, linewidth=0, snap=True, zorder=2)
            inside = Rectangle((x + BOX_BORDER, y + BOX_BORDER), w - 2 * BOX_BORDER,
                               h - 2 * BOX_BORDER, facecolor=fill, linewidth=0, snap=True, zorder=3)
            ax.add_patch(border)
            ax.add_patch(inside)
            body_size, spacing = (9.05, 12.2) if roomy else (8.65, 11.2)
            content = [(title, 9.7, "bold"), *((row, body_size, "normal") for row in body)]
            top = y + (h - spacing * (len(content) - 1)) / 2
            for i, (text, size, weight) in enumerate(content):
                label = ax.text(x + w / 2, top + i * spacing, text, ha="center", va="center",
                                color=INK, size=size, weight=weight, zorder=4)
                labels.append((inside if roomy else border, label, roomy))

        def heading(y, panel, label, right_edge):
            title = ax.text(12, y, f"({panel})  {label}", va="center",
                            size=11.2, weight="bold", color=INK)
            headings.append((title, right_edge))

        def stroke(points, color=LINE):
            x, y = zip(*points)
            ax.plot(x, y, color=color, linewidth=.9, solid_joinstyle="miter", zorder=5)

        def arrow(points):
            connector = FancyArrowPatch(path=PlotPath(points), arrowstyle="-|>,head_width=0.205,head_length=0.29",
                                        mutation_scale=10, facecolor=LINE, edgecolor=LINE, linewidth=.9,
                                        linestyle="-", joinstyle="miter", zorder=6)
            ax.add_patch(connector)

        heading(14, "a", "Acoustic–phonetic evidence", 323)
        box(12, 26, 149, 22, r"Learner audio $A$", fill=WHITE)
        box(174, 26, 149, 22, r"Known prompt $T$", fill=WHITE)
        box(12, 62, 149, 39, "Frozen speech encoders",
            (r"wav2vec 2.0 CTC ($R$), WavLM, SA",))
        box(174, 62, 149, 39, r"Canonical timeline $S$",
            ("Corpus TextGrid or runtime MFA",))
        for x in (86.5, 248.5):
            arrow([(x, 49), (x, 60.5)])
            arrow([(x, 102), (x, 112.5)])
        box(12, 114, 311, 39, "Interval pooling and feature extraction",
            (r"$E_i^{(0)}=(M_i,C_i,A_i)$;    $x_i=\phi(C_i,A_i)$",
             "Pooled encoder features, duration and energy"))

        cascade_x = 167.5
        heading(163, "b", "Diagnostic cascade", cascade_x)
        arrow([(cascade_x, 154), (cascade_x, 176.5)])
        box(86, 178, 163, 29, "Stage 1 · Error detection",
            (r"MLP score $s_i$ and threshold $t_f$",), fill=GREEN)

        stroke([(167.5, 208), (167.5, 217)])
        stroke([(60.5, 217), (274.5, 217)])
        for x in (60.5, 167.5, 274.5):
            arrow([(x, 217), (x, 228.5)])
        box(12, 230, 97, 46, "No error flagged", (r"$s_i<t_f-\delta$", "none"), fill=WHITE)
        box(119, 230, 97, 46, "Borderline", (r"$t_f-\delta\leq s_i<t_f$", "cautious_hint"), fill=WHITE)
        box(226, 230, 97, 46, "Flagged", (r"$s_i\geq t_f$", "Run Stage 2"), fill=WHITE)
        for x in (60.5, 167.5, 274.5):
            arrow([(x, 277), (x, 289.5)])
        box(12, 291, 193, 39, "Bypass Stage 2",
            ("Stage 2 label and score are unset",), fill=GREEN)
        box(217, 291, 106, 65, "Stage 2 · Diagnosis",
            (r"$\hat{o}_i$ (40 classes), score $c_i^{(2)}$",
             "Label and score guards", "articulatory / basic_deletion", "or cautious_hint"), fill=GREEN)

        stroke([(167.5, 331), (167.5, 366)])
        stroke([(274.5, 357), (274.5, 366), (167.5, 366)])
        ax.scatter([167.5], [366], s=6, color=LINE, zorder=7)
        record_connector_x = 167.5
        heading(374, "c", "Record and feedback", record_connector_x)
        arrow([(record_connector_x, 366), (record_connector_x, 385), (59.5, 385), (59.5, 396.5)])
        box(12, 398, 95, 58, "Completed record",
            (r"$E_i^{(*)}$", "Retains Stage 2", "output when run"), roomy=True)
        box(120, 398, 95, 58, r"Payload $Z_i$",
            ("Hide Stage 2 label", "for none or cautious"), roomy=True)
        box(228, 398, 95, 58, r"Renderer $F_i$", ("Template or LLM", "Optional output"),
            fill=CREAM, roomy=True)
        arrow([(108.5, 427), (118.5, 427)])
        # One filled path keeps the gold shaft and head continuous.
        ax.add_patch(Polygon([(216.5, 426.15), (222.2, 426.15), (222.2, 424.3), (226.5, 427),
                              (222.2, 429.7), (222.2, 427.85), (216.5, 427.85)],
                             closed=True, facecolor=GOLD, edgecolor="none", zorder=12))

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        heading_gap = 5 * fig.dpi / 72
        for title, right_edge in headings:
            limit = ax.transData.transform((right_edge, 0))[0] - heading_gap
            bounds = title.get_window_extent(renderer)
            if bounds.x1 > limit and family != FONT_FAMILIES[0]:
                available = limit - bounds.x0
                title.set_fontsize(title.get_fontsize() * available / bounds.width * .98)
                bounds = title.get_window_extent(renderer)
            if bounds.x1 > limit:
                raise ValueError(f"Figure 1 heading crosses the layout boundary: {title.get_text()}")
        for border, label, roomy in labels:
            frame = border.get_window_extent(renderer)
            bounds = label.get_window_extent(renderer)
            x_pad = (5 if roomy else 2.8) * fig.dpi / 72
            y_pad = (5 if roomy else 0) * fig.dpi / 72
            if family != FONT_FAMILIES[0]:
                _, anchor_y = label.get_transform().transform(label.get_position())
                available_height = 2 * min(anchor_y - frame.y0 - y_pad, frame.y1 - y_pad - anchor_y)
                fit = min((frame.width - 2 * x_pad) / bounds.width, available_height / bounds.height)
                if fit < 1:
                    label.set_fontsize(label.get_fontsize() * fit * .95)
                    bounds = label.get_window_extent(renderer)
            if not (frame.contains(bounds.x0 - x_pad, bounds.y0 - y_pad)
                    and frame.contains(bounds.x1 + x_pad, bounds.y1 + y_pad)):
                raise ValueError(f"Figure 1 label does not fit: {label.get_text()}")
        return fig


def save_method_figure(*paths, font_family=None):
    family = resolve_font(font_family)
    with plt.rc_context(method_style(family)):
        fig = method_figure(family)
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            format_options = {
                ".pdf": {"metadata": {"CreationDate": None, "ModDate": None}},
                ".png": {"dpi": 600},
                ".jpg": {"dpi": 350, "pil_kwargs": {"quality": 96, "subsampling": 0}},
            }
            fig.savefig(path, **format_options[path.suffix])
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures_redesigned")
    parser.add_argument("--font-family", help="Override the automatic Times New Roman or serif font selection.")
    args = parser.parse_args()
    save_method_figure(args.output_dir / "Fig1.pdf", args.output_dir / "Fig1.png", font_family=args.font_family)


if __name__ == "__main__":
    main()
