"""One slide: the 3×3 Q-table at iteration 0, all zeros."""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import maps.tiny_cliff as g  # noqa: E402

FIGURES = ROOT / "slides" / "figures"
OUT = ROOT / "slides" / "empty_qtable.pptx"

BLACK = RGBColor(0x00, 0x00, 0x00)
BLUE = RGBColor(0x1F, 0x77, 0xB4)
ARROWS = ["↑", "→", "↓", "←"]
VALUE_POS = [
    (0.0, -0.45, "center", "top"),
    (0.46, 0.0, "right", "center"),
    (0.0, 0.45, "center", "bottom"),
    (-0.46, 0.0, "left", "center"),
]


def add_text(slide, left, top, width, height, lines, size=16):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        text, opts = (line, {}) if isinstance(line, str) else line
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(opts.get("space", 2))
        run = p.add_run()
        run.text = text
        run.font.size = Pt(opts.get("size", size))
        run.font.bold = opts.get("bold", False)
        run.font.color.rgb = BLACK
    return box


def draw_grid(q, filename):
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    ax.set_xlim(-0.5, g.COLS - 0.5)
    ax.set_ylim(g.ROWS - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    for r in range(g.ROWS):
        for c in range(g.COLS):
            cell = (r, c)
            sid = g.square_id(cell)
            if cell == g.CLIFF:
                color, label = "#6b0000", "cliff"
            elif cell == g.GOAL:
                color, label = "#2d6a4f", "G"
            else:
                color, label = "#ffffff", None
            ax.add_patch(plt.Rectangle(
                (c - 0.5, r - 0.5), 1, 1,
                facecolor=color, edgecolor="#c8c8c8", linewidth=1.3,
            ))
            id_label = f"{sid} S" if cell == g.START else str(sid)
            ax.text(c - 0.46, r - 0.46, id_label, ha="left", va="top",
                    fontsize=16, color="#555555", fontweight="bold")
            if label:
                ax.text(c, r + 0.08, label, ha="center", va="center", fontsize=22,
                        fontweight="bold", color="white")
                continue
            vals = q[cell]
            for a, (dx, dy, ha, va) in enumerate(VALUE_POS):
                ax.text(c + dx, r + dy, f"{ARROWS[a]}{int(vals[a])}",
                        ha=ha, va=va, fontsize=18, color="black")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def main():
    q = {s: np.zeros(4) for s in g.STATES}
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / "qtable3_empty.png"
    draw_grid(q, path)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    add_text(slide, 0.28, 0.14, 12.8, 0.36, [
        ("Empty Q-table  ·  iteration 0", {"size": 20, "bold": True}),
    ])
    slide.shapes.add_picture(str(path), Inches(3.15), Inches(0.52), width=Inches(7.0))
    add_text(slide, 0.5, 6.85, 12.3, 0.45, [
        ("Q(s, a) = 0 for every square and action. Same starting table for SARSA and Q-learning.",
         {"size": 16}),
    ])
    prs.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
