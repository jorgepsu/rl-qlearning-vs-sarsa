"""Five-slide deck: ε = 0 equations, then 3×3 Q-tables with substitutions.

Uses α = 0.5, γ = 1, same as src/cliff_walking.py.
One PNG per grid so the squares stay large; equation text is small.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import maps.tiny_cliff as g  # noqa: E402

FIGURES = ROOT / "slides" / "figures"
OUT = ROOT / "slides" / "epsilon0_qtable.pptx"

BLACK = RGBColor(0x00, 0x00, 0x00)
BLUE = RGBColor(0x1F, 0x77, 0xB4)
ARROWS = ["↑", "→", "↓", "←"]
VALUE_POS = [
    (0.0, -0.45, "center", "top"),    # up
    (0.46, 0.0, "right", "center"),   # right
    (0.0, 0.45, "center", "bottom"),  # down
    (-0.46, 0.0, "left", "center"),   # left
]
ALPHA, GAMMA = 0.5, 1.0


def fmt(v):
    text = f"{v:.4f}".rstrip("0").rstrip(".")
    return text.replace("-", "−")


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


def draw_grid(q, title, filename):
    fig, ax = plt.subplots(figsize=(5.7, 5.7))
    ax.set_xlim(-0.5, g.COLS - 0.5)
    ax.set_ylim(g.ROWS - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=15, pad=6, color="black")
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
                facecolor=color, edgecolor="#c8c8c8", linewidth=1.2,
            ))
            id_label = f"{sid} S" if cell == g.START else str(sid)
            ax.text(c - 0.46, r - 0.46, id_label, ha="left", va="top",
                    fontsize=13, color="#555555", fontweight="bold")
            if label:
                ax.text(c, r + 0.08, label, ha="center", va="center", fontsize=18,
                        fontweight="bold", color="white")
                continue
            vals = q[cell]
            best = vals.max()
            for a, (dx, dy, ha, va) in enumerate(VALUE_POS):
                win = abs(vals[a] - best) < 1e-9
                side = a in (1, 3)
                ax.text(c + dx, r + dy, f"{ARROWS[a]}{fmt(vals[a])}",
                        ha=ha, va=va, fontsize=10 if side else 13,
                        fontweight="bold" if win else "normal",
                        color="black")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.03)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def new_slide(prs, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    add_text(slide, 0.28, 0.14, 12.8, 0.36, [(title, {"size": 17, "bold": True})])
    return slide


def add_grids(slide, left_path, right_path):
    w = Inches(5.35)
    slide.shapes.add_picture(str(left_path), Inches(1.15), Inches(0.46), width=w)
    slide.shapes.add_picture(str(right_path), Inches(6.83), Inches(0.46), width=w)


def main():
    sarsa = g.run(n_iters=4, on_policy=True, alpha=ALPHA, gamma=GAMMA)
    qlearn = g.run(n_iters=4, on_policy=False, alpha=ALPHA, gamma=GAMMA)
    FIGURES.mkdir(exist_ok=True)
    figs = {}
    for label, hist, tag in (
        ("SARSA, ε = 0", sarsa, "sarsa"),
        ("Q-learning", qlearn, "qlearn"),
    ):
        for it in (1, 2, 3, 4):
            path = FIGURES / f"qtable3_{tag}_{it}.png"
            draw_grid(hist[it], f"{label}  ·  iteration {it}", path)
            figs[f"{tag}{it}"] = path

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide = new_slide(prs, "ε = 0: the two updates become the same")
    add_text(slide, 0.7, 1.1, 12.0, 5.8, [
        ("Q-learning", {"bold": True, "size": 28, "space": 8}),
        ("Q(s, a) ← Q(s, a) + α [ r + γ maxₐ Q(s′, a) − Q(s, a) ]",
         {"size": 26, "space": 22}),
        ("SARSA", {"bold": True, "size": 28, "space": 8}),
        ("Q(s, a) ← Q(s, a) + α [ r + γ Q(s′, a′) − Q(s, a) ]",
         {"size": 26, "space": 28}),
        ("At ε = 0, a′ is always the greedy action, so Q(s′, a′) = maxₐ Q(s′, a).",
         {"size": 22}),
    ])
    add_text(slide, 0.7, 6.7, 12.0, 0.45, [
        ("α = 0.5, γ = 1  ·  same as the CliffWalking experiment", {"size": 16}),
    ])

    sarsa_eq = "Q(s, a) ← Q(s, a) + α [ r + γ Q(s′, a′) − Q(s, a) ]"
    qlearn_eq = "Q(s, a) ← Q(s, a) + α [ r + γ maxₐ Q(s′, a) − Q(s, a) ]"

    slide = new_slide(prs, "SARSA, ε = 0  ·  iterations 1 and 2")
    add_grids(slide, figs["sarsa1"], figs["sarsa2"])
    add_text(slide, 0.28, 6.12, 12.8, 0.22, [(sarsa_eq, {"size": 11, "bold": True})])
    add_text(slide, 0.28, 6.36, 6.3, 1.05, [
        ("Square 4 ↓ into the cliff, iter 0 → 1", {"bold": True, "size": 10, "space": 1}),
        ("Lands on square 6 (S). r = −100. Old Q(4,↓) = 0. Q(6) is all 0, so a′ = ↑.",
         {"size": 9, "space": 1}),
        ("Q(4,↓) ← Q(4,↓) + α [ r + γ Q(6,↑) − Q(4,↓) ]", {"size": 9, "space": 1}),
        ("0 + 0.5 [ −100 + 1 · 0 − 0 ] = −50", {"size": 10}),
    ])
    add_text(slide, 6.75, 6.36, 6.3, 1.05, [
        ("Square 4 ↓ again, iter 1 → 2", {"bold": True, "size": 10, "space": 1}),
        ("Old Q(4,↓) = −50. Q(6) = [↑ −0.5, → −50, ↓ −0.5, ← −0.5], so a′ = ↑.",
         {"size": 9, "space": 1}),
        ("Q(4,↓) ← Q(4,↓) + α [ r + γ Q(6,↑) − Q(4,↓) ]", {"size": 9, "space": 1}),
        ("−50 + 0.5 [ −100 + 1 · (−0.5) − (−50) ] = −75.25", {"size": 10}),
    ])

    slide = new_slide(prs, "Q-learning  ·  iterations 1 and 2")
    add_grids(slide, figs["qlearn1"], figs["qlearn2"])
    add_text(slide, 0.28, 6.12, 12.8, 0.22, [(qlearn_eq, {"size": 11, "bold": True})])
    add_text(slide, 0.28, 6.36, 6.3, 1.05, [
        ("Square 4 ↓ into the cliff, iter 0 → 1", {"bold": True, "size": 10, "space": 1}),
        ("Lands on square 6 (S). r = −100. Old Q(4,↓) = 0. max Q(6,·) = 0.",
         {"size": 9, "space": 1}),
        ("Q(4,↓) ← Q(4,↓) + α [ r + γ max Q(6,·) − Q(4,↓) ]", {"size": 9, "space": 1}),
        ("0 + 0.5 [ −100 + 1 · 0 − 0 ] = −50", {"size": 10}),
    ])
    add_text(slide, 6.75, 6.36, 6.3, 1.05, [
        ("Square 4 ↓ again, iter 1 → 2", {"bold": True, "size": 10, "space": 1}),
        ("Old Q(4,↓) = −50. Q(6) = [↑ −0.5, → −50, ↓ −0.5, ← −0.5], so max = −0.5.",
         {"size": 9, "space": 1}),
        ("Q(4,↓) ← Q(4,↓) + α [ r + γ max Q(6,·) − Q(4,↓) ]", {"size": 9, "space": 1}),
        ("−50 + 0.5 [ −100 + 1 · (−0.5) − (−50) ] = −75.25", {"size": 10}),
    ])

    slide = new_slide(prs, "SARSA, ε = 0  ·  iterations 3 and 4")
    add_grids(slide, figs["sarsa3"], figs["sarsa4"])
    add_text(slide, 0.28, 6.12, 12.8, 0.22, [(sarsa_eq, {"size": 11, "bold": True})])
    add_text(slide, 0.28, 6.36, 6.3, 1.05, [
        ("Square 4 ↓, iter 2 → 3", {"bold": True, "size": 10, "space": 1}),
        ("Old Q(4,↓) = −75.25. a′ = ↑, Q(6,↑) = −1. r = −100.",
         {"size": 9, "space": 1}),
        ("Q(4,↓) ← Q(4,↓) + α [ r + γ Q(6,↑) − Q(4,↓) ]", {"size": 9, "space": 1}),
        ("−75.25 + 0.5 [ −100 + 1 · (−1) − (−75.25) ] = −88.125", {"size": 10}),
    ])
    add_text(slide, 6.75, 6.36, 6.3, 1.05, [
        ("Square 4 ↓, iter 3 → 4", {"bold": True, "size": 10, "space": 1}),
        ("Old Q(4,↓) = −88.125. Q(6,↑) = −1.5.", {"size": 9, "space": 1}),
        ("Q(4,↓) ← Q(4,↓) + α [ r + γ Q(6,↑) − Q(4,↓) ]", {"size": 9, "space": 1}),
        ("−88.125 + 0.5 [ −100 + 1 · (−1.5) − (−88.125) ] = −94.8125", {"size": 10}),
    ])

    slide = new_slide(prs, "Q-learning  ·  iterations 3 and 4")
    add_grids(slide, figs["qlearn3"], figs["qlearn4"])
    add_text(slide, 0.28, 6.12, 12.8, 0.22, [(qlearn_eq, {"size": 11, "bold": True})])
    add_text(slide, 0.28, 6.36, 6.3, 1.05, [
        ("Square 4 ↓, iter 2 → 3", {"bold": True, "size": 10, "space": 1}),
        ("Old Q(4,↓) = −75.25. max Q(6,·) = −1. r = −100.",
         {"size": 9, "space": 1}),
        ("Q(4,↓) ← Q(4,↓) + α [ r + γ max Q(6,·) − Q(4,↓) ]", {"size": 9, "space": 1}),
        ("−75.25 + 0.5 [ −100 + 1 · (−1) − (−75.25) ] = −88.125", {"size": 10}),
    ])
    add_text(slide, 6.75, 6.36, 6.3, 1.05, [
        ("Square 4 ↓, iter 3 → 4", {"bold": True, "size": 10, "space": 1}),
        ("Old Q(4,↓) = −88.125. max Q(6,·) = −1.5.", {"size": 9, "space": 1}),
        ("Q(4,↓) ← Q(4,↓) + α [ r + γ max Q(6,·) − Q(4,↓) ]", {"size": 9, "space": 1}),
        ("−88.125 + 0.5 [ −100 + 1 · (−1.5) − (−88.125) ] = −94.8125", {"size": 10}),
    ])

    prs.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
