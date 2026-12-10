"""Builds slides/results.pptx from the ε-sweep outputs in results/."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cliff_walking import artifact_name, slug_from_run_dir

RESULTS = ROOT / "results"
FIGURES = ROOT / "slides" / "figures"
OUT = ROOT / "slides" / "results.pptx"

BLACK = RGBColor(0x00, 0x00, 0x00)
BLUE = RGBColor(0x1F, 0x77, 0xB4)
HEADER_GRAY = RGBColor(0xD9, 0xD9, 0xD9)
LIGHT_GRAY = RGBColor(0xF2, 0xF2, 0xF2)
LIGHT_GREEN = RGBColor(0xD5, 0xF0, 0xD9)
LIGHT_BLUE = RGBColor(0xD6, 0xEA, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SUBSCRIPT = "ₐ"

EPSILONS = [0, 0.05, 0.1, 0.2, 0.3]
SWEEP_SLIDES = [0, 0.05, 0.2, 0.3]  # 0.1 is the core-experiment slide
PATH_NOTES = {
    0: "Same ε as training (none). Both take the 13-step edge path.",
    0.05: "Same ε as training. SARSA stays on the top; Q-learning stays on the edge.",
    0.1: "Same ε as training. SARSA stays high; Q-learning walks the edge.",
    0.2: "Same ε as training. SARSA wanders on the top; Q-learning still hugs the edge.",
    0.3: "Same ε as training. SARSA wanders on the top and still reaches G; Q-learning stays on the edge.",
}

EXPECTED_PATHS = {
    "Q-learning: shortest path (cliff edge)": (
        [(3, 0), (2, 0)] + [(2, c) for c in range(1, 12)] + [(3, 11)]
    ),
    "SARSA: safer path (along the top)": (
        [(3, 0), (2, 0), (1, 0), (0, 0)] + [(0, c) for c in range(1, 11)]
        + [(1, 10), (1, 11), (2, 11), (3, 11)]
    ),
}


def cliffwalking_dir():
    runs = sorted(
        p for p in RESULTS.iterdir()
        if p.is_dir() and (
            p.name.endswith("_gym_cliff") or p.name.endswith("_cliffwalking")
        )
    )
    return runs[-1] if runs else RESULTS


def result_file(eps, kind, ext=None):
    run = cliffwalking_dir()
    slug = slug_from_run_dir(run)
    new = run / artifact_name(eps, kind, slug)
    if new.exists():
        return new
    old = run / artifact_name(eps, kind)
    if old.exists():
        return old
    if ext is None:
        ext = "npz" if kind in ("rewards", "q_history") else "png"
    return RESULTS / f"{kind}_eps{eps:g}.{ext}"


def load_stats():
    rows = []
    for eps in EPSILONS:
        data = np.load(result_file(eps, "rewards"))
        sarsa = float(data["SARSA"][:, -100:].mean())
        q = float(data["Q-learning"][:, -100:].mean())
        rows.append((eps, sarsa, q, sarsa - q))
    return rows


def fmt(v):
    text = f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"
    return text.replace("-", "−")


def add_runs(p, text, size, bold):
    for k, part in enumerate(text.split(SUBSCRIPT)):
        pieces = [(part, False)] if k == 0 else [("a", True), (part, False)]
        for piece, sub in pieces:
            if not piece:
                continue
            run = p.add_run()
            run.text = piece
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = BLACK
            if sub:
                run.font._rPr.set("baseline", "-25000")


def add_text(slide, left, top, width, height, lines, size=20):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        text, opts = (line, {}) if isinstance(line, str) else line
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = opts.get("level", 0)
        p.space_after = Pt(opts.get("space", 8))
        add_runs(p, text, opts.get("size", size), opts.get("bold", False))
    return box


def new_slide(prs, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    add_text(slide, 0.6, 0.28, 12.1, 0.7, [(title, {"size": 28, "bold": True})])
    return slide


def set_cell(cell, text, size=14, bold=False, fill=None):
    p = cell.text_frame.paragraphs[0]
    p.alignment = 2
    add_runs(p, text, size, bold)
    cell.vertical_anchor = 3
    cell.margin_top = cell.margin_bottom = Inches(0.03)
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill


def add_table(slide, left, top, col_widths, row_height, header, rows, size=14):
    shape = slide.shapes.add_table(
        len(rows) + 1, len(header), Inches(left), Inches(top),
        Inches(sum(col_widths)), Inches(row_height * (len(rows) + 1)),
    )
    table = shape.table
    for j, w in enumerate(col_widths):
        table.columns[j].width = Inches(w)
    for i in range(len(rows) + 1):
        table.rows[i].height = Inches(row_height)
    for j, text in enumerate(header):
        set_cell(table.cell(0, j), text, size=size, bold=True, fill=HEADER_GRAY)
    for i, row in enumerate(rows, start=1):
        for j, (text, fill, bold) in enumerate(row):
            set_cell(
                table.cell(i, j), text, size=size, bold=bold,
                fill=fill or (LIGHT_GRAY if i % 2 == 0 else WHITE),
            )
    return table


def draw_return_paths(filename):
    """Edge vs top with the ε = 0 returns (no falls, only −1 per step)."""
    panels = [
        ("Edge: 13 steps  →  return −13", EXPECTED_PATHS["Q-learning: shortest path (cliff edge)"]),
        ("Top: 17 steps  →  return −17", EXPECTED_PATHS["SARSA: safer path (along the top)"]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.0))
    for ax, (title, path) in zip(axes, panels):
        grid = np.zeros((4, 12))
        grid[3, 1:11] = -1
        ax.imshow(grid, cmap="Reds_r", vmin=-1.5, vmax=0)
        rows, cols = zip(*path)
        ax.plot(cols, rows, "o-", color="tab:blue", linewidth=2)
        ax.text(0, 3, "S", ha="center", va="center", fontsize=12, weight="bold")
        ax.text(11, 3, "G", ha="center", va="center", fontsize=12, weight="bold")
        ax.set_title(title, fontsize=12)
        ax.set_xticks(np.arange(-0.5, 12), minor=True)
        ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="gray", linewidth=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(which="both", length=0)
    fig.suptitle("ε = 0: only −1 per step is in the return", fontsize=12)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def draw_expected_paths(filename):
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.4))
    for ax, (title, path) in zip(axes, EXPECTED_PATHS.items()):
        grid = np.zeros((4, 12))
        grid[3, 1:11] = -1
        ax.imshow(grid, cmap="Reds_r", vmin=-1.5, vmax=0)
        rows, cols = zip(*path)
        ax.plot(cols, rows, "o-", color="tab:blue", linewidth=2)
        ax.text(0, 3, "S", ha="center", va="center", fontsize=12, weight="bold")
        ax.text(11, 3, "G", ha="center", va="center", fontsize=12, weight="bold")
        ax.set_title(title)
        ax.set_xticks(np.arange(-0.5, 12), minor=True)
        ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="gray", linewidth=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(which="both", length=0)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def draw_summary_chart(stats, filename):
    eps = [row[0] for row in stats]
    sarsa = [row[1] for row in stats]
    q = [row[2] for row in stats]
    x = np.arange(len(eps))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.bar(x - width / 2, sarsa, width, label="SARSA", color="#1f77b4")
    ax.bar(x + width / 2, q, width, label="Q-learning", color="#ff7f0e")
    ax.set_xticks(x, [f"ε = {e:g}" for e in eps])
    ax.set_ylabel("Mean reward, last 100 episodes")
    ax.set_ylim(-220, 0)
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Training reward vs. exploration rate")
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def add_result_plots(slide, eps, note):
    add_text(slide, 0.6, 6.85, 12.1, 0.45, [(note, {"size": 15})])
    slide.shapes.add_picture(
        str(result_file(eps, "learning_curves")),
        Inches(0.35), Inches(1.55), width=Inches(6.7),
    )
    slide.shapes.add_picture(
        str(result_file(eps, "policy_evolution")),
        Inches(7.15), Inches(1.55), width=Inches(5.8),
    )


def main():
    stats = load_stats()
    by_eps = {row[0]: row for row in stats}
    FIGURES.mkdir(exist_ok=True)
    draw_expected_paths(FIGURES / "expected_paths.png")
    draw_return_paths(FIGURES / "epsilon0_returns.png")
    draw_summary_chart(stats, FIGURES / "reward_vs_epsilon.png")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_text(slide, 0.8, 2.1, 11.7, 3.8, [
        ("Q-Learning vs. SARSA on CliffWalking", {"size": 40, "bold": True}),
        ("Core reproduction of Sutton & Barto Example 6.6, then an ε sweep", {"size": 22}),
        ("", {"size": 10}),
        ("Jorge Prado  ·  RL Final Project  ·  Fall 2026", {"size": 18}),
    ])

    slide = new_slide(prs, "The problem: get to G without falling")
    add_text(slide, 0.6, 1.15, 6.4, 5.9, [
        ("A 4 × 12 grid. Start at S, goal at G. The bottom row between them is a cliff.",
         {"size": 18, "space": 10}),
        ("Reward: −1 per step. Stepping on the cliff is −100 and sends the agent back to S.",
         {"size": 18, "space": 10}),
        ("The shortest route is 13 steps along the edge. A safer route walks the top of the grid.",
         {"size": 18, "space": 10}),
        ("Both agents learn only from these rewards. They keep a Q-table and act ε-greedy: "
         "with probability ε take a random move, otherwise take the current best move.",
         {"size": 18, "space": 10}),
        ("The question: while the agent is still exploring, should it learn the shortest path "
         "or the path that is safest given that it still makes random moves?",
         {"size": 18}),
    ])
    slide.shapes.add_picture(
        str(FIGURES / "expected_paths.png"), Inches(7.05), Inches(1.35), width=Inches(5.9),
    )

    slide = new_slide(prs, "The two algorithms differ by one term")
    add_text(slide, 0.6, 1.2, 12.1, 5.9, [
        ("Both choose the next move the same way (ε-greedy). They differ in the TD update.",
         {"size": 18, "space": 12}),
        ("Q-learning (off-policy)", {"bold": True, "size": 22, "space": 4}),
        ("Q(s, a) ← Q(s, a) + α [ r + γ · maxₐ Q(s′, a) − Q(s, a) ]",
         {"size": 20, "bold": True, "space": 6}),
        ("Uses the best move from the next square, even if the agent does not take it.",
         {"size": 18, "space": 14}),
        ("SARSA (on-policy)", {"bold": True, "size": 22, "space": 4}),
        ("Q(s, a) ← Q(s, a) + α [ r + γ · Q(s′, a′) − Q(s, a) ]",
         {"size": 20, "bold": True, "space": 6}),
        ("Uses the move a′ the agent actually takes next, including random falls.",
         {"size": 18, "space": 14}),
        ("α = 0.5, γ = 1. If the episode ends, both set the target to r.",
         {"size": 18}),
    ])

    slide = new_slide(prs, "The experiment (Sutton & Barto, Example 6.6)")
    add_text(slide, 0.6, 1.15, 12.1, 0.7, [
        ("One environment, two algorithms, one exploration rate. Measure reward while they are still exploring.",
         {"size": 18}),
    ])
    add_table(
        slide, 0.6, 1.9, [3.2, 8.8], 0.48,
        ["Piece", "Setting"],
        [
            [("Environment", None, True), ("CliffWalking, 4 × 12 grid, S → G, cliff on the bottom row", None, False)],
            [("Reward", None, True), ("−1 per step; −100 for a fall (return to S). Episode ends at G.", None, False)],
            [("Algorithms", None, True), ("SARSA and Q-learning, same ε-greedy behavior", None, False)],
            [("Exploration", None, True), ("ε = 0.1 for every move, the entire run (no decay)", None, False)],
            [("Learning", None, True), ("α = 0.5, γ = 1, Q-table starts at 0", None, False)],
            [("Budget", None, True), ("500 episodes, averaged over 50 random seeds", None, False)],
            [("Metric", None, True), ("Sum of rewards during the episode (online, not greedy test)", None, False)],
        ],
        size=15,
    )
    add_text(slide, 0.6, 5.9, 12.1, 1.3, [
        ("What the figure is for: Q-learning learns the shortest path, but with ε = 0.1 it still "
         "falls off that path. SARSA learns a longer, safer path and scores better during training. "
         "The book’s plot settles near SARSA ≈ −25 and Q-learning ≈ −50.",
         {"size": 17}),
    ])

    _, sarsa_01, q_01, gap_01 = by_eps[0.1]
    slide = new_slide(prs, "Core result: ε = 0.1")
    add_text(slide, 0.6, 1.05, 12.1, 0.45, [
        (f"Last 100 episodes:  SARSA {fmt(sarsa_01)}    Q-learning {fmt(q_01)}    gap {fmt(gap_01)}",
         {"size": 18, "bold": True}),
    ])
    slide.shapes.add_picture(
        str(result_file(0.1, "learning_curves")),
        Inches(0.35), Inches(1.5), width=Inches(6.5),
    )
    slide.shapes.add_picture(
        str(result_file(0.1, "policy_evolution")),
        Inches(7.0), Inches(1.5), width=Inches(5.9),
    )
    add_table(
        slide, 0.45, 5.55, [1.7, 1.55, 1.55], 0.38,
        ["ε = 0.1", "Book Fig. 6.4", "Ours"],
        [
            [("SARSA", None, True), ("≈ −25", None, False), (fmt(sarsa_01), LIGHT_GREEN, True)],
            [("Q-learning", None, True), ("≈ −50", None, False), (fmt(q_01), LIGHT_GREEN, True)],
        ],
        size=13,
    )
    add_text(slide, 5.5, 5.6, 7.4, 1.5, [
        ("SARSA walks high and scores better during training. "
         "Q-learning walks the edge and falls more often. Same ordering and roughly the same numbers as the book.",
         {"size": 16}),
    ])

    slide = new_slide(prs, "Extension: does ε change that gap?")
    add_text(slide, 0.6, 1.2, 12.1, 5.8, [
        ("Change", {"bold": True, "size": 22}),
        ("Repeat the experiment at ε ∈ {0, 0.05, 0.1, 0.2, 0.3}. Keep α, γ, episodes, and seeds fixed.",
         {"size": 20, "space": 12}),
        ("Why this is the right knob", {"bold": True, "size": 22}),
        ("The algorithms differ only in whether the update counts exploratory moves. "
         "If that is the cause of the gap, changing ε should change the gap.",
         {"size": 20, "space": 12}),
        ("Prediction (written before the run)", {"bold": True, "size": 22}),
        ("The gap grows with ε. More random moves make the cliff-edge path riskier for Q-learning; "
         "SARSA moves farther from the edge.",
         {"size": 20, "space": 8}),
        ("At ε = 0 both should learn the same shortest path and score the same.",
         {"size": 20}),
    ])

    for eps in SWEEP_SLIDES:
        _, sarsa, q, gap = by_eps[eps]
        extra = "  ·  no exploration" if eps == 0 else ""
        slide = new_slide(prs, f"ε = {eps:g}{extra}")
        add_text(slide, 0.6, 1.05, 12.1, 0.5, [
            (f"Last 100 episodes:  SARSA {fmt(sarsa)}    Q-learning {fmt(q)}    gap {fmt(gap)}",
             {"size": 18, "bold": True}),
        ])
        add_result_plots(slide, eps, PATH_NOTES[eps])
        if eps == 0:
            slide = new_slide(prs, "ε = 0: why the cliff-edge action wins")
            add_text(slide, 0.6, 1.15, 6.5, 5.9, [
                ("The two updates become the same", {"bold": True, "size": 18, "space": 4}),
                ("With no random moves, a′ is the greedy action, so Q(s′, a′) = maxₐ Q(s′, a).",
                 {"size": 16, "space": 4}),
                ("SARSA’s target is then identical to Q-learning’s.",
                 {"size": 16, "space": 12}),
                ("Which rewards are in Q?", {"bold": True, "size": 18, "space": 4}),
                ("Only −1 per step. A fall is −100, but a random down never happens, so that −100 is never written into Q.",
                 {"size": 16, "space": 12}),
                ("So the edge wins", {"bold": True, "size": 18, "space": 4}),
                ("Edge: 13 × (−1) = −13.  Top: 17 × (−1) = −17.",
                 {"size": 16, "space": 4}),
                ("−13 is better, so from any square the action that stays nearer the cliff (fewer steps) has the higher Q.",
                 {"size": 16, "space": 12}),
                ("That flips only when ε > 0: SARSA’s a′ is sometimes down, the −100 enters Q, and walking up beats hugging the edge.",
                 {"size": 16}),
            ])
            slide.shapes.add_picture(
                str(FIGURES / "epsilon0_returns.png"),
                Inches(7.1), Inches(1.4), width=Inches(5.8),
            )

    slide = new_slide(prs, "The gap grows with ε")
    add_table(
        slide, 0.6, 1.2, [1.5, 2.3, 2.5, 2.5, 2.4], 0.42,
        ["ε", "SARSA", "Q-learning", "Gap (SARSA − Q)", "Role"],
        [[
            (f"{eps:g}", LIGHT_BLUE if eps == 0.1 else None, True),
            (fmt(sarsa), LIGHT_GREEN if gap > 0 else None, False),
            (fmt(q), None, False),
            (fmt(gap), LIGHT_GREEN if gap > 0 else None, True),
            ("core experiment" if eps == 0.1 else ("no exploration" if eps == 0 else "extension"),
             LIGHT_BLUE if eps == 0.1 else None, eps == 0.1),
        ] for eps, sarsa, q, gap in stats],
        size=15,
    )
    add_text(slide, 0.6, 4.15, 12.1, 0.35, [
        ("Mean reward, last 100 episodes, 50 seeds. Less negative is better. Highlighted row is the textbook setting.",
         {"size": 13}),
    ])
    slide.shapes.add_picture(
        str(FIGURES / "reward_vs_epsilon.png"),
        Inches(3.15), Inches(4.40), width=Inches(7.0),
    )

    gaps = [by_eps[e][3] for e in (0, 0.05, 0.1, 0.2, 0.3)]
    slide = new_slide(prs, "Conclusion")
    add_text(slide, 0.6, 1.15, 12.1, 6.0, [
        ("The textbook experiment reproduced.", {"bold": True, "size": 22, "space": 6}),
        (f"At ε = 0.1, SARSA {fmt(sarsa_01)} vs Q-learning {fmt(q_01)}, matching Fig. 6.4’s "
         "≈ −25 vs ≈ −50. SARSA takes the safe path; Q-learning takes the edge.",
         {"size": 18, "space": 12}),
        ("The prediction held.", {"bold": True, "size": 22, "space": 6}),
        (f"At ε = 0 both score {fmt(by_eps[0][1])} on the edge path. The gap then grows: "
         + " → ".join(fmt(g) for g in gaps) + ".",
         {"size": 18, "space": 12}),
        ("Why", {"bold": True, "size": 22, "space": 6}),
        ("Q-learning ignores exploratory falls, so it keeps the edge and the extra ε only adds −100s. "
         "SARSA writes those falls into Q and walks a safer route.",
         {"size": 18, "space": 12}),
        ("Takeaway", {"bold": True, "size": 22, "space": 6}),
        ("SARSA is not a better learner of the optimal path. It is better while the agent is still exploring, "
         "and that advantage is exactly the cost of ε.",
         {"size": 18, "space": 10}),
        ("Limitation: policy-evolution panels are seed 0 only, not the 50-seed mean. "
         "Next: decay ε to 0 and test whether both end on the edge.",
         {"size": 15}),
    ])

    prs.save(OUT)
    print(f"Wrote {OUT}")
    for eps, sarsa, q, gap in stats:
        print(f"eps={eps:<5g} SARSA {sarsa:7.1f}  Q-learning {q:7.1f}  gap {gap:7.1f}")


if __name__ == "__main__":
    main()
