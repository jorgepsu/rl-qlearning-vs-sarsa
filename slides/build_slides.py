"""Builds slides/proposal.pptx. Import it into Google Slides via File > Import slides
or by uploading it to Google Drive and opening it with Google Slides."""

import re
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
import maps.tiny_cliff as tiny_cliff  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "slides" / "figures"
OUT = ROOT / "slides" / "proposal.pptx"

NOTES = ROOT / "docs" / "proposal-notes.md"

BLACK = RGBColor(0x00, 0x00, 0x00)
BLUE = RGBColor(0x1F, 0x77, 0xB4)
GRAY = RGBColor(0x55, 0x55, 0x55)
SUBSCRIPT = "ₐ"
GYMNASIUM_URL = "https://gymnasium.farama.org/environments/toy_text/cliff_walking/"

# Worked example on the tiny grid, using the finished Q-learning table: agent in D moves right into E.
Q_HISTORY = tiny_cliff.run()
Q_FINAL = Q_HISTORY[-1]
E_VALUES = {a: tiny_cliff.value(Q_FINAL, "E", a) for a in tiny_cliff.ACTIONS}
D_RIGHT = tiny_cliff.value(Q_FINAL, "D", "right")
D_UP = tiny_cliff.value(Q_FINAL, "D", "up")
SARSA_ALPHA = 0.5

# Slide 3 shows the one step in the convergence table where D -> right changes: iteration 2 -> 3.
Q_ITER2 = Q_HISTORY[2]
E_VALUES_ITER2 = {a: tiny_cliff.value(Q_ITER2, "E", a) for a in tiny_cliff.ACTIONS}
D_RIGHT_ITER2 = tiny_cliff.value(Q_ITER2, "D", "right")


def update(old, alpha, next_value, reward=-1):
    """Full update Q <- Q + alpha [r + gamma * next_value - Q] with gamma = 1, written out with numbers."""
    new = old + alpha * (reward + next_value - old)
    text = (f"{fmt(old)} + {alpha:g} × [{fmt(reward)} + 1 × ({fmt(next_value)}) − ({fmt(old)})] "
            f"= {fmt(new)}")
    return new, text


def draw_walkthrough_grid(filename, sarsa, e_values):
    """The tiny 3x3 cliff with the example step D -> E and the values of each move from E."""
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    for r, row in enumerate(tiny_cliff.NAMES):
        for c, name in enumerate(row):
            color = {"X": "#e74c3c", "G": "#7dcea0", "D": "#cfe3f5", "E": "#cfe3f5"}.get(name, "white")
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=color, edgecolor="gray"))
            label = {"X": "cliff", "D": "D = s", "E": "E = s′"}.get(name, name)
            ax.text(c - 0.42, r + (0.3 if name == "X" else -0.38), label, fontsize=12, weight="bold",
                    color="white" if name == "X" else "#1f2a44")
    ax.annotate("", xy=(0.78, 1.3), xytext=(0.05, 1.3),
                arrowprops=dict(arrowstyle="->", lw=2.2, color="#1f2a44"))
    ax.text(0.4, 1.42, "right, r = −1", fontsize=10, ha="center", va="top")

    def arrow(dx, dy, value, color, style="-"):
        ax.annotate("", xy=(1 + dx * 0.4, 1 + dy * 0.4), xytext=(1, 1),
                    arrowprops=dict(arrowstyle="->", lw=2.5, color=color, linestyle=style))
        ax.text(1 + dx * 0.68, 1 + dy * 0.68, fmt(value), fontsize=14, weight="bold",
                ha="center", va="center", color="black",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color))

    arrow(1, 0, e_values["right"], "#2ca02c")
    arrow(0, -1, e_values["up"], "#555555")
    if sarsa:
        arrow(0, 1, e_values["down"], "#c0392b", style="--")
        ax.set_title("SARSA uses the next move it actually takes", fontsize=13)
    else:
        arrow(0, 1, e_values["down"], "#888888")
        ax.set_title("Q-learning always uses the best next move", fontsize=13)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIGURES / filename, dpi=200)
    plt.close()


EXPECTED_PATHS = {
    "Q-learning: expected path (edge)": [(3, 0), (2, 0)] + [(2, c) for c in range(1, 12)] + [(3, 11)],
    "SARSA: expected path (safe)": [(3, 0), (2, 0), (1, 0), (0, 0)] + [(0, c) for c in range(1, 11)]
                                   + [(1, 10), (1, 11), (2, 11), (3, 11)],
}


def draw_expected_paths(filename):
    """The textbook's expected paths on the full 4x12 CliffWalking grid (Sutton & Barto Ex. 6.6)."""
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
    plt.savefig(FIGURES / filename, dpi=200)
    plt.close()


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_runs(p, text, size, bold):
    """Adds text to paragraph p; each "ₐ" becomes a real subscript "a" (renders in any font)."""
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
    """lines: list of str or (str, dict) where dict may set bold/size/level/space."""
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


def new_slide(title):
    slide = prs.slides.add_slide(BLANK)
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    add_text(slide, 0.6, 0.35, 12, 0.9, [(title, {"size": 34, "bold": True})])
    return slide


LIGHT_GREEN = RGBColor(0xD5, 0xF0, 0xD9)
LIGHT_GRAY = RGBColor(0xF2, 0xF2, 0xF2)
HEADER_GRAY = RGBColor(0xD9, 0xD9, 0xD9)
LIGHT_RED = RGBColor(0xF9, 0xD6, 0xD2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def fmt(v):
    text = f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"
    return text.replace("-", "−")


def set_cell(cell, text, size=14, bold=False, fill=None):
    p = cell.text_frame.paragraphs[0]
    p.alignment = 2  # center
    add_runs(p, text, size, bold)
    cell.vertical_anchor = 3  # middle
    cell.margin_top = cell.margin_bottom = Inches(0.03)
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill


def add_table(slide, left, top, col_widths, row_height, header, rows, size=14):
    """rows: list of lists of (text, fill, bold). Returns the table."""
    shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(left), Inches(top),
                                   Inches(sum(col_widths)), Inches(row_height * (len(rows) + 1)))
    table = shape.table
    for j, w in enumerate(col_widths):
        table.columns[j].width = Inches(w)
    for i in range(len(rows) + 1):
        table.rows[i].height = Inches(row_height)
    for j, text in enumerate(header):
        set_cell(table.cell(0, j), text, size=size, bold=True, fill=HEADER_GRAY)
    for i, row in enumerate(rows, start=1):
        for j, (text, fill, bold) in enumerate(row):
            set_cell(table.cell(i, j), text, size=size, bold=bold,
                     fill=fill or (LIGHT_GRAY if i % 2 == 0 else WHITE))
    return table


def draw_mini_grid(slide, left, top, cell, path, path_color):
    """The 3x3 tiny cliff as native shapes; squares on `path` are filled with path_color."""
    for r, row in enumerate(tiny_cliff.NAMES):
        for c, name in enumerate(row):
            box = slide.shapes.add_shape(1, Inches(left + c * cell), Inches(top + r * cell),
                                         Inches(cell), Inches(cell))
            fill = {"X": RGBColor(0xE7, 0x4C, 0x3C), "G": RGBColor(0x7D, 0xCE, 0xA0)}.get(
                name, path_color if name in path else WHITE)
            box.fill.solid()
            box.fill.fore_color.rgb = fill
            box.line.color.rgb = GRAY
            tf = box.text_frame
            tf.text = "cliff" if name == "X" else name
            run = tf.paragraphs[0].runs[0]
            run.font.size = Pt(14 if name == "X" else 20)
            run.font.bold = True
            run.font.color.rgb = BLACK


def convergence_rows(history, columns, moves):
    """One table row per (square, action): the value at each shown iteration.
    The column where the value reaches its final value (and stays) is highlighted."""
    rows = []
    for name, action, label in moves:
        values = [tiny_cliff.value(history[i], name, action) for i in columns]
        final = values[-1]
        settled = len(values) - 1
        while settled > 0 and abs(values[settled - 1] - final) < 0.05:
            settled -= 1
        row = [(label, None, True)]
        for k, v in enumerate(values):
            row.append((fmt(v), LIGHT_GREEN if k == settled else None, k == settled))
        rows.append(row)
    return rows


FIGURES.mkdir(exist_ok=True)
draw_walkthrough_grid("walkthrough_qlearning.png", sarsa=False, e_values=E_VALUES_ITER2)
draw_walkthrough_grid("walkthrough_sarsa.png", sarsa=True, e_values=E_VALUES)
draw_expected_paths("expected_paths.png")

# Title slide
slide = prs.slides.add_slide(BLANK)
add_text(slide, 0.8, 2.2, 11.7, 3.5, [
    ("Q-Learning vs. SARSA", {"size": 48, "bold": True}),
    ("On-policy vs. off-policy learning on CliffWalking", {"size": 26}),
    ("", {"size": 12}),
    ("Jorge Prado  ·  RL Final Project Proposal  ·  Fall 2026", {"size": 20}),
])

# Why this project: the two equations and epsilon-greedy
slide = new_slide("Why I Chose This Project")
add_text(slide, 0.6, 1.4, 5.9, 5.9, [
    ("Why this project", {"bold": True}),
    ("It isolates one core RL idea: on-policy vs. off-policy learning", {"size": 16, "space": 6}),
    ("The two methods differ by one term in one equation, yet learn very different paths",
     {"size": 16, "space": 6}),
    ("Small and tabular: runs on a laptop, and every update can be checked by hand", {"size": 16, "space": 6}),
    ("A well-known result to reproduce (Sutton & Barto, Fig. 6.4)", {"size": 16, "space": 6}),
    ("ε-greedy: how both methods choose moves", {"bold": True}),
    ("With probability 1 − ε: take the best move, argmaxₐ Q(s, a)", {"size": 16, "space": 6}),
    ("With probability ε: take a random move (each of the 4 is equally likely)", {"size": 16, "space": 6}),
    ("ε = 0.1: 1 move in 10 is random, so a random 'down' is 2.5% of moves", {"size": 16, "space": 6}),
])
add_text(slide, 6.9, 1.4, 6.0, 5.9, [
    ("Update equations", {"bold": True}),
    ("SARSA (on-policy):", {"size": 16, "bold": True, "space": 2}),
    ("Q(s, a) ← Q(s, a) + α [ r + γ · Q(s′, a′) − Q(s, a) ]", {"size": 16, "bold": True}),
    ("Q-learning (off-policy):", {"size": 16, "bold": True, "space": 2}),
    ("Q(s, a) ← Q(s, a) + α [ r + γ · maxₐ Q(s′, a) − Q(s, a) ]", {"size": 16, "bold": True}),
    ("s′ = next square, a′ = next move actually taken, maxₐ Q(s′, a) = value of the best move from s′, "
     "α = learning rate, γ = discount", {"size": 14}),
    ("How each method uses ε", {"bold": True}),
    ("SARSA: ε-greedy picks the move it takes AND the a′ in its update, so random moves "
     "(and falls) are written into its Q-table.", {"size": 16, "space": 6}),
    ("Q-learning: ε-greedy only picks the move it takes. The update uses the best move, so it learns "
     "as if it never explores.", {"size": 16, "space": 6}),
])

# Problem + RL setup
slide = new_slide("The Problem: Walking Along a Cliff")
add_text(slide, 0.6, 1.4, 6.3, 5.8, [
    ("Setup (Sutton & Barto, Ex. 6.6)", {"bold": True}),
    ("State: grid cell (4 × 12 = 48 states)", {"size": 16, "space": 5}),
    ("Actions: up, down, left, right", {"size": 16, "space": 5}),
    ("Reward: −1 per step, −100 for falling off the cliff (back to start)", {"size": 16, "space": 5}),
    ("Q-table: Q(state, action) = expected total future reward", {"size": 16, "space": 5}),
    ("Policy: ε-greedy — best action, except a random one with probability ε = 0.1", {"size": 16, "space": 5}),
    ("Update equations", {"bold": True}),
    ("SARSA:  Q(s, a) ← Q(s, a) + α [ r + γ · Q(s′, a′) − Q(s, a) ]", {"size": 16, "bold": True}),
    ("Q-learning:  Q(s, a) ← Q(s, a) + α [ r + γ · maxₐ Q(s′, a) − Q(s, a) ]",
     {"size": 16, "bold": True}),
    ("s′ = next square, a′ = next move actually taken, maxₐ Q(s′, a) = value of the best move from s′; "
     "α = learning rate, γ = discount (1 here)", {"size": 14}),
    ("The only difference: SARSA uses the move it actually takes next; Q-learning uses the best move.",
     {"size": 16}),
])
slide.shapes.add_picture(str(FIGURES / "expected_paths.png"), Inches(7.0), Inches(1.5), width=Inches(5.9))

def e_list(values):
    return (f"up {fmt(values['up'])},  right {fmt(values['right'])},  "
            f"left {fmt(values['left'])},  down (cliff) {fmt(values['down'])}")


# Q-learning walkthrough
max_e2 = max(E_VALUES_ITER2.values())
_, q_step_text = update(D_RIGHT_ITER2, 1, max_e2)
slide = new_slide("Q-Learning: How One Update Works")
add_text(slide, 0.6, 1.4, 6.9, 5.9, [
    ("Tiny 3×3 version of the cliff (the real grid is 4×12). Values from the next slide's table, "
     "iteration 2 → 3; α = 1, γ = 1.", {"size": 14}),
    ("Q(s, a) ← Q(s, a) + α [ r + γ · maxₐ Q(s′, a) − Q(s, a) ]", {"size": 17, "bold": True}),
    (f"1. Agent is in D, moves right, gets r = −1, lands in E. Old Q(D, right) = {fmt(D_RIGHT_ITER2)}",
     {"size": 17}),
    ("2. Values of every move from E:", {"size": 17}),
    (e_list(E_VALUES_ITER2), {"size": 16, "level": 1}),
    (f"3. Q-learning uses the BEST one: maxₐ Q(E, a) = {fmt(max_e2)}", {"size": 17}),
    ("4. Substitute into the equation:", {"size": 17}),
    (f"Q(D, right) = {q_step_text}", {"size": 17, "level": 1, "bold": True}),
    ("Result", {"bold": True, "size": 18}),
    (f"The cliff value ({fmt(E_VALUES_ITER2['down'])}) is never used, even when the next move is random. "
     "Squares next to the cliff stay cheap, so Q-learning keeps the shortest path, along the edge.",
     {"size": 16}),
])
slide.shapes.add_picture(str(FIGURES / "walkthrough_qlearning.png"), Inches(7.7), Inches(1.4), width=Inches(5.2))

SETTINGS_TEXT = [
    ("Tiny 3×3 cliff", {"bold": True, "size": 16}),
    ("α = 1: the world is deterministic, so each update can jump all the way to the new value (fastest)",
     {"size": 13}),
    ("γ = 1, all Q-values start at 0", {"size": 13}),
    ("1 iteration = update every square once, using the previous table", {"size": 13}),
    ("Green = iteration where the value stops changing", {"size": 13}),
]

# Q-learning convergence
slide = new_slide("Q-Learning: Watching the Q-Table Converge")
draw_mini_grid(slide, 0.6, 1.5, 0.62, set("SDEF"), RGBColor(0xFD, 0xD9, 0xB5))
add_text(slide, 0.5, 3.5, 3.1, 3.5, SETTINGS_TEXT + [
    ("Final path: S → D → E → F → G (4 steps, along the cliff)", {"size": 13, "bold": True}),
])
q_columns = list(range(len(Q_HISTORY)))
add_table(slide, 3.8, 1.5, [2.4] + [1.07] * len(q_columns), 0.4,
          ["Square → move"] + [f"iter {i}" for i in q_columns],
          convergence_rows(Q_HISTORY, q_columns, [
              ("F", "down", "F → down (goal)"),
              ("E", "right", "E → right"),
              ("D", "right", "D → right (edge)"),
              ("S", "up", "S → up"),
              ("D", "up", "D → up (safe)"),
              ("E", "down", "E → down (cliff)"),
          ]))
_, q_iter1_text = update(tiny_cliff.value(Q_HISTORY[1], "D", "right"), 1, Q_HISTORY[1][(1, 1)].max())
add_text(slide, 3.8, 4.45, 8.9, 2.9, [
    ("Q(s, a) ← Q(s, a) + α [ r + γ · maxₐ Q(s′, a) − Q(s, a) ],  α = 1, γ = 1",
     {"size": 17, "bold": True, "space": 4}),
    (f"Example, iteration 1 → 2:  Q(D, right) = {q_iter1_text}   (old Q(D, right) and maxₐ Q(E, a) "
     "from iteration 1)", {"size": 14}),
    ("The goal's information travels back one square per iteration (F, E, D, S); "
     "after iteration 5 every value is exactly −(steps to the goal).", {"size": 15}),
    (f"The cliff ({fmt(E_VALUES['down'])} = −100 + S's value) never spreads, because the max ignores it. "
     f"At D, right ({fmt(D_RIGHT)}) beats up ({fmt(D_UP)}), so Q-learning keeps the edge path.", {"size": 15}),
])

NEXT_MOVES = ["right", "down", "right", "right", "right", "right", "right"]


def add_fall_table(slide, sarsa):
    """Same 7 next moves for both algorithms; each row = one time the agent moves right from D."""
    rows, q = [], D_RIGHT
    rows.append([("start", None, True), ("—", None, False), ("—", None, False),
                 (fmt(q), None, True), (fmt(D_UP), None, False), ("right", None, False)])
    for k, move in enumerate(NEXT_MOVES, start=1):
        fell = move == "down"
        next_value = E_VALUES[move] if sarsa else max(E_VALUES.values())
        old = q
        q, calc_text = update(old, SARSA_ALPHA, next_value)
        changed = abs(q - old) > 1e-9
        better = "right" if q > D_UP else "up (safe)"
        rows.append([
            (str(k), None, True),
            ("down (random fall)" if fell else "right", LIGHT_RED if fell else None, fell),
            (calc_text, LIGHT_RED if fell and sarsa else None, False),
            (fmt(q), LIGHT_RED if changed else None, True),
            (fmt(D_UP), None, False),
            (better, LIGHT_GREEN if better != "right" else None, better != "right"),
        ])
    used = "Q(E, a′)" if sarsa else "maxₐ Q(E, a)"
    add_table(slide, 3.55, 1.45, [0.75, 1.6, 4.1, 1.05, 0.95, 1.05], 0.38,
              ["Update", "Next move a′", f"New Q(D, right) = Q + α [ r + γ · {used} − Q ]",
               "Q(D, right)", "Q(D, up)", "Better at D"],
              rows, size=12)


# Q-learning: same sequence of moves
slide = new_slide("Q-Learning: What Happens After a Fall")
draw_mini_grid(slide, 0.6, 1.5, 0.62, set("SDEF"), RGBColor(0xFD, 0xD9, 0xB5))
add_text(slide, 0.5, 3.5, 2.95, 3.6, [
    ("Same tiny grid", {"bold": True, "size": 16}),
    ("α = 0.5 here, to match the SARSA table", {"size": 13}),
    ("Each row = one time the agent moves right from D", {"size": 13}),
    ("Same next moves as the SARSA table, including the random fall", {"size": 13}),
    ("Q-learning's path: S → D → E → F → G (4 steps, along the cliff)",
     {"size": 13, "bold": True}),
])
add_fall_table(slide, sarsa=False)
add_text(slide, 3.55, 5.0, 9.5, 2.4, [
    ("Q(s, a) ← Q(s, a) + α [ r + γ · maxₐ Q(s′, a) − Q(s, a) ],  α = 0.5, γ = 1",
     {"size": 17, "bold": True, "space": 4}),
    (f"The agent still falls on update 2, but the equation uses E's best move (right, "
     f"{fmt(E_VALUES['right'])}), not the move it took. The bracket is −1 + 1 × ({fmt(E_VALUES['right'])}) "
     f"− ({fmt(D_RIGHT)}) = 0 on every row, so Q(D, right) never changes.", {"size": 15}),
    ("The fall never shows up in Q(D, right), so the edge keeps looking best and Q-learning "
     "stays on the shortest path.", {"size": 15}),
])

# SARSA walkthrough
_, right_text = update(D_RIGHT, SARSA_ALPHA, E_VALUES["right"])
_, fall_text = update(D_RIGHT, SARSA_ALPHA, E_VALUES["down"])
slide = new_slide("SARSA: How One Update Works")
add_text(slide, 0.6, 1.4, 6.9, 5.9, [
    ("Same tiny grid, values from the finished table (iteration 5); α = 0.5, γ = 1.",
     {"size": 14}),
    ("Q(s, a) ← Q(s, a) + α [ r + γ · Q(s′, a′) − Q(s, a) ]", {"size": 17, "bold": True}),
    (f"1. Same step: D → right, r = −1 → E. Old Q(D, right) = {fmt(D_RIGHT)}", {"size": 17}),
    ("2. Pick the next move a′ the way the agent really acts (ε-greedy, ε = 0.1): usually the best "
     "move (right), but 2.5% of the time a random down", {"size": 17}),
    ("3. Substitute Q(E, a′) for the move it actually takes:", {"size": 17}),
    (f"a′ = right, Q(E, right) = {fmt(E_VALUES['right'])}:", {"size": 16, "level": 1}),
    (f"Q(D, right) = {right_text}", {"size": 16, "level": 1, "bold": True}),
    (f"a′ = down, Q(E, down) = {fmt(E_VALUES['down'])}:", {"size": 16, "level": 1}),
    (f"Q(D, right) = {fall_text}", {"size": 16, "level": 1, "bold": True}),
    ("Result", {"bold": True, "size": 18}),
    ("A random fall gets written into the value of the square before the cliff. Q-learning would use "
     f"maxₐ Q(E, a) = {fmt(E_VALUES['right'])} either way, so it stays {fmt(D_RIGHT)}.", {"size": 16}),
])
slide.shapes.add_picture(str(FIGURES / "walkthrough_sarsa.png"), Inches(7.7), Inches(1.4), width=Inches(5.2))

# SARSA: a few updates in a row
slide = new_slide("SARSA: What Happens After a Fall")
draw_mini_grid(slide, 0.6, 1.5, 0.62, set("SDABCF"), RGBColor(0xCF, 0xE3, 0xF5))
add_text(slide, 0.5, 3.5, 2.95, 3.6, [
    ("Same tiny grid", {"bold": True, "size": 16}),
    ("α = 0.5: each update moves Q halfway to the new value", {"size": 13}),
    ("Each row = one time the agent moves right from D", {"size": 13}),
    (f"D → up never passes the cliff, so its value stays at {fmt(D_UP)}", {"size": 13}),
    ("SARSA's path: S → D → A → B → C → F → G (6 steps, away from the cliff)",
     {"size": 13, "bold": True}),
])
add_fall_table(slide, sarsa=True)
add_text(slide, 3.55, 5.0, 9.5, 2.4, [
    ("Q(s, a) ← Q(s, a) + α [ r + γ · Q(s′, a′) − Q(s, a) ],  α = 0.5, γ = 1, a′ = the move actually taken",
     {"size": 16, "bold": True, "space": 4}),
    (f"On the fall, the equation uses the cliff move's value ({fmt(E_VALUES['down'])}), so the bracket is "
     f"−1 + 1 × ({fmt(E_VALUES['down'])}) − ({fmt(D_RIGHT)}) = {fmt(-1 + E_VALUES['down'] - D_RIGHT)} and the value "
     "drops halfway. It takes about 5 normal updates to recover; meanwhile up looks better.", {"size": 15}),
    ("Falls keep happening at every square next to the cliff, so SARSA learns to stay away from the edge. "
     "Q-learning's equation always uses the best move, so a fall never shows up in its table.", {"size": 15}),
])

# Why the paths differ + core reproduction
slide = new_slide("Expected Result: Shortest Path vs. Safest Path")
add_text(slide, 0.6, 1.4, 5.6, 5.8, [
    ("Q-learning: edge path, 13 steps", {"bold": True, "size": 19}),
    ("Optimal if it never makes a mistake", {"size": 17}),
    ("~11 steps next to the cliff; a random 'down' costs −100", {"size": 17}),
    ("SARSA: safe path, 17 steps", {"bold": True, "size": 19}),
    ("Best path given that it keeps exploring", {"size": 17}),
    ("Random moves only cost an extra step or two", {"size": 17}),
    ("Core reproduction (Sutton & Barto Fig. 6.4)", {"bold": True, "size": 19}),
    ("CliffWalking-v1, α = 0.5, γ = 1, ε = 0.1, 500 episodes, 50 seeds", {"size": 17}),
    ("Metric: sum of rewards per episode", {"size": 17}),
])
add_text(slide, 6.5, 1.4, 6.4, 0.5, [
    ("Expected result (Sutton & Barto Fig. 6.4)", {"bold": True, "size": 20}),
])
add_table(slide, 6.5, 2.0, [1.5, 2.1, 0.9, 1.9], 0.6,
          ["Algorithm", "Path", "Steps", "Reward / episode (training)"],
          [[("SARSA", None, True), ("Safe, along the top", None, False), ("17", None, False),
            ("≈ −25", LIGHT_GREEN, True)],
           [("Q-learning", None, True), ("Cliff edge", None, False), ("13", None, False),
            ("≈ −50", None, True)]], size=15)
add_text(slide, 6.5, 4.0, 6.4, 2.5, [
    ("Success criterion", {"bold": True, "size": 18}),
    ("Reproduction succeeds if SARSA's training reward settles clearly above Q-learning's.",
     {"size": 17}),
])

# Uses of each
slide = new_slide("When to Use Each")
add_text(slide, 0.6, 1.4, 6.0, 5.8, [
    ("Q-learning (off-policy)", {"bold": True, "size": 22}),
    ("Use when mistakes during training are cheap and you act greedily afterward", {"size": 17, "bold": True}),
    ("Game AI and simulators: train in simulation, deploy the best policy (DQN on Atari)", {"size": 17}),
    ("Learning from logged data: past decisions, other agents' or humans' experience", {"size": 17}),
    ("Why SARSA fails here", {"bold": True, "size": 17}),
    ("It learns the value of the policy that generated the data, so it can't learn the optimal "
     "policy from someone else's experience, and it settles for a more cautious, longer route.", {"size": 17}),
])
add_text(slide, 6.9, 1.4, 6.0, 5.8, [
    ("SARSA (on-policy)", {"bold": True, "size": 22}),
    ("Use when the agent learns while acting and mistakes are costly", {"size": 17, "bold": True}),
    ("Robots learning on real hardware near hazards (stairs, edges, people)", {"size": 17}),
    ("Live systems that must keep exploring: energy/HVAC control, trading with real money", {"size": 17}),
    ("Why Q-learning fails here", {"bold": True, "size": 17}),
    ("It plans as if it will never make a mistake, so it takes risky actions while still exploring. "
     "In Sutton & Barto's experiment: about −50 vs. −25 reward per episode.", {"size": 17}),
])

# Extension + prediction
slide = new_slide("Extension: How Much Does Exploration Matter?")
add_text(slide, 0.6, 1.4, 12.2, 5.8, [
    ("Change", {"bold": True}),
    ("Sweep the exploration rate ε ∈ {0, 0.05, 0.1, 0.2}; keep α, γ, episodes and seeds fixed.", {"size": 20}),
    ("Research question", {"bold": True}),
    ("We want to investigate whether changing ε affects the reward gap between SARSA and Q-learning, "
     "because the two algorithms differ only in how they account for exploratory moves.", {"size": 20}),
    ("Prediction (before running)", {"bold": True}),
    ("The gap grows as ε increases: more random moves make the cliff-edge path riskier for Q-learning, "
     "while SARSA shifts to paths farther from the edge.", {"size": 20}),
    ("At ε = 0 both should learn the same shortest path and score the same.", {"size": 20}),
    ("Evaluation", {"bold": True}),
    ("Reward during training (with exploration) and greedy-policy reward (ε = 0 at test time), averaged over 50 seeds.", {"size": 20}),
])

# Resources, feasibility, backup
slide = new_slide("Implementation, Feasibility and Backup")
gif = slide.shapes.add_picture(str(FIGURES / "cliff_walking.gif"), Inches(8.3), Inches(1.5), width=Inches(4.6))
gif.click_action.hyperlink.address = GYMNASIUM_URL
add_text(slide, 8.3, 1.5 + gif.height / 914400 + 0.05, 4.6, 0.5, [
    ("Gymnasium CliffWalking-v1 (click for the docs)", {"size": 13}),
]).text_frame.paragraphs[0].runs[0].hyperlink.address = GYMNASIUM_URL
add_text(slide, 0.6, 1.4, 7.4, 5.9, [
    ("Resources", {"bold": True, "size": 18}),
    ("Python, Gymnasium (CliffWalking-v1), NumPy, Matplotlib — tabular Q-learning and SARSA, no neural networks.", {"size": 15}),
    ("AI tools will be leveraged for implementation, debugging and plotting; update rules and results "
     "will be verified against Sutton & Barto Ch. 6.", {"size": 15}),
    ("AI was used to create the worked-example Q-tables on the tiny 3×3 grid (slides 4–8 and the appendix); every value "
     "follows from the update equations shown and can be checked by hand.", {"size": 15}),
    ("Compute", {"bold": True, "size": 18}),
    ("Laptop CPU only. Core reproduction: ~1 minute for 50 seeds × 2 algorithms. Full ε sweep: ~5 minutes.", {"size": 15}),
    ("Backup plan", {"bold": True, "size": 18}),
    ("Noisy results → more seeds and longer averaging windows.", {"size": 15}),
    ("Unexpected behavior → test on a tiny hand-checkable grid, or switch to deterministic FrozenLake.", {"size": 15}),
    ("Additional extensions if time allows: cliff penalty size, learning rate α, or a slippery (stochastic) grid.", {"size": 15}),
])

# Appendix: full converged Q-learning table
slide = new_slide("Appendix: Full Converged Q-Table (Q-Learning, Tiny Cliff)")


def full_table_rows(q):
    rows = []
    for r, c in tiny_cliff.STATES:
        values = q[(r, c)]
        best = values.max()
        rows.append([(tiny_cliff.NAMES[r][c], None, True)] + [
            (fmt(v), LIGHT_GREEN if abs(v - best) < 1e-9 else None, abs(v - best) < 1e-9)
            for v in values])
    return rows


draw_mini_grid(slide, 0.9, 1.6, 0.8, set("SDEF"), RGBColor(0xFD, 0xD9, 0xB5))
add_text(slide, 0.8, 4.2, 3.0, 2.5, [
    ("Green = best move in each square. Following green from S gives the path S → D → E → F → G.",
     {"size": 14}),
])
add_table(slide, 4.6, 1.6, [1.3] + [1.6] * 4, 0.55, ["Square"] + tiny_cliff.ACTIONS,
          full_table_rows(Q_FINAL), size=16)



def load_notes():
    """Speaker notes come from the "## Slide N: ..." sections of docs/proposal-notes.md."""
    notes, current = {}, None
    for line in NOTES.read_text().splitlines():
        match = re.match(r"## Slide (\d+):", line)
        if match:
            current = int(match.group(1))
            notes[current] = []
        elif line.startswith("## "):
            current = None
        elif current is not None:
            notes[current].append(line.replace("**", "").replace("*", ""))
    return {n: "\n".join(lines).strip() for n, lines in notes.items()}


notes = load_notes()
assert sorted(notes) == list(range(1, len(prs.slides) + 1)), "notes sections don't match the slides"
for n, slide in enumerate(prs.slides, start=1):
    slide.notes_slide.notes_text_frame.text = notes[n]

prs.save(OUT)
print(f"Wrote {OUT}")
