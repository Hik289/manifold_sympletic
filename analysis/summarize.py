"""Print the main result tables of the paper as Markdown from the run records.

usage: python summarize.py
"""
import math

import nonlinear as NL
from catalog import FLOOR, METHODS, ROWNAME, STRESS_COLS, TEACHER_LABELS, metric
from results import best_runs, finite, require


def fmt(v):
    if v is None or not finite(v):
        return "div."
    if v < FLOOR:
        return "<1e-13"
    return f"{v:.1e}"


def table(title, kind, cols, rows, get):
    if not require(kind, title):
        return
    B = best_runs(kind)
    print(f"\n### {title}\n")
    print("| Method | " + " | ".join(c for _, c in cols) + " |")
    print("| :-- | " + " | ".join(":--:" for _ in cols) + " |")
    for m in rows:
        cells = [fmt(get(B.get((s, m)))) for s, _ in cols]
        name = f"**{ROWNAME[m]}**" if m == "ours" else ROWNAME[m]
        print(f"| {name} | " + " | ".join(cells) + " |")


def sympnet_table(title, kind, systems, squeezes):
    """Relative test error of the selected run for every system and squeeze, and the best baseline / ours."""
    if not require(kind, title):
        return
    T = NL.table(kind, systems, squeezes)
    cols = [(sy, s) for sy in systems for s in squeezes]
    print(f"\n### {title}\n")
    print("| Method | " + " | ".join(f"{sy}, s={s}" for sy, s in cols) + " |")
    print("| :-- | " + " | ".join(":--:" for _ in cols) + " |")
    for m in NL.METHODS:
        cells = [f"{T[(sy, s, m)][0]:.1e}" if math.isfinite(T[(sy, s, m)][0]) else "div." for sy, s in cols]
        name = f"**{ROWNAME[m]}**" if m == "ours" else ROWNAME[m]
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("| Best baseline / ours | " + " | ".join(f"{NL.ratio(T, sy, s):.2f}" for sy, s in cols) + " |")


if __name__ == "__main__":
    table("Mass-spring chains, exact data: relative error of the learned map (energy norm)", "teacher0",
          TEACHER_LABELS, METHODS, lambda r: metric(r, "eparam"))
    table("Squeezed canonical coordinates: relative error of the learned map", "stress0", STRESS_COLS, METHODS,
          lambda r: metric(r, "eparam"))
    sympnet_table("SympNets on nonlinear lattices in squeezed coordinates: relative test error", "latsq",
                  NL.LATTICES, [0, 1, 2, 3])
    sympnet_table("SympNets on classical systems in squeezed coordinates: relative test error", "classic",
                  NL.CLASSIC, [0, 2, 3])
