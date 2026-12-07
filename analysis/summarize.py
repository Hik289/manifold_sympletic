"""Print the main result tables of the paper as Markdown from the run records.

usage: python summarize.py
"""
from catalog import FLOOR, METHODS, ROWNAME, STRESS_COLS, TEACHER_LABELS, metric
from results import best_runs, finite


def fmt(v):
    if v is None or not finite(v):
        return "div."
    if v < FLOOR:
        return "<1e-13"
    return f"{v:.1e}"


def table(title, kind, cols, rows, get):
    B = best_runs(kind)
    print(f"\n### {title}\n")
    print("| Method | " + " | ".join(c for _, c in cols) + " |")
    print("| :-- | " + " | ".join(":--:" for _ in cols) + " |")
    for m in rows:
        cells = [fmt(get(B.get((s, m)))) for s, _ in cols]
        name = f"**{ROWNAME[m]}**" if m == "ours" else ROWNAME[m]
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    table("Mass-spring chains, exact data: relative error of the learned map (energy norm)", "teacher0",
          TEACHER_LABELS, METHODS, lambda r: metric(r, "eparam"))
    table("Squeezed canonical coordinates: relative error of the learned map", "stress0", STRESS_COLS, METHODS,
          lambda r: metric(r, "eparam"))
