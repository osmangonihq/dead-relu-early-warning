"""Advanced module architecture v2 with data sources, units, early-warning branch, legend."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "plots"

BLUE = "#a8d3f0"; BLUE_E = "#2c5f8a"
GREEN = "#c7e5c0"; GREEN_E = "#3a7d3a"
ORANGE = "#f8d9b0"; ORANGE_E = "#c77b28"
PURPLE = "#dcc6ec"; PURPLE_E = "#6a3d9a"
RED = "#b22222"
GREY = "#e8e8e8"; GREY_E = "#777777"
YELLOW = "#fff2cc"; YELLOW_E = "#b8860b"


def box(ax, x, y, w, h, text, fc, ec, fs=8, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                       facecolor=fc, edgecolor=ec, linewidth=1.2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal")
    return p


def arrow(ax, x1, y1, x2, y2, color="#444444", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=10, linewidth=lw,
                                 color=color, linestyle=ls))


def build():
    fig, ax = plt.subplots(figsize=(13.6, 8.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.4)
    ax.axis("off")

    # ---- data sources column ----
    ax.text(1.0, 8.2, "Data sources (seed 1000+s)", fontsize=9.5,
            ha="center", weight="bold")
    sources = ["quadratic", "sine", "abs", "diabetes", "breast\ncancer", "wine"]
    ys = [7.15, 6.73, 6.31, 5.89, 5.47, 5.05]
    for s, y in zip(sources, ys):
        box(ax, 0.25, y - 0.18, 1.5, 0.4, s, BLUE, BLUE_E, fs=7.5)

    # ---- four unit rows ----
    ax.text(4.55, 8.2, "Four from-scratch laboratory units", fontsize=9.5,
            ha="center", weight="bold")
    units = [
        (7.1, "Unit 1\nOLS + ridge"),
        (6.05, "Unit 2\nLogistic / SVM"),
        (5.0, "Unit 3\nSoftmax"),
        (3.95, "Unit 4\n1-8-1 ReLU"),
    ]
    for y, name in units:
        box(ax, 2.4, y, 1.5, 0.8, name, BLUE, BLUE_E, fs=8, bold=True)
        box(ax, 4.1, y + 0.06, 0.95, 0.34, "Loss", GREEN, GREEN_E, fs=7)
        box(ax, 4.1, y - 0.42, 0.95, 0.34, "Grad", GREEN, GREEN_E, fs=7)
        box(ax, 5.25, y - 0.18, 1.0, 0.58, "Update", GREEN, GREEN_E, fs=7.5)
        arrow(ax, 3.93, y + 0.4, 4.1, y + 0.23)
        arrow(ax, 3.93, y + 0.4, 4.1, y - 0.25)
        arrow(ax, 5.07, y + 0.23, 5.25, y + 0.11)
        arrow(ax, 5.07, y - 0.25, 5.25, y + 0.11)
        arrow(ax, 1.83, y + 0.4, 2.4, y + 0.4)

    # ---- shared core ----
    box(ax, 6.65, 4.0, 1.5, 3.55,
        "Shared\nNumPy\nCore\n\nloss\n->\ngradient\n->\nupdate",
        GREEN, GREEN_E, fs=9, bold=True)
    for y, name in units:
        arrow(ax, 6.27, y + 0.11, 6.65, y + 0.55)

    # ---- early-warning branch ----
    ax.text(10.35, 8.2, "Early-warning branch (first 50 steps)",
            fontsize=9.5, ha="center", weight="bold")
    box(ax, 8.5, 6.6, 1.75, 0.95,
        "Per-unit feature\nlogger (50 steps)\nmargin | active\ngrad | drift",
        ORANGE, ORANGE_E, fs=7.5, bold=True)
    arrow(ax, 8.15, 7.05, 8.5, 7.05)

    box(ax, 10.55, 6.6, 1.6, 0.95, "Logistic death\npredictor\nAUC 0.979",
        PURPLE, PURPLE_E, fs=8, bold=True)
    arrow(ax, 10.25, 7.05, 10.55, 7.05)

    box(ax, 12.45, 6.6, 1.3, 0.95, "Early\nwarning\np > 0.5",
        ORANGE, ORANGE_E, fs=8, bold=True)
    arrow(ax, 12.15, 7.05, 12.45, 7.05)

    box(ax, 12.45, 5.15, 1.3, 0.8, "Re-initialise\nor repair\nunit",
        PURPLE, PURPLE_E, fs=7.5)
    arrow(ax, 13.1, 6.6, 13.1, 5.95, color=RED, lw=1.4, ls="--")
    arrow(ax, 12.45, 5.55, 8.65, 3.55, color=RED, lw=1.4, ls="--")
    ax.text(10.4, 4.35, "repaired unit re-enters training", fontsize=7.5,
            color=RED, ha="center", style="italic")

    box(ax, 8.5, 3.3, 1.75, 0.8, "Repaired\n1-8-1 network\nMSE 0.097",
        GREY, GREY_E, fs=7.5)

    # ---- evaluation and outputs ----
    box(ax, 10.55, 3.3, 1.6, 0.8,
        "Evaluation\nbootstrap 0.75\nMann-Whitney", YELLOW, YELLOW_E, fs=7.5)
    arrow(ax, 10.25, 3.7, 10.55, 3.7)
    box(ax, 12.45, 3.3, 1.3, 0.8,
        "Outputs\nfigures, tables,\nJSON records", GREY, GREY_E, fs=7.5)
    arrow(ax, 12.15, 3.7, 12.45, 3.7)
    box(ax, 12.45, 2.1, 1.3, 0.8, "Reports\nDOCX / PDF", BLUE, BLUE_E, fs=7.5)
    arrow(ax, 13.1, 3.3, 13.1, 2.9)

    # ---- checkpoints note ----
    box(ax, 2.4, 2.85, 4.85, 0.45,
        "Numerical checkpoints: log 2 | log 3 | gradients | forward example",
        YELLOW, YELLOW_E, fs=7.5)

    # ---- legend ----
    ax.text(0.25, 1.62, "Legend", fontsize=9, weight="bold")
    legend_items = [
        (BLUE, BLUE_E, "Unit / Data"),
        (GREEN, GREEN_E, "Loss / Update"),
        (ORANGE, ORANGE_E, "Logger / Warning"),
        (PURPLE, PURPLE_E, "Predictor / Repair"),
        (YELLOW, YELLOW_E, "Checkpoint / Eval."),
        (GREY, GREY_E, "Outputs"),
    ]
    x = 1.3
    for fc, ec, name in legend_items:
        box(ax, x, 1.3, 0.5, 0.36, "", fc, ec)
        ax.text(x + 0.6, 1.48, name, fontsize=7.5, va="center")
        x += 2.1

    ax.add_patch(FancyBboxPatch((0.12, 2.62), 13.7, 5.95,
                 boxstyle="round,pad=0.02", fill=False,
                 edgecolor="#5a7fa0", linewidth=1.2, linestyle="--"))

    fig.savefig(PLOTS / "icecer_architecture.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote plots/icecer_architecture.png")


if __name__ == "__main__":
    build()
