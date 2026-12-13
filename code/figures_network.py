"""Advanced 1-8-1 network diagram v2 with forward/backward passes and early-warning."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle


ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "plots"

GREEN = "#c7e5c0"; GREEN_E = "#3a7d3a"
RED = "#b22222"
ORANGE = "#f8d9b0"; ORANGE_E = "#c77b28"
PURPLE = "#dcc6ec"; PURPLE_E = "#6a3d9a"
BLUE = "#a8d3f0"; BLUE_E = "#2c5f8a"
GREY = "#d9d9d9"; GREY_E = "#888888"
YELLOW = "#fff2cc"; YELLOW_E = "#b8860b"


def box(ax, x, y, w, h, text, fc, ec, fs=8, bold=False, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                       facecolor=fc, edgecolor=ec, linewidth=1.2, linestyle=ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal")
    return p


def arrow(ax, x1, y1, x2, y2, color="#444444", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=10, linewidth=lw,
                                 color=color, linestyle=ls))


def build():
    fig, ax = plt.subplots(figsize=(12.5, 9.2))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    # ---- section titles ----
    ax.text(6.25, 9.0, "Forward pass", fontsize=10.5, ha="center",
            weight="bold", color=GREEN_E)

    # ---- input ----
    ax.add_patch(Circle((0.9, 7.9), 0.26, facecolor=BLUE, edgecolor=BLUE_E, linewidth=1.4))
    ax.text(0.9, 7.9, "x", ha="center", va="center", fontsize=11)
    ax.text(0.9, 8.35, "input", ha="center", fontsize=9)

    # ---- hidden units ----
    ys = [8.55 - j * 0.62 for j in range(8)]
    dead = {1, 5}
    for j, y in enumerate(ys):
        is_dead = (j + 1) in dead
        fc = GREY if is_dead else GREEN
        ec = GREY_E if is_dead else GREEN_E
        ax.add_patch(Circle((5.3, y), 0.22, facecolor=fc, edgecolor=ec,
                            linewidth=1.4, linestyle="--" if is_dead else "-"))
        label = f"$h_{{{j+1}}}$" + ("  dead" if is_dead else "")
        ax.text(5.68, y, label, va="center", fontsize=9,
                color="#999999" if is_dead else "#222222")
        arrow(ax, 1.18, 7.9, 5.05, y, color="#aaaaaa", lw=0.8)

    ax.add_patch(Circle((9.3, 7.9), 0.26, facecolor="#f3e6f3",
                        edgecolor="#7a3d9a", linewidth=1.4))
    ax.text(9.3, 7.9, r"$\hat y$", ha="center", va="center", fontsize=11)
    for y in ys:
        arrow(ax, 5.54, y, 9.0, 7.9, color="#444444", lw=0.9)

    ax.text(3.1, 9.15, r"$W^{(1)}\in\mathbb{R}^{8\times1},\; b^{(1)}\in\mathbb{R}^{8}$",
            ha="center", fontsize=9.5)
    ax.text(7.4, 9.15, r"$W^{(2)}\in\mathbb{R}^{1\times8},\; b^{(2)}\in\mathbb{R}$",
            ha="center", fontsize=9.5)

    # ---- loss box ----
    box(ax, 11.0, 7.5, 1.35, 0.8, "Loss\nL = (1/2n)\n$\\sum(\\hat y-y)^2$",
        GREEN, GREEN_E, fs=7.5, bold=True)
    arrow(ax, 9.58, 7.9, 11.0, 7.9)

    # ---- backward pass ----
    box(ax, 0.35, 3.95, 3.4, 1.9,
        "$\\delta^{(2)} = \\hat y - y$\n\n"
        "$\\delta^{(1)} = (W^{(2)})^\\top\\delta^{(2)}$\n"
        "$\\odot\\; ReLU'(z^{(1)})$\n\n"
        "grad: $\\delta^{(2)}(h^{(1)})^\\top$, $\\delta^{(1)}x^\\top$",
        "#fbe4e4", RED, fs=8.5)
    arrow(ax, 3.75, 5.1, 5.05, 5.9, color=RED, lw=1.4)
    ax.text(4.5, 5.85, r"$\delta^{(1)}$", color=RED, fontsize=11)
    arrow(ax, 10.5, 7.5, 6.6, 6.2, color=RED, lw=1.4)
    ax.text(8.6, 7.1, r"$\delta^{(2)}$", color=RED, fontsize=11)

    box(ax, 0.35, 2.65, 3.4, 1.0,
        "Dead units: $ReLU'(z)=0$\nso grad = 0 for\nincoming w and b",
        GREY, GREY_E, fs=8)
    arrow(ax, 2.0, 3.95, 2.0, 3.65, color=GREY_E, lw=1.2)

    # ---- optimizer state and early warning ----
    box(ax, 7.6, 4.05, 4.55, 1.65,
        "Optimizer state (moments survive death)\n"
        "momentum: drift = mu/(1-mu) * nu\n"
        "Adam: drift ~ eta * m/sqrt(v) * rho/(1-rho)\n"
        "rho = 0.90 -> up to ~ 65 eta of motion\n"
        "a dead unit can revive",
        ORANGE, ORANGE_E, fs=8)
    arrow(ax, 10.5, 6.8, 9.9, 6.2, color=RED, lw=1.2, ls="--")

    box(ax, 7.6, 2.9, 4.55, 1.15,
        "Early-warning logger (first 50 steps)\n"
        "margin | active fraction | gradients | drift\n"
        "-> logistic death predictor (AUC 0.979)\n"
        "-> flag dying units before they are lost",
        PURPLE, PURPLE_E, fs=8, bold=True)
    arrow(ax, 9.9, 4.55, 9.9, 4.05, color=PURPLE_E, lw=1.3, ls="--")
    ax.text(10.05, 4.3, "repair", fontsize=8, color=PURPLE_E)

    # ---- legend ----
    ax.text(0.35, 1.95, "Legend", fontsize=9, weight="bold")
    legend_items = [
        (GREEN, GREEN_E, "alive unit / forward"),
        (GREY, GREY_E, "dead unit"),
        ("#fbe4e4", RED, "backward pass"),
        (ORANGE, ORANGE_E, "optimizer state"),
        (PURPLE, PURPLE_E, "early warning"),
    ]
    x = 1.35
    for fc, ec, name in legend_items:
        box(ax, x, 1.6, 0.5, 0.36, "", fc, ec)
        ax.text(x + 0.6, 1.78, name, fontsize=7.5, va="center")
        x += 2.05

    fig.savefig(PLOTS / "unified_arch_mlp.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote plots/unified_arch_mlp.png")


if __name__ == "__main__":
    build()
