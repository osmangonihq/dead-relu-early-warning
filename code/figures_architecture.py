"""Top-tier architecture figures: system pipeline and network internals."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "plots"

# palette (soft fills, dark strokes) used consistently across both figures
C = {
    "data":   ("#e8f1fa", "#2b5f8a"),
    "unit":   ("#dbeafe", "#1e40af"),
    "core":   ("#dcfce7", "#166534"),
    "warn":   ("#fef3c7", "#b45309"),
    "pred":   ("#ede9fe", "#5b21b6"),
    "out":    ("#f3f4f6", "#374151"),
    "dead":   ("#e5e7eb", "#9ca3af"),
    "loss":   ("#fee2e2", "#b91c1c"),
}
FS_TITLE = 11
FS_BOX = 8.2
FS_SMALL = 7.0
FS_MATH = 7.6


def box(ax, x, y, w, h, lines, kind="unit", fs=FS_BOX, bold_first=False,
        ls="-", lw=1.1, alpha=1.0, radius=0.035):
    fc, ec = C[kind]
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
                       alpha=alpha, zorder=2)
    ax.add_patch(p)
    if isinstance(lines, str):
        lines = [lines]
    n = len(lines)
    step = h / (n + 0.6)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h - (i + 0.75) * step, t, ha="center", va="center",
                fontsize=fs, zorder=3,
                fontweight="bold" if (i == 0 and bold_first) else "normal")
    return p


def arrow(ax, p0, p1, color="#334155", lw=1.1, ls="-", rad=0.0, z=1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


def legend(ax, x, y, items, ncol=None):
    ncol = ncol or len(items)
    w = 0.55
    gap = 2.62
    for i, (kind, label) in enumerate(items):
        xx = x + i * gap
        fc, ec = C[kind]
        ax.add_patch(Rectangle((xx, y), w, 0.28, facecolor=fc, edgecolor=ec,
                               linewidth=1.0, zorder=2))
        ax.text(xx + w + 0.12, y + 0.14, label, va="center", fontsize=FS_SMALL)


# ---------------------------------------------------------------------------
# Figure 1: system architecture
# ---------------------------------------------------------------------------
def system():
    fig, ax = plt.subplots(figsize=(15.5, 9.4))
    ax.set_xlim(0, 15.5); ax.set_ylim(0, 9.4); ax.axis("off")

    ax.text(0.25, 9.12, "(a)  Data, units and shared core", fontsize=FS_TITLE,
            weight="bold", ha="left")
    ax.text(8.55, 9.12, "(b)  Early-warning and repair loop", fontsize=FS_TITLE,
            weight="bold", ha="left")

    # ---------------- data column ----------------
    ax.text(1.15, 8.62, "Data sources", fontsize=9.2, weight="bold", ha="center")
    ax.text(1.15, 8.34, r"$n=84$, seed $1000{+}s$", fontsize=FS_SMALL, ha="center",
            color="#475569")
    data = [
        ("quadratic", r"$84\times1$"),
        ("sine", r"$84\times1$"),
        ("abs", r"$84\times1$"),
        ("diabetes", r"$309\times10$"),
        ("wine", r"$124\times13$"),
        ("breast cancer", r"$398\times30$"),
    ]
    for i, (nm, shp) in enumerate(data):
        y = 7.62 - i * 0.62
        box(ax, 0.22, y, 1.62, 0.5, [nm, shp], kind="data", fs=FS_SMALL, bold_first=True)
        arrow(ax, (1.84, y + 0.25), (2.18, y + 0.25))

    # ---------------- unit column ----------------
    units = [
        (7.45, "Unit 1  ·  OLS / ridge", r"$\theta\in\mathbb{R}^{41}$",
         r"$L=\frac{1}{2n}\|y-X\theta\|^2+\lambda\|\theta\|^2$"),
        (6.05, "Unit 2  ·  logistic / SVM", r"$w\in\mathbb{R}^{d},\ b\in\mathbb{R}$",
         r"$L=-\frac{1}{n}\sum_i y_i\log p_i+(1-y_i)\log(1-p_i)$"),
        (4.65, "Unit 3  ·  softmax", r"$W\in\mathbb{R}^{3\times d},\ b\in\mathbb{R}^{3}$",
         r"$L=-\frac{1}{n}\sum_i\sum_k y_{ik}\log h_{ik}$"),
        (3.25, "Unit 4  ·  1-8-1 ReLU", r"$W^{(1)}\in\mathbb{R}^{8\times d},\ W^{(2)}\in\mathbb{R}^{1\times8}$",
         r"$L=\frac{1}{2n}\sum_i(\hat y_i-y_i)^2$"),
    ]
    for y, name, par, loss in units:
        box(ax, 2.18, y, 2.05, 1.18, [], kind="unit")
        ax.text(3.205, y + 0.97, name, ha="center", fontsize=8.0, weight="bold")
        ax.text(3.205, y + 0.66, par, ha="center", fontsize=FS_MATH)
        ax.text(3.205, y + 0.30, loss, ha="center", fontsize=6.5)
        arrow(ax, (4.23, y + 0.59), (4.55, y + 0.59))

    # ---------------- shared core ----------------
    box(ax, 4.55, 3.05, 1.55, 5.55, [], kind="core", lw=1.4)
    ax.text(5.33, 8.22, "Shared", ha="center", fontsize=9.0, weight="bold")
    ax.text(5.33, 8.00, "NumPy core", ha="center", fontsize=9.0, weight="bold")
    stages = [
        (7.05, "forward", r"$\hat y=f_\theta(x)$"),
        (6.05, "loss", r"$L(\hat y,y)$"),
        (5.05, "gradient", r"$\nabla_\theta L$"),
        (4.05, "update", r"$\theta\leftarrow\theta-\eta\nabla_\theta L$"),
        (3.20, "checkpoint", r"$L_0=\log 2,\ \log 3$"),
    ]
    for y, nm, expr in stages:
        box(ax, 4.72, y, 1.22, 0.62, [nm], kind="core", fs=FS_SMALL, bold_first=True)
        ax.text(5.33, y + 0.16, expr, ha="center", fontsize=6.8)
    for y, *_ in stages[:-1]:
        arrow(ax, (5.33, y), (5.33, y - 0.30), lw=0.9)
    for y, *_rest in units:
        arrow(ax, (4.55, y + 0.59), (4.72, min(7.36, max(3.36, y + 0.3))), lw=0.9)

    # ---------------- evaluation / outputs ----------------
    box(ax, 6.55, 2.35, 1.85, 0.78,
        ["Evaluation", r"bootstrap $P(A{>}B){>}0.75$", "Mann–Whitney"], kind="warn",
        fs=FS_SMALL, bold_first=True)
    arrow(ax, (6.10, 4.05), (6.55, 2.95), lw=0.9, rad=-0.15)
    box(ax, 6.55, 1.35, 1.85, 0.78,
        ["Artifacts", "figures · tables", "per-run JSON"], kind="out",
        fs=FS_SMALL, bold_first=True)
    arrow(ax, (7.47, 2.35), (7.47, 2.13), lw=0.9)

    # ---------------- early-warning branch ----------------
    box(ax, 8.72, 6.05, 1.95, 1.60, [], kind="warn", lw=1.2)
    ax.text(9.70, 7.44, "Per-unit logger", ha="center", fontsize=8.2, weight="bold")
    ax.text(9.70, 7.24, r"$K=50$ steps, $\phi_j\in\mathbb{R}^{9}$", ha="center", fontsize=6.8)
    feats = [r"margin $m_j=\min_i z_{ij}$", r"active fraction $\alpha_j$",
             r"$|w_j|,\ |b_j|$", r"$|\nabla w_j|,\ |\nabla b_j|$",
             r"drift $\Delta m_j$"]
    for i, f in enumerate(feats):
        ax.text(9.70, 7.02 - i * 0.19, f, ha="center", fontsize=6.4)
    arrow(ax, (6.72, 6.05), (8.72, 6.85), lw=1.0, rad=-0.12)

    box(ax, 11.05, 6.55, 1.75, 0.95,
        ["Logistic detector", r"$p_j=\sigma(\beta^\top\phi_j)$"], kind="pred",
        fs=8.0, bold_first=True)
    arrow(ax, (10.67, 6.85), (11.05, 6.85), lw=1.0)
    ax.text(12.05, 7.68, r"AUC $0.979$", fontsize=7.2, ha="center", color="#5b21b6")
    ax.text(12.05, 7.50, r"(digits: $1.000$)", fontsize=6.4, ha="center", color="#5b21b6")

    box(ax, 13.10, 6.55, 1.15, 0.95, ["Threshold", r"$p_j>0.5$"], kind="warn",
        fs=FS_SMALL, bold_first=True)
    arrow(ax, (12.80, 7.02), (13.10, 7.02), lw=1.0)

    box(ax, 13.10, 5.15, 1.15, 0.95, ["Repair", "re-init", r"$w_j,b_j$"], kind="pred",
        fs=FS_SMALL, bold_first=True)
    arrow(ax, (13.68, 6.55), (13.68, 6.10), lw=1.2, color="#b91c1c", ls="--")
    arrow(ax, (13.10, 5.62), (6.10, 4.10), lw=1.3, color="#b91c1c", ls="--", rad=0.10)
    ax.text(9.35, 4.98, "repaired unit re-enters training", fontsize=7.0,
            color="#b91c1c", style="italic", ha="center")

    # ---------------- capacity panel ----------------
    box(ax, 8.72, 2.35, 5.53, 2.55, [], kind="out", lw=1.0, ls=":")
    ax.text(11.48, 4.70, "Capacity threshold (Sec. V-J)", fontsize=8.4,
            weight="bold", ha="center")
    bars = [("width 2", 0.528, 0.313), ("width 3", 0.699, 0.411),
            ("width 4", 0.802, 0.547), ("width 8", 0.944, 0.865)]
    for i, (lab, rep, ctrl) in enumerate(bars):
        x0 = 9.05 + i * 1.32
        ax.add_patch(Rectangle((x0, 2.65), 0.34, ctrl * 1.35, facecolor="#cbd5e1",
                               edgecolor="#64748b", lw=0.8, zorder=2))
        ax.add_patch(Rectangle((x0 + 0.36, 2.65), 0.34, rep * 1.35, facecolor="#bbf7d0",
                               edgecolor="#166534", lw=0.8, zorder=2))
        ax.text(x0 + 0.35, 2.52, lab, ha="center", fontsize=6.6)
        ax.text(x0 + 0.35, 2.65 + rep * 1.35 + 0.07, f"{rep*100:.0f}", ha="center",
                fontsize=6.4, color="#166534")
    ax.text(9.05, 4.42, "control", fontsize=6.4, color="#64748b")
    ax.text(9.72, 4.42, "repaired", fontsize=6.4, color="#166534")
    ax.text(11.48, 2.40, "test accuracy (%) on handwritten digits", fontsize=6.4,
            ha="center", color="#475569")

    legend(ax, 0.25, 0.62,
           [("data", "data"), ("unit", "model unit"), ("core", "loss / grad / update"),
            ("warn", "logging / decision"), ("pred", "predictor / repair"),
            ("out", "artifacts")], ncol=6)
    ax.text(0.25, 0.25, "shapes are given as (n × d);  seed $1000+s$ fixed per run", fontsize=6.4, ha="left", color="#64748b")

    fig.savefig(PLOTS / "arch_system.png", dpi=260, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print("wrote arch_system.png")


# ---------------------------------------------------------------------------
# Figure 2: network internals
# ---------------------------------------------------------------------------
def network():
    fig, ax = plt.subplots(figsize=(15.2, 9.3))
    ax.set_xlim(0, 15.2); ax.set_ylim(0, 9.3); ax.axis("off")

    ax.text(0.25, 9.05, "(a)  Forward and backward computation", fontsize=FS_TITLE,
            weight="bold", ha="left")
    ax.text(10.55, 9.05, "(b)  Why width matters", fontsize=FS_TITLE,
            weight="bold", ha="left")

    # ---------- forward ----------
    ax.text(2.95, 8.68, r"hidden layer:  $h=\mathrm{ReLU}(W^{(1)}x+b^{(1)})$",
            fontsize=8.0, ha="center")
    ax.text(2.95, 8.44, r"$W^{(1)}\!\in\!\mathbb{R}^{8\times d},\ \ b^{(1)}\!\in\!\mathbb{R}^{8}$",
            fontsize=7.2, ha="center")
    ax.text(6.05, 8.68, r"$W^{(2)}\!\in\!\mathbb{R}^{1\times8}$", fontsize=7.2, ha="center")

    box(ax, 0.25, 6.45, 1.05, 0.80, ["input", r"$x\in\mathbb{R}^{d}$"], kind="data",
        fs=7.4, bold_first=True)

    ys = [8.05 - j * 0.46 for j in range(8)]
    dead = {1, 5}
    for j, y in enumerate(ys):
        isdead = (j + 1) in dead
        ax.add_patch(Circle((2.95, y), 0.155,
                            facecolor=C["dead"][0] if isdead else C["core"][0],
                            edgecolor=C["dead"][1] if isdead else C["core"][1],
                            linewidth=1.0, linestyle="--" if isdead else "-", zorder=3))
        ax.text(3.18, y, f"$h_{{{j+1}}}$" + ("  dead" if isdead else ""), va="center",
                fontsize=6.6, color="#9ca3af" if isdead else "#111827")
        arrow(ax, (1.30, 6.85), (2.79, y), lw=0.45, color="#d1d5db")

    ax.add_patch(Circle((5.05, 6.85), 0.19, facecolor=C["pred"][0],
                        edgecolor=C["pred"][1], linewidth=1.1, zorder=3))
    ax.text(5.05, 6.85, r"$\hat y$", ha="center", va="center", fontsize=8.5)
    for y in ys:
        arrow(ax, (3.11, y), (4.86, 6.85), lw=0.45, color="#9ca3af")

    box(ax, 5.65, 6.48, 1.45, 0.74, ["loss", r"$L=\frac{1}{2n}\sum(\hat y-y)^2$"],
        kind="loss", fs=7.0, bold_first=True)
    arrow(ax, (5.24, 6.85), (5.65, 6.85))

    # ---------- backward ----------
    box(ax, 0.25, 2.85, 3.30, 1.72, [], kind="loss", lw=1.0)
    ax.text(1.90, 4.38, "backward pass", fontsize=8.2, weight="bold",
            ha="center", color="#b91c1c")
    ax.text(1.90, 4.06, r"$\delta^{(2)}=\hat y-y$", fontsize=7.4, ha="center")
    ax.text(1.90, 3.78, r"$\delta^{(1)}=(W^{(2)})^{\top}\delta^{(2)}\odot\mathbf{1}[z^{(1)}{>}0]$",
            fontsize=6.9, ha="center")
    ax.text(1.90, 3.48, r"$\nabla W^{(2)}=\delta^{(2)}h^{\top},\quad \nabla W^{(1)}=\delta^{(1)}x^{\top}$",
            fontsize=6.9, ha="center")
    ax.text(1.90, 3.16, r"shapes: $(1{\times}n)(n{\times}8)$ and $(8{\times}n)(n{\times}d)$",
            fontsize=6.2, ha="center", color="#7f1d1d")
    arrow(ax, (5.65, 7.22), (3.20, 4.35), lw=1.1, color="#b91c1c", rad=0.10)
    ax.text(4.55, 5.90, r"$\delta^{(2)}$", fontsize=8.2, color="#b91c1c")

    box(ax, 0.25, 1.80, 3.30, 0.82,
        ["zero gradient on dead units",
         r"$\mathbf{1}[z^{(1)}{>}0]=0\ \Rightarrow\ \nabla w_j=\nabla b_j=0$"],
        kind="dead", fs=6.7, bold_first=True)
    arrow(ax, (1.90, 2.85), (1.90, 2.62), lw=1.0, color="#9ca3af")

    # ---------- optimizer ----------
    box(ax, 3.75, 2.85, 3.15, 1.72, [], kind="warn", lw=1.0)
    ax.text(5.32, 4.38, "optimiser state", fontsize=8.2, weight="bold",
            ha="center", color="#b45309")
    ax.text(5.32, 4.06, r"momentum: $\Delta=\frac{\mu}{1-\mu}\nu_\tau$", fontsize=7.0, ha="center")
    ax.text(5.32, 3.78, r"Adam: $\Delta\approx\eta\frac{m_\tau}{\sqrt{v_\tau}}\frac{\rho}{1-\rho}$",
            fontsize=7.0, ha="center")
    ax.text(5.32, 3.50, r"$\rho=\beta_1/\sqrt{\beta_2}\approx0.90$", fontsize=7.0, ha="center")
    ax.text(5.32, 3.22, r"$\Rightarrow$ up to $65\eta$ of post-death drift", fontsize=6.8, ha="center")
    ax.text(5.32, 2.98, "death is quasi-absorbing, not absorbing", fontsize=6.3,
            ha="center", style="italic", color="#92400e")
    arrow(ax, (6.30, 6.48), (5.60, 4.60), lw=0.9, color="#b45309", ls="--")

    # ---------- early warning ----------
    box(ax, 7.05, 2.85, 2.10, 1.72, [], kind="pred", lw=1.0)
    ax.text(8.10, 4.38, "early warning", fontsize=8.2, weight="bold",
            ha="center", color="#5b21b6")
    for i, t in enumerate([r"$\phi_j\in\mathbb{R}^{9}$", r"$p_j=\sigma(\beta^{\top}\phi_j)$",
                           r"AUC $0.979$ (digits $1.000$)", r"flag if $p_j>0.5$",
                           "repair at step 50"]):
        ax.text(8.10, 4.04 - i * 0.23, t, fontsize=6.6, ha="center")
    # routed feature path, clear of all boxes
    ax.plot([2.95, 2.95], [4.72, 4.82], color="#5b21b6", lw=0.9, ls=":", zorder=1)
    ax.plot([2.95, 9.30], [4.82, 4.82], color="#5b21b6", lw=0.9, ls=":", zorder=1)
    arrow(ax, (9.30, 4.82), (9.30, 4.60), color="#5b21b6", lw=0.9, ls=":")
    ax.text(6.10, 4.92, "per-unit features", fontsize=6.6, color="#5b21b6", ha="center")

    # ---------- panel b ----------
    ax.text(10.55, 8.20, "width 2: one dead unit removes 50% of the basis",
            fontsize=7.2, ha="left")
    for k in range(2):
        ax.add_patch(Circle((10.75 + k * 0.55, 7.72), 0.14,
                            facecolor=C["core"][0], edgecolor=C["core"][1], lw=1.0, zorder=3))
    ax.add_patch(Circle((11.30, 7.72), 0.14, facecolor=C["dead"][0],
                        edgecolor=C["dead"][1], lw=1.0, linestyle="--", zorder=3))
    ax.text(11.60, 7.72, r"$\Rightarrow$ 1 of 2 lost", fontsize=6.9, va="center")

    ax.text(10.55, 7.05, "width 8: one dead unit removes 12.5%", fontsize=7.2, ha="left")
    for k in range(8):
        ax.add_patch(Circle((10.75 + k * 0.32, 6.62), 0.10,
                            facecolor=C["core"][0], edgecolor=C["core"][1], lw=0.9, zorder=3))
    ax.add_patch(Circle((11.07, 6.62), 0.10, facecolor=C["dead"][0],
                        edgecolor=C["dead"][1], lw=0.9, linestyle="--", zorder=3))
    ax.text(13.45, 6.62, r"$\Rightarrow$ 7 of 8 survive", fontsize=6.9, va="center")

    ax.text(10.55, 5.85, "repair gain on handwritten digits (accuracy, %)",
            fontsize=7.4, ha="left", weight="bold")
    data = [("2", 31.3, 52.8), ("3", 41.1, 69.9), ("4", 54.7, 80.2),
            ("8", 86.5, 94.4), ("16", 95.8, 96.7)]
    base = 2.60
    for i, (lab, ctrl, rep) in enumerate(data):
        x0 = 10.65 + i * 0.92
        ax.add_patch(Rectangle((x0, base), 0.24, ctrl * 0.0235, facecolor="#cbd5e1",
                               edgecolor="#64748b", lw=0.7, zorder=2))
        ax.add_patch(Rectangle((x0 + 0.26, base), 0.24, rep * 0.0235, facecolor="#bbf7d0",
                               edgecolor="#166534", lw=0.7, zorder=2))
        ax.text(x0 + 0.25, base - 0.13, lab, ha="center", fontsize=6.4)
        ax.text(x0 + 0.38, base + rep * 0.0235 + 0.06, f"{rep:.0f}", ha="center",
                fontsize=6.0, color="#166534")
    ax.text(12.75, 1.92, "hidden width", fontsize=6.4, color="#475569", ha="center")
    ax.add_patch(Rectangle((10.65, 5.55), 0.16, 0.13, facecolor="#cbd5e1",
                           edgecolor="#64748b", lw=0.7, zorder=3))
    ax.text(10.86, 5.615, "control", fontsize=6.2, va="center", color="#475569")
    ax.add_patch(Rectangle((11.75, 5.55), 0.16, 0.13, facecolor="#bbf7d0",
                           edgecolor="#166534", lw=0.7, zorder=3))
    ax.text(11.96, 5.615, "repaired", fontsize=6.2, va="center", color="#166534")

    legend(ax, 0.25, 0.35,
           [("core", "alive unit"), ("dead", "dead unit"), ("loss", "backward pass"),
            ("warn", "optimiser state"), ("pred", "early warning")], ncol=5)

    fig.savefig(PLOTS / "arch_network.png", dpi=260, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print("wrote arch_network.png")


if __name__ == "__main__":
    system()
    network()
