"""Expanded dead-ReLU study: emergence during training, target families and learning rate."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)

N_SEEDS = 100
N = 120
N_TRAIN = 84
WIDTHS = (4, 8, 16, 32)
INITS = ("baseline", "xavier", "he")
FAMILIES = ("quadratic", "sine", "abs")
ETA = 0.05
EPOCHS = 3000
CHECKPOINTS = {0, 1, 5, 20, 100, 300, 1000, 2000, 3000}


def target(x, family):
    if family == "quadratic":
        return 0.5 + 0.8 * x + 0.7 * x ** 2
    if family == "sine":
        return np.sin(2.0 * x) + 0.3 * x
    if family == "abs":
        return np.abs(x) + 0.2 * x
    raise ValueError(family)


def generate_data(seed, family):
    rng = np.random.RandomState(seed)
    x = rng.uniform(-2.5, 2.5, size=N)
    y = target(x, family) + rng.normal(0.0, 0.25, size=N)
    idx = rng.permutation(N)
    x, y = x[idx], y[idx]
    return (x[:N_TRAIN].reshape(-1, 1), y[:N_TRAIN],
            x[N_TRAIN:].reshape(-1, 1), y[N_TRAIN:])


def initialise(width, kind, rng):
    if kind == "baseline":
        W1 = rng.normal(0.0, 0.5, size=(width, 1))
        W2 = rng.normal(0.0, 0.5, size=(1, width))
    elif kind == "xavier":
        lim = np.sqrt(6.0 / (1 + width))
        W1 = rng.uniform(-lim, lim, size=(width, 1))
        W2 = rng.uniform(-lim, lim, size=(1, width))
    else:
        W1 = rng.normal(0.0, np.sqrt(2.0), size=(width, 1))
        W2 = rng.normal(0.0, np.sqrt(2.0 / width), size=(1, width))
    return W1, np.zeros(width), W2, 0.0


def dead_count(X, W1, b1):
    return int(np.sum(np.mean(X @ W1.T + b1 > 0, axis=0) == 0))


def train(Xtr, ytr, W1, b1, W2, b2, eta=ETA, epochs=EPOCHS, track=False):
    n = Xtr.shape[0]
    traj = []
    for ep in range(1, epochs + 1):
        Z1 = Xtr @ W1.T + b1
        H1 = np.maximum(0.0, Z1)
        D2 = ((H1 @ W2.T + b2).ravel() - ytr).reshape(-1, 1)
        gW2 = (D2.T @ H1) / n
        gb2 = float(np.mean(D2))
        D1 = (D2 @ W2) * (Z1 > 0)
        gW1 = (D1.T @ Xtr) / n
        gb1 = np.mean(D1, axis=0)
        W2 -= eta * gW2
        b2 -= eta * gb2
        W1 -= eta * gW1
        b1 -= eta * gb1
        if track and ep in CHECKPOINTS:
            traj.append({"epoch": ep, "dead": dead_count(Xtr, W1, b1),
                         "norm_W1": float(np.linalg.norm(W1))})
    return traj


def test_mse(Xte, yte, W1, b1, W2, b2):
    H1 = np.maximum(0.0, Xte @ W1.T + b1)
    return float(np.mean(((H1 @ W2.T + b2).ravel() - yte) ** 2))


def main_sweep():
    records = []
    trajectories = []
    for family in FAMILIES:
        for s in range(N_SEEDS):
            Xtr, ytr, Xte, yte = generate_data(1000 + s, family)
            for width in WIDTHS:
                for kind in INITS:
                    rng = np.random.RandomState(2000 + s)
                    W1, b1, W2, b2 = initialise(width, kind, rng)
                    d0 = dead_count(Xtr, W1, b1)
                    traj = train(Xtr, ytr, W1, b1, W2, b2,
                                 track=(s < 20 and width == 8 and kind == "baseline"))
                    if traj:
                        for row in traj:
                            trajectories.append({"family": family, "seed": s, **row})
                    records.append({
                        "family": family, "seed": s, "width": width, "init": kind,
                        "dead_initial": d0, "dead_final": dead_count(Xtr, W1, b1),
                        "test_mse": test_mse(Xte, yte, W1, b1, W2, b2),
                    })
        print(f"family {family} complete", flush=True)
    return records, trajectories


def lr_study():
    rows = []
    for eta in (0.01, 0.05, 0.10):
        for s in range(N_SEEDS):
            Xtr, ytr, Xte, yte = generate_data(1000 + s, "quadratic")
            for kind in ("baseline", "he"):
                rng = np.random.RandomState(2000 + s)
                W1, b1, W2, b2 = initialise(8, kind, rng)
                d0 = dead_count(Xtr, W1, b1)
                train(Xtr, ytr, W1, b1, W2, b2, eta=eta)
                rows.append({"eta": eta, "seed": s, "init": kind,
                             "dead_initial": d0, "dead_final": dead_count(Xtr, W1, b1),
                             "test_mse": test_mse(Xte, yte, W1, b1, W2, b2)})
    return rows


def plots(records, trajectories, lr):
    # emergence trajectories
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for family in FAMILIES:
        sub = [t for t in trajectories if t["family"] == family]
        epochs = sorted({t["epoch"] for t in sub})
        means = [np.mean([t["dead"] for t in sub if t["epoch"] == e]) for e in epochs]
        ax.semilogx(epochs, means, marker='o', label=family)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Mean number of dead units")
    ax.set_title("Emergence of dead ReLU units during training (width 8, baseline init)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "paper2_v2_emergence.png", dpi=200)
    plt.close(fig)

    # death probability by family / init
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, family in zip(axes, FAMILIES):
        for kind in INITS:
            p = [np.mean([r["dead_final"] > 0 for r in records
                          if r["family"] == family and r["width"] == w and r["init"] == kind])
                 for w in WIDTHS]
            ax.plot(WIDTHS, p, marker='o', label=kind)
        ax.set_title(family)
        ax.set_xlabel("Hidden width")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("P(any dead unit)")
    fig.tight_layout()
    fig.savefig(PLOTS / "paper2_v2_families.png", dpi=200)
    plt.close(fig)

    # learning rate effect
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for kind in ("baseline", "he"):
        p = [np.mean([r["dead_final"] > 0 for r in lr
                      if r["eta"] == e and r["init"] == kind]) for e in (0.01, 0.05, 0.10)]
        ax.plot([0.01, 0.05, 0.10], p, marker='s', label=kind)
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("P(any dead unit)")
    ax.set_title("Death probability versus learning rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "paper2_v2_lr.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    records, trajectories = main_sweep()
    lr = lr_study()
    (ROOT / "paper2_results_v2.json").write_text(
        json.dumps({"records": records, "trajectories": trajectories, "lr": lr}, indent=2),
        encoding="utf-8")
    plots(records, trajectories, lr)
    print("\nInitial dead units:", sum(r["dead_initial"] for r in records),
          " final dead units:", sum(r["dead_final"] for r in records))
    for family in FAMILIES:
        for kind in INITS:
            sub = [r for r in records if r["family"] == family and r["width"] == 8 and r["init"] == kind]
            print(f"  {family:10s} {kind:8s} p(dead)={np.mean([r['dead_final']>0 for r in sub]):.3f} "
                  f"testMSE={np.mean([r['test_mse'] for r in sub]):.4f}")
    print("V2 results written to paper2_results_v2.json")
