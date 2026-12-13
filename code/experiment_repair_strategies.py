"""Repair-strategy comparison on digits: re-init vs prune vs He-bias vs control."""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
SEEDS = 60
T0, T, ETA = 50, 600, 0.05
WIDTHS = (2, 3, 4, 8)


def load():
    X, y = load_digits(return_X_y=True)
    return X / 16.0, np.eye(10)[y], y


def init(d, h, rng):
    return [[rng.normal(0, np.sqrt(2 / d), (h, d)), np.zeros(h)],
            [rng.normal(0, np.sqrt(2 / h), (10, h)), np.zeros(10)]]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fwd(X, ps):
    z = X @ ps[0][0].T + ps[0][1]
    h = np.maximum(0, z)
    return softmax(h @ ps[1][0].T + ps[1][1]), z, h


def step(X, Y, ps, st, t):
    p, z, h = fwd(X, ps)
    n = X.shape[0]
    dl = (p - Y) / n
    gW2, gb2 = dl.T @ h, dl.sum(axis=0)
    d1 = (dl @ ps[1][0]) * (z > 0)
    gW1, gb1 = d1.T @ X, d1.sum(axis=0)
    for i, (W, b) in enumerate(ps):
        gW, gb = (gW1, gb1) if i == 0 else (gW2, gb2)
        mW = st.setdefault((i, "mW"), np.zeros_like(W)); vW = st.setdefault((i, "vW"), np.zeros_like(W))
        mb = st.setdefault((i, "mb"), np.zeros_like(b)); vb = st.setdefault((i, "vb"), np.zeros_like(b))
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW ** 2
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb ** 2
        ps[i] = [W - ETA * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8),
                 b - ETA * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)]
        st[(i, "mW")], st[(i, "vW")] = mW, vW
        st[(i, "mb")], st[(i, "vb")] = mb, vb
    return ps


def acc(X, y, ps):
    return float(np.mean(np.argmax(fwd(X, ps)[0], axis=1) == y))


def run():
    X, Y, y = load()
    rows = []
    for h in WIDTHS:
        for seed in range(SEEDS):
            Xtr, Xte, Ytr, Yte, ytr, yte = train_test_split(
                X, Y, y, test_size=0.3, random_state=seed, stratify=y)
            rng = np.random.RandomState(2000 + seed)
            ps = init(X.shape[1], h, rng)
            st = {}
            for t in range(1, T0 + 1):
                ps = step(Xtr, Ytr, ps, st, t)
            z = Xtr @ ps[0][0].T + ps[0][1]
            dead = np.where(np.mean(z > 0, axis=0) == 0)[0]
            arms = {}
            for name in ("control", "reinit", "prune", "he_bias"):
                p2 = [[W.copy(), b.copy()] for W, b in ps]
                s2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in st.items()}
                rr = np.random.RandomState(seed + 31)
                if len(dead):
                    if name == "reinit":
                        for j in dead:
                            p2[0][0][j] = rr.normal(0, np.sqrt(2 / X.shape[1]), X.shape[1])
                            p2[0][1][j] = 0.0
                            p2[1][0][:, j] = rr.normal(0, np.sqrt(2 / h), 10)
                    elif name == "prune":
                        for j in dead:
                            p2[1][0][:, j] = 0.0
                    elif name == "he_bias":
                        for j in dead:
                            p2[0][0][j] = rr.normal(0, np.sqrt(2 / X.shape[1]), X.shape[1])
                            p2[0][1][j] = 0.01
                            p2[1][0][:, j] = rr.normal(0, np.sqrt(2 / h), 10)
                for t in range(T0 + 1, T + 1):
                    p2 = step(Xtr, Ytr, p2, s2, t)
                arms[name] = acc(Xte, yte, p2)
            rows.append({"width": h, "seed": seed, "dead": int(len(dead)), **arms})
        print("width", h, "done", flush=True)
    return rows


if __name__ == "__main__":
    rows = run()
    (ROOT / "repair_strategies.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{'w':>3} {'ctrl':>6} {'reinit':>7} {'prune':>6} {'he_b':>6}")
    for h in WIDTHS:
        sub = [r for r in rows if r["width"] == h]
        vals = [np.mean([r[k] for r in sub]) for k in ("control", "reinit", "prune", "he_bias")]
        print(f"{h:3d} " + " ".join(f"{v:7.4f}" for v in vals))
