"""Capacity threshold on a real task: narrow ReLU MLP on handwritten digits.

Tests whether repairing dead hidden units improves test accuracy when the
bottleneck is narrow, on a real 10-class image classification problem.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
SEEDS = 60
T0 = 50
T = 600
ETA = 0.05
WIDTHS = (2, 3, 4, 8, 16)
OPT = "adam"


def load():
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Y = np.eye(10)[y]
    return X, Y, y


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
    dlog = (p - Y) / n
    gW2 = dlog.T @ h
    gb2 = dlog.sum(axis=0)
    d1 = (dlog @ ps[1][0]) * (z > 0)
    gW1 = d1.T @ X
    gb1 = d1.sum(axis=0)
    for i, (W, b) in enumerate(ps):
        gW, gb = (gW1, gb1) if i == 0 else (gW2, gb2)
        mW = st.setdefault((i, "mW"), np.zeros_like(W))
        vW = st.setdefault((i, "vW"), np.zeros_like(W))
        mb = st.setdefault((i, "mb"), np.zeros_like(b))
        vb = st.setdefault((i, "vb"), np.zeros_like(b))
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
            dead = np.mean(z > 0, axis=0) == 0
            ctrl = [[W.copy(), b.copy()] for W, b in ps]
            stc = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in st.items()}
            for t in range(T0 + 1, T + 1):
                ctrl = step(Xtr, Ytr, ctrl, stc, t)
            rep = [[W.copy(), b.copy()] for W, b in ps]
            str_ = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in st.items()}
            if dead.any():
                rr = np.random.RandomState(seed + 99)
                for j in np.where(dead)[0]:
                    rep[0][0][j] = rr.normal(0, np.sqrt(2 / X.shape[1]), X.shape[1])
                    rep[0][1][j] = 0.0
                    rep[1][0][:, j] = rr.normal(0, np.sqrt(2 / h), 10)
            for t in range(T0 + 1, T + 1):
                rep = step(Xtr, Ytr, rep, str_, t)
            rows.append({"width": h, "seed": seed, "dead": int(dead.sum()),
                         "acc_ctrl": acc(Xte, yte, ctrl), "acc_rep": acc(Xte, yte, rep)})
        print("width", h, "done", flush=True)
    return rows


if __name__ == "__main__":
    rows = run()
    (ROOT / "digits_results.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{'w':>3} {'n_dead':>7} {'acc_ctrl':>9} {'acc_rep':>8} {'delta':>7} {'win':>5}")
    for h in WIDTHS:
        sub = [r for r in rows if r["width"] == h]
        c = np.array([r["acc_ctrl"] for r in sub])
        rp = np.array([r["acc_rep"] for r in sub])
        print(f"{h:3d} {np.mean([r['dead'] for r in sub]):7.2f} {c.mean():9.4f} "
              f"{rp.mean():8.4f} {100*(rp.mean()-c.mean()):+7.2f} {np.mean(rp > c):5.2f}")
