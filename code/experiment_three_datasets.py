"""Repair on three real datasets: digits, wine, breast cancer (classification)."""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
T, ETA = 600, 0.05
SEEDS = 40
WIDTHS = (4, 8)


def data(name):
    if name == "digits":
        X, y = load_digits(return_X_y=True)
        X = X / 16.0
    elif name == "wine":
        X, y = load_wine(return_X_y=True)
    else:
        X, y = load_breast_cancer(return_X_y=True)
    X = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-8)   # min-max to [0,1]
    k = int(y.max()) + 1
    return X, np.eye(k)[y], y


def init(d, h, k, rng):
    return [[rng.normal(0, np.sqrt(2 / d), (h, d)), np.zeros(h)],
            [rng.normal(0, np.sqrt(2 / h), (k, h)), np.zeros(k)]]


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
    rows = []
    for name in ("digits", "wine", "breast_cancer"):
        X, Y, y = data(name)
        k = Y.shape[1]
        for h in WIDTHS:
            for seed in range(SEEDS):
                Xtr, Xte, Ytr, Yte, ytr, yte = train_test_split(
                    X, Y, y, test_size=0.3, random_state=seed, stratify=y)
                rng = np.random.RandomState(2000 + seed)
                ps = init(X.shape[1], h, k, rng)
                st = {}
                for t in range(1, 51):
                    ps = step(Xtr, Ytr, ps, st, t)
                z = Xtr @ ps[0][0].T + ps[0][1]
                dead = np.where(np.mean(z > 0, axis=0) == 0)[0]
                ctrl = [[W.copy(), b.copy()] for W, b in ps]
                sc = {kk: (v.copy() if hasattr(v, "copy") else v) for kk, v in st.items()}
                for t in range(52, T + 1):
                    ctrl = step(Xtr, Ytr, ctrl, sc, t)
                rep = [[W.copy(), b.copy()] for W, b in ps]
                sr = {kk: (v.copy() if hasattr(v, "copy") else v) for kk, v in st.items()}
                rr = np.random.RandomState(seed + 5)
                for j in dead:
                    rep[0][0][j] = rr.normal(0, np.sqrt(2 / X.shape[1]), X.shape[1])
                    rep[0][1][j] = 0.0
                    rep[1][0][:, j] = rr.normal(0, np.sqrt(2 / h), k)
                for t in range(52, T + 1):
                    rep = step(Xtr, Ytr, rep, sr, t)
                rows.append({"data": name, "width": h, "seed": seed, "dead": int(len(dead)),
                             "ctrl": acc(Xte, yte, ctrl), "rep": acc(Xte, yte, rep)})
        print(name, "done", flush=True)
    return rows


if __name__ == "__main__":
    rows = run()
    (ROOT / "three_datasets.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{'data':>14} {'w':>3} {'dead':>5} {'ctrl':>7} {'rep':>7} {'delta':>7} {'win':>5}")
    for name in ("digits", "wine", "breast_cancer"):
        for h in WIDTHS:
            sub = [r for r in rows if r["data"] == name and r["width"] == h]
            c = np.mean([r["ctrl"] for r in sub]) * 100
            p = np.mean([r["rep"] for r in sub]) * 100
            w = np.mean([r["rep"] > r["ctrl"] for r in sub])
            print(f"{name:>14} {h:3d} {np.mean([r['dead'] for r in sub]):5.2f} "
                  f"{c:7.2f} {p:7.2f} {p-c:+7.2f} {w:5.2f}")
