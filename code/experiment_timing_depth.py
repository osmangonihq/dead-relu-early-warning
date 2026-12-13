"""Repair-timing sweep and depth test on handwritten digits."""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
T, ETA = 600, 0.05
SEEDS = 40
TIMES = (10, 25, 50, 100, 200)
TWIDTHS = (2, 4, 8)
DEPTH_CFG = ((8, 8), (16, 16))


def load():
    X, y = load_digits(return_X_y=True)
    return X / 16.0, np.eye(10)[y], y


def init(sizes, rng):
    """sizes = [d_in, h1, h2, ..., n_classes]; W_i has shape (sizes[i+1], sizes[i])."""
    ps = []
    for i in range(len(sizes) - 1):
        din, dout = sizes[i], sizes[i + 1]
        ps.append([rng.normal(0, np.sqrt(2 / din), (dout, din)), np.zeros(dout)])
    return ps


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fwd(X, ps):
    a = X
    zs = []
    for W, b in ps[:-1]:
        z = a @ W.T + b
        zs.append(z)
        a = np.maximum(0, z)
    return softmax(a @ ps[-1][0].T + ps[-1][1]), zs, a


def step(X, Y, ps, st, t):
    p, zs, a = fwd(X, ps)
    n = X.shape[0]
    dl = (p - Y) / n
    grads = [None] * len(ps)
    grads[-1] = (dl.T @ a, dl.sum(axis=0))
    d = dl
    for i in range(len(ps) - 2, -1, -1):
        d = (d @ ps[i + 1][0]) * (zs[i] > 0)
        a_in = X if i == 0 else np.maximum(0, zs[i - 1])
        grads[i] = (d.T @ a_in, d.sum(axis=0))
    for i, (W, b) in enumerate(ps):
        gW, gb = grads[i]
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


def dead_units(X, ps, layer=0):
    a = X
    for i in range(layer):
        a = np.maximum(0, a @ ps[i][0].T + ps[i][1])
    z = a @ ps[layer][0].T + ps[layer][1]
    return np.where(np.mean(z > 0, axis=0) == 0)[0]


def repair(ps, idx, layer, seed):
    if len(idx) == 0:
        return ps
    ps = [[W.copy(), b.copy()] for W, b in ps]
    rr = np.random.RandomState(seed + 13)
    din = ps[layer][0].shape[1]
    h = ps[layer][0].shape[0]
    for j in idx:
        ps[layer][0][j] = rr.normal(0, np.sqrt(2 / din), din)
        ps[layer][1][j] = 0.0
        if layer + 1 < len(ps):
            ps[layer + 1][0][:, j] = rr.normal(0, np.sqrt(2 / h), ps[layer + 1][0].shape[0])
    return ps


def timing():
    X, Y, y = load()
    out = []
    for h in TWIDTHS:
        for seed in range(SEEDS):
            Xtr, Xte, Ytr, Yte, ytr, yte = train_test_split(
                X, Y, y, test_size=0.3, random_state=seed, stratify=y)
            for t0 in (0,) + TIMES:
                rng = np.random.RandomState(2000 + seed)
                ps = init([X.shape[1], h, 10], rng)
                st = {}
                for t in range(1, t0 + 1):
                    ps = step(Xtr, Ytr, ps, st, t)
                if t0 > 0:
                    ps = repair(ps, dead_units(Xtr, ps), 0, seed)
                for t in range(t0 + 1, T + 1):
                    ps = step(Xtr, Ytr, ps, st, t)
                out.append({"width": h, "seed": seed, "t0": t0,
                            "acc": acc(Xte, yte, ps)})
        print("timing width", h, "done", flush=True)
    return out


def depth():
    X, Y, y = load()
    out = []
    for dims in DEPTH_CFG:
        for seed in range(SEEDS):
            Xtr, Xte, Ytr, Yte, ytr, yte = train_test_split(
                X, Y, y, test_size=0.3, random_state=seed, stratify=y)
            for arm in ("control", "repair_l1", "repair_all"):
                rng = np.random.RandomState(2000 + seed)
                ps = init([X.shape[1], dims[0], dims[1], 10], rng)
                st = {}
                for t in range(1, 51):
                    ps = step(Xtr, Ytr, ps, st, t)
                if arm == "repair_l1":
                    ps = repair(ps, dead_units(Xtr, ps, 0), 0, seed)
                elif arm == "repair_all":
                    ps = repair(ps, dead_units(Xtr, ps, 0), 0, seed)
                    ps = repair(ps, dead_units(Xtr, ps, 1), 1, seed)
                for t in range(52, T + 1):
                    ps = step(Xtr, Ytr, ps, st, t)
                out.append({"dims": "x".join(map(str, dims)), "seed": seed,
                            "arm": arm, "acc": acc(Xte, yte, ps)})
        print("depth", dims, "done", flush=True)
    return out


if __name__ == "__main__":
    t = timing()
    d = depth()
    (ROOT / "timing_depth.json").write_text(json.dumps({"timing": t, "depth": d}),
                                            encoding="utf-8")
    print("\nrepair timing (accuracy %):")
    print(f"{'w':>3} " + " ".join(f"{('t='+str(x)) if x else 'ctrl':>7}" for x in (0,) + TIMES))
    for h in TWIDTHS:
        vals = []
        for t0 in (0,) + TIMES:
            sub = [r for r in t if r["width"] == h and r["t0"] == t0]
            vals.append(np.mean([r["acc"] for r in sub]) * 100)
        print(f"{h:3d} " + " ".join(f"{v:7.1f}" for v in vals))
    print("\ndepth test (accuracy %):")
    for dims in ("8x8", "16x16"):
        for arm in ("control", "repair_l1", "repair_all"):
            sub = [r for r in d if r["dims"] == dims and r["arm"] == arm]
            print(f"  {dims:6s} {arm:11s} {np.mean([r['acc'] for r in sub])*100:6.1f}")
