"""Narrow-width experiment: does death hurt, and does repair help, when capacity is scarce?

Sweeps hidden width over {2, 3, 4, 6, 8} on the three 1D targets, with an oracle
repair arm at step 50. If capacity is the binding constraint, a dead unit should
raise test error and repair should recover it.
"""
import json
from pathlib import Path

import numpy as np

import core as base


ROOT = Path(__file__).resolve().parent
SEEDS = 100
T0 = 50
T = 1500
ETA = 0.05
WIDTHS = (2, 3, 4, 6, 8)
FAMILIES = ("quadratic", "sine", "abs")
OPTS = ("sgd", "adam")


def init_net(d, h, rng):
    W1 = rng.normal(0, np.sqrt(2 / d), (h, d))
    W2 = rng.normal(0, np.sqrt(2 / h), (1, h))
    return [[W1, np.zeros(h)], [W2, np.zeros(1)]]


def fwd(X, ps):
    z = X @ ps[0][0].T + ps[0][1]
    a = np.maximum(0, z)
    return (a @ ps[1][0].T).ravel() + ps[1][1].ravel(), z, a


def step(X, y, ps, opt, st, t):
    yhat, z, a = fwd(X, ps)
    n = X.shape[0]
    d2 = ((yhat - y) / n).reshape(-1, 1)
    gW2 = d2.T @ a
    gb2 = d2.sum(axis=0)
    d1 = (d2 @ ps[1][0]) * (z > 0)
    gW1 = d1.T @ X
    gb1 = d1.sum(axis=0)
    grads = [[gW1, gb1], [gW2, gb2]]
    for i, (W, b) in enumerate(ps):
        gW, gb = grads[i]
        if opt == "sgd":
            ps[i] = [W - ETA * gW, b - ETA * gb]
        else:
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


def mse(X, y, ps):
    return float(np.mean((fwd(X, ps)[0] - y) ** 2))


def run():
    rows = []
    for fam in FAMILIES:
        for opt in OPTS:
            for h in WIDTHS:
                for seed in range(SEEDS):
                    Xtr, ytr, Xte, yte = base.synthetic(seed, fam)
                    rng = np.random.RandomState(2000 + seed)
                    ps = init_net(Xtr.shape[1], h, rng)
                    st = {}
                    for t in range(1, T0 + 1):
                        ps = step(Xtr, ytr, ps, opt, st, t)
                    z = Xtr @ ps[0][0].T + ps[0][1]
                    dead = np.mean(z > 0, axis=0) == 0
                    ctrl = [[W.copy(), b.copy()] for W, b in ps]
                    st_c = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in st.items()}
                    for t in range(T0 + 1, T + 1):
                        ctrl = step(Xtr, ytr, ctrl, opt, st_c, t)
                    rep = [[W.copy(), b.copy()] for W, b in ps]
                    st_r = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in st.items()}
                    if dead.any():
                        rr = np.random.RandomState(seed)
                        for j in np.where(dead)[0]:
                            rep[0][0][j] = rr.normal(0, np.sqrt(2 / Xtr.shape[1]), Xtr.shape[1])
                            rep[0][1][j] = 0.0
                    for t in range(T0 + 1, T + 1):
                        rep = step(Xtr, ytr, rep, opt, st_r, t)
                    rows.append({"family": fam, "opt": opt, "width": h, "seed": seed,
                                 "dead": int(dead.sum()), "frac_dead": float(dead.mean()),
                                 "mse_ctrl": mse(Xte, yte, ctrl),
                                 "mse_rep": mse(Xte, yte, rep)})
        print("family", fam, "done", flush=True)
    return rows


if __name__ == "__main__":
    rows = run()
    (ROOT / "narrow_results.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{'width':>5} {'dead':>5} {'ctrl':>8} {'repair':>8} {'delta%':>7} {'win':>5}")
    for h in WIDTHS:
        sub = [r for r in rows if r["width"] == h]
        c = np.array([r["mse_ctrl"] for r in sub])
        rp = np.array([r["mse_rep"] for r in sub])
        print(f"{h:5d} {np.mean([r['dead'] for r in sub]):5.2f} {c.mean():8.4f} "
              f"{rp.mean():8.4f} {100*(rp.mean()-c.mean())/c.mean():+7.2f} "
              f"{np.mean(rp < c):5.2f}")
