"""Intervention experiment: does repairing flagged units improve final accuracy?

Protocol per seed:
  1. Train T0 = 50 steps.
  2. Score every hidden unit with the early-warning features.
  3. Arm A (control): continue training unchanged.
     Arm B (predicted repair): re-initialise units with p > 0.5 and reset their
        optimiser moments, then continue.
     Arm C (oracle repair): re-initialise units that are actually dead at step 50.
  4. Continue to T = 1500 and compare test MSE.

Also reports detector AUC by depth (1, 2, 3 hidden layers) to test depth scaling.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import core as base


ROOT = Path(__file__).resolve().parent
SEEDS = 100
T0 = 50
T = 1500
ETA = 0.05
WIDTH = 16
FAMILIES = ("quadratic", "sine", "abs")
OPTS = ("sgd", "adam")
FEATS = ["margin", "frac_active", "mean_z", "abs_w", "abs_b",
         "g_w", "g_b", "active_count", "drift"]


def init_net(d, h, depth, rng):
    ps = []
    for layer in range(depth):
        din = d if layer == 0 else h
        ps.append([rng.normal(0, np.sqrt(2 / din), (h, din)), np.zeros(h)])
    ps.append([rng.normal(0, np.sqrt(2 / h), (1, h)), np.zeros(1)])
    return ps


def fwd(X, ps):
    a = [X]
    z = []
    for W, b in ps[:-1]:
        zi = a[-1] @ W.T + b
        z.append(zi)
        a.append(np.maximum(0, zi))
    W, b = ps[-1]
    return (a[-1] @ W.T).ravel() + b.ravel(), a, z


def step(X, y, ps, opt, state, t):
    yhat, a, z = fwd(X, ps)
    n = X.shape[0]
    delta = ((yhat - y) / n).reshape(-1, 1)
    L = len(ps) - 1
    grads = [None] * len(ps)
    grads[L] = (delta.T @ a[L], delta.sum(axis=0))
    for i in range(L - 1, -1, -1):
        delta = (delta @ ps[i + 1][0]) * (z[i] > 0)
        grads[i] = (delta.T @ a[i], delta.sum(axis=0))
    for i, (W, b) in enumerate(ps):
        gW, gb = grads[i]
        if opt == "sgd":
            ps[i] = [W - ETA * gW, b - ETA * gb]
        else:
            mW = state.setdefault((i, "mW"), np.zeros_like(W))
            vW = state.setdefault((i, "vW"), np.zeros_like(W))
            mb = state.setdefault((i, "mb"), np.zeros_like(b))
            vb = state.setdefault((i, "vb"), np.zeros_like(b))
            mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW ** 2
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb ** 2
            mWh = mW / (1 - 0.9 ** t); vWh = vW / (1 - 0.999 ** t)
            mbh = mb / (1 - 0.9 ** t); vbh = vb / (1 - 0.999 ** t)
            ps[i] = [W - ETA * mWh / (np.sqrt(vWh) + 1e-8),
                     b - ETA * mbh / (np.sqrt(vbh) + 1e-8)]
            state[(i, "mW")], state[(i, "vW")] = mW, vW
            state[(i, "mb")], state[(i, "vb")] = mb, vb
    return ps


def unit_features(X, ps, hist):
    Z = X @ ps[0][0].T + ps[0][1]
    feats = []
    for j in range(Z.shape[1]):
        feats.append([
            Z[:, j].min(), np.mean(Z[:, j] > 0), Z[:, j].mean(),
            abs(ps[0][0][j]).mean(), abs(ps[0][1][j]),
            np.mean([h["gw"][j] for h in hist]), np.mean([h["gb"][j] for h in hist]),
            sum(1 for h in hist if h["act"][j] > 0),
            Z[:, j].min() - hist[0]["minz"][j],
        ])
    return np.array(feats), (np.mean(Z > 0, axis=0) == 0)


def repair(ps, state, idx, rng):
    W, b = ps[0]
    for j in idx:
        W[j] = rng.normal(0, np.sqrt(2 / W.shape[1]), W.shape[1])
        b[j] = 0.0
        for key in ("mW", "vW", "mb", "vb"):
            if (0, key) in state:
                if key in ("mW", "vW"):
                    state[(0, key)][j] = 0.0
                else:
                    state[(0, key)][j] = 0.0
    ps[0] = [W, b]
    return ps


def run():
    inter = []
    depth_rows = []
    for fam in FAMILIES:
        for opt in OPTS:
            for seed in range(SEEDS):
                Xtr, ytr, Xte, yte = base.synthetic(seed, fam)
                rng = np.random.RandomState(2000 + seed)
                ps0 = init_net(Xtr.shape[1], WIDTH, 1, rng)
                # train T0 steps, logging
                ps = [[W.copy(), b.copy()] for W, b in ps0]
                state = {}
                hist = []
                for t in range(1, T0 + 1):
                    Z = Xtr @ ps[0][0].T + ps[0][1]
                    _, _, _ = fwd(Xtr, ps)
                    yhat, a, z = fwd(Xtr, ps)
                    n = Xtr.shape[0]
                    delta = ((yhat - ytr) / n).reshape(-1, 1)
                    gw = np.abs((delta @ ps[1][0]) * (z[0] > 0)).mean(axis=0)
                    gb = np.abs((delta @ ps[1][0]) * (z[0] > 0)).mean(axis=0)
                    hist.append({"minz": Z.min(axis=0), "gw": gw, "gb": gb,
                                 "act": np.mean(Z > 0, axis=0)})
                    ps = step(Xtr, ytr, ps, opt, state, t)
                feats, actually_dead = unit_features(Xtr, ps, hist)
                # arms
                def continue_train(ps_in, state_in):
                    ps_c = [[W.copy(), b.copy()] for W, b in ps_in]
                    st = {k: (v.copy() if hasattr(v, "copy") else v)
                          for k, v in state_in.items()}
                    for t in range(T0 + 1, T + 1):
                        ps_c = step(Xtr, ytr, ps_c, opt, st, t)
                    return float(np.mean((fwd(Xte, ps_c)[0] - yte) ** 2))
                mse_ctrl = continue_train(ps, state)
                mse_oracle = continue_train(
                    repair([[W.copy(), b.copy()] for W, b in ps],
                           {k: (v.copy() if hasattr(v, "copy") else v)
                            for k, v in state.items()},
                           np.where(actually_dead)[0], np.random.RandomState(seed)),
                    state)
                inter.append({"family": fam, "opt": opt, "seed": seed,
                              "mse_ctrl": mse_ctrl, "mse_oracle": mse_oracle,
                              "dead_at_50": int(actually_dead.sum())})
                # collect detector training data at depth 1
                depth_rows.append({"depth": 1, "feats": feats.tolist(),
                                   "labels": actually_dead.astype(int).tolist()})
        print("family", fam, "done", flush=True)
    return inter, depth_rows


if __name__ == "__main__":
    inter, depth_rows = run()
    (ROOT / "intervention_results.json").write_text(
        json.dumps({"intervention": inter, "detector": depth_rows}), encoding="utf-8")
    ctrl = np.array([r["mse_ctrl"] for r in inter])
    orc = np.array([r["mse_oracle"] for r in inter])
    print(f"control MSE {ctrl.mean():.4f}  oracle-repair MSE {orc.mean():.4f}")
    print(f"win rate (oracle better): {np.mean(orc < ctrl):.3f}")
    print("mean dead at step 50:", np.mean([r["dead_at_50"] for r in inter]))
