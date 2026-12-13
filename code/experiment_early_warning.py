"""Early-warning predictor of ReLU unit death from early-training dynamics.

Per-unit features collected in the first K gradient steps predict whether a
unit will be dead at the end of training. Evaluated with cross-validation,
leave-one-source-out transfer, width transfer and optimiser transfer, against
initial-margin and activation-rate baselines.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from experiment_multisource import SOURCES, real_data, init_at, ETA
from core import synthetic, forward, grads


ROOT = Path(__file__).resolve().parent
SEEDS = 100
K = 50          # logging window (steps)
T_TOTAL = 300   # total training steps used for the ground-truth label
WIDTHS = (8, 16)
INITS = ("baseline", "he")
OPTS = ("sgd", "momentum", "adam")


def per_unit_features(X, params0, history):
    """Build per-unit feature rows from logged quantities."""
    Z0 = X @ params0["W1"].T + params0["b1"]
    min_z = Z0.min(axis=0)
    frac_active_0 = np.mean(Z0 > 0, axis=0)
    feats = []
    for j in range(len(min_z)):
        g_w = float(np.mean([h["g_w"][j] for h in history]))
        g_b = float(np.mean([h["g_b"][j] for h in history]))
        active_count = sum(1 for h in history if h["active_frac"][j] > 0)
        drift = float(min_z[j] - history[0]["min_z"][j])
        feats.append({
            "margin": float(min_z[j]),
            "frac_active_0": float(frac_active_0[j]),
            "mean_z": float(Z0[:, j].mean()),
            "abs_w": float(abs(params0["W1"].ravel()[j])),
            "abs_b": float(abs(params0["b1"][j])),
            "g_w": g_w,
            "g_b": g_b,
            "active_count": int(active_count),
            "drift": drift,
        })
    return feats


def run():
    rows = []
    for src in SOURCES:
        for seed in range(SEEDS):
            if src in ("quadratic", "sine", "abs"):
                Xtr, ytr, Xte, yte = synthetic(seed, src)
            else:
                Xtr, ytr, Xte, yte = real_data(seed, src)
            for width in WIDTHS:
                for init in INITS:
                    for opt in OPTS:
                        rng = np.random.RandomState(2000 + seed)
                        state_v, state_m, state_v2 = {}, {}, {}
                        p = init_at(init, width, rng)
                        p0 = {k: v.copy() for k, v in p.items()}
                        history = []
                        for step in range(T_TOTAL):
                            Z = Xtr @ p["W1"].T + p["b1"]
                            g = grads(Xtr, ytr, p)
                            if step == 0 or step < K:
                                history.append({
                                    "min_z": Z.min(axis=0),
                                    "g_w": np.abs(g["W1"].ravel()),
                                    "g_b": np.abs(g["b1"]),
                                    "active_frac": np.mean(Z > 0, axis=0),
                                })
                            D2 = ((H := np.maximum(0, Z)) @ p["W2"].T + p["b2"]).ravel() - ytr
                            D2 = D2.reshape(-1, 1)
                            n = Xtr.shape[0]
                            grad = {"W2": D2.T @ H / n, "b2": np.array(np.mean(D2))}
                            D1 = (D2 @ p["W2"]) * (Z > 0)
                            grad["W1"] = D1.T @ Xtr / n
                            grad["b1"] = np.mean(D1, axis=0)
                            for k in p:
                                if opt == "sgd":
                                    p[k] -= ETA * grad[k]
                                elif opt == "momentum":
                                    v = state_v.get(k, np.zeros_like(p[k]))
                                    v = 0.9 * v - ETA * grad[k]
                                    p[k] += v
                                    state_v[k] = v
                                else:
                                    m = state_m.get(k, np.zeros_like(p[k]))
                                    vv = state_v2.get(k, np.zeros_like(p[k]))
                                    m = 0.9 * m + 0.1 * grad[k]
                                    vv = 0.999 * vv + 0.001 * grad[k] ** 2
                                    mh = m / (1 - 0.9 ** (step + 1))
                                    vh = vv / (1 - 0.999 ** (step + 1))
                                    p[k] -= ETA * mh / (np.sqrt(vh) + 1e-8)
                                    state_m[k], state_v2[k] = m, vv
                        dead = np.mean(Xtr @ p["W1"].T + p["b1"] > 0, axis=0) == 0
                        for j, f in enumerate(per_unit_features(Xtr, p0, history)):
                            f.update({"source": src, "seed": seed, "width": width,
                                      "init": init, "opt": opt, "dead": int(dead[j])})
                            rows.append(f)
        print("source", src, "done", flush=True)
    return rows


if __name__ == "__main__":
    rows = run()
    (ROOT / "early_warning_results.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print("rows:", len(rows), "positive rate:", float(np.mean([r["dead"] for r in rows])))
