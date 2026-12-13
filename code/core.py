"""Additional experiments for the top-tier revision: optimisers and a real dataset."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.datasets import load_diabetes


ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "plots"
SEEDS = 100
EPOCHS = 1500
ETA = 0.05
WIDTH = 8
OPTIMISERS = ("sgd", "momentum", "adam")
INITS = ("baseline", "he")


def target(x, family):
    if family == "quadratic":
        return 0.5 + 0.8 * x + 0.7 * x ** 2
    if family == "sine":
        return np.sin(2 * x) + 0.3 * x
    return np.abs(x) + 0.2 * x


def synthetic(seed, family):
    rng = np.random.RandomState(1000 + seed)
    x = rng.uniform(-2.5, 2.5, 120)
    y = target(x, family) + rng.normal(0, 0.25, 120)
    idx = rng.permutation(120)
    x, y = x[idx], y[idx]
    return x[:84].reshape(-1, 1), y[:84], x[84:].reshape(-1, 1), y[84:]


def real_data(seed):
    data = load_diabetes()
    x = data.data[:, 2].astype(float)
    y = data.target.astype(float)
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()
    rng = np.random.RandomState(1000 + seed)
    idx = rng.permutation(len(x))
    x, y = x[idx], y[idx]
    ntr = int(0.7 * len(x))
    return x[:ntr].reshape(-1, 1), y[:ntr], x[ntr:].reshape(-1, 1), y[ntr:]


def initialise(kind, rng):
    if kind == "baseline":
        W1 = rng.normal(0, 0.5, (WIDTH, 1)); W2 = rng.normal(0, 0.5, (1, WIDTH))
    else:
        W1 = rng.normal(0, np.sqrt(2), (WIDTH, 1)); W2 = rng.normal(0, np.sqrt(2 / WIDTH), (1, WIDTH))
    return {"W1": W1, "b1": np.zeros(WIDTH), "W2": W2, "b2": np.array(0.0)}


def forward(X, p):
    Z = X @ p["W1"].T + p["b1"]
    H = np.maximum(0, Z)
    return Z, H, (H @ p["W2"].T + p["b2"]).ravel()


def grads(X, y, p):
    Z, H, yhat = forward(X, p)
    D2 = (yhat - y).reshape(-1, 1)
    n = X.shape[0]
    gW2 = D2.T @ H / n
    gb2 = np.array(np.mean(D2))
    D1 = (D2 @ p["W2"]) * (Z > 0)
    gW1 = D1.T @ X / n
    gb1 = np.mean(D1, axis=0)
    return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}


def train(X, y, p, opt):
    state = {}
    t = 0
    for _ in range(EPOCHS):
        t += 1
        g = grads(X, y, p)
        for k in p:
            if opt == "sgd":
                p[k] -= ETA * g[k]
            elif opt == "momentum":
                v = state.get(k, np.zeros_like(p[k]))
                v = 0.9 * v - ETA * g[k]
                p[k] += v
                state[k] = v
            else:
                m = state.get(k + "m", np.zeros_like(p[k]))
                v = state.get(k + "v", np.zeros_like(p[k]))
                m = 0.9 * m + 0.1 * g[k]
                v = 0.999 * v + 0.001 * g[k] ** 2
                mh = m / (1 - 0.9 ** t); vh = v / (1 - 0.999 ** t)
                p[k] -= ETA * mh / (np.sqrt(vh) + 1e-8)
                state[k + "m"], state[k + "v"] = m, v
    return p


def mse(X, y, p):
    return float(np.mean((forward(X, p)[2] - y) ** 2))


def dead(X, p):
    return int(np.sum(np.mean(X @ p["W1"].T + p["b1"] > 0, axis=0) == 0))


def run():
    rows = []
    for family in ("quadratic", "sine", "abs"):
        for s in range(SEEDS):
            Xtr, ytr, Xte, yte = synthetic(s, family)
            for init in INITS:
                for opt in OPTIMISERS:
                    rng = np.random.RandomState(2000 + s)
                    p = train(Xtr, ytr, initialise(init, rng), opt)
                    rows.append({"source": family, "seed": s, "init": init, "opt": opt,
                                 "dead": dead(Xtr, p), "mse": mse(Xte, yte, p)})
        print(f"synthetic family {family} done", flush=True)
    for s in range(SEEDS):
        Xtr, ytr, Xte, yte = real_data(s)
        for init in INITS:
            for opt in OPTIMISERS:
                rng = np.random.RandomState(2000 + s)
                p = train(Xtr, ytr, initialise(init, rng), opt)
                rows.append({"source": "diabetes", "seed": s, "init": init, "opt": opt,
                             "dead": dead(Xtr, p), "mse": mse(Xte, yte, p)})
    print("real dataset done", flush=True)
    return rows


def summarise(rows):
    out = []
    for source in ("quadratic", "sine", "abs", "diabetes"):
        for init in INITS:
            for opt in OPTIMISERS:
                sub = [r for r in rows if r["source"] == source and r["init"] == init and r["opt"] == opt]
                d = np.array([r["dead"] for r in sub])
                m = np.array([r["mse"] for r in sub])
                out.append({"source": source, "init": init, "opt": opt,
                            "p_dead": float(np.mean(d > 0)), "mean_dead": float(d.mean()),
                            "mse": float(m.mean()), "sd_mse": float(m.std())})
    return out


def tests(rows):
    out = []
    for source in ("quadratic", "sine", "abs", "diabetes"):
        for opt in OPTIMISERS:
            a = np.array([r["mse"] for r in rows if r["source"] == source and r["init"] == "baseline" and r["opt"] == opt])
            b = np.array([r["mse"] for r in rows if r["source"] == source and r["init"] == "he" and r["opt"] == opt])
            u, p = mannwhitneyu(a, b, alternative="two-sided")
            out.append({"source": source, "opt": opt, "U": float(u), "p": float(p),
                        "median_base": float(np.median(a)), "median_he": float(np.median(b))})
    return out


if __name__ == "__main__":
    rows = run()
    summary = summarise(rows)
    stats = tests(rows)
    (ROOT / "top_tier_results.json").write_text(
        json.dumps({"rows": rows, "summary": summary, "tests": stats}, indent=2), encoding="utf-8")
    for r in summary:
        print(f"  {r['source']:10s} {r['init']:8s} {r['opt']:8s} pdead={r['p_dead']:.2f} mse={r['mse']:.4f}")
    print("top-tier results written")
