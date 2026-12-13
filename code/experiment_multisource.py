"""Broader experiments and a predictive model of ReLU death for the IEEE paper."""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes, load_breast_cancer, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold

from core import forward, grads, initialise, synthetic, target


ROOT = Path(__file__).resolve().parent
SEEDS = 80
EPOCHS = 1000
ETA = 0.05
WIDTHS = (4, 8, 16)
INITS = ("baseline", "he")
OPTS = ("sgd", "momentum", "adam")
SOURCES = ("quadratic", "sine", "abs", "diabetes", "breast_cancer", "wine")


def real_data(seed, name):
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True)
        x, y = X[:, 2].astype(float), y.astype(float)
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        x, y = X[:, 0].astype(float), y.astype(float)
    else:
        X, y = load_wine(return_X_y=True)
        x, y = X[:, 0].astype(float), y.astype(float)
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()
    rng = np.random.RandomState(1000 + seed)
    idx = rng.permutation(len(x))
    x, y = x[idx], y[idx]
    ntr = int(0.7 * len(x))
    return x[:ntr].reshape(-1, 1), y[:ntr], x[ntr:].reshape(-1, 1), y[ntr:]


def init_at(kind, width, rng):
    if kind == "baseline":
        W1 = rng.normal(0, 0.5, (width, 1))
        W2 = rng.normal(0, 0.5, (1, width))
    else:
        W1 = rng.normal(0, np.sqrt(2), (width, 1))
        W2 = rng.normal(0, np.sqrt(2 / width), (1, width))
    return {"W1": W1, "b1": np.zeros(width), "W2": W2, "b2": np.array(0.0)}


def train(X, y, p, opt, epochs=EPOCHS):
    state = {}
    t = 0
    for _ in range(epochs):
        t += 1
        Z, H, yhat = forward(X, p)
        D2 = (yhat - y).reshape(-1, 1)
        n = X.shape[0]
        g = {"W2": D2.T @ H / n, "b2": np.array(np.mean(D2))}
        D1 = (D2 @ p["W2"]) * (Z > 0)
        g["W1"] = D1.T @ X / n
        g["b1"] = np.mean(D1, axis=0)
        for k in p:
            if opt == "sgd":
                p[k] -= ETA * g[k]
            elif opt == "momentum":
                v = state.get(k, np.zeros_like(p[k]))
                v = 0.9 * v - ETA * g[k]
                p[k] += v; state[k] = v
            else:
                m = state.get(k + "m", np.zeros_like(p[k]))
                v = state.get(k + "v", np.zeros_like(p[k]))
                m = 0.9 * m + 0.1 * g[k]
                v = 0.999 * v + 0.001 * g[k] ** 2
                p[k] -= ETA * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
                state[k + "m"], state[k + "v"] = m, v
    return p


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
                        p = train(Xtr, ytr, init_at(init, width, rng), opt)
                        dead = int(np.sum(np.mean(Xtr @ p["W1"].T + p["b1"] > 0, axis=0) == 0))
                        mse = float(np.mean((forward(Xte, p)[2] - yte) ** 2))
                        rows.append({"source": src, "seed": seed, "width": width,
                                     "init": init, "opt": opt, "dead": dead, "mse": mse})
        print("source", src, "done", flush=True)
    return rows


def predictive_model(rows):
    X = []
    y = []
    for r in rows:
        logvar = np.log(0.25 if r["init"] == "baseline" else 2.0)
        feats = [logvar, np.log(r["width"]), 1.0 * (r["opt"] == "momentum"),
                 1.0 * (r["opt"] == "adam")]
        feats += [1.0 * (r["source"] == s) for s in SOURCES[1:]]
        X.append(feats)
        y.append(r["dead"] > 0)
    X, y = np.array(X), np.array(y, dtype=int)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    pred = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        m = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    full = LogisticRegression(max_iter=1000).fit(X, y)
    names = ["log_init_var", "log_width", "momentum", "adam"] + ["src_" + s for s in SOURCES[1:]]
    return {
        "auc": float(roc_auc_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred > 0.5)),
        "brier": float(brier_score_loss(y, pred)),
        "prevalence": float(y.mean()),
        "coefficients": {n: float(c) for n, c in zip(names, full.coef_[0])},
        "intercept": float(full.intercept_[0]),
    }


if __name__ == "__main__":
    rows = run()
    model = predictive_model(rows)
    (ROOT / "ieee_results.json").write_text(
        json.dumps({"rows": rows, "model": model}, indent=2), encoding="utf-8")
    print("model:", json.dumps(model, indent=2))
    print("ieee results written")
