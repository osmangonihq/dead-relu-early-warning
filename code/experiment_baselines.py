"""Published baselines, multivariate data and deeper networks.

Compares He, He+constant bias, RAI-style asymmetric sign initialisation
(Lu et al. 2020), leaky ReLU (PReLU-style) and the proposed bias-aware rule
on three multivariate regression datasets and two depths.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes, load_wine, load_breast_cancer


ROOT = Path(__file__).resolve().parent
SEEDS = 60
ETA = 0.05
EPOCHS = 800
WIDTH = 16
METHODS = ("he", "he_bias", "rai", "leaky", "ours")


def multivariate(seed, name):
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True)
        y = y.astype(float)
    elif name == "wine":
        X, y = load_wine(return_X_y=True)
        y = X[:, 0].astype(float)          # regress on alcohol content
    else:
        X, y = load_breast_cancer(return_X_y=True)
        y = X[:, 0].astype(float)          # regress on mean radius
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    rng = np.random.RandomState(1000 + seed)
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]
    ntr = int(0.7 * len(y))
    return X[:ntr], y[:ntr], X[ntr:], y[ntr:]


def init_params(method, d, h, depth, rng):
    """Return list of (W, b) per hidden layer plus output layer."""
    params = []
    for layer in range(depth):
        din = d if layer == 0 else h
        if method == "he":
            W = rng.normal(0, np.sqrt(2 / din), (h, din)); b = np.zeros(h)
        elif method == "he_bias":
            W = rng.normal(0, np.sqrt(2 / din), (h, din)); b = np.full(h, 0.01)
        elif method == "rai":
            sigma = np.sqrt(2 / ((1 + 0.5 ** 2) * din))
            signs = np.where(rng.random((h, din)) < 0.3, 1.0, -1.0)
            W = sigma * signs
            b = -0.5 * sigma * np.ones(h)
        elif method == "leaky":
            W = rng.normal(0, np.sqrt(2 / din), (h, din)); b = np.zeros(h)
        else:  # ours
            W = rng.normal(0, np.sqrt(2 / din), (h, din))
            scale = 0.5 * np.abs(W).mean(axis=1)
            b = scale
        params.append((W, b))
    Wout = rng.normal(0, np.sqrt(2 / h), (1, h))
    params.append((Wout, np.zeros(1)))
    return params


def act(z, method):
    return np.where(z > 0, z, 0.01 * z) if method == "leaky" else np.maximum(0, z)


def dact(z, method):
    return np.where(z > 0, 1.0, 0.01) if method == "leaky" else (z > 0).astype(float)


def forward(X, params, method):
    """Return yhat, activations a[0..L] and pre-activations z[0..L-1]."""
    a = [X]
    z = []
    for W, b in params[:-1]:
        zi = a[-1] @ W.T + b
        z.append(zi)
        a.append(act(zi, method))
    W, b = params[-1]
    yhat = (a[-1] @ W.T).ravel() + b.ravel()
    return yhat, a, z


def train(X, y, params, method):
    n = X.shape[0]
    L = len(params) - 1
    for _ in range(EPOCHS):
        yhat, a, z = forward(X, params, method)
        delta = ((yhat - y) / n).reshape(-1, 1)
        grads = [None] * len(params)
        grads[L] = (delta.T @ a[L], delta.sum(axis=0))
        for i in range(L - 1, -1, -1):
            delta = (delta @ params[i + 1][0]) * dact(z[i], method)
            grads[i] = (delta.T @ a[i], delta.sum(axis=0))
        params = [(W - ETA * gW, b - ETA * gb)
                  for (W, b), (gW, gb) in zip(params, grads)]
    return params


def dead_fraction(X, params, method):
    """Fraction of hidden units dead in any layer."""
    dead = 0
    total = 0
    a = X
    for W, b in params[:-1]:
        z = a @ W.T + b
        dead += int(np.sum(np.mean(z > 0, axis=0) == 0))
        total += W.shape[0]
        a = act(z, method)
    return dead / total


def run():
    rows = []
    for name in ("diabetes", "wine", "breast_cancer"):
        for depth in (1, 2):
            for method in METHODS:
                for seed in range(SEEDS):
                    Xtr, ytr, Xte, yte = multivariate(seed, name)
                    rng = np.random.RandomState(2000 + seed)
                    p = init_params(method, Xtr.shape[1], WIDTH, depth, rng)
                    p = train(Xtr, ytr, p, method)
                    mse = float(np.mean((forward(Xte, p, method)[0] - yte) ** 2))
                    rows.append({"source": name, "depth": depth, "method": method,
                                 "seed": seed, "dead": dead_fraction(Xtr, p, method),
                                 "mse": mse})
        print("source", name, "done", flush=True)
    return rows


if __name__ == "__main__":
    rows = run()
    summary = []
    for name in ("diabetes", "wine", "breast_cancer"):
        for depth in (1, 2):
            for method in METHODS:
                sub = [r for r in rows if r["source"] == name and r["depth"] == depth
                       and r["method"] == method]
                summary.append({"source": name, "depth": depth, "method": method,
                                "dead": float(np.mean([r["dead"] for r in sub])),
                                "p_dead": float(np.mean([r["dead"] > 0 for r in sub])),
                                "mse": float(np.mean([r["mse"] for r in sub]))})
    (ROOT / "baselines_results.json").write_text(
        json.dumps({"rows": rows, "summary": summary}, indent=2), encoding="utf-8")
    for s in summary:
        print(f"  {s['source']:14s} d={s['depth']} {s['method']:8s} "
              f"pdead={s['p_dead']:.2f} deadfrac={s['dead']:.3f} mse={s['mse']:.4f}")
