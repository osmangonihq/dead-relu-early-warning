"""End-to-end test on digits: detector predicts death, repair acts on predictions.

Pass 1 collects per-unit features and death labels at step 50.
A logistic detector is trained with seed-wise cross-validation.
Pass 2 re-runs each seed, repairs units with predicted p > 0.5, and compares
test accuracy against the control arm and the oracle-repair arm.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
SEEDS = 60
T0 = 50
T = 600
ETA = 0.05
WIDTHS = (2, 3, 4, 8, 16)
FEATS = 9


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
    dlog = (p - Y) / n
    gW2 = dlog.T @ h; gb2 = dlog.sum(axis=0)
    d1 = (dlog @ ps[1][0]) * (z > 0)
    gW1 = d1.T @ X; gb1 = d1.sum(axis=0)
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


def features(X, ps, hist):
    z = X @ ps[0][0].T + ps[0][1]
    out = []
    for j in range(z.shape[1]):
        out.append([z[:, j].min(), np.mean(z[:, j] > 0), z[:, j].mean(),
                    np.abs(ps[0][0][j]).mean(), abs(ps[0][1][j]),
                    np.mean([h["gw"][j] for h in hist]),
                    np.mean([h["gb"][j] for h in hist]),
                    sum(1 for h in hist if h["act"][j] > 0),
                    z[:, j].min() - hist[0]["minz"][j]])
    return np.array(out), (np.mean(z > 0, axis=0) == 0)


def warm(Xtr, Ytr, h, seed, collect):
    rng = np.random.RandomState(2000 + seed)
    ps = init(Xtr.shape[1], h, rng)
    st = {}
    hist = []
    for t in range(1, T0 + 1):
        if collect:
            p, z, _ = fwd(Xtr, ps)
            n = Xtr.shape[0]
            dlog = (p - Ytr) / n
            d1 = (dlog @ ps[1][0]) * (z > 0)
            hist.append({"minz": z.min(axis=0),
                         "gw": np.abs(d1.T @ Xtr).mean(axis=0),
                         "gb": np.abs(d1.sum(axis=0)),
                         "act": np.mean(z > 0, axis=0)})
        ps = step(Xtr, Ytr, ps, st, t)
    return ps, st, hist


def finish(Xtr, Ytr, ps, st):
    ps = [[W.copy(), b.copy()] for W, b in ps]
    st2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in st.items()}
    for t in range(T0 + 1, T + 1):
        ps = step(Xtr, Ytr, ps, st2, t)
    return ps


def repair_units(ps, idx, h, d, seed):
    if len(idx) == 0:
        return ps
    ps = [[W.copy(), b.copy()] for W, b in ps]
    rr = np.random.RandomState(seed + 7)
    for j in idx:
        ps[0][0][j] = rr.normal(0, np.sqrt(2 / d), d)
        ps[0][1][j] = 0.0
        ps[1][0][:, j] = rr.normal(0, np.sqrt(2 / h), 10)
    return ps


def main():
    X, Y, y = load()
    data = {}
    for h in WIDTHS:
        for seed in range(SEEDS):
            Xtr, Xte, Ytr, Yte, ytr, yte = train_test_split(
                X, Y, y, test_size=0.3, random_state=seed, stratify=y)
            ps, st, hist = warm(Xtr, Ytr, h, seed, collect=True)
            f, dead = features(Xtr, ps, hist)
            data[(h, seed)] = (f, dead, Xtr, Xte, Ytr, Yte, yte)
        print("collected width", h, flush=True)

    results = []
    for h in WIDTHS:
        # seed-wise 5-fold CV
        folds = np.array_split(np.arange(SEEDS), 5)
        pred = {}
        for k, te_seeds in enumerate(folds):
            tr_rows, tr_lab = [], []
            for s in range(SEEDS):
                if s in te_seeds:
                    continue
                f, dead, *_ = data[(h, s)]
                tr_rows.append(f); tr_lab.append(dead.astype(int))
            Xd = np.vstack(tr_rows); yd = np.concatenate(tr_lab)
            if yd.min() == yd.max():
                for s in te_seeds:
                    pred[(h, s)] = np.zeros(len(data[(h, s)][0]))
                continue
            m = LogisticRegression(max_iter=2000).fit(Xd, yd)
            for s in te_seeds:
                f = data[(h, s)][0]
                pred[(h, s)] = m.predict_proba(f)[:, 1]
        all_lab = np.concatenate([data[(h, s)][1].astype(int) for s in range(SEEDS)])
        all_pred = np.concatenate([pred[(h, s)] for s in range(SEEDS)])
        auc = roc_auc_score(all_lab, all_pred) if all_lab.min() != all_lab.max() else float("nan")
        for seed in range(SEEDS):
            f, dead, Xtr, Xte, Ytr, Yte, yte = data[(h, seed)]
            ps, st, _ = warm(Xtr, Ytr, h, seed, collect=False)
            ctrl = finish(Xtr, Ytr, ps, st)
            orc = finish(Xtr, Ytr, repair_units(ps, np.where(dead)[0], h, Xtr.shape[1], seed), st)
            pidx = np.where(pred[(h, seed)] > 0.5)[0]
            prd = finish(Xtr, Ytr, repair_units(ps, pidx, h, Xtr.shape[1], seed), st)
            results.append({"width": h, "seed": seed, "dead": int(dead.sum()),
                            "n_pred": int(len(pidx)),
                            "acc_ctrl": acc(Xte, yte, ctrl),
                            "acc_oracle": acc(Xte, yte, orc),
                            "acc_pred": acc(Xte, yte, prd)})
        print("width", h, "AUC", round(auc, 3), flush=True)
    (ROOT / "digits_e2e.json").write_text(json.dumps(results), encoding="utf-8")
    print(f"{'w':>3} {'ctrl':>7} {'oracle':>7} {'pred':>7} {'d_orc':>7} {'d_prd':>7} {'win_prd':>8}")
    for h in WIDTHS:
        sub = [r for r in results if r["width"] == h]
        c = np.mean([r["acc_ctrl"] for r in sub])
        o = np.mean([r["acc_oracle"] for r in sub])
        p = np.mean([r["acc_pred"] for r in sub])
        w = np.mean([r["acc_pred"] > r["acc_ctrl"] for r in sub])
        print(f"{h:3d} {c:7.4f} {o:7.4f} {p:7.4f} {100*(o-c):+7.2f} {100*(p-c):+7.2f} {w:8.2f}")


if __name__ == "__main__":
    main()
