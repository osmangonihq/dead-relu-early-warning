"""Evaluate the early-warning death predictor against baselines and transfers."""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parent
ROWS = json.loads((ROOT / "early_warning_results.json").read_text(encoding="utf-8"))

FEATURES_FULL = ["margin", "frac_active_0", "mean_z", "abs_w", "abs_b",
                 "g_w", "g_b", "active_count", "drift"]
FEATURES_MARGIN = ["margin", "abs_w", "abs_b"]
FEATURES_ACTIVE = ["frac_active_0"]


def mat(rows, feats):
    return np.array([[r[f] for f in feats] for r in rows])


def labels(rows):
    return np.array([r["dead"] for r in rows], dtype=int)


def cv_auc(X, y, model="logistic", folds=5, seed=0):
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    pred = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        if model == "logistic":
            m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
        else:
            m = HistGradientBoostingClassifier(random_state=seed).fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, pred)), float(accuracy_score(y, pred > 0.5))


def transfer(rows, train_mask, test_mask, feats, model="logistic"):
    Xtr, ytr = mat(rows, feats)[train_mask], labels(rows)[train_mask]
    Xte, yte = mat(rows, feats)[test_mask], labels(rows)[test_mask]
    if model == "logistic":
        m = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    else:
        m = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
    pred = m.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(yte, pred)), float(accuracy_score(yte, pred > 0.5))


if __name__ == "__main__":
    results = {}
    y = labels(ROWS)
    for name, feats in (("full_features", FEATURES_FULL),
                        ("initial_margin_only", FEATURES_MARGIN),
                        ("activation_rate_only", FEATURES_ACTIVE)):
        auc, acc = cv_auc(mat(ROWS, feats), y)
        results[name] = {"auc": auc, "accuracy": acc}
    auc_g, acc_g = cv_auc(mat(ROWS, FEATURES_FULL), y, model="gbdt")
    results["full_features_gbdt"] = {"auc": auc_g, "accuracy": acc_g}

    srcs = sorted({r["source"] for r in ROWS})
    loso = {}
    for s in srcs:
        tr = np.array([r["source"] != s for r in ROWS])
        te = ~tr
        a, acc = transfer(ROWS, tr, te, FEATURES_FULL)
        loso[s] = {"auc": a, "accuracy": acc}
    results["leave_one_source_out"] = loso

    w_tr = np.array([r["width"] == 8 for r in ROWS])
    w_te = np.array([r["width"] == 16 for r in ROWS])
    results["width_transfer_8_to_16"] = dict(zip(("auc", "accuracy"),
        transfer(ROWS, w_tr, w_te, FEATURES_FULL)))

    opt_tr = np.array([r["opt"] == "sgd" for r in ROWS])
    opt_tr2 = np.array([r["opt"] in ("sgd", "momentum") for r in ROWS])
    a, acc = transfer(ROWS, opt_tr2, np.array([r["opt"] == "adam" for r in ROWS]), FEATURES_FULL)
    results["optimiser_transfer_adam2"] = {"auc": a, "accuracy": acc}

    print(json.dumps(results, indent=2))
    (ROOT / "early_warning_evaluation.json").write_text(json.dumps(results, indent=2),
                                                        encoding="utf-8")
    print("evaluation written")
