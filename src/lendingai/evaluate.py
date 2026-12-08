"""Model evaluation on the held-out test period.

Reports ranking quality (ROC-AUC with bootstrap confidence intervals), the
classification trade-off at a threshold chosen on the validation period
(precision, recall, confusion matrix) and probability calibration (Brier
score and a reliability table).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score)

from . import config as C


def choose_threshold(y_valid, p_valid) -> float:
    """Probability cut-off that maximises F1 on the validation period."""
    grid = np.round(np.arange(0.05, 0.50, 0.005), 3)
    scores = [f1_score(y_valid, p_valid >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def bootstrap_auc(y, scores: dict, n_boot=500, seed=C.SEED) -> pd.DataFrame:
    """Paired bootstrap of test ROC-AUC for several models (same resampled loans)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    names = list(scores)
    draws = {n: [] for n in names}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for n in names:
            draws[n].append(roc_auc_score(y[idx], np.asarray(scores[n])[idx]))
    return pd.DataFrame(draws)


def classification_report(y_test, p_test, threshold) -> dict:
    pred = (p_test >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "flagged_share": float(pred.mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def calibration_table(y, p, n_bins=10) -> pd.DataFrame:
    """Loans grouped into deciles of predicted PD: predicted vs actual default rate."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False)
    return d.groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index()


def evaluate_models(models, X, y, log=print):
    """Score every model on validation (threshold) and test (all metrics)."""
    rows, probs, calib = [], {}, {}
    for name, model in models.items():
        p_valid = model.predict_proba(X["valid"])[:, 1]
        p_test = model.predict_proba(X["test"])[:, 1]
        probs[name] = {"valid": p_valid, "test": p_test}
        thr = choose_threshold(y["valid"], p_valid)
        row = {
            "model": name,
            "valid_auc": roc_auc_score(y["valid"], p_valid),
            "test_auc": roc_auc_score(y["test"], p_test),
            "test_pr_auc": average_precision_score(y["test"], p_test),
            "test_brier": brier_score_loss(y["test"], p_test),
            "test_log_loss": log_loss(y["test"], p_test),
            "test_mean_pd": float(p_test.mean()),
            "test_default_rate": float(np.mean(y["test"])),
        }
        row.update(classification_report(y["test"], p_test, thr))
        rows.append(row)
        calib[name] = calibration_table(y["test"], p_test)
        log(f"    {name:<14} test AUC {row['test_auc']:.4f}  Brier {row['test_brier']:.4f}  "
            f"recall {row['recall']:.3f} @ {thr}")
    metrics = pd.DataFrame(rows)

    boot = bootstrap_auc(y["test"], {n: probs[n]["test"] for n in models})
    ci = []
    for n in models:
        lo, hi = np.percentile(boot[n], [2.5, 97.5])
        diff = boot[n] - boot["grade_only"]
        dlo, dhi = np.percentile(diff, [2.5, 97.5])
        ci.append({"model": n, "test_auc_ci_low": lo, "test_auc_ci_high": hi,
                   "auc_gain_vs_grade": float(diff.mean()), "gain_ci_low": dlo, "gain_ci_high": dhi})
    metrics = metrics.merge(pd.DataFrame(ci), on="model")
    return metrics, probs, calib
