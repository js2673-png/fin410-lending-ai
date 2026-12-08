"""Default-probability models: grade-only baseline, logistic regression, random forest.

All preprocessing (imputation, scaling, one-hot encoding) lives inside each
scikit-learn Pipeline, so it is learned from the training rows only.
Hyper-parameters are chosen on the validation period; the test period is used once.
"""
from __future__ import annotations

import itertools
import time

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .features import CATEGORICAL_FEATURES, GRADE_ONLY_FEATURES, NUMERIC_FEATURES


def _preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                                sparse_output=False)
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def grade_only_model() -> Pipeline:
    """Logistic regression on LendingClub's sub-grade alone (the non-ML benchmark)."""
    pre = ColumnTransformer([("grade", StandardScaler(), GRADE_ONLY_FEATURES)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


def logistic_model(C_reg: float = 1.0) -> Pipeline:
    return Pipeline([("pre", _preprocessor(scale=True)),
                     ("clf", LogisticRegression(C=C_reg, max_iter=2000))])


def forest_model(n_estimators=300, max_depth=12, min_samples_leaf=100) -> Pipeline:
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                min_samples_leaf=min_samples_leaf, max_features="sqrt",
                                n_jobs=-1, random_state=C.SEED)
    return Pipeline([("pre", _preprocessor(scale=False)), ("clf", rf)])


# Small, deliberate grids (the point is an honest comparison, not a tuning contest).
GRIDS = {
    "logistic": {"C_reg": [0.01, 0.1, 1.0]},
    "random_forest": {"max_depth": [8, 12, 16, 20], "min_samples_leaf": [50, 200]},
}
QUICK_GRIDS = {
    "logistic": {"C_reg": [0.1, 1.0]},
    "random_forest": {"max_depth": [10], "min_samples_leaf": [100]},
}
BUILDERS = {"logistic": logistic_model, "random_forest": forest_model}


def tune_and_fit(X_train, y_train, X_valid, y_valid, quick=False, log=print):
    """Fit every grid point on train, score ROC-AUC on validation, keep the best.

    Returns (models, tuning_rows): models maps name -> fitted Pipeline (fit on the
    training period only); tuning_rows lists every grid point's validation AUC.
    """
    grids = QUICK_GRIDS if quick else GRIDS
    rf_trees = 150 if quick else 300
    models, rows = {}, []

    start = time.time()
    base = grade_only_model().fit(X_train, y_train)
    auc = roc_auc_score(y_valid, base.predict_proba(X_valid)[:, 1])
    rows.append({"model": "grade_only", "params": "-", "valid_auc": auc, "seconds": time.time() - start})
    models["grade_only"] = base
    log(f"    grade_only           valid AUC {auc:.4f}")

    for name, grid in grids.items():
        best = None
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            params = dict(zip(keys, values))
            if name == "random_forest":
                params["n_estimators"] = rf_trees
            start = time.time()
            model = BUILDERS[name](**params).fit(X_train, y_train)
            auc = roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1])
            secs = time.time() - start
            rows.append({"model": name, "params": str(params), "valid_auc": auc, "seconds": secs})
            log(f"    {name:<20} {params}  valid AUC {auc:.4f}  ({secs:.0f}s)")
            if best is None or auc > best[0]:
                best = (auc, model)
        models[name] = best[1]
    return models, rows
