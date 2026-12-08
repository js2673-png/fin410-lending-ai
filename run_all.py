"""Single entry point: reproduce every number and figure in the README.

    python run_all.py            # full run   -> results/full/   (about 5 minutes)
    python run_all.py --quick    # quick run  -> results/quick/  (under 1 minute)

Steps: download data (pinned + hash-checked) -> build cohort -> data
understanding -> features -> tune models on validation -> evaluate on test ->
portfolio backtest in dollars -> figures -> results summary.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from lendingai import config as C  # noqa: E402
from lendingai import data, evaluate, features, models, plots, portfolio, report  # noqa: E402


def main(quick: bool) -> None:
    t0 = time.time()
    mode = "quick" if quick else "full"
    out = C.RESULTS / mode
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    print(f"== FIN 410 Project 2 — {mode} run ==")

    print("[1/7] Data: download + build cohort")
    df = data.build_cohort()
    log = json.loads((C.DATA_PROCESSED / "cohort_log.json").read_text())
    if quick:  # same design, 25% random sample of loans in every month
        df = (df.groupby(df["issue_d"].dt.to_period("M"), group_keys=False)
                .sample(frac=0.25, random_state=C.SEED).sort_values(["issue_d", "loan_key"]).reset_index(drop=True))
    splits = data.split_by_time(df)
    print(f"      {len(df):,} loans | " + " | ".join(f"{k} {len(v):,}" for k, v in splits.items()))

    print("[2/7] Data understanding")
    by_year = df.groupby(df["issue_d"].dt.year).agg(
        loans=("default", "size"), default_rate=("default", "mean"), avg_interest_rate=("int_rate", "mean"),
        avg_loan_amount=("loan_amnt", "mean")).reset_index().rename(columns={"issue_d": "issue_year"})
    by_grade = df.groupby("grade").agg(loans=("default", "size"), default_rate=("default", "mean"),
                                       avg_interest_rate=("int_rate", "mean")).reset_index()
    X_all = features.make_features(df)
    missing = X_all[features.NUMERIC_FEATURES].isna().mean().rename("share_missing")
    by_year.to_csv(out / "data_by_year.csv", index=False)
    by_grade.to_csv(out / "data_by_grade.csv", index=False)
    missing[missing > 0].to_csv(out / "missing_values.csv")
    split_tbl = pd.DataFrame([{"split": k, "first_issue": v["issue_d"].min().date(), "last_issue": v["issue_d"].max().date(),
                               "loans": len(v), "default_rate": v["default"].mean()} for k, v in splits.items()])
    split_tbl.to_csv(out / "splits.csv", index=False)
    plots.default_by_grade(df, figs / "01_default_by_grade.png")
    plots.default_by_vintage(df, figs / "02_default_by_vintage.png")

    print("[3/7] Features (origination-time allowlist)")
    X = {k: features.make_features(v) for k, v in splits.items()}
    y = {k: v["default"].to_numpy() for k, v in splits.items()}
    print(f"      {X['train'].shape[1]} input columns; leakage check passed")

    print("[4/7] Models: tune on validation period")
    fitted, tuning = models.tune_and_fit(X["train"], y["train"], X["valid"], y["valid"], quick=quick,
                                         log=lambda s: print("  " + s))
    pd.DataFrame(tuning).to_csv(out / "model_tuning.csv", index=False)

    print("[5/7] Evaluate on test period (used once)")
    metrics, probs, calib = evaluate.evaluate_models(fitted, X, y, log=lambda s: print("  " + s))
    metrics.to_csv(out / "model_metrics.csv", index=False)
    for name, tbl in calib.items():
        tbl.to_csv(out / f"calibration_{name}.csv", index=False)
    best = max(["logistic", "random_forest"], key=lambda n: metrics.set_index("model").loc[n, "valid_auc"])
    print(f"      model used for strategies (best validation AUC): {best}")

    print("[6/7] Portfolio backtest")
    econ = portfolio.fit_economics(splits["train"])
    (out / "economics.json").write_text(json.dumps(econ, indent=2))
    cf_test = portfolio.loan_cashflows(splits["test"])
    strategy_tables, cutoffs = {}, {}
    for name in ["logistic", "random_forest"]:  # the grade-only benchmark is covered by the "Rule" strategies
        ev_valid = portfolio.expected_values(splits["valid"], probs[name]["valid"], econ)
        ev_test = portfolio.expected_values(splits["test"], probs[name]["test"], econ)
        cutoffs[name] = portfolio.strategy_cutoffs(splits["valid"], ev_valid)
        masks = portfolio.select(splits["test"], ev_test, cutoffs[name])
        ev_stress = portfolio.expected_values(splits["test"], probs[name]["test"], econ, stress=1.5)
        tbl = portfolio.summarize(splits["test"], cf_test, ev_test, masks, ev_stress=ev_stress)
        tbl.insert(0, "model", name)
        strategy_tables[name] = (tbl, masks)
        tbl.to_csv(out / f"strategies_{name}.csv", index=False)
    (out / "strategy_cutoffs.json").write_text(json.dumps(cutoffs, indent=2))
    main_tbl, main_masks = strategy_tables[best]
    main_tbl.to_csv(out / "strategies.csv", index=False)
    mc, sims = portfolio.monte_carlo(cf_test, main_masks)
    mc.to_csv(out / "monte_carlo_10k.csv", index=False)
    for _, r in main_tbl.iterrows():
        print(f"      {r['strategy']:<46} profit/$100k ${r['actual_profit_$']:>8,.0f}  "
              f"ROI {r['actual_roi']:6.2%} (~{r['approx_annual_return']:.1%}/yr)  defaults {r['actual_default_rate']:.1%}")

    print("[7/7] Figures + summary")
    plots.roc_curves(y["test"], probs, metrics, figs / "03_roc_test.png")
    plots.calibration(calib, figs / "04_calibration_test.png")
    plots.strategy_profit(main_tbl, figs / "05_strategy_profit.png")
    plots.monte_carlo(sims, mc, figs / "06_monte_carlo_10k.png")
    plots.lr_coefficients(fitted["logistic"], figs / "07_logistic_drivers.png")
    imp = plots.permutation_importance_chart(fitted["random_forest"], X["test"], y["test"],
                                             figs / "08_forest_importance.png", n_rows=5_000 if quick else 20_000)
    imp.to_csv(out / "forest_permutation_importance.csv", index=False)

    info = {
        "mode": mode, "seconds": round(time.time() - t0, 1), "seed": C.SEED,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__, "data_source": f"{C.SOURCE_REPO}@{C.SOURCE_COMMIT}",
        "cohort_steps": log, "loans_used": len(df), "strategy_model": best,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    report.write_summary(out, info, split_tbl, metrics, main_tbl, mc, econ, best)
    print(f"Done in {info['seconds']:.0f}s -> {out.relative_to(ROOT)}/summary.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="25%% sample and a smaller grid (fast check)")
    main(parser.parse_args().quick)
