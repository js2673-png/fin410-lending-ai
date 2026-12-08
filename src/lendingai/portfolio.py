"""Turn default predictions into investment decisions and measure the money.

For every loan we know (after the fact) exactly how much cash the investor got
back. This module answers, for each selection strategy:

* EXPECTED, at decision time (using only the model and the training period):
  expected credit loss = PD x LGD x amount, and expected profit.
* REALIZED, on the test loans: interest earned, credit losses, fees, net
  profit or loss, ROI and default rate.
* RISK for a small investor: a Monte Carlo of a $10,000 portfolio of $25 notes.

Returns are nominal over the life of the loans (up to 3 years), not annualised.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# ----------------------------------------------------------------- per-loan cash flows


def loan_cashflows(df: pd.DataFrame, service_fee: float = C.SERVICE_FEE) -> pd.DataFrame:
    """Realized results per $1 invested in each loan.

    total_pymnt already includes recoveries, so recoveries are NOT added again.
    LendingClub kept `service_fee` of each borrower payment and charged a
    collection fee on recoveries (collection_recovery_fee).
    """
    funded = df["funded_amnt"].astype(float)
    borrower_paid = df["total_pymnt"] - df["recoveries"]          # scheduled + prepaid payments
    net_recoveries = df["recoveries"] - df["collection_recovery_fee"]
    net_cash = (1 - service_fee) * borrower_paid + net_recoveries
    out = pd.DataFrame(index=df.index)
    out["interest"] = (1 - service_fee) * (df["total_rec_int"] + df["total_rec_late_fee"]) / funded
    out["credit_loss"] = ((funded - df["total_rec_prncp"] - net_recoveries) / funded).clip(lower=0)
    out.loc[df["default"] == 0, "credit_loss"] = 0.0
    out["fee_on_principal"] = service_fee * df["total_rec_prncp"] / funded
    out["roi"] = net_cash / funded - 1                               # profit per $1 invested
    out["capital_years"] = capital_years(df)
    return out


CHARGE_OFF_LAG_MONTHS = 5  # LendingClub charged a loan off ~150 days after the last payment


def capital_years(df: pd.DataFrame, term: int = C.TERM_MONTHS) -> pd.Series:
    """Approximate dollar-years of capital tied up per $1 invested.

    Assumes the scheduled (amortising) balance is outstanding each month until the
    last payment; a paid-off loan then returns the rest (prepayment), a defaulted
    loan keeps its balance at risk for CHARGE_OFF_LAG_MONTHS more months.
    Used only to turn life-of-loan ROI into an approximate annual return.
    """
    r = (df["int_rate"].to_numpy() / 12)[:, None]
    issue, last = df["issue_d"], df["last_pymnt_d"]
    months = ((last.dt.year - issue.dt.year) * 12 + (last.dt.month - issue.dt.month)).fillna(0)
    months = months.clip(0, term).to_numpy()[:, None]
    k = np.arange(term)[None, :]
    growth = (1 + r) ** term
    balance = (growth - (1 + r) ** k) / (growth - 1)                  # balance at start of month k
    active = (k < months)
    years = (balance * active).sum(axis=1) / 12
    last_balance = np.take_along_axis(balance, np.clip(months.astype(int), 0, term - 1), axis=1)[:, 0]
    defaulted = df["default"].to_numpy() == 1
    years = years + np.where(defaulted, last_balance * CHARGE_OFF_LAG_MONTHS / 12, 0.0)
    return pd.Series(years, index=df.index)


# ----------------------------------------------------------------- ex-ante economics


def fit_economics(train: pd.DataFrame) -> dict:
    """Learn, from the TRAINING period only, what a paid-off or a defaulted loan returns.

    * interest_factor: for fully paid loans, ROI / interest rate (how many "years
      of interest" a paid-off 36-month loan earns after prepayments; ~1.5).
    * default_roi[grade]: average ROI of a charged-off loan in each grade (negative).
    * lgd[grade]: average share of principal lost when a loan in that grade defaults.
    """
    cf = loan_cashflows(train)
    paid = train["default"] == 0
    factor = float((cf.loc[paid, "roi"] / train.loc[paid, "int_rate"]).mean())
    by_grade = pd.DataFrame({"grade": train["grade"], "roi": cf["roi"], "loss": cf["credit_loss"],
                             "default": train["default"]})
    bad = by_grade[by_grade["default"] == 1].groupby("grade")
    return {
        "interest_factor": factor,
        "default_roi": bad["roi"].mean().to_dict(),
        "lgd": bad["loss"].mean().to_dict(),
    }


def expected_values(df: pd.DataFrame, pd_hat: np.ndarray, econ: dict, stress: float = 1.0) -> pd.DataFrame:
    """Per-$1 expected loss and expected profit for each loan, given predicted PD.

    stress > 1 scales every PD up (e.g. 1.5 = defaults run 50% above the model)."""
    pd_hat = np.clip(np.asarray(pd_hat) * stress, 0, 1)
    lgd = df["grade"].map(econ["lgd"]).astype(float).to_numpy()
    roi_paid = econ["interest_factor"] * df["int_rate"].to_numpy()
    roi_default = df["grade"].map(econ["default_roi"]).astype(float).to_numpy()
    return pd.DataFrame({
        "pd": pd_hat,
        "expected_loss": pd_hat * lgd,
        "expected_roi": (1 - pd_hat) * roi_paid + pd_hat * roi_default,
    }, index=df.index)


# ----------------------------------------------------------------- strategies

STRATEGY_ORDER = [
    "Benchmark: buy every loan",
    "Rule: lowest-rate 20% (no ML)",
    "Model: conservative (lowest PD 20%)",
    "Model: balanced (best expected return 20%)",
    "Rule: highest-rate 20% (no ML)",
    "Model: risk-seeking (high rate, PD-screened)",
]


def strategy_cutoffs(valid: pd.DataFrame, ev_valid: pd.DataFrame, share=C.SELECT_SHARE) -> dict:
    """Selection thresholds fixed on the VALIDATION period, then applied to test."""
    hi_rate = valid["int_rate"] >= valid["int_rate"].quantile(1 - share)
    return {
        "rate_low": float(valid["int_rate"].quantile(share)),
        "rate_high": float(valid["int_rate"].quantile(1 - share)),
        "pd_low": float(ev_valid["pd"].quantile(share)),
        "er_high": float(ev_valid["expected_roi"].quantile(1 - share)),
        "pd_screen_high_rate": float(ev_valid.loc[hi_rate, "pd"].median()),
    }


def select(df: pd.DataFrame, ev: pd.DataFrame, cut: dict) -> dict:
    """Boolean masks (one per strategy) over the rows of df."""
    rate = df["int_rate"]
    return {
        STRATEGY_ORDER[0]: pd.Series(True, index=df.index),
        STRATEGY_ORDER[1]: rate <= cut["rate_low"],
        STRATEGY_ORDER[2]: ev["pd"] <= cut["pd_low"],
        STRATEGY_ORDER[3]: ev["expected_roi"] >= cut["er_high"],
        STRATEGY_ORDER[4]: rate >= cut["rate_high"],
        STRATEGY_ORDER[5]: (rate >= cut["rate_high"]) & (ev["pd"] <= cut["pd_screen_high_rate"]),
    }


def summarize(df, cf, ev, masks, ev_stress=None, per=100_000, n_boot=1000, seed=C.SEED) -> pd.DataFrame:
    """Equal dollars in every selected loan; money figures are per `per` dollars invested."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, m in masks.items():
        m = m.to_numpy()
        roi = cf["roi"].to_numpy()[m]
        boot = [roi[rng.integers(0, len(roi), len(roi))].mean() for _ in range(n_boot)]
        rows.append({
            "strategy": name,
            "loans": int(m.sum()),
            "share_of_test_loans": float(m.mean()),
            "avg_interest_rate": float(df["int_rate"].to_numpy()[m].mean()),
            "predicted_default_rate": float(ev["pd"].to_numpy()[m].mean()),
            "actual_default_rate": float(df["default"].to_numpy()[m].mean()),
            "expected_loss_$": per * float(ev["expected_loss"].to_numpy()[m].mean()),
            "actual_credit_loss_$": per * float(cf["credit_loss"].to_numpy()[m].mean()),
            "expected_profit_$": per * float(ev["expected_roi"].to_numpy()[m].mean()),
            "interest_earned_$": per * float(cf["interest"].to_numpy()[m].mean()),
            "fees_on_principal_$": per * float(cf["fee_on_principal"].to_numpy()[m].mean()),
            "actual_profit_$": per * float(roi.mean()),
            "actual_roi": float(roi.mean()),
            "approx_annual_return": float(roi.sum() / cf["capital_years"].to_numpy()[m].sum()),
            "stress_profit_$": (per * float(ev_stress["expected_roi"].to_numpy()[m].mean())
                                if ev_stress is not None else float("nan")),
            "roi_ci_low": float(np.percentile(boot, 2.5)),
            "roi_ci_high": float(np.percentile(boot, 97.5)),
        })
    return pd.DataFrame(rows)


def monte_carlo(cf, masks, dollars=C.PORTFOLIO_DOLLARS, note=C.NOTE_SIZE,
                n_sims=C.N_SIMULATIONS, seed=C.SEED) -> tuple[pd.DataFrame, dict]:
    """Small investor: `dollars` split into `note`-sized pieces of randomly chosen eligible loans.

    Returns a summary table and the raw simulated profits (for plotting).
    """
    rng = np.random.default_rng(seed)
    k = dollars // note
    roi_all = cf["roi"].to_numpy()
    rows, sims = [], {}
    for name, m in masks.items():
        pool = roi_all[m.to_numpy()]
        profits = np.array([note * rng.choice(pool, size=k, replace=False).sum() for _ in range(n_sims)])
        sims[name] = profits
        rows.append({
            "strategy": name,
            "notes": int(k),
            "mean_profit_$": float(profits.mean()),
            "median_profit_$": float(np.median(profits)),
            "worst_5pct_$": float(np.percentile(profits, 5)),
            "best_5pct_$": float(np.percentile(profits, 95)),
            "chance_of_losing_money": float((profits < 0).mean()),
        })
    return pd.DataFrame(rows), sims
