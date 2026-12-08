"""Unit tests for the parts that decide the results: target, cohort, split,
leakage guard and the money calculations. They use synthetic loans only."""
import numpy as np
import pandas as pd
import pytest

from lendingai import config as C
from lendingai import data, features, portfolio


# ------------------------------------------------------------------ target and cohort
def test_target_mapping():
    s = pd.Series(["Fully Paid", "Charged Off", "Current", "Late (31-120 days)", "Default"])
    out = data.label_outcome(s)
    assert out.iloc[0] == 0 and out.iloc[1] == 1
    assert out.iloc[2:].isna().all()  # unresolved loans have no label


def test_cohort_keeps_only_final_36_month_loans(loans):
    raw = pd.DataFrame([
        loans(),                                                          # kept
        loans(loan_status="Charged Off"),                                 # kept
        loans(loan_status="Current"),                                     # unresolved
        loans(term=" 60"),                                                # wrong term
        loans(issue_d=pd.Timestamp("2014-10-01")),                        # too recent
        loans(loan_status="Does not meet the credit policy. Status:Fully Paid"),
    ])
    log = {}
    out = data.filter_cohort(raw, log)
    assert len(out) == 2
    assert out["default"].tolist() == [0, 1]
    assert log["raw rows"] == 6 and log["final outcome (Fully Paid / Charged Off)"] == 2


def test_split_is_chronological_and_complete(loans):
    months = pd.date_range("2012-01-01", "2014-09-01", freq="MS")
    df = pd.DataFrame([loans(issue_d=m) for m in months])
    s = data.split_by_time(df)
    assert sum(len(v) for v in s.values()) == len(df)
    assert s["train"]["issue_d"].max() < s["valid"]["issue_d"].min()
    assert s["valid"]["issue_d"].max() < s["test"]["issue_d"].min()
    assert s["train"]["issue_d"].max() == pd.Timestamp(C.TRAIN_END)


# ------------------------------------------------------------------ leakage guard
def test_features_use_allowlist_only(loans):
    X = features.make_features(pd.DataFrame([loans(), loans(loan_status="Charged Off")]))
    assert list(X.columns) == features.FEATURES
    assert not set(X.columns) & features.FORBIDDEN


def test_features_ignore_outcome_columns(loans):
    """Changing every post-origination field must not change a single feature value."""
    a = pd.DataFrame([loans()])
    b = pd.DataFrame([loans(loan_status="Charged Off", total_pymnt=1.0, total_rec_prncp=1.0,
                            recoveries=500.0, last_pymnt_d=pd.Timestamp("2014-03-01"))])
    pd.testing.assert_frame_equal(features.make_features(a), features.make_features(b))


def test_leakage_guard_raises():
    with pytest.raises(ValueError):
        features.assert_no_leakage(["int_rate", "total_pymnt"])
    with pytest.raises(ValueError):
        features.assert_no_leakage(["int_rate", "some_new_column"])


def test_sub_grade_and_emp_length_parsing():
    assert features.sub_grade_to_num(pd.Series(["A1", "B3", "G5"])).tolist() == [1, 8, 35]
    years = features.emp_length_to_years(pd.Series(["< 1 year", "1 year", "10+ years", None]))
    assert years.iloc[:3].tolist() == [0, 1, 10] and np.isnan(years.iloc[3])


# ------------------------------------------------------------------ money
def test_roi_fully_paid(loans):
    df = pd.DataFrame([loans()]).assign(default=0)
    cf = portfolio.loan_cashflows(df, service_fee=0.01)
    expected = 0.99 * 11_957 / 10_000 - 1
    assert cf["roi"].iloc[0] == pytest.approx(expected)
    assert cf["credit_loss"].iloc[0] == 0


def test_roi_default_does_not_double_count_recoveries(loans):
    # Borrower paid 3,000 (2,000 principal + 1,000 interest); 500 recovered later, 50 collection fee.
    # LendingClub's total_pymnt already INCLUDES the 500 recovery.
    df = pd.DataFrame([loans(loan_status="Charged Off", total_pymnt=3_500.0, total_rec_prncp=2_000.0,
                             total_rec_int=1_000.0, recoveries=500.0, collection_recovery_fee=50.0)]).assign(default=1)
    cf = portfolio.loan_cashflows(df, service_fee=0.0)
    assert cf["roi"].iloc[0] == pytest.approx((3_000 + 450) / 10_000 - 1)
    assert cf["credit_loss"].iloc[0] == pytest.approx((10_000 - 2_000 - 450) / 10_000)


def test_capital_years_full_schedule(loans):
    """A loan paid exactly on schedule ties up the sum of its monthly balances."""
    df = pd.DataFrame([loans(last_pymnt_d=pd.Timestamp("2017-01-01"))]).assign(default=0)
    r, n = 0.12 / 12, 36
    bal = [((1 + r) ** n - (1 + r) ** k) / ((1 + r) ** n - 1) for k in range(n)]
    assert portfolio.capital_years(df).iloc[0] == pytest.approx(sum(bal) / 12)


def test_expected_values_limits(loans):
    df = pd.DataFrame([loans(grade="B", int_rate=0.10)] * 2)
    econ = {"interest_factor": 1.3, "default_roi": {"B": -0.4}, "lgd": {"B": 0.5}}
    ev = portfolio.expected_values(df, np.array([0.0, 1.0]), econ)
    assert ev["expected_roi"].tolist() == pytest.approx([0.13, -0.4])
    assert ev["expected_loss"].tolist() == pytest.approx([0.0, 0.5])
    stressed = portfolio.expected_values(df, np.array([0.8, 0.8]), econ, stress=1.5)
    assert stressed["pd"].max() == 1.0  # probabilities are capped at 1
