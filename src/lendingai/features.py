"""Feature engineering with an explicit allowlist (leakage guard).

Only information available on the day a loan is issued may enter a model.
`make_features` builds the model inputs from origination-time columns, and
`assert_no_leakage` fails loudly if any post-origination column slips in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Columns that are only known after the loan is issued (payments, status,
# recoveries, later credit pulls, hardship/settlement programmes). They may be
# used to build the target or to measure returns, but never as features.
FORBIDDEN = {
    "loan_status", "default", "funded_amnt_inv", "out_prncp", "out_prncp_inv",
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee", "last_pymnt_d",
    "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d", "pymnt_plan",
    "hardship_flag", "debt_settlement_flag", "settlement_status", "settlement_amount",
}

NUMERIC_FEATURES = [
    "loan_amnt", "int_rate", "installment", "sub_grade_num", "emp_years",
    "log_annual_inc", "dti", "payment_to_income", "loan_to_income",
    "delinq_2yrs", "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record",
    "open_acc", "pub_rec", "log_revol_bal", "revol_util", "total_acc", "credit_hist_months",
    "pub_rec_bankruptcies", "tax_liens", "collections_12_mths_ex_med", "acc_now_delinq",
    "log_delinq_amnt", "chargeoff_within_12_mths",
]
CATEGORICAL_FEATURES = [
    "home_ownership", "verification_status", "purpose", "addr_state", "initial_list_status",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# The non-ML benchmark model sees only LendingClub's own risk grade.
GRADE_ONLY_FEATURES = ["sub_grade_num"]


def sub_grade_to_num(sub_grade: pd.Series) -> pd.Series:
    """'A1' -> 1, 'A5' -> 5, 'B1' -> 6, ... 'G5' -> 35 (higher = riskier)."""
    s = sub_grade.astype(str).str.strip().str.upper()
    letter = s.str[0].map({g: i for i, g in enumerate("ABCDEFG")})
    number = pd.to_numeric(s.str[1], errors="coerce")
    return letter * 5 + number


def emp_length_to_years(emp_length: pd.Series) -> pd.Series:
    """'< 1 year' -> 0, '1 year' -> 1, '10+ years' -> 10, 'n/a'/missing -> NaN."""
    s = emp_length.astype("string").str.strip()
    s = s.str.replace("< 1", "0", regex=False).str.extract(r"(\d+)")[0]
    return pd.to_numeric(s, errors="coerce").astype(float)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model input table (one row per loan, FEATURES columns only)."""
    X = pd.DataFrame(index=df.index)
    income = df["annual_inc"].clip(lower=1_000)  # a handful of near-zero incomes
    X["loan_amnt"] = df["loan_amnt"]
    X["int_rate"] = df["int_rate"]
    X["installment"] = df["installment"]
    X["sub_grade_num"] = sub_grade_to_num(df["sub_grade"])
    X["emp_years"] = emp_length_to_years(df["emp_length"])
    X["log_annual_inc"] = np.log(income)
    X["dti"] = df["dti"]
    X["payment_to_income"] = 12 * df["installment"] / income
    X["loan_to_income"] = df["loan_amnt"] / income
    for col in ["delinq_2yrs", "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record",
                "open_acc", "pub_rec", "revol_util", "total_acc", "pub_rec_bankruptcies", "tax_liens",
                "collections_12_mths_ex_med", "acc_now_delinq", "chargeoff_within_12_mths"]:
        X[col] = pd.to_numeric(df[col], errors="coerce")
    X["log_revol_bal"] = np.log1p(df["revol_bal"].clip(lower=0))
    X["log_delinq_amnt"] = np.log1p(df["delinq_amnt"].clip(lower=0))
    months = (df["issue_d"].dt.year - df["earliest_cr_line"].dt.year) * 12 + (
        df["issue_d"].dt.month - df["earliest_cr_line"].dt.month)
    X["credit_hist_months"] = months
    X["home_ownership"] = df["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})
    for col in ["verification_status", "purpose", "addr_state", "initial_list_status"]:
        X[col] = df[col].astype(str)
    X = X[FEATURES]
    assert_no_leakage(X.columns)
    return X


def assert_no_leakage(columns) -> None:
    """Raise if any column is post-origination or outside the allowlist."""
    cols = set(columns)
    leaked = cols & FORBIDDEN
    if leaked:
        raise ValueError(f"post-origination columns used as features: {sorted(leaked)}")
    unknown = cols - set(FEATURES)
    if unknown:
        raise ValueError(f"columns not on the origination-time allowlist: {sorted(unknown)}")
