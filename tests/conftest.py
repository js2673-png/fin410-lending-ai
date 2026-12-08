import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_loan(**overrides):
    """One synthetic loan row with every column the pipeline reads."""
    row = {
        "loan_key": "2014-000001", "issue_d": pd.Timestamp("2014-01-01"), "term": " 36",
        "loan_amnt": 10_000, "funded_amnt": 10_000, "int_rate": 0.12, "installment": 332.14,
        "grade": "B", "sub_grade": "B3", "emp_length": "5 years", "home_ownership": "RENT",
        "annual_inc": 60_000, "verification_status": "Verified", "purpose": "credit_card",
        "addr_state": "NJ", "dti": 15.0, "delinq_2yrs": 0, "earliest_cr_line": pd.Timestamp("2004-01-01"),
        "inq_last_6mths": 1, "mths_since_last_delinq": float("nan"), "mths_since_last_record": float("nan"),
        "open_acc": 8, "pub_rec": 0, "revol_bal": 5_000, "revol_util": 0.4, "total_acc": 20,
        "initial_list_status": "f", "pub_rec_bankruptcies": 0, "tax_liens": 0,
        "collections_12_mths_ex_med": 0, "acc_now_delinq": 0, "delinq_amnt": 0,
        "chargeoff_within_12_mths": 0, "loan_status": "Fully Paid",
        "total_pymnt": 11_957.0, "total_rec_prncp": 10_000.0, "total_rec_int": 1_957.0,
        "total_rec_late_fee": 0.0, "recoveries": 0.0, "collection_recovery_fee": 0.0,
        "last_pymnt_d": pd.Timestamp("2017-01-01"),
    }
    row.update(overrides)
    return row


@pytest.fixture
def loans():
    return make_loan
