"""Download the raw LendingClub files and build the study cohort.

Steps
1. download_raw(): fetch the yearly .rda files from a pinned GitHub commit and
   verify their SHA-256 hashes (skip files already present and valid).
2. build_cohort(): keep 36-month loans issued Jun-2007..Sep-2014 that reached a
   final outcome (Fully Paid / Charged Off), keep only the columns we need, and
   write data/processed/loans.csv.gz plus a cohort log.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
import warnings

import pandas as pd
import pyreadr

from . import config as C

# Columns known when the loan is issued (candidate model inputs).
ORIGINATION_COLUMNS = [
    "loan_amnt", "int_rate", "installment", "grade", "sub_grade", "emp_length",
    "home_ownership", "annual_inc", "verification_status", "purpose", "addr_state",
    "dti", "delinq_2yrs", "earliest_cr_line", "inq_last_6mths", "mths_since_last_delinq",
    "mths_since_last_record", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "initial_list_status", "pub_rec_bankruptcies", "tax_liens",
    "collections_12_mths_ex_med", "acc_now_delinq", "delinq_amnt", "chargeoff_within_12_mths",
]
# Columns known only AFTER issue. Used for the target and for measuring returns,
# never as model inputs (see features.FORBIDDEN).
OUTCOME_COLUMNS = [
    "loan_status", "funded_amnt", "total_pymnt", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee", "last_pymnt_d",
]
ID_COLUMNS = ["loan_key", "issue_d", "term"]  # public files have blank ids


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(years=C.YEARS, verbose=True) -> list:
    """Download each yearly file once and check its hash. Returns the local paths."""
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    paths = []
    for year in years:
        path = C.DATA_RAW / f"LendingClubData_{year}.rda"
        expected = C.SOURCE_SHA256[year]
        if not (path.exists() and _sha256(path) == expected):
            url = C.SOURCE_URL.format(year=year)
            if verbose:
                print(f"  downloading {url}")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            got = _sha256(tmp)
            if got != expected:
                tmp.unlink()
                raise RuntimeError(f"SHA-256 mismatch for {year}: got {got}, expected {expected}")
            tmp.replace(path)
        elif verbose:
            print(f"  {path.name} already present (hash OK)")
        paths.append(path)
    return paths


def load_year(year: int) -> pd.DataFrame:
    """Read one yearly .rda file into a DataFrame (all original columns)."""
    with warnings.catch_warnings():  # pyreadr warns harmlessly when casting all-missing columns
        warnings.simplefilter("ignore", RuntimeWarning)
        result = pyreadr.read_r(str(C.DATA_RAW / f"LendingClubData_{year}.rda"))
    return next(iter(result.values()))


def label_outcome(status: pd.Series) -> pd.Series:
    """Map final loan status to the target: 1 = Charged Off, 0 = Fully Paid, NaN otherwise."""
    return status.astype(str).map(C.FINAL_STATUSES).astype("float")


def filter_cohort(df: pd.DataFrame, log: dict | None = None) -> pd.DataFrame:
    """Apply the cohort rules to one raw yearly table; record row counts in `log`."""
    out = df.reset_index(drop=True).copy()
    out["issue_d"] = pd.to_datetime(out["issue_d"])
    # Stable key: issue year + row position in the original yearly file.
    out["loan_key"] = out["issue_d"].dt.year.astype(str) + "-" + out.index.astype(str).str.zfill(6)
    out["term"] = pd.to_numeric(out["term"].astype(str).str.strip(), errors="coerce")
    steps = [
        ("raw rows", None),
        ("36-month term", out["term"] == C.TERM_MONTHS),
        (f"issued {C.ISSUE_START[:7]}..{C.ISSUE_END[:7]}",
         out["issue_d"].between(pd.Timestamp(C.ISSUE_START), pd.Timestamp(C.ISSUE_END))),
        ("meets current credit policy",
         ~out["loan_status"].astype(str).str.startswith("Does not meet the credit policy")),
        ("final outcome (Fully Paid / Charged Off)", out["loan_status"].astype(str).isin(list(C.FINAL_STATUSES))),
    ]
    keep = pd.Series(True, index=out.index)
    for name, mask in steps:
        if mask is not None:
            keep &= mask
        if log is not None:
            log[name] = log.get(name, 0) + int(keep.sum())
    out = out.loc[keep, ID_COLUMNS + ORIGINATION_COLUMNS + OUTCOME_COLUMNS].copy()
    out["default"] = label_outcome(out["loan_status"]).astype(int)
    return out


def build_cohort(force=False, verbose=True) -> pd.DataFrame:
    """Build (or load) data/processed/loans.csv.gz from the raw yearly files."""
    out_path = C.DATA_PROCESSED / "loans.csv.gz"
    if out_path.exists() and not force:
        return load_cohort()
    download_raw(verbose=verbose)
    log, parts = {}, []
    for year in C.YEARS:
        parts.append(filter_cohort(load_year(year), log))
        if verbose:
            print(f"  {year}: {len(parts[-1]):,} loans kept")
    df = pd.concat(parts, ignore_index=True).sort_values(["issue_d", "loan_key"]).reset_index(drop=True)
    for col in ["grade", "sub_grade", "emp_length", "home_ownership", "verification_status",
                "purpose", "addr_state", "initial_list_status", "loan_status"]:
        df[col] = df[col].astype(str)
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, compression={"method": "gzip", "mtime": 0})
    (C.DATA_PROCESSED / "cohort_log.json").write_text(json.dumps(log, indent=2))
    return load_cohort()


def load_cohort() -> pd.DataFrame:
    """Load the processed cohort with proper dtypes."""
    df = pd.read_csv(C.DATA_PROCESSED / "loans.csv.gz",
                     parse_dates=["issue_d", "earliest_cr_line", "last_pymnt_d"],
                     dtype={"loan_key": str, "emp_length": str})
    return df


def split_by_time(df: pd.DataFrame) -> dict:
    """Chronological train / validation / test split by issue month."""
    t_end, v_end = pd.Timestamp(C.TRAIN_END), pd.Timestamp(C.VALID_END)
    return {
        "train": df[df["issue_d"] <= t_end].copy(),
        "valid": df[(df["issue_d"] > t_end) & (df["issue_d"] <= v_end)].copy(),
        "test": df[df["issue_d"] > v_end].copy(),
    }
