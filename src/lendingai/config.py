"""Project-wide settings: paths, data source, study design, seeds.

Every other module imports from here, so the whole study design can be read in
one place. All paths are relative to the repository root.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# ---------------------------------------------------------------- reproducibility
SEED = 410  # one seed for every random step (sampling, forests, bootstrap, Monte Carlo)

# ---------------------------------------------------------------- data source
# LendingClub's public "LoanStats" files, as packaged in the MIT-licensed
# GitHub repository kuhnrl30/LendingClubData (snapshot published Nov 2017).
# Pinned to one commit so every run downloads byte-identical files.
SOURCE_REPO = "kuhnrl30/LendingClubData"
SOURCE_COMMIT = "b9203b82a0a12609f9a75ab2d625d2bcf76ecc69"
SOURCE_URL = (
    "https://raw.githubusercontent.com/" + SOURCE_REPO + "/" + SOURCE_COMMIT + "/data/LendingClubData_{year}.rda"
)
# SHA-256 of each yearly file (checked after download).
SOURCE_SHA256 = {
    2007: "42733a1c2c00b786b597451b4fbe4cd214bc9ffa4a352bc32be059ff796f3133",
    2008: "8d05bf7d2b4c91c3b317e096fb82378e06336920bd7fd8f4996a73d4dd920fb3",
    2009: "a9a33a2d317b4765b46dee1ef2fef0536fd14ccd05b4934276953e6dff219b8a",
    2010: "b0aeed35f11fbd0e8193193a61b2908cd4d235b897566037541a26c435777d2c",
    2011: "defaa6eab64069d1bd750b9bad1c2289887a31660fb5b9935ecd2e89c8e81464",
    2012: "ce871dec42aa272786d134ea3a806c06dd935affa25e1362812ed0ef6ef045f7",
    2013: "327fa7c171a26ea669f6ae731815de380b1dd06c5b9d6593bca646b96276b2c9",
    2014: "8c55dffaaef122fc230c12e04b40d47819af5ba14b7632ce7ba585eaabbe2ef2",
}
YEARS = sorted(SOURCE_SHA256)

# ---------------------------------------------------------------- study cohort
# The snapshot ends Nov 2017. 36-month loans issued up to Sep 2014 have had
# their full term (>99% have a final outcome). Later vintages and 60-month
# loans are mostly still "Current", so they are excluded to avoid censoring bias.
TERM_MONTHS = 36
ISSUE_START = "2007-06-01"
ISSUE_END = "2014-09-01"          # inclusive (issue_d is the 1st of the month)
FINAL_STATUSES = {"Fully Paid": 0, "Charged Off": 1}   # target: 1 = default

# Chronological split by issue month (no shuffling across time).
TRAIN_END = "2013-06-01"          # train: 2007-06 .. 2013-06
VALID_END = "2013-12-01"          # validation: 2013-07 .. 2013-12 ; test: 2014-01 .. 2014-09

# ---------------------------------------------------------------- investor economics
SERVICE_FEE = 0.01                # LendingClub charged investors 1% of each borrower payment
PORTFOLIO_DOLLARS = 10_000        # Monte Carlo investor: $10,000 ...
NOTE_SIZE = 25                    # ... spread over $25 notes (400 loans)
N_SIMULATIONS = 2_000
SELECT_SHARE = 0.20               # each strategy targets roughly the best/worst 20% of loans
