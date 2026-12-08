# Can AI Make Better Lending Investments?

**FIN 410 — Project 2 (NJIT, Fall 2026)**
**Team:** Joshua Saint Pierre (JS2673@NJIT.EDU), individual project
**AI coding agent:** Claude (Claude Code), see [`ai_log/`](ai_log/)

## The problem

A peer-to-peer lending investor can earn more by funding riskier borrowers, but defaults can wipe out
that extra interest. This project asks two questions:

1. **Prediction.** Using only information known on the day a loan is issued, can machine learning rank
   LendingClub borrowers by default risk better than LendingClub's own letter grade?
2. **Money.** If an investor uses those predictions to choose loans, how much do they earn or lose,
   what loss should they expect, and does the model beat simple rules that use no ML?

Everything is a historical backtest on loans that have already finished. It is not investment advice,
and LendingClub no longer sells these notes to retail investors.

## Main results (test period: 112,418 loans issued Jan–Sep 2014)

| Model | Test ROC-AUC (95% CI) | Gain vs. grade only |
|---|---|---|
| Grade only (LendingClub sub-grade) | 0.652 (0.648–0.657) | — |
| Logistic regression | 0.666 (0.661–0.670) | +0.014 (+0.010 to +0.017) |
| Random forest | **0.672** (0.667–0.676) | **+0.019** (+0.016 to +0.022) |

| Strategy (per $100,000 invested) | Loans | Defaulted | Expected loss | Actual credit loss | Expected profit | Actual profit | ≈ per year |
|---|---|---|---|---|---|---|---|
| Benchmark: buy every loan | 112,418 | 13.3% | $6,912 | $6,863 | $8,659 | **$8,228** | 6.2% |
| Rule: lowest-rate 20% (no ML) | 29,813 | 6.0% | $3,545 | $2,745 | $6,451 | $6,642 | 5.0% |
| Model: conservative (lowest predicted risk) | 23,740 | 5.0% | $2,944 | $2,268 | $7,328 | **$7,286** | 5.6% |
| Model: balanced (best expected return) | 14,668 | 16.5% | $8,599 | $9,072 | $12,899 | **$11,810** | 9.2% |
| Rule: highest-rate 20% (no ML) | 15,747 | 23.2% | $11,804 | $13,176 | $11,427 | $9,737 | 7.5% |
| Model: risk-seeking (high rate, risk-screened) | 6,711 | 17.4% | $9,519 | $9,459 | $13,415 | **$12,661** | 9.9% |

**In short:**

- The random forest ranks risk better than the grade alone. The gain is real (the confidence interval
  excludes zero) but small, because LendingClub's grade already captures most of the risk.
- The money gain is larger. The model's picks beat the matching no-ML rule at both ends:
  - Low-risk end: $7,286 vs. $6,642 per $100k, with fewer defaults.
  - High-yield end: $12,661 vs. $9,737, with 17.4% vs. 23.2% defaults. The model mostly helps by
    screening out the worst high-rate loans.
- Expected loss (PD × LGD × amount, set before any test loan paid) was close to the actual loss for the
  whole market ($6,912 vs. $6,863 per $100k).
- Expected profit was too optimistic for the risky strategies. More 2014 loans defaulted (13.3%) than
  in the training years (12.6%).
- **For a small investor** ($10,000 in 400 random $25 notes from a strategy), the model's risk-seeking
  picks earned about **$1,269 on average**, with $1,057 in a bad case (5th percentile). Buying every loan
  earned $822 ($640 in a bad case). None of the 2,000 simulated portfolios lost money in 2014.
- A stress test (every PD 50% higher than predicted) cuts expected profit on the high-rate rule by more
  than half, to $4,828 per $100k. The model's risk-seeking picks would still be expected to earn $8,142. See [`results/full/summary.md`](results/full/summary.md).

Full tables, confusion matrices and the Monte Carlo are in
[`results/full/summary.md`](results/full/summary.md). The findings and lessons learned are in
[`report/`](report/), and the slides are in [`slides/`](slides/).

![Strategy profit](results/full/figures/05_strategy_profit.png)

## Dataset

| | |
|---|---|
| **What** | LendingClub "LoanStats" public loan files: every loan issued 2007–2017 with ~145 columns, including final status and all payments received |
| **Source used** | GitHub repo [`kuhnrl30/LendingClubData`](https://github.com/kuhnrl30/LendingClubData), pinned to commit `b9203b8` (snapshot through Nov 2017). The same LendingClub files are behind the Kaggle archive [`wordsforthewise/lending-club`](https://www.kaggle.com/datasets/wordsforthewise/lending-club) named in the proposal (2.26M loans, 151 columns, 2007–2018). |
| **License** | Repository: MIT. Underlying data: LendingClub's public loan data. The data is **not** committed here; `run_all.py` downloads it. |
| **Size downloaded** | 8 yearly files (2007–2014), 59 MB, 466,345 loans. SHA-256 of each file is checked. |
| **Study cohort** | **285,406** loans: 36-month term, issued Jun-2007 to Sep-2014, meeting current credit policy, with a final status (Fully Paid or Charged Off) |
| **Target** | `default` = 1 if Charged Off (12.8% overall), 0 if Fully Paid |

**Why not Kaggle?** Kaggle needs a login and API key, and it was not reachable from the environment the
agent ran in. The GitHub copy downloads with no account, so anyone can re-run the project.

**Why this cohort?** The snapshot ends in November 2017. Every 36-month loan issued up to September 2014
had its full term by then (more than 99% have a final status). Later loans, and most 60-month loans, are
still "Current". Keeping them would bias the results, because the loans that finish early are mostly the
defaults and the prepayments. The cohort steps are logged in `results/full/run_info.json`:
466,345 raw → 337,996 36-month → 287,976 in date range → 285,538 meet credit policy → 285,406 with a
final status.

## Approach

1. **Data understanding.** Default rates by grade and by issue quarter, and missing values
   (`results/full/data_*.csv`, figures 01–02).
2. **Features with a leakage guard.** There are 30 inputs, all known at issue: rate, sub-grade, amount,
   income, DTI, payment-to-income, credit history length, delinquencies, inquiries, revolving
   utilisation, home ownership, purpose, state and so on (`src/lendingai/features.py`). Payment, recovery
   and status columns are on a `FORBIDDEN` list. A unit test checks that changing them does not change
   any feature. Credit-bureau fields that only exist from 2012 (e.g. `mort_acc`) were left out so that
   "missing" does not stand in for "old loan".
3. **Chronological split.** Loans are split by issue date and never shuffled across time:

   | Split | Issue dates | Loans |
   |---|---|---|
   | Train | Jun-2007 → Jun-2013 | 113,690 |
   | Validation | Jul-2013 → Dec-2013 | 59,298 |
   | Test | Jan-2014 → Sep-2014 | 112,418 |

   Imputation, scaling and one-hot encoding are inside scikit-learn pipelines, so they are learned on
   the training rows only.
4. **Models.**
   - Grade-only logistic regression (the non-ML benchmark).
   - Logistic regression (C ∈ {0.01, 0.1, 1}).
   - Random forest (300 trees, depth ∈ {8, 12, 16, 20}, min leaf ∈ {50, 200}).

   Settings were chosen by validation ROC-AUC. No resampling was used, so predicted probabilities stay
   calibrated, which the expected-loss maths needs.
5. **Evaluation (test set used once).**
   - ROC-AUC with a paired bootstrap CI against the grade-only model.
   - Precision, recall and confusion matrix, at an F1-optimal threshold chosen on validation.
   - Brier score and decile calibration.
   - Permutation importance.
6. **Portfolio backtest in dollars** (`src/lendingai/portfolio.py`):
   - **Actual result per loan:** cash received ÷ amount invested − 1, after LendingClub's 1% service fee
     and collection fees. `total_pymnt` already includes recoveries, so they are not added twice
     (unit-tested).
   - **Expected loss** = PD × LGD × amount. LGD is the average share of principal lost by defaulted
     loans of the same grade in the training period (50% for A up to 64% for G).
   - **Expected profit** = (1 − PD) × (what a paid-off loan earns at that rate) + PD × (what a
     defaulted loan of that grade returns), using training-period averages only.
   - **Strategies:** the six in the table above. Every cut-off (e.g. "lowest 20% of predicted PD") is
     fixed on the validation period before the test loans are touched.
   - **≈ per year:** profit ÷ average capital outstanding, which approximates the annual return.
   - **Stress test:** expected profit if every PD were 50% higher than predicted.
   - **Monte Carlo:** 2,000 random $10,000 portfolios of 400 × $25 notes per strategy, showing the
     range of outcomes a small investor could see.

## Reproduce everything from a fresh clone

Tested from a fresh clone with Python 3.12 (full run) and with Python 3.11, 3.13 and 3.14 (quick run).
Every reported number was identical. You need about 1 GB of free RAM, internet access (to download the
59 MB of data), and no API keys or accounts. Python 3.11–3.14 all work with the pinned versions.

```bash
git clone <this-repo-url> fin410-lending-ai
cd fin410-lending-ai
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                  # 11 unit tests, < 1 second
python run_all.py --quick            # quick check: 25% sample, small grid, ~15 seconds -> results/quick/
python run_all.py                    # full run: ~3-4 minutes on 2 CPU cores -> results/full/
```

The first run downloads the data into `data/raw/` and builds `data/processed/loans.csv.gz` (both git-ignored).
Each run rewrites its own `results/<mode>/` folder: `summary.md` (all tables above), CSV files for every
table, `run_info.json` (versions, timing, cohort counts) and `figures/`. To check reproducibility,
compare your `results/full/summary.md` with the committed one, for example with `git diff results/`.
Only run times and the Python version line should differ.

All randomness uses seed `410` (`src/lendingai/config.py`). All paths are relative to the repo folder.

## Repository layout

```
run_all.py                 single entry point (--quick for the fast configuration)
requirements.txt           pinned package versions
src/lendingai/
  config.py                paths, data source + hashes, cohort dates, split dates, seed
  data.py                  download (hash-checked), cohort rules, chronological split
  features.py              origination-time features + leakage guard
  models.py                grade-only baseline, logistic regression, random forest, tuning
  evaluate.py              AUC + bootstrap CI, threshold, confusion matrix, calibration
  portfolio.py             cash flows, expected loss/profit, strategies, Monte Carlo
  plots.py, report.py      figures and results/<mode>/summary.md
tests/test_pipeline.py     target mapping, cohort, split, leakage, ROI/recoveries, capital-years
results/full/, results/quick/   committed outputs to compare against
ai_log/                    prompts given to the AI agent and what was kept or changed
report/                    written report (findings, what worked, what did not, lessons)
slides/                    proposal deck and final presentation
```

## Limitations

- **One vintage, one cycle.** The test loans (2014) were issued in a calm economy. Returns would have been
  lower in a recession; the stress test gives a rough idea of how much lower.
- **Approved loans only.** We never see the applicants LendingClub rejected.
- **No FICO score** is included in this public snapshot. The grade partly reflects it.
- **Returns are nominal**, over each loan's life. "≈ per year" is an approximation, not an IRR, and ignores
  taxes and the time needed to reinvest repayments.
- **Strategy sizes differ.** The risk-seeking pool is about 6% of loans. A large investor could not have
  put much money into it, but the $10,000 investor in the Monte Carlo could.

## Credits

Data: LendingClub public loan data via Ryan Kuhn's `LendingClubData` (MIT). Code written with the help of
Claude (Anthropic); design decisions, checks and write-up by the team, see `ai_log/`.
