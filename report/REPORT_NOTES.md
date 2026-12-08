# Notes for the report (facts to write from)

> These are the agent's notes: numbers and points, not finished prose. The course requires the report
> to be in your own words, so write `report/report.md` (or a PDF, max 4 pages) from these notes,
> then delete this file or keep it as an appendix.
> All numbers come from `results/full/summary.md` (full run, seed 410).

## Suggested structure (≈ 2½–3½ pages)

1. Question and why it matters (½ page)
2. Data and design choices (½ page)
3. Findings: prediction (½ page, figure 03 or 04)
4. Findings: money (1 page, figure 05 + the $10k table)
5. What worked / what did not (½ page)
6. Working with an AI coding agent (½ page): your own experience

## 1 · Question
- Can ML beat LendingClub's own grade at ranking default risk, using only data known at issue?
- Does that translate into more money for an investor? How much would they earn or lose, and what loss
  should they expect? (This was the professor's feedback on the proposal.)

## 2 · Data and design
- LendingClub LoanStats via the GitHub mirror (pinned commit, SHA-256 checked); snapshot to Nov 2017.
- Cohort: 285,406 36-month loans issued Jun-2007 to Sep-2014 with a final status. Overall default rate
  12.8%.
  - Why: those loans had their full 3-year term by the snapshot (>99% resolved).
  - Later or 60-month loans are mostly "Current", and keeping them would bias the results.
- Split by time: train 113,690 (to Jun-2013), validation 59,298 (H2-2013), test 112,418 (Jan–Sep 2014).
  Default rates: 12.6%, 12.0%, 13.3%.
- 30 origination-time features, a leakage FORBIDDEN list, and a unit test that proves outcome columns
  cannot change features.
- Change from the proposal: the data came from the GitHub mirror instead of Kaggle (no account needed;
  Kaggle was blocked in the agent's sandbox). We used all 285k resolved loans instead of a 50–100k sample,
  because the full run still takes only ~3–4 minutes.

## 3 · Findings: prediction (test period)
- Test ROC-AUC:
  - grade only 0.652
  - logistic regression 0.666
  - random forest 0.672
- The forest's gain over grade is +0.019 (95% CI +0.016 to +0.022): statistically real, practically small.
- Why the gain is small: interest rate and sub-grade are the two most important inputs (permutation
  importance ≈ 0.019 AUC each). Next come payment-to-income, income, recent inquiries and DTI. The
  grade already holds most of the information.
- Calibration is good. The mean predicted PD was 12.8% (forest) vs. 13.3% actual. The model under-predicts
  slightly because 2014 loans defaulted more than the training years.
- Classification at the F1-best threshold (0.165, chosen on validation): the forest flags 26% of loans,
  catches 44% of defaults, and 23.1% of the flagged loans actually default. The grade-only model catches
  more defaults (57.5%) but flags many more good loans (35k false positives vs. 22k).
- Takeaway: accuracy is the wrong metric here, because 87% of loans are paid back. AUC, recall/precision
  and calibration tell the real story.

## 4 · Findings: money (per $100,000, equal dollars per loan, after fees)

| Strategy | Defaults | Expected loss | Actual loss | Expected profit | Actual profit | ≈/yr |
|---|---|---|---|---|---|---|
| Buy every loan | 13.3% | $6,912 | $6,863 | $8,659 | $8,228 | 6.2% |
| Rule: lowest-rate 20% | 6.0% | $3,545 | $2,745 | $6,451 | $6,642 | 5.0% |
| Model: conservative | 5.0% | $2,944 | $2,268 | $7,328 | $7,286 | 5.6% |
| Model: balanced | 16.5% | $8,599 | $9,072 | $12,899 | $11,810 | 9.2% |
| Rule: highest-rate 20% | 23.2% | $11,804 | $13,176 | $11,427 | $9,737 | 7.5% |
| Model: risk-seeking | 17.4% | $9,519 | $9,459 | $13,415 | $12,661 | 9.9% |

- Matched comparisons (model vs. the no-ML rule at the same end), with non-overlapping 95% CIs:
  - **Safe end:** model $7,286 vs. rule $6,642. Fewer defaults (5.0% vs 6.0%) at about the same
    interest rate (8.2% vs 8.0%).
  - **High-yield end:** model $12,661 vs. rule $9,737. The model kept loans at nearly the same rate
    (19.0% vs 19.5%) but with far fewer defaults (17.4% vs 23.2%). This is where ML pays: it filters out
    the worst of the high-rate loans.
- Being "safe" earned less than buying everything ($7.3k vs $8.2k). Low defaults do not mean high
  profit, because the safest loans pay low interest.
- Expected loss was accurate for the whole market ($6,912 vs $6,863) and for the model's risk-seeking
  pool ($9,519 vs $9,459). For the high-rate rule it under-predicted the loss ($11,804 vs $13,176).
- Expected profit was optimistic for the risky strategies (balanced $12.9k expected vs $11.8k actual),
  because 2014 defaulted more than the training years.
- Small investor, $10,000 in 400 × $25 notes (2,000 simulations):

  | Strategy | Average profit | Bad case (5th pct) |
  |---|---|---|
  | Buy every loan | $822 | $640 |
  | Model: conservative | $729 | $629 |
  | Rule: highest-rate | $973 | $723 |
  | Model: risk-seeking | $1,269 | $1,057 |

  No simulated portfolio lost money, because 400 notes diversify well.
- Stress test (all PDs × 1.5): expected profit falls to $4,970 (buy every loan), $4,828 (rule: highest
  rate) and $8,142 (model: risk-seeking). The risk-screened pool holds up best.

## 5 · What worked / what did not
**Worked**
- A strict time split plus the leakage guard: the test numbers are honest, out-of-sample results.
- The expected-loss framework (PD × LGD) was easy to explain and close to reality for the market overall.
- Fixing every cut-off on the validation period kept the test set clean.
- Results were reproducible: identical numbers on Python 3.11, 3.13 and 3.14.

**Did not work / limits**
- The ML gain in AUC is small (+0.02); the grade already contains most of the signal.
- Expected profit is too optimistic when defaults rise, because the model is trained on calmer years.
- Only one test vintage (2014, a calm economy). We could not test a recession.
- No FICO score in this public snapshot; approved loans only; nominal returns (not IRR); 60-month loans
  excluded.
- The risk-seeking pool is small (6% of loans): fine for a $10k investor, hard to scale for a large one.

**What we would do next:** add gradient boosting; test on 60-month loans once they mature; build the
stress test from a real recession vintage (2007–2008 loans); compute a true IRR from monthly payment
files.

## 6 · Working with the AI agent (write from your own experience)
Facts you can draw on (see `ai_log/README.md`):
- The agent moved fast on plumbing: downloads, hashes, pipelines, charts, tests, pinning versions.
- Some decisions needed judgement, and you should say whether you agreed:
  - the cohort cut for censoring;
  - dropping 2012+ fields;
  - not resampling the classes (to keep probabilities calibrated for expected loss);
  - how to define the strategies.
- The tests caught a real bug (employment length type), and looking at the charts caught layout and
  colour problems.
- The agent could not reach Kaggle or push to GitHub, so those steps needed a person.
- Things to reflect on:
  - What did you check by hand?
  - What did you not understand at first?
  - Can you explain every line, as the assignment requires?
