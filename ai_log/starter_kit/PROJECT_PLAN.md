# Project 2 scope & roadmap

## Research objective
Evaluate if out-of-sample default probability estimates from logistic regression and random forests help construct historical loan portfolios with better realized nominal ROI and lower default rates than a transparent baseline.

## Proposal status
**Not yet approved as of 2026-10-21.** Present on 2026-10-22 by 4 PM. Do not implement the project until instructor approval.

## Data
- Primary: https://www.kaggle.com/datasets/wordsforthewise/lending-club
- Dataset: accepted loans, 2007–2018 (archive contains approximately 2.26 million accepted loans; roughly 151 raw variables).
- Access status: dataset is **publicly available online**; not downloaded or verified locally as part of this setup.
- Intended 50–100k observations or other computationally manageable subset, restricted to final outcomes. Avoid distorting temporal evaluation or dropping entire issue vintages via naive random sampling.
- Primary outcome: fully repaid versus charged off; unresolved loans excluded from ground truth.
- Typical origination-time predictors (subject to schema audit): income, DTI, interest rate, loan term, amount, credit grade, historical credit metrics.
- Post-origination outcome fields (e.g. amount repaid, recoveries, last payment dates, current FICO, collection performance) **must never enter prediction features**; some may be used only in return evaluation.

## Post-approval milestones
| Timing | Milestone | Acceptance criterion |
|---|---|---|
| Oct 22 | Instructor pitch and approval | Scope approved or changes documented |
| Late October | Environment/data access & EDA | Raw-file instructions; documented data dictionary; final-outcome cohort; missingness audit |
| Early November | Baseline & nonlinear model | Chronological split; logistic vs. random forest; leakage checklist; ROC-AUC, recall and calibration |
| Mid November | Strategy backtest | Defined selection criteria, matched vintage/term baseline, realized nominal ROI comparison and sensitivity checks |
| Late November onward | Dashboard, tests, docs and GitHub | Reproducible code, requirements, README, charts, limitations; exact course deadline verified |

## Proposed comparison
- Benchmark: all eligible loans in relevant issue vintage / term cohort, equally weighted if treating each loan as one investment.
- Conservative: select lowest-risk decile/quintile based on out-of-sample predicted default probabilities.
- Balanced: rank expected net reward using origination-time loan terms/rates plus modeled default risk; state any LGD / recovery assumptions.
- Risk-seeking: prioritize higher interest rate with a defined limit on predicted risk; avoid ranking on ex post realized return.

Report the number of loans, capital weights, nominal ROI, defaults, and any rebalancing or selection constraints for all comparisons. Acknowledge that the data includes only loans previously approved by LendingClub, that completed-only outcome filtering can bias cohorts, and that historical returns do not guarantee modern investability.

## Evaluation discipline
1. Confirm each column's timing; build `available_at_origination` allowlist instead of trying to manually enumerate all leaks.
2. Time-split by loan `issue_d`; do not let later-vintage data inform preprocessing or model tuning.
3. Assess ROC-AUC, precision/recall tradeoff, confusion matrix at a chosen threshold, and probability calibration.
4. Align ROI measurement horizons or clearly note different loan terms and seasoning effects. `total_pymnt_inv` often aggregates all cash received; check definitions before calculating ROI, and do not add recoveries again if included.
5. Use deterministic random seeds, tracked package versions, code tests and data provenance.

## Planned deliverables after approval
- Python scripts / notebook(s) for loading, cleaning, splitting, training, evaluating and backtesting.
- At least three clear plots showing default risk, model comparison and loan selection financial outcomes, plus optional Streamlit dashboard.
- GitHub repository: README with instructions; requirements; reproducible entrypoint; tests; documented dataset download method; no raw dataset in Git.
- Human-AI collaboration statement indicating Claude Code assisted code generation and visualizations while student evaluated assumptions/results.

## Source notes
- Kaggle archive: https://www.kaggle.com/datasets/wordsforthewise/lending-club
- Claude Code docs: https://code.claude.com/docs/en/quickstart
