# FIN 410 Project 2 — AI-Powered Loan Investment Strategy

## Project context
- Course: NJIT FIN 410, Fall 2026.
- Working title: **Can AI Make Better Lending Investments?**
- AI coding agent: Claude Code.
- Status as of 2026-10-21: **PROPOSAL — NOT YET APPROVED.** Professor approval is required before starting the project.
- Proposal presentation: Thursday, **October 22, 2026, by 4:00 PM Eastern**, up to 3 minutes in class.
- Final: reproducible GitHub repository after Thanksgiving; exact final deadline must be checked in the course's separate final-submission instructions.
- This is an individual project by default. Do not fabricate the student's name, NJIT address, collaborators, data access, completed experiments, model accuracy, or returns.

## Business/research question
Can machine-learning estimates of peer-to-peer loan default risk improve **historical loan selection** and **realized nominal portfolio ROI**, compared with a transparent, non-ML baseline?

## Study design, subject to instructor feedback
1. Public source: *Lending Club Loan Data* from Kaggle, archive by `wordsforthewise`:
   https://www.kaggle.com/datasets/wordsforthewise/lending-club
2. Raw accepted-loan dataset: approximately 2.26 million rows, about 151 columns, 2007–2018; these are **published archive dimensions**, not a claim that the data was locally downloaded or audited. Use a documented ~50,000–100,000 completed-loan study subset if practical; adjust only with justification.
3. Predicted target: terminal loan outcome (`Fully Paid` vs. `Charged Off`, considering other terminal statuses only with explicit and defensible mappings). Exclude `Current`, `In Grace Period`, `Late` and other unresolved statuses from supervised classification. Document outcome selection and any censoring bias.
4. Predictors: only fields observable **at origination / investment decision time**, e.g. loan amount, interest rate, term, income, debt-to-income, credit grade, credit history. Rigorously audit candidate feature availability to avoid look-ahead leakage.
5. Models: logistic regression baseline; random forest as nonlinear alternative. Consider more models only if useful and well-justified.
6. Evaluation: time-based train/validation/test split by loan issuance date where feasible; all imputers, encoders, scaling and feature selection learned **only on training data**; avoid resampling leakage. Report ROC-AUC, recall, precision, confusion matrix and probability calibration. Do not overemphasize accuracy if classes are imbalanced.
7. Selection strategies: (A) eligible-loan benchmark, (B) conservative / lowest predicted risk, (C) balanced / interest versus modeled risk, (D) risk-seeking / higher advertised coupon with risk controls. Use only out-of-sample predictions to select test loans.
8. Economic outcome: compare realized **nominal ROI** on matched issue-vintage / term groups. Possible gross proxy: `(total_pymnt_inv - funded_amnt_inv) / funded_amnt_inv` if those fields are present, consistent and meaningful; if not, review data definitions and define an explicit alternative. Do not double-count recoveries if already included in total payments. ROI is not an annualized IRR and does not model timing, taxes, account fees or opportunity cost unless specifically implemented.
9. Make no guarantees or live-investment claims: this is an educational retrospective backtest. State key limitations, including selection bias (approved loans only), censoring/maturity, historical regime, and model robustness.

## Tech stack
- Python 3.11 or later, pandas, NumPy, scikit-learn, matplotlib and/or Plotly, optional Streamlit for dashboard, pytest for testing.
- Use Claude Code as AI coding assistant. Final methodology, conclusions and verification remain the student's responsibility.
- Reproducible GitHub repository with README, environment/install instructions, scripts/notebooks, evaluated metrics, charts, and clear instructions to obtain raw data (do not upload the raw 1.6 GB+ dataset to GitHub).
- Use relative paths, lock / pin versions at project completion, and seed random steps. Keep raw datasets outside Git tracking.

## Mandatory behavior for Claude Code
1. **Before instructor approval: do not create ML training code, run models, download massive datasets, or generate fake charts.** You may improve the proposal slides, validate source metadata and dataset schema from documentation, suggest revisions, and generate a plan.
2. Ask for explicit confirmation that the instructor approved the proposal **before moving from proposal to implementation**.
3. Start implementation in small, testable phases only after approval: schema audit → cleaning → leakage audit → baseline model → random forest → portfolio backtest → visualization / dashboard → documentation.
4. Show assumptions and methodology before implementing anything that changes labels, splitting strategy, investment returns, or model interpretation.
5. Never represent simulated, demo, or invented numbers as measured historical performance. Clearly label example visualizations as illustrative, and prefer no charts with made-up outcomes.
6. Add docstrings, unit tests for target mapping, splits, leakage exclusions, and ROI calculations, then run them.
7. Explicitly document the human-AI workflow in the repository.
8. Do not infer or add personal information; keep student name/email editable until supplied.

## Current proposal artifacts
- `FIN410_Project2_Proposal.pptx` — editable six-slide pitch (copy in project root).
- `SPEAKER_NOTES.md` — approximately three-minute script.
- `CLAUDE_FIRST_PROMPT.md` — prompt for first Claude Code session.
- `PROJECT_PLAN.md` — post-approval implementation roadmap.
