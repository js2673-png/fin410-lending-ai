# FIN 410 Project 2 — three-minute presentation script

**Before presenting:** Replace `[YOUR NAME]` and `[YOUR_NETID@NJIT.EDU]` on the first slide. Verify if working individually or in a group. These are proposal statements, not completed results.

## Slide 1 — Title (20 seconds)
“My project asks a question at the intersection of finance and machine learning: can AI make better lending investments? Instead of stopping after predicting which borrowers might default, I want to test whether those predictions can actually help select better loans.”

## Slide 2 — Problem (30 seconds)
“Lenders and investors face a tradeoff. Higher-interest loans can offer more income, but their risk of default is also higher. My project will estimate that risk, use it to select historical loans under different risk appetites, and compare the financial results. This is a historical simulation, not a live trading system.”

## Slide 3 — Dataset (30 seconds)
“I plan to use the publicly available LendingClub accepted-loan archive from Kaggle. It has about 2.26 million loan records from 2007 to 2018 and roughly 151 original columns. I have located the dataset, but I have not yet downloaded it. I will work with a manageable subset, using borrower and loan information available at origination and loans with known final outcomes.”

## Slide 4 — Methods (35 seconds)
“Claude Code will assist me with the Python code and visuals. I plan to compare logistic regression, which we've covered in class, with random forests. I'll clean the data, use a chronological testing split, and prevent leakage from repayment information that wouldn't have been known when the loan was issued. Then I'll simulate several loan selection strategies.”

## Slide 5 — Success criteria (35 seconds)
“I'll evaluate the risk models using ROC-AUC, recall and probability calibration. For investing, I'll compare a broad baseline with conservative, balanced and higher-risk selection strategies, using default rates and realized nominal returns. I'll compare similar loan cohorts to make the comparison fair, and be explicit about the assumptions and historical limitations.”

## Slide 6 — Timeline (25 seconds)
“I'm proposing to work individually. I'll make the financial and methodological decisions while Claude assists with code, charts and an optional dashboard. Following approval, I'll spend late October on data preparation, early November on modeling, and the following weeks on strategy comparisons, visualization and documentation. The final output will be a GitHub repository that can reproduce the results.”

**Approximate duration:** 2 minutes 55 seconds at a natural speaking pace.

## If the professor asks…
- **“Is it different from the default peer-to-peer lending assignment?”** Yes. Default prediction is an intermediate step; the main extra research question is whether estimates improve historical *investment selection and returns*.
- **“How do you avoid cheating with future data?”** Only origination-time variables enter predictors; repayments and recoveries are used exclusively to evaluate the backtest.
- **“What if a fancy model is no better?”** That is still a result. We will compare against logistic regression and simple selection rules and report whether the more complex approach actually helps.
- **“Why not stock trading?”** Loan data allows us to measure a clearly labeled borrower outcome and compare economic results within the course timeframe.
