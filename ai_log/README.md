# AI-agent log

**Agent:** Claude (Anthropic), used through claude.ai sessions with Claude Code tools (shell, file
editing, web search). **Exact prompts:** [`prompts.md`](prompts.md).
**Planning files from before approval:** [`starter_kit/`](starter_kit/).

## Timeline

| Date | What I asked for | What the agent produced |
|---|---|---|
| Oct 21 | Review and finish the proposal deck | Fixed placeholders and wording, added a concrete success bar to slide 5, fixed invalid shapes and margins, added speaker notes → `slides/1_proposal_2026-10-22.pptx` |
| Oct 22 | Talking points for a 5-minute pitch | A spoken script, slide by slide (not in the repo) |
| Dec 7–8 | Build the final project from the assignment and the professor's feedback | Everything in `src/`, `tests/`, `run_all.py`, `results/`, the README draft, this log's tables, and the final slides |

## What the agent built, and the problems it hit (Dec 7–8)

This is a factual record of the build session, in order.

1. **Data access.** Kaggle (the source named in the proposal) and Hugging Face were blocked from the
   agent's sandbox. The agent found the same LendingClub LoanStats files in the MIT-licensed GitHub repo
   `kuhnrl30/LendingClubData`. It pinned that repo to one commit and added SHA-256 checks, so anyone can
   download the data with no Kaggle account.
2. **Censoring.** The agent checked loan status by issue year and term. The snapshot ends Nov 2017, and
   more than 99% of 36-month loans issued up to Sep 2014 have a final outcome, while most later loans are
   still "Current". The cohort was limited to those loans (285,406 instead of the full archive).
3. **Blank loan ids.** The `id` column is empty in the public files, so the agent built a key from issue
   year + row position.
4. **Features.** Bureau fields that start in 2012 (`mort_acc`, `tot_cur_bal`, …) were dropped, because
   they are 100% missing before 2012 and would let the model "see" the loan's age.
5. **Leakage guard.** A FORBIDDEN list of post-issue columns, plus a unit test that changes several
   payment/status fields and checks that the features do not change.
6. **Models.** Grade-only logistic regression (benchmark), logistic regression and random forest, tuned
   on a validation period with the test period used once. The first forest grid had its best value on
   the edge (depth 16), so the grid was widened to 20 (no change in the result).
7. **Professor's feedback (earn/lose, expected loss).** The agent added:
   - per-loan cash flows after fees;
   - expected loss = PD × LGD × amount, with LGD from the training years;
   - expected vs. actual profit;
   - an approximate annual return;
   - a stress test with 50% higher PDs;
   - a $10,000 / 400-note Monte Carlo.
8. **Bugs found by tests or by looking at the output.**
   - Employment length came back as a nullable integer type. A test failed and it was converted to float.
   - Grade-only strategy pools came out empty, because that model gives the same PD to a whole sub-grade.
     They were removed, since the "Rule" strategies already cover selecting by grade.
   - Several charts had red/green colours (swapped for a colour-blind-safe pair), overlapping labels
     (moved), and "$" signs read as math notation (escaped).
9. **Reproducibility.** The newest library versions need Python ≥ 3.12, so the agent pinned versions
   that also install on 3.11 and 3.14. It ran the quick configuration on Python 3.11, 3.13 and 3.14 and
   got identical summaries. It then cloned the repo into an empty folder, built a new Python 3.12
   environment from `requirements.txt`, and re-ran the tests and both runs. Every reported number matched
   the committed results (only run times differed).

## What I kept, what I changed, what I checked (my notes)

### What was kept

This project keeps the time divide, 36-month experienced cohort, origination-only features, and comparison with LendingClub sub-grade. It also keeps the new portfolio calculations done according to professor's comments: expected credit loss, post-fee profit, other loan selection methods, stress test, and $10,000 portfolio simulation. All of that makes the model solve some real-world finance problem instead of just giving out the prediction score.

### What changed

Implementation relies on GitHub pinned mirror and full eligible population rather than Kaggle and the smaller sample suggested. The agent fixed employment tenure data type, deleted variables not available in past vintages, and excluded empty pools for grade-only strategy. This is the list of agent’s implementation rather than claimed manual fixes. In the document limitation discussion, the limitations were expanded to differentiate a split based on issue date and point-in-time backtest – some results may have not become known yet by 2014.

### What was checked

The Claude results report an updated-clone reproduction and successful unit tests, as shown in the above timeline. In a different review on December 8, ChatGPT made comparisons between the saved report numbers and `results/full/summary.md`, and the CSVs, ensured the allowlist contains 30 fields without any restricted names, and the guard fails on outcome and unknown columns. ChatGPT tested a synthetic charged-off loan of $10,000 in the cash flow function (ROI -65.8%, credit loss 75.5%), and validated the expected loss and expected profit formulas using the saved economics parameters. The saved portfolio profit amounts are ROI times $100,000. The full test suite was not re-run independently at that point due to missing `pyreadr`.

### What to improve next time

The following phase should include the financial goal, rules, and dates for label availability prior to deployment, as well as hand calculated sample problems along with automation testing. The model may perform well yet not even ask the correct question. Specifically, loan maturity and known outcomes need to be treated just as much as the model’s AUC.


## Follow-up agent review (December 8)

**Agent:** ChatGPT. See the follow-up entry in [`prompts.md`](prompts.md). It prepared documentation drafts and a code walkthrough, reviewed saved outputs, and ran targeted calculation checks. It did not change the modeling code, regenerate the full results, or push to GitHub. The student is responsible for reviewing and rewriting the written material and confirming the final repository runs.
