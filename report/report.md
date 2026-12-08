# Can AI Make Better Lending Investments?

**Joshua Saint Pierre | FIN 410, Fall 2026 | Project 2**

## 1. Problem and objective

An increased interest rate is not synonymous with a good investment. In cases where a borrower fails, the amount of principal that will be lost could be greater than the additional interest that would have been earned. The objective of this project was to find out whether it would be possible for machine learning techniques to surpass the current risk grades provided by LendingClub and if it could result in better investments.

## 2. Data and methodology

The data came from [LendingClub's LoanStats files](https://github.com/kuhnrl30/LendingClubData), pinned to a specific GitHub commit with file hashes checked during download. This replaced the proposed Kaggle source because it was inaccessible to the coding agent. Of the 466,345 downloaded loans, 285,406 met the study requirements: 36-month loans issued between June 2007 and September 2014, meeting the credit policy and either fully paid or charged off. The overall default rate was 12.8%. Limiting the cohort to loans old enough to finish by the November 2017 snapshot reduced the problem of unresolved outcomes.

The split was chronological: 113,690 loans for training (through June 2013), 59,298 for validation (July–December 2013), and 112,418 for testing (January–September 2014). The model used 30 origination-time features, including interest rate, sub-grade, income, debt-to-income ratio and credit history. Actual payments, recoveries and final status were excluded from the inputs. Preprocessing was fitted on training data only. The benchmark was a logistic regression using only LendingClub's sub-grade; the alternatives were a full logistic regression and a random forest. Hyperparameters and strategy cutoffs were selected on validation data. Random seed 410 was used throughout.

## 3. Default prediction results

| Model | Test ROC-AUC | Brier score | Recall | Precision |
|---|---:|---:|---:|---:|
| Grade only | 0.652 | 0.1120 | 57.5% | 19.7% |
| Logistic regression | 0.666 | 0.1111 | 47.5% | 22.1% |
| Random forest | 0.672 | 0.1107 | 44.3% | 23.1% |

The random forest showed the highest ROC-AUC. The estimated benefit of the model over the grade-only approach was 0.019, with a 95% bootstrap confidence interval of 0.016 to 0.022. While the improvement was statistically different from zero, it was relatively small in practical terms. Sub-grade and interest rate were the two most significant input variables of the forest, indicating that LendingClub itself included most useful information in their own underwriting process.

The random forest predicted an average default probability of 12.8% against the real average of 13.3%. For the validation-selected threshold of 0.165, the model recognized 44.3% of defaults and returned 22,095 false positives compared to 35,058 false positives for the grade-only baseline at its own threshold. This demonstrates why accuracy is not enough since guessing that all borrowers repay would be right in 87% of cases.

## 4. Portfolio results

Credit loss was calculated by PD multiplied by LGD and the sum of investment in financial analysis. LGD and average rates of return on both paid-off and defaulted loans were estimated based on the training sample. Profit was calculated based on actual cash flows minus the assumed 1% fee for services and collection fees. All strategies invest the same amount of money in selected loans.

| Strategy | Default rate | Expected loss | Actual credit loss | Expected profit | Actual profit |
|---|---:|---:|---:|---:|---:|
| All loans | 13.3% | $6,912 | $6,863 | $8,659 | $8,228 |
| Lowest-rate rule | 6.0% | $3,545 | $2,745 | $6,451 | $6,642 |
| Conservative model | 5.0% | $2,944 | $2,268 | $7,328 | $7,286 |
| Balanced model | 16.5% | $8,599 | $9,072 | $12,899 | $11,810 |
| Highest-rate rule | 23.2% | $11,804 | $13,176 | $11,427 | $9,737 |
| Risk-seeking model | 17.4% | $9,519 | $9,459 | $13,415 | $12,661 |

*All amounts are per $100,000 invested over the life of the loans, not annual profits.*

The most successful approach was the high rate and risk screening approach. It offered $2,924 extra profit per $100,000 over the high rate only approach and lowered the rate of default from 23.2% to 17.4%. The conservative approach outperformed its matching rule by $644, however, it did not offer as much profit as buying all loans. While not defaulting on loans is good, avoiding defaults does not mean maximizing profit. The risk seeking approach earned about 9.9% annual rate of return compared to 7.5% of the highest rate approach.

The two thousand trials per strategy corresponded to an investment of $10,000 from an investor who would buy 400 different $25 notes in the allowable pool. The risk-loving strategy gave an average profit of $1,269 and a fifth percentile profit of $1,057. The highest interest rate rule gave an average profit of $973 ($723 at the fifth percentile), while the all loan portfolio benchmark gave an average of $822 ($640). None of the simulated portfolios incurred losses, although this is only on the basis of the historical test sample, not proof that losses are not possible. With the probability of default increased by 50%,
everywhere, the expected profit dropped to $8,142 for the risk loving strategy, $4,828 for the highest interest rate rule, and $4,970 for the all loan portfolio benchmark.

## 5. What worked, what did not, and next steps

The separation of input variables from the outcome dataset and the training-only pre-processing procedure simplified the auditing of this analysis. The estimates of expected loss were similar to the realized credit losses for both the all-loan and risk-seeking portfolio strategies. Still, the tree had little gain in prediction, and the profits for higher-risk strategies seemed overly optimistic. Defaults were greater in the test group than in the training group.

An additional weakness of this approach is that grouping by the issue date cannot guarantee that the previous loans were completed before issuing new ones. The 2017 dataset provides final results for the training and validation periods, and some of them may not have been available in 2014. It is a retrospective held-out cohort comparison, not a point-in-time investment simulation. An honest backtest would train and tune the model using only the outcomes that were available at the time of decision. Some other weaknesses include loans approved only, absence of the FICO score in this dataset, single test vintage, excluding 60-month loans, and nominal rather than true IRR returns. Additionally, the risk-seeking strategy chose only 6% of test loans.

Future work could compare gradient boosting, test across additional economic cycles and matured 60-month loans, and calculate true IRR using monthly cash flows.

## 6. Working with an AI coding agent

Claude was able to assist in downloading the data, model pipeline, portfolio calculations, tests, plots, and reproducibility preparations. The build log includes a genuine example of a bug related to employment data type, the necessity to revise strategy comparison when the grade-only model returned empty pools, and chart adjustments. These examples demonstrate why automatic code generation requires further verification. Cohort rules, prevention of leakage, probabilities calculation, and the definition of profit matter more than making sure that your script works properly. In the follow-up review done by ChatGPT of saved charts and selected calculations, the limitation described above was recognized. The key takeaway from the project is that while AI helps to implement solutions faster, it cannot replace the reasoning behind finding an answer to the financial problem.

*Results and supporting figures: [full run](../results/full/summary.md). Agent history: [AI log](../ai_log/README.md).*
