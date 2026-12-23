 **Decisions made while engineering this model**
 
 # we can't inspect real transaction so here is realistic fake transaction dataset containing 6.3 million rows in 744 hours
Train on earlier day and testing on later days

# paysim handle fraud cases by not updating the **newbalanceOrig** and **newbalanceDest** and **oldbalanceOrig** and **oldbalanceDest**  these are the leakage suspects so we won't directly feed these two feature otherwise model would get the cheetcode that whenever these columsn dont get updated flag it to be fraudalent transcation but in real life i need to predict before this happen and not depent on this

IsFlaggedFraud is not included because it would not teach model something fruitful

## Account-ID reality: Almost every sender (nameOrig) appears only once, so sender-history features are useless; receivers (nameDest) repeat frequently, making receiver behavior our best future feature direction
 100% of fraud occurs in TRANSFER and CASH_OUT (CASH_IN, DEBIT, and PAYMENT have 0 frauds), so we filter our model to only those two types
 isFlaggedFraud it caught only 16 real frauds out of 8,213, missing over 99.8%


## Phase 2: Data Splitting & Baseline Model

### 1. Scoping & Chronological Split
- **Transaction Scope:** Out of 6.3M rows, I filtered to the 2.77M `TRANSFER` and `CASH_OUT` rows where 100% of fraud occurs. Keeping 3.6M impossible-to-be-fraud rows only dilutes the fraud signal, worsens class imbalance, and wastes compute; the excluded types are treated as deterministic zero-risk.

**Whole-Hour Splitting:** Thousands of transactions happen inside the same hour (`step`), including linked `TRANSFER` and `CASH_OUT` fraud pairs. Slicing by raw row count (`iloc`) can cut through the middle of an hour and split one fraud event across Train and Validation, so I split chronologically on whole-hour `step` boundaries (~60% Train / ~20% Validation / ~20% Test).
- **Train / Validation / Test Discipline:** Hyperparameters (which control how the model learns and avoids overfitting) and the probability threshold (which controls the Precision vs. Recall trade-off) are tuned strictly on Train and Validation. The Test set stays completely untouched until final evaluation.

- 
### 2. Baseline Setup
- **Features:** Only 3 pre-transaction, leakage-free features—`amount`, `is_transfer`, and `hour_of_day` (`step % 24`).
- **Pipeline:** `StandardScaler` + `LogisticRegression(class_weight="balanced")`. Wrapping scaling inside a scikit-learn `Pipeline` guarantees mean and standard deviation are fit strictly on `X_train` and only transformed on `X_val` and `X_test` (zero leakage).

### 3. Evaluation Metrics
Because fraud is severely imbalanced (<0.3% of rows), predicting "Normal" every time still gives >99.7% accuracy, and ROC-AUC can look deceptively high by rewarding millions of easy True Negatives.
- **Precision:** When the alarm rings, how often is it actually a thief?
- **Recall:** Out of all real thieves in the bank, what fraction did the model catch?
- **PR-AUC vs. ROC-AUC:** Both evaluate the model across every threshold from `0.00` to `1.00`. PR-AUC plots Precision vs. Recall, while ROC-AUC plots Recall vs. False Positive Rate. I track both, but treat **PR-AUC** as the primary scoreboard.

## STATISTICAL ANALYSIS
 
PR-AUC:  0.0052
ROC-AUC: 0.8076
---
At default threshold 0.50:
Frauds caught (True Positives):  530
Frauds missed (False Negatives): 232
False alarms  (False Positives): 93781
Precision: 0.0056
Recall:    0.6955

### 4. Baseline Validation Results (Test Set Untouched)
- **PR-AUC:** `0.0052`
- **ROC-AUC:** `0.8076`

**At default threshold `0.50`:**
- **Actual Frauds (`TP + FN`):** `530 + 232 = 762`
- **Frauds Caught (`TP`):** `530` (`Recall = 0.6955` — ~69.6% of frauds caught)
- **Frauds Missed (`FN`):** `232`
- **False Alarms (`FP`):** `93,781`
- **Precision:** `0.0056` (`530` real frauds out of `94,311` total alerts — ~177 innocent customers flagged per fraud caught)

**Takeaway:** A `0.8076` ROC-AUC masked an unusable `0.0052` PR-AUC. Because PR-AUC is low across all thresholds, threshold tuning alone cannot fix this baseline—next step is behavioral feature engineering and non-linear tree models.

## Phase-3 : Feature Engineering

Here the oldbalanceDest, newbalanaceOrg ,newbalanceDest and nameOrig are totally ruled out because 
I modeled this as an issuing-bank fraud engine. At transaction time, the bank knows its own customer's pre-transaction balance (oldbalanceOrg), so I engineered drain-ratio features from it—but it has no visibility into an external recipient's balance (oldbalanceDest), so I excluded it to mirror production constraints

nameOrig is 99.94% (99.9358%) unique and nameDest is 18.39% uniques so sender-side velocity/consecutive-transfer history yields mostly zeros and gets dropped; receiver-side history is viable

In addition to those three feature I engineering three more important features
orig_balance_is_zero: 
 binary flag for oldbalanceOrg == 0 so the model distinguishes missing/zero balances from tiny drain fractions.

log_drain_ratio:
 continuous amount / oldbalanceOrg (safe fallback 0 when 0/NaN) instead of a hardcoded 80% rule, letting the model learn thresholds—wrapped in np.log1p so extreme outliers don't stretch StandardScaler

 dest_past_tx_count: 
 strictly prior-hour (step < current_step) count on nameDest, computed on chronologically sorted tc before splitting so Train history carries into Validation without resetting and arbitrary within-hour ordering never leaks.

 buggy ecoding result
 PR-AUC 0.0174, ROC-AUC 0.9427, TP 684, FN 78, FP 86,252, Precision 0.0079, Recall 0.8976
 debugged
 PR-AUC:  0.022
Precision: 0.0096
Recall:    0.9619
