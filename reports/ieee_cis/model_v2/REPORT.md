# IEEE-CIS model v2

*Written by scripts/write_ieee_cis_model_v2_report.py from results/ieee_cis/metrics.json (sections model_v2_features, model_v2_feature_ablation, model_v2_tuning, model_v2_models, model_v2_decisions, model_v2_test_days, model_v2_by_card_age, model_v2_without_matured_labels, model_v2_label_delay, model_v2_kaggle). Every number is there, unrounded.*

Every feature uses only earlier rows, and labels only once they are 30 days old, so the model could run in production. Many Kaggle solutions used later rows too, so v2 may score below them.

## Card identity

card1 + addr1 + (day - D1) on days 1-121: 165,894 cards for 417,559 rows (median 1 per card, mean 2.52). Of the 68,968 cards with two or more rows, 96.73% have only fraud or only legitimate rows.

V columns: 339 in 13 missing-value groups, 143 kept.

## Feature groups

Validation days 61-121 (193,821 rows, 7,743 fraud), each month scored by a model trained on the earlier days. One fixed LightGBM setting, three seeds averaged.
Rule: a group is kept only if the pooled PR-AUC of both validation months with it is significantly higher than without it (paired bootstrap, 95%); groups are tried in the configured order.

| Group | Features | PR-AUC [95% CI] | ROC-AUC [95% CI] | PR-AUC change [95% CI] | Result |
|---|---|---|---|---|---|
| v1 features | 104 | 0.4886 [0.4773, 0.4992] | 0.8917 [0.8876, 0.8953] |  | kept |
| card_identity | no new columns: v1 already uses this card ID |  |  |  | kept |
| c_and_v | 261 | 0.6151 [0.6031, 0.6255] | 0.9135 [0.9098, 0.9170] | +0.1264 [+0.1203, +0.1338], significant | kept |
| card_behaviour | 276 | 0.6284 [0.6168, 0.6383] | 0.9181 [0.9145, 0.9218] | +0.0133 [+0.0106, +0.0169], significant | kept |
| new_for_card | 282 | 0.6291 [0.6182, 0.6388] | 0.9171 [0.9132, 0.9207] | +0.0007 [-0.0011, +0.0024], not significant | dropped |
| shared_entities | 277 | 0.6294 [0.6185, 0.6386] | 0.9194 [0.9156, 0.9231] | +0.0010 [-0.0011, +0.0029], not significant | dropped |
| encodings | 293 | 0.6320 [0.6208, 0.6421] | 0.9176 [0.9138, 0.9213] | +0.0036 [+0.0014, +0.0059], significant | kept |
| amount_details | 295 | 0.6303 [0.6198, 0.6396] | 0.9170 [0.9130, 0.9207] | -0.0016 [-0.0035, +0.0004], not significant | dropped |
| matured_labels | 296 | 0.6823 [0.6729, 0.6919] | 0.9364 [0.9333, 0.9398] | +0.0504 [+0.0460, +0.0559], significant | kept |

Chosen: 296 features.

Matured labels count a card's earlier frauds once their labels are 30 days old. The matured-label gain may partly come from how Vesta labelled the data rather than from fraud itself: once a card had a confirmed fraud, Vesta often marked that card's later transactions as fraud too. A model that knows a card's earlier fraud can then predict those labels easily, and a real fraud team might not see the same gain.

## Models on the validation months

Both validation months pooled, each scored by a model trained on the days before it.

| Model | Optuna trials | PR-AUC [95% CI] | ROC-AUC [95% CI] |
|---|---|---|---|
| lightgbm | 30 (14 stopped early) | 0.6858 [0.6757, 0.6952] | 0.9318 [0.9285, 0.9352] |
| xgboost | 15 (5 stopped early) | 0.6882 [0.6784, 0.6974] | 0.9410 [0.9382, 0.9439] |
| catboost | 10 (5 stopped early) | 0.6670 [0.6567, 0.6771] | 0.9331 [0.9299, 0.9360] |
| logreg | none, fixed settings | 0.6105 [0.5991, 0.6196] | 0.9192 [0.9158, 0.9222] |

Blend (rank average, weights lightgbm 0.6, xgboost 0.4, catboost 0, chosen on days 61-91): against xgboost on days 92-121, PR-AUC +0.0043 [+0.0008, +0.0069], significant. Kept. Proposed model: blend.

## Calibration days 122-151

Final models trained on days 1-121. 83,655 rows, 2,828 fraud.

| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] |
|---|---|---|
| lightgbm | 0.7178 [0.7012, 0.7329] | 0.9512 [0.9460, 0.9552] |
| xgboost | 0.7048 [0.6877, 0.7197] | 0.9543 [0.9505, 0.9580] |
| catboost | 0.6843 [0.6681, 0.7003] | 0.9508 [0.9468, 0.9551] |
| logreg | 0.6271 [0.6085, 0.6434] | 0.9372 [0.9325, 0.9420] |
| blend | 0.7189 [0.7015, 0.7344] | 0.9548 [0.9503, 0.9586] |
| v1 (lightgbm) | 0.4258 [0.4085, 0.4463] | 0.8676 [0.8605, 0.8752] |

blend minus v1, PR-AUC: +0.2931 [+0.2766, +0.3096], significant.
Calibration: platt.

## Days 152-182

Days 152-182 were already used by v1's final test: this is a second look at them, not an untouched test. 89,326 rows, 3,114 fraud.

| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] |
|---|---|---|
| v2 | 0.6542 [0.6396, 0.6706] | 0.9382 [0.9344, 0.9428] |
| v1 | 0.3702 [0.3547, 0.3869] | 0.8485 [0.8420, 0.8555] |
| rule_engine | 0.0326 [0.0314, 0.0339] | 0.4625 [0.4562, 0.4698] |
| logistic_regression_v2_features | 0.6016 [0.5866, 0.6177] | 0.9287 [0.9247, 0.9336] |
| lightgbm_member | 0.6436 [0.6284, 0.6609] | 0.9314 [0.9273, 0.9367] |
| xgboost_member | 0.6536 [0.6395, 0.6703] | 0.9413 [0.9374, 0.9458] |
| catboost_member | 0.6376 [0.6225, 0.6548] | 0.9359 [0.9325, 0.9409] |

v2 minus v1: PR-AUC +0.2840 [+0.2695, +0.3017], significant; ROC-AUC +0.0898 [+0.0832, +0.0956], significant.

Under v2's costs (a missed fraud costs its amount, a wrongful block the larger of 25 or 10% of the amount, a review 3), with thresholds chosen on the calibration days:

| Setting | Model | Cost | Fraud caught | Review rate | Wrongful blocks |
|---|---|---|---|---|---|
| review cap 5% | v2 | 141,382.14 | 2,309 of 3,114 | 6.14% | 119 |
| review cap 5% | v1 | 282,559.74 | 1,646 of 3,114 | 6.22% | 302 |
| review cap 5% | rule_engine | 240,718.49 | 2,422 of 3,114 | 85.02% | 0 |
| review cap 10% | v2 | 114,629.21 | 2,559 of 3,114 | 11.65% | 49 |
| review cap 10% | v1 | 234,674.56 | 1,951 of 3,114 | 12.50% | 28 |
| review cap 10% | rule_engine | 240,718.49 | 2,422 of 3,114 | 85.02% | 0 |
| review cap 20% | v2 | 95,147.93 | 2,769 of 3,114 | 19.38% | 49 |
| review cap 20% | v1 | 179,219.86 | 2,351 of 3,114 | 23.18% | 27 |
| review cap 20% | rule_engine | 240,718.49 | 2,422 of 3,114 | 85.02% | 0 |
| no cap | v2 | 95,147.93 | 2,769 of 3,114 | 19.38% | 49 |
| no cap | v1 | 164,454.60 | 2,613 of 3,114 | 35.71% | 17 |
| no cap | rule_engine | 240,718.49 | 2,422 of 3,114 | 85.02% | 0 |

At the main review cap (10.00%): v2 minus v1, cost -120,045.35 [-137,706.51, -101,203.48], significant; v2 minus rule_engine, cost -126,089.28 [-141,750.36, -109,855.51], significant. Blocking nothing would cost 477,355.93; reviewing everything 267,978.00.

Under v1's costs (review 1, wrongful block 5, no cap): v2 49,856.63, v1 74,540.54; v2 minus v1 -24,683.91 [-32,473.11, -15,584.47], significant.

The caps were set on the calibration days. On these days more transactions scored high, so at the main cap v2 reviewed 11.65% of transactions. The rule is not capped: it is v1's recorded rule.

Breakdowns at the main review cap. The review rate counts every transaction in the group.

Known and new cards:

| Model | Group | Rows | Fraud | Caught | Review rate | Wrongful blocks | Cost |
|---|---|---|---|---|---|---|---|
| v2 | new in the test period | 48,965 | 2,341 | 80.65% | 18.64% | 45 | 102,433.16 |
| v2 | seen before the test period | 40,361 | 773 | 86.80% | 3.18% | 4 | 12,196.05 |
| v1 | new in the test period | 48,965 | 2,341 | 66.13% | 16.30% | 27 | 177,245.77 |
| v1 | seen before the test period | 40,361 | 773 | 52.13% | 7.89% | 1 | 57,428.79 |

Product code:

| Model | Group | Rows | Fraud | Caught | Review rate | Wrongful blocks | Cost |
|---|---|---|---|---|---|---|---|
| v2 | W | 70,080 | 1,300 | 71.77% | 8.59% | 1 | 90,681.25 |
| v2 | C | 9,478 | 1,291 | 90.78% | 27.97% | 46 | 13,768.96 |
| v2 | R | 4,201 | 213 | 92.02% | 17.23% | 2 | 4,522.00 |
| v2 | S | 2,989 | 145 | 82.76% | 11.27% | 0 | 1,926.00 |
| v2 | H | 2,578 | 165 | 83.64% | 26.26% | 0 | 3,731.00 |
| v1 | W | 70,080 | 1,300 | 36.54% | 6.60% | 1 | 196,792.89 |
| v1 | C | 9,478 | 1,291 | 85.82% | 33.69% | 25 | 16,808.67 |
| v1 | R | 4,201 | 213 | 85.92% | 24.23% | 0 | 7,754.00 |
| v1 | S | 2,989 | 145 | 43.45% | 49.95% | 0 | 7,579.00 |
| v1 | H | 2,578 | 165 | 73.94% | 32.39% | 2 | 5,740.00 |

Amount quartile (cut-offs from these days' amounts):

| Model | Group | Rows | Fraud | Caught | Review rate | Wrongful blocks | Cost |
|---|---|---|---|---|---|---|---|
| v2 | Q3 | 22,466 | 621 | 76.49% | 10.74% | 13 | 22,223.96 |
| v2 | Q2 | 22,370 | 529 | 72.78% | 5.51% | 6 | 11,619.15 |
| v2 | Q1 | 22,333 | 1,066 | 84.62% | 10.24% | 26 | 12,011.31 |
| v2 | Q4 | 22,157 | 898 | 88.75% | 20.21% | 4 | 68,774.79 |
| v1 | Q3 | 22,466 | 621 | 50.08% | 13.50% | 8 | 40,128.26 |
| v1 | Q2 | 22,370 | 529 | 53.50% | 6.90% | 2 | 18,058.03 |
| v1 | Q1 | 22,333 | 1,066 | 71.39% | 12.06% | 12 | 16,271.41 |
| v1 | Q4 | 22,157 | 898 | 66.37% | 17.58% | 6 | 160,216.87 |

Device type:

| Model | Group | Rows | Fraud | Caught | Review rate | Wrongful blocks | Cost |
|---|---|---|---|---|---|---|---|
| v2 | missing | 71,013 | 1,363 | 72.34% | 8.79% | 1 | 91,783.84 |
| v2 | desktop | 10,540 | 807 | 90.95% | 19.38% | 13 | 11,515.83 |
| v2 | mobile | 7,773 | 944 | 88.88% | 27.34% | 35 | 11,329.54 |
| v1 | missing | 71,013 | 1,363 | 36.68% | 6.76% | 1 | 199,710.04 |
| v1 | desktop | 10,540 | 807 | 82.28% | 35.58% | 12 | 19,546.19 |
| v1 | mobile | 7,773 | 944 | 83.37% | 33.67% | 15 | 15,418.33 |

PR-AUC by week (the model was trained up to day 121, so these are 31 to 61 days later):

| Days | Fraud | v2 | v1 |
|---|---|---|---|
| 152-158 | 663 | 0.6659 | 0.3991 |
| 159-165 | 642 | 0.6119 | 0.3968 |
| 166-172 | 725 | 0.6344 | 0.3756 |
| 173-182 | 1,084 | 0.6908 | 0.3418 |

Drift of the 20 inputs with the most gain, days 1-121 against these days. PSI compares the values that are present; missing shares are shown apart. Above 0.25 is usually read as a large shift. Counts of earlier rows and dates grow with time, so their PSI is high by design; the C and V columns barely moved.

| Input | PSI | Missing before | Missing now |
|---|---|---|---|
| V242 | 0.0052 | 75.69% | 82.07% |
| card_matured_fraud_share | 0.0536 | 79.93% | 60.18% |
| V257 | 0.0156 | 75.69% | 82.07% |
| C14 | 0.0071 | 0.00% | 0.00% |
| rows_before_card2 | 0.5614 | 1.57% | 1.81% |
| C11 | 0.0131 | 0.00% | 0.00% |
| V201 | 0.0066 | 74.30% | 79.52% |
| card1 | 0.0038 | 0.00% | 0.00% |
| D15_day | 1.0761 | 16.44% | 9.73% |
| rows_before_P_emaildomain | 3.2041 | 15.55% | 18.09% |
| D10_day | 1.3714 | 14.73% | 8.17% |
| C13 | 0.0248 | 0.00% | 0.00% |
| card2 | 0.0100 | 1.57% | 1.81% |
| shared_addr1_senders_before | 1.0264 | 11.49% | 10.50% |
| rows_before_card1 | 0.3308 | 0.00% | 0.00% |
| amount | 0.0048 | 0.00% | 0.00% |
| D1_day | 1.7956 | 0.07% | 0.05% |
| C10 | 0.0171 | 0.00% | 0.00% |
| C1 | 0.0128 | 0.00% | 0.00% |
| D2 | 0.0199 | 49.86% | 41.79% |

What drives the score: LightGBM member, first seed (TreeSHAP, log-odds), on 20,000 sampled rows. Mean absolute SHAP value, with the plain reason shown to reviewers.

| Input | Mean absolute SHAP | Reason |
|---|---|---|
| card_matured_fraud_share | 0.9698 | the card had confirmed fraud at least 30 days ago |
| C13 | 0.3715 | Vesta's counts linked to the card (C columns) |
| amount | 0.1939 | the amount |
| rows_before_card2 | 0.1840 | how often this card, email domain or device has been seen before |
| cat_card6 | 0.1824 | a category such as the card type, email domain or device |
| card1 | 0.1684 | the card's issuer and type codes |
| C5 | 0.1669 | Vesta's counts linked to the card (C columns) |
| C14 | 0.1616 | Vesta's counts linked to the card (C columns) |
| card2 | 0.1605 | the card's issuer and type codes |
| log_amount | 0.1552 | the input log_amount |

Registration as fraud_scorer/ieee_cis/v2: pr auc calibrate significantly higher: yes, pr auc test significantly higher: yes, cost at main cap not significantly higher: yes. Registered as fraud_scorer/ieee_cis/v2.

## Known and new cards

Days 152-182, at the main review cap (10.00%). A card is seen before if its first row (card1 + addr1 + day - D1) is before day 152. The review rate counts every transaction in the group. This is a report-only check: the registered model and its verdict are unchanged.

| Model | Cards | Rows | PR-AUC [95% CI] | Fraud caught | Review rate | Wrongful blocks |
|---|---|---|---|---|---|---|
| v2 | seen before the test period | 40,361 | 0.8243 [0.7974, 0.8458] | 671 of 773 | 3.18% | 4 |
| v2 | new in the test period | 48,965 | 0.5818 [0.5576, 0.6019] | 1,888 of 2,341 | 18.64% | 45 |
| v1 | seen before the test period | 40,361 | 0.3086 [0.2722, 0.3448] | 403 of 773 | 7.89% | 1 |
| v1 | new in the test period | 48,965 | 0.3931 [0.3706, 0.4111] | 1,548 of 2,341 | 16.30% | 27 |

## Without the matured-label inputs

The same blend fitted on days 1-121 without card_matured_rows, card_matured_frauds, card_matured_fraud_share, calibrated and given thresholds on days 122-151 as v2 was, and scored on days 152-182. Report only: nothing was chosen from it, and the registered v2 is unchanged.

| Model | PR-AUC [95% CI] | Cost at the main cap | Fraud caught | Review rate | Wrongful blocks |
|---|---|---|---|---|---|
| v2 | 0.6542 [0.6396, 0.6706] | 114,629.21 | 2,559 of 3,114 | 11.65% | 49 |
| v2 without matured labels | 0.5705 [0.5573, 0.5908] | 126,613.72 | 2,425 of 3,114 | 11.77% | 66 |

v2 minus this, PR-AUC: +0.0837 [+0.0754, +0.0939], significant. This minus v1: +0.2003 [+0.1885, +0.2160], significant. So 29.48% of v2's PR-AUC gain over v1 rests on the matured-label inputs.
Cost at the main cap, this minus v2: +11,984.51 [+7,407.87, +16,198.58], significant; this minus v1: -108,060.84 [-124,955.18, -90,167.97], significant.

Known and new cards without them:

| Model | Cards | Rows | PR-AUC [95% CI] | Fraud caught | Review rate | Wrongful blocks |
|---|---|---|---|---|---|---|
| without matured labels | seen before the test period | 40,361 | 0.5431 [0.5061, 0.5817] | 540 of 773 | 4.75% | 0 |
| without matured labels | new in the test period | 48,965 | 0.5842 [0.5595, 0.6043] | 1,885 of 2,341 | 17.55% | 66 |

The gain is on known cards: their PR-AUC is 0.8243 with the matured-label inputs and 0.5431 without them. On new cards, which have almost no matured labels, it is 0.5818 and 0.5842.

The matured-label gain may partly come from how Vesta labelled the data rather than from fraud itself: once a card had a confirmed fraud, Vesta often marked that card's later transactions as fraud too. A model that knows a card's earlier fraud can then predict those labels easily, and a real fraud team might not see the same gain.

## If labels arrive later

v2 was trained with labels that count after 30 days. Here the same model scores days 152-182 with longer delays: only the three matured-label inputs change; the model and every other input stay as trained.

| Delay (days) | PR-AUC [95% CI] | Rows whose card has a matured label | Change from 30 days [95% CI] |
|---|---|---|---|
| 30 | 0.6542 [0.6396, 0.6706] | 39.82% |  |
| 45 | 0.6339 [0.6202, 0.6500] | 34.24% | -0.0203 [-0.0242, -0.0164], significant |
| 60 | 0.6228 [0.6084, 0.6385] | 30.91% | -0.0314 [-0.0369, -0.0266], significant |
| 90 | 0.6096 [0.5955, 0.6274] | 24.63% | -0.0447 [-0.0516, -0.0390], significant |

## Kaggle's test set

Retrained on days 1-182 and scored on Kaggle's unlabelled test file. Kaggle reported ROC-AUC 0.955718 on its public split and 0.924532 on its private split (2026-12-31). Every input uses earlier rows only, which many leaderboard solutions did not.
