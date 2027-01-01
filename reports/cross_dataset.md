# PaySim and IEEE-CIS: one method, two datasets

PaySim is a simulation of mobile-money transfers. IEEE-CIS is real card-not-present e-commerce data from Vesta, released for a Kaggle competition. Model v3 was built on PaySim; IEEE-CIS model v1 was built afterwards with the same pipeline, to see how much of the method carries over to real data.

Every number below is in `results/metrics.json` (PaySim) or `results/ieee_cis/metrics.json` (IEEE-CIS), unrounded, with the script that produced it. Intervals are 95% bootstrap intervals.

## The same method

- Time splits. Each model is trained on earlier days, tuned and calibrated on later ones, and tested on the last days. IEEE-CIS: train days 1–91, tune 92–121, calibrate 122–151 (check days 145–151), test 152–182. PaySim: test days 14–16.
- Features from earlier rows only. A transaction's features use nothing that happened after it, and stage 03 checks this by rebuilding them on a cut-off prefix of the data.
- One test, once. The test days were scored a single time, under a rule written down before: the model replaces the best hand-written rule only if its cost is significantly lower (paired bootstrap).
- The same costs: a missed fraud costs its amount, a wrongful block 5, a review 1.

## Results on the test days

| | PaySim v3 | Best rule (PaySim) | IEEE-CIS v1 | Best rule (IEEE-CIS) |
|---|---|---|---|---|
| Transactions (fraud) | 1,202,642 (822) | | 89,326 (3,114) | |
| PR-AUC | 0.8730 [0.8474, 0.8927] | | 0.3702 [0.3547, 0.3869] | 0.0326 [0.0314, 0.0339] |
| ROC-AUC | 0.9990 [0.9987, 0.9992] | | 0.8485 [0.8420, 0.8555] | 0.4625 [0.4562, 0.4698] |
| Total cost | 32,586 | 196,675 | 74,540.54 | 88,832.49 |
| Frauds let through | 0 | 1 | 137 | 692 |
| Legitimate reviewed | 2.69% | 16.36% | 69.48% | 85.28% |
| Wrongful blocks | 3 | 0 | 28 | 0 |

On IEEE-CIS the model passed its test: it cost 14,291.95 less than the rule, interval [−17,217.93, −11,294.16]. Logistic regression, scored on the same days for reference, reached PR-AUC 0.2264 [0.2106, 0.2413].

## Why PaySim scores so much higher

PaySim's simulator leaves a trace: in fraudulent transfers the account balances often do not add up. Without its three balance features, the leak-free PaySim model's PR-AUC falls from 0.8632 to 0.5028. IEEE-CIS has no account balances, so that signal does not exist there. Real fraud is harder, and the IEEE-CIS number is the more realistic one.

## The model is not only recognising known cards

IEEE-CIS has no card number, so a card is approximated by card1, addr1 and the card's first day. More than half of the test transactions come from cards never seen before day 152. The model caught 97.05% of the fraud on those new cards (2,341 frauds, 69 let through) and 91.20% on known cards (773 frauds, 68 let through). The card ID is only a stand-in, but the result says the model is learning what fraud looks like, not memorising which cards committed it.

## But the thresholds do not give a usable operating point

The cost rule picks thresholds that are cheap but not workable:

- At a review cost of 1, the model sends 69.48% of legitimate transactions to review. No fraud team could review that many.
- With thresholds chosen again on the calibration days at a review cost of 5 or 10, the review and block thresholds meet: nothing is reviewed and everything above the line is blocked. That gives 19,369 wrongful blocks at a review cost of 5 and 10,300 at 10.

Three things cause this:

- Small amounts. The median IEEE-CIS transaction is 68.77, against 74,871.94 in PaySim. A missed fraud costs little, so the review and block prices decide almost everything.
- A wrongful block that costs too little. At 5, turning away a good customer is priced like five reviews, far below what it costs in lost sales and trust.
- No limit on review capacity. The cost rule assumes any number of transactions can be reviewed.

## Model v2

IEEE-CIS model v2 keeps v1 and its test as recorded. Its costs were written down before any v2 model was trained: a wrongful block costs the larger of 25 or 10% of the amount, a review 3, and the review rate is capped at 5%, 10% or 20%, with 10% the main setting. Every v2 choice was made on monthly folds inside days 1–151. The full report is `reports/ieee_cis/model_v2/REPORT.md`.

Two groups of inputs did most of the work: Vesta's C and V columns (validation PR-AUC +0.1264) and a card's confirmed frauds once their labels are 30 days old (+0.0504). The model is a rank blend of LightGBM and XGBoost.

On days 152–182, which v1's test had already used, v2 reached PR-AUC 0.6542 [0.6396, 0.6706] against v1's 0.3702, and ROC-AUC 0.9382 [0.9344, 0.9428]. At the main review cap:

| | IEEE-CIS v2 | IEEE-CIS v1 |
|---|---|---|
| Total cost | 114,629.21 | 234,674.56 |
| Fraud caught | 2,559 of 3,114 | 1,951 of 3,114 |
| Review rate | 11.65% | 12.50% |
| Wrongful blocks | 49 | 28 |

v2 cost 120,045.35 less, interval [−137,706.51, −101,203.48]. The review rate went over the 10% cap because the thresholds were set on the calibration days and more transactions scored high on the test days. Under v1's own costs, v2 also cost less: 49,856.63 against 74,540.54.

Known and new cards, at the main review cap. A card counts as known if it was seen before day 152.

| | Rows | PR-AUC | Fraud caught | Review rate | Wrongful blocks |
|---|---|---|---|---|---|
| v2, known cards | 40,361 | 0.8243 [0.7974, 0.8458] | 671 of 773 | 3.18% | 4 |
| v2, new cards | 48,965 | 0.5818 [0.5576, 0.6019] | 1,888 of 2,341 | 18.64% | 45 |
| v1, known cards | 40,361 | 0.3086 [0.2722, 0.3448] | 403 of 773 | 7.89% | 1 |
| v1, new cards | 48,965 | 0.3931 [0.3706, 0.4111] | 1,548 of 2,341 | 16.30% | 27 |

Fraud on new cards is harder to catch inside the review cap. v1's 97.05% on new cards came from reviewing 69.48% of legitimate transactions.

## How much of v2 rests on matured labels

The same blend, fitted without the three matured-label inputs and given thresholds on the calibration days in the same way, reached PR-AUC 0.5705 [0.5573, 0.5908] on days 152–182. That is still far above v1's 0.3702, and its cost at the main cap was 126,613.72, which is 108,060.84 less than v1's. But 29.48% of v2's PR-AUC gain over v1 rests on those inputs, and the gain is almost all on known cards: their PR-AUC is 0.8243 with the inputs and 0.5431 without them. On new cards it barely moves (0.5818 and 0.5842).

This gain may partly come from how Vesta labelled the data, not from fraud itself. Once a card had a confirmed fraud, Vesta often marked that card's later transactions as fraud too. A model that knows a card's earlier fraud can then predict those labels easily, and a real fraud team might not see the same gain. The safer reading of v2's improvement over v1 is the version without matured labels.

If labels arrived after 90 days instead of 30, the same model's PR-AUC would fall to 0.6096 [0.5955, 0.6274]. That is still well above v1's.

## Kaggle's test set

As an independent check, v2 was retrained on all 182 labelled days and scored on Kaggle's unlabelled test file. Kaggle reported ROC-AUC 0.955718 on its public split and 0.924532 on its private split. Every input uses earlier rows only, which many leaderboard solutions did not.
