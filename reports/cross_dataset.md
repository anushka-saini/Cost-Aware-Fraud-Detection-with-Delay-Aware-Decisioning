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

## What model v2 changes

IEEE-CIS model v2 keeps v1 and its test as recorded and fixes the costs before any v2 test. A wrongful block will cost the larger of 25 or 10% of the amount, a review 3, and the review rate will be capped (5%, 10% and 20%, with 10% the main setting). v1 will be scored under the same costs and caps, so the two can be compared fairly. Every v2 choice will be made on monthly folds inside days 1–151.
