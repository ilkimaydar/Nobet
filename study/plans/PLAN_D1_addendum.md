# PLAN D1. Addendum to plan D
Written by the design step on 2026-12-24 before the result of DC-D03 or DC-07 was opened. Plan D stays as it is: same data, rules, main score, hypotheses H1 to H8.

## Why
After plan D was hashed I took the facts of the frozen score apart on the development data (study/ablation.py, out_dev3/ablation.csv; RCAEval only). Lines divided by the lines with all 17 facts, geometric mean of 7 sets, entry service asks / any service asks:
- seven strengths only: 0.99 / 0.96; without places 0.99 / 1.03; without number of kinds and alarms 0.91 / 0.88; without strengths 1.28 / 1.17; without the latency signal 2.42 / 2.24;
- nothing learned, all seven strengths with weight one, share of the question: 1.25 / 1.20; the same without the load signal 1.14 / 1.07.
So the honest question for the sealed systems is how much of the gain needs learned weights at all.

## What is added
Three ways to make the points, fixed now, run by `study/evaluate_d1.py` (it calls the frozen `evaluate.py`):
1. *Seven strengths only:* learned like the main score, but from the seven strengths alone (`study/points_sealed_d1/points_strength.json`).
2. *All weights one:* points = sum of the seven strengths; nothing is learned.
3. *All weights one, no load:* the same without the load signal. This one was chosen after a look at the learned weights of RCAEval (load is the only negative one).
They are forms of our own score, so they do not enter "the best single rule", which stands for rules in use.

| | Statement (new kind, promise 0.90, entry service asks) | Holds if | Development |
|---|---|---|---|
| H9 | The learned weights are worth something: all weights one / ours, geometric mean over the systems | at least 1.05 and lower end of the 95 percent interval above 1 | 1.25 |
| H10 | Seven numbers are enough: seven strengths / ours | between 0.9 and 1.1 | 0.99 |

What follows: if H9 fails, the manuscript says that adding up strengths, taking the share of the question and setting one bar is enough, and the learned weights move to the supplement. If H10 holds, the manuscript prints the seven-number table as the simplest form that does the work, named as chosen before the sealed run; the main score of plan D stays the one of the tests. Statistics as in plan D; H9 is tested alone (two-sided p), no correction with the four tests of plan D, and this is said where it is printed.
