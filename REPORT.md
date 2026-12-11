# Dispatch rules under breakdowns, rush orders and noisy estimates: a validated simulation study

Harsh Modak, IIT Bombay. Synthetic job-shop simulation in Python (SimPy). December 2026.

## 1. Question
A job shop shares machines between jobs with different routes. Each time a machine frees up, a dispatching rule picks the next
job. Which standard rule keeps jobs closest to their due dates when machines break down, rush orders arrive and processing times
are known only approximately, and what does the winning rule cost in the worst case?

## 2. Model
Layout A has 4 machines and 3 routes, with machine 2 as the bottleneck. A second hand-built layout has 5 machines and 4 routes.
Thirty random layouts (4 to 6 machines, 3 to 5 routes, 2 to 4 operations per route) test generalisation, and a separate set of
12 layouts is used only for training. Arrivals are Poisson, processing times gamma-2 with route-specific means, and due dates are
arrival plus 3.0 times route work (rush jobs 1.5 times). Breakdowns are preempt-resume with exponential failure and repair times
(MTTR 4 h; MTBF none, 40 h or 20 h). Arrival rates are scaled by availability so that the effective bottleneck load is 0.8 at
every breakdown level; otherwise breakdowns also raise load and the two effects cannot be separated. Each run has 3,000 h of
arrivals, discards the first 300 h and measures about 1,640 jobs. Dispatch rules see estimates equal to the true time times
exp(N(0, sigma)). A seed fixes the job stream, the failures and the estimate noise, so every rule faces identical conditions.

Rules: FIFO, shortest processing time (SPT), earliest due date (EDD), least slack, critical ratio (CR), SPT with aging (key =
estimated time minus alpha times wait at the machine), and a linear rule over five features (operation time, downstream work,
time to due date, wait, rush flag) with weights fitted by the cross-entropy method.

## 3. Validation
Seven closed-form checks pass with theory inside the 95 % interval: M/M/1 flow time (3.333 vs 3.276 +- 0.066) and utilisation,
M/G/1 flow time with gamma-2 service (2.750 vs 2.754 +- 0.056), breakdown availability (0.909 vs 0.911), and constant effective
load at three breakdown levels. SPT is checked against the non-preemptive SPT formula for an M/M/1 queue: 2.312 in theory, 2.295
+- 0.025 simulated (FIFO would be 3.333). A hand-computed test confirms the order chosen by every rule on a known queue, and
seven pytest tests run in CI.

## 4. Results
Mean tardiness, hours, 30 random shops, 10 seeds each, 10 % rush orders, no rush priority:

| Breakdowns | FIFO | EDD | SPT | Slack | CR | SPT minus EDD (95 % half-width) |
| --- | --- | --- | --- | --- | --- | --- |
| None | 1.82 | 1.68 | 1.00 | 1.84 | 1.61 | -0.68 (0.18), better in 30/30 shops |
| MTBF 40 h | 5.91 | 5.82 | 3.18 | 6.07 | 5.30 | -2.65 (0.45), 30/30 |
| MTBF 20 h | 8.90 | 8.91 | 4.87 | 9.14 | 8.06 | -4.05 (0.70), 30/30 |

With estimate noise 0.5 the SPT lead is -0.47 (0.15), -2.18 (0.40) and -3.40 (0.64) hours: smaller, still in 30 of 30 shops.
One-factor sensitivity on layout A (load 0.7 to 0.9, due-date factor 2 to 5, processing-time shape 1 to 4, repair time 1 to 8 h at
fixed availability, run length 1,500 to 6,000 h, warm-up 0 to 1,000 h) leaves SPT first in all 18 conditions. Its relative lead
over EDD runs from 27 % (low variability) to 56 % (load 0.9).

Worst case. Mean per-run maximum tardiness is 99 / 162 / 181 h for SPT against 21 / 44 / 52 h for EDD, 3.4 to 4.8 times higher
in every shop. The longest third of jobs by work has about the same mean tardiness under SPT (2.35 vs 2.21 h without breakdowns, lower with breakdowns), so the damage sits in a few extreme jobs.

Aging and a learned rule (held-out shops 100-129, noise 0.25). Aging with alpha 0.1 cuts SPT's worst case from 101 / 167 / 186 h to
49 / 69 / 76 h and raises mean tardiness from 1.07 / 3.33 / 5.08 to 1.09 / 3.87 / 6.04 h. The linear rule trained on mean
tardiness alone performs like SPT (0.2 to 4 % lower mean tardiness, worst case slightly lower). Trained on mean tardiness plus 0.03 times the worst
case, it reaches 1.05 / 4.03 / 6.39 h mean with a worst case of 39 / 56 / 62 h, which is 9.0 / 6.5 / 8.0 % lower mean tardiness than
the aging curve at the same worst case. Its fitted weights favour short operations (0.72) and early due dates (0.59), and give
small priority to long waits (-0.22) and rush jobs (-0.16). The balanced rule has a lower mean-plus-worst-case score than aging
in two of three conditions and ties in the third. See frontier.png.

## 5. Limits
Inputs are synthetic and one family of distributions is used. The weight of 0.03 on the worst case is a choice, and a different
weight gives a different learned rule. Training and test shops come from the same generator. The aging and learned-rule ideas are
known in the scheduling literature, so these results measure and validate them in a small setting. They are not a new method.
No comparison with published numbers was made, and the full texts of the 2026 Journal of Simulation study on 20 dispatching rules
under breakdowns and of the Bilkent thesis on breakdowns with rush orders were not read.
