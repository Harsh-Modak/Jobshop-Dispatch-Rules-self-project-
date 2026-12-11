Name : Harsh Modak
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Harsh-Modak/jobshop-dispatch-rules/blob/main/jobshop_colab (1).ipynb)
# Dispatch rules in a synthetic job shop: breakdowns, rush orders, noisy estimates

A SimPy discrete-event study of how dispatching rules behave when machines break down, rush orders arrive and processing
times are only known approximately. All inputs are synthetic. Results describe the model, not any real shop.
The full write-up is in [REPORT.md](REPORT.md), the background reading is in [SOURCES.md](SOURCES.md), and the main chart is [frontier.png](frontier.png).

## Run it
`pip install -r requirements.txt`, then `python -m pytest -q` (seconds) and `python3 validate.py && python3 validate_spt.py`.
`./run_all.sh` reruns everything (about 20 minutes on 2 cores). Files: jobshop_sim.py (model), layouts.py (random shops),
test_rules.py (hand-computed rule order), validate*.py (closed-form checks), run_grid.py / exp_*.py (experiments),
train.py (learned rule), analyse*.py (tables), make_chart.py, results*.csv (raw runs, about 28,000), table_*.csv, *_output.txt.

## Model
Machines pick the next job from a queue using a rule evaluated when the machine frees up. Breakdowns are preempt-resume with
exponential failure and repair times (MTTR 4 h; MTBF none, 40 h or 20 h). Effective bottleneck load is 0.8 at every breakdown
level (arrivals are scaled by availability). Rush orders are 10 or 20 % of arrivals with a shorter due date. Processing times are
gamma-2. SPT, slack, critical ratio, aging and the learned rule read estimates (true time x log-normal noise, sigma 0 to 0.5).
Common random numbers: a seed fixes jobs, failures and estimate noise for every rule. Intervals are paired, Bonferroni-adjusted 95 %.

Rules: FIFO, SPT, EDD, slack, critical ratio (CR), SPT with aging (AGE, key = estimated time - alpha x wait), and a learned
linear rule (LIN, five features, weights found by the cross-entropy method on training shops 0-11, tested on shops 100-129).

## Checks that must pass
test_rules.py: hand-computed dispatch order for all rules and rush priority. validate.py: M/M/1 flow time and utilisation,
M/G/1 flow time, breakdown availability, constant effective load. validate_spt.py: SPT against the non-preemptive SPT formula
(2.295 +- 0.025 simulated vs 2.312 theory). tests/: pytest versions, run in CI.

## Findings (mean tardiness in hours unless stated)
1. 30 random shops, perfect estimates, 10 % rush: SPT beats EDD in 30 of 30 shops at every breakdown level.
   Mean 1.00 / 3.18 / 4.87 vs 1.68 / 5.82 / 8.91 (no breakdowns / MTBF 40 / MTBF 20), about 40 to 45 % lower.
2. Estimate noise 0.5 shrinks the lead by about 31 % (no breakdowns) and 16 to 18 % (with breakdowns). It never removes it.
3. One-factor sensitivity (load, due-date tightness, processing-time variability, repair time at fixed availability, run length,
   warm-up): SPT is best in all 18 conditions; its relative lead ranges from 27 % to 56 %.
4. SPT's cost is a very bad worst case: mean per-run maximum tardiness 99 / 162 / 181 h vs 21 / 44 / 52 h for EDD (3.4 to 4.8 times).
   The mean tardiness of the longest third of jobs is about the same (2.35 vs 2.21 without breakdowns; 6.4 vs 7.0 and 9.3 vs 10.5 with),
   so the damage is a few extreme jobs.
5. Aging (alpha 0.1) cuts SPT's worst case by about 52 to 59 % for 2 % (no breakdowns), 16 % (MTBF 40) and 19 % (MTBF 20) more mean tardiness.
6. Learned linear rule, held-out shops, noise 0.25: trained for mean tardiness alone it performs like SPT (0.2 to 4 % lower mean tardiness). Trained for
   mean + 0.03 x worst case it sits 6.5 to 9 % below the aging curve at the same worst case. The lambda of 0.03 is my choice.
7. Critical ratio gives a small consistent gain over EDD on mean tardiness (about 0.5 to 0.9 h with breakdowns) and is dominated by aging.

## Limits
Synthetic inputs, one processing-time family, one repair time in the main runs, one rush design. The learned rule is a small linear
policy trained and tested on shops from the same random generator, and the aging and learned-rule ideas are known in the
scheduling literature (for example evolved dispatching rules), so this is a measured, validated replication in a small setting.
Not compared against published results; the full texts of the 2026 Journal of Simulation study and the Bilkent thesis were not read.
Bonferroni counts are per table. Frontier comparisons interpolate linearly along the aging sweep.
