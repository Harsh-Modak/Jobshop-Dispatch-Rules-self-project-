#!/usr/bin/env bash
# Full pipeline. About 20 minutes on 2 cores. Each step writes its own CSV and *_output.txt.
set -e
python3 test_rules.py && python3 validate.py && python3 validate_spt.py
python3 run_grid.py && python3 analyse.py
python3 exp_random.py && python3 exp_sensitivity.py && python3 analyse_random.py
python3 train.py && python3 exp_frontier.py && python3 analyse_frontier.py && python3 frontier_extra.py && python3 make_chart.py
