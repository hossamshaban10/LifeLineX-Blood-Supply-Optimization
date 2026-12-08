#!/bin/sh
# Resumes the D/E extension (seeds 5012..5099, 4 scenarios). Safe to interrupt: finished jobs are in results/de_ext.csv and are skipped.
cd "$(dirname "$0")" && python3 run_experiments.py de_ext && python3 analyze.py && python3 analyze_extra.py
