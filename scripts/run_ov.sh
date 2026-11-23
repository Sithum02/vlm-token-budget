#!/usr/bin/env bash
# Main grid on LLaVA-OneVision-0.5B (RQ1, RQ2): the settings reported in the README, about 75 min on an RTX 2050 (4 GB).
# Predictions are saved per question, so an interrupted run resumes where it stopped.
set -e
python run_eval.py --model llava-ov-0.5b --task pope    --n 900
python run_eval.py --model llava-ov-0.5b --task textvqa --n 500
python run_eval.py --model llava-ov-0.5b --task mme     --n 1000
python tools/summarize.py
python tools/significance.py
