#!/usr/bin/env bash
# Scale check: LLaVA-1.5-7B in 4-bit (RQ3). About 6-8 hours on a 16 GB T4; an interrupted run resumes where it stopped.
# Budgets 576 -> 256 / 144 / 64 match the published FastV / VisionZip tables.
set -e
python run_eval.py --model llava-1.5-7b --task pope    --n 900
python run_eval.py --model llava-1.5-7b --task textvqa --n 500
python tools/summarize.py
