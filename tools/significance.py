"""
Which differences between methods are real? Paired bootstrap over the benchmark questions.

All methods answer the SAME questions, so we resample questions (MME: images, within each subtask, keeping
both questions of an image together) with replacement, recompute every method's score on each resample, and
look at the distribution of the DIFFERENCE between two methods. A 95% interval that excludes 0 means the
difference is unlikely to be an accident of which questions happened to be sampled.

  python tools/significance.py                      # -> results/significance.md

Reference = `pool` (the simple baseline every clever method should beat), at each token budget.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenbudget.metrics import MME_PERCEPTION, vqa_accuracy, yes_no

R = 2000


def load(path):
    return [json.loads(line) for line in open(path)]


def pope_scores(rows, keys, rng):
    """POPE F1 = 2TP / (2TP + FP + FN) on each resample of questions. Returns {key: (R,) array}, point estimates."""
    ans = np.array([r['answer'] == 'yes' for r in rows])
    idx = rng.integers(0, len(rows), (R, len(rows)))
    out, point = {}, {}
    for k in keys:
        y = np.array([yes_no(r['preds'][k]) == 'yes' for r in rows])
        f1 = lambda yy, aa: 100 * 2 * (yy & aa).sum(-1) / np.maximum(2 * (yy & aa).sum(-1) + (yy & ~aa).sum(-1) + (~yy & aa).sum(-1), 1)
        out[k], point[k] = f1(y[idx], ans[idx]), float(f1(y, ans))
    return out, point


def textvqa_scores(rows, keys, rng):
    idx = rng.integers(0, len(rows), (R, len(rows)))
    out, point = {}, {}
    for k in keys:
        acc = np.array([vqa_accuracy(r['preds'][k], r['answer']) for r in rows])
        out[k], point[k] = 100 * acc[idx].mean(1), float(100 * acc.mean())
    return out, point


def mme_scores(rows, keys, rng):
    """MME perception = sum over the 10 perception subtasks of (acc + acc+); resample images within subtasks."""
    images = defaultdict(lambda: defaultdict(list))                # category -> image -> [row, row]
    for r in rows:
        images[r['category']][r['id'].split('#')[0]].append(r)
    cats = [c for c in MME_PERCEPTION if c in images]
    idx = {c: rng.integers(0, len(images[c]), (R, len(images[c]))) for c in cats}
    out, point = {}, {}
    for k in keys:
        tot, pt = np.zeros(R), 0.0
        for c in cats:
            groups = list(images[c].values())
            nq = np.array([len(g) for g in groups])
            nc = np.array([sum(yes_no(r['preds'][k]) == r['answer'].strip().lower() for r in g) for g in groups])
            allc = (nc == nq).astype(float)
            i = idx[c]
            tot += 100 * nc[i].sum(1) / nq[i].sum(1) + 100 * allc[i].mean(1)
            pt += 100 * nc.sum() / nq.sum() + 100 * allc.mean()
        out[k], point[k] = tot, pt
    return out, point


SCORERS = {'pope': ('POPE F1', pope_scores), 'textvqa': ('TextVQA accuracy', textvqa_scores),
           'mme': ('MME perception', mme_scores)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='llava-ov-0.5b')
    p.add_argument('--ref', default='pool')
    a = p.parse_args()
    parts = [f"# Paired bootstrap ({R} resamples): each method minus `{a.ref}` at the same token budget\n",
             "Cells: difference [95% interval]. **Bold** = the interval excludes 0.\n"]
    for task, (name, fn) in SCORERS.items():
        path = f'results/{a.model}/{task}.jsonl'
        if not os.path.exists(path):
            continue
        rows = load(path)
        keys = list(rows[0]['preds'])
        boot, point = fn(rows, keys, np.random.default_rng(0))
        budgets = sorted({int(k.split('@')[1]) for k in keys if not k.startswith('full')}, reverse=True)
        methods = [m for m in dict.fromkeys(k.split('@')[0] for k in keys) if m not in ('full', a.ref)]
        parts.append(f"\n## {name} (n = {len(rows)})\n")
        parts.append("| method | " + " | ".join(f"{b} tokens" for b in budgets) + " |")
        parts.append("|---" * (len(budgets) + 1) + "|")
        parts.append(f"| {a.ref} (score) | " + " | ".join(f"{point[f'{a.ref}@{b}']:.1f}" for b in budgets) + " |")
        for m in methods:
            cells = []
            for b in budgets:
                d = boot[f'{m}@{b}'] - boot[f'{a.ref}@{b}']
                lo, hi = np.percentile(d, [2.5, 97.5])
                diff = point[f'{m}@{b}'] - point[f'{a.ref}@{b}']
                txt = f"{diff:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                cells.append(f"**{txt}**" if lo > 0 or hi < 0 else txt)
            parts.append(f"| {m} | " + " | ".join(cells) + " |")
    text = "\n".join(parts) + "\n"
    open('results/significance.md', 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
