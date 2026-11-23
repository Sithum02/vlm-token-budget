"""
Collect every results/<model>/<task>_scores.json into tables and figures.

  python tools/summarize.py                 # writes results/summary.md and results/figures/*.png

Tables: main metric per method x token budget, absolute and relative to all tokens (= 100%).
Figures: accuracy vs. number of visual tokens (one panel per task); MME subtask sensitivity at the
smallest budget (which abilities break first).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenbudget.metrics import MME_COGNITION, MME_PERCEPTION
from tokenbudget.reducers import METHODS

MAIN_NAME = {'pope': 'POPE F1', 'textvqa': 'TextVQA acc', 'mme': 'MME perception'}


def load_all(root):
    out = {}
    for path in sorted(glob.glob(os.path.join(root, '*', '*_scores.json'))):
        s = json.load(open(path))
        out[(s['model'], s['task'])] = s
    return out


def table(s):
    res = s['results']
    full = next(r for r in res.values() if r['method'] == 'full')
    budgets = sorted({r['tokens'] for r in res.values() if r['method'] != 'full'}, reverse=True)
    head = f"| Method | {full['tokens']} tokens | " + " | ".join(f"{k}" for k in budgets) + " |"
    lines = [head, "|---" * (len(budgets) + 2) + "|"]
    for m in METHODS:
        if m == 'full':
            lines.append(f"| full | {full['main']:.2f} |" + " |" * len(budgets))
            continue
        cells = []
        for k in budgets:
            r = res.get(f'{m}@{k}')
            rel = f" ({100 * r['main'] / full['main']:.0f}%)" if r is not None and full['main'] else ''
            cells.append('' if r is None else f"{r['main']:.2f}{rel}")
        if any(cells):
            lines.append(f"| {m} | | " + " | ".join(cells) + " |")
    flops = " | ".join(f"{res[f'pool@{k}']['llm_prefill_tflops']:.3f}" for k in budgets if f'pool@{k}' in res)
    if 'llm_prefill_tflops' in full:
        lines.append(f"| *LLM prefill TFLOPs* | *{full['llm_prefill_tflops']:.3f}* | {flops} |")
    return "\n".join(lines)


def mme_breakdown(s):
    res = s['results']
    k = min(r['tokens'] for r in res.values())
    full = next(r for r in res.values() if r['method'] == 'full')
    cats = [c for c in MME_PERCEPTION + MME_COGNITION if c in full]
    methods = [m for m in METHODS if m != 'full' and f'{m}@{k}' in res]
    lines = [f"| MME subtask (score at {k} tokens, % of all-token score) | full | " + " | ".join(methods) + " |",
             "|---" * (len(methods) + 2) + "|"]
    for c in cats:
        base = full[c]['score']
        cells = [f"{100 * res[f'{m}@{k}'][c]['score'] / base:.0f}%" if base and c in res[f'{m}@{k}'] else '-'
                 for m in methods]
        lines.append(f"| {c} | {base:.0f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(all_scores, fig_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    for model in sorted({m for m, _ in all_scores}):
        tasks = [t for (m, t) in all_scores if m == model]
        fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.6), squeeze=False)
        for ax, task in zip(axes[0], tasks):
            res = all_scores[(model, task)]['results']
            full = next(r for r in res.values() if r['method'] == 'full')
            for m in METHODS[1:]:
                pts = sorted((r['tokens'], r['main']) for r in res.values() if r['method'] == m)
                if pts:
                    ax.plot(*zip(*pts), marker='o', label=m)
            ax.axhline(full['main'], color='k', ls='--', lw=1, label=f"full ({full['tokens']})")
            ax.set_xscale('log', base=2)
            ax.set_xlabel('visual tokens kept')
            ax.set_ylabel(MAIN_NAME[task])
            ax.set_title(task)
            ax.grid(alpha=0.3)
        axes[0][-1].legend(fontsize=7, loc='lower right')
        fig.suptitle(model)
        fig.tight_layout()
        path = os.path.join(fig_dir, f'accuracy_vs_tokens_{model}.png')
        fig.savefig(path, dpi=150)
        print(f"saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='results')
    args = p.parse_args()
    all_scores = load_all(args.results)
    if not all_scores:
        sys.exit(f"no *_scores.json found under {args.results}/")
    parts = []
    for (model, task), s in all_scores.items():
        parts.append(f"## {model} / {task} (n = {s['n']}; {MAIN_NAME[task]})\n\n{table(s)}\n")
        if task == 'mme':
            parts.append(mme_breakdown(s) + "\n")
    text = "\n".join(parts)
    with open(os.path.join(args.results, 'summary.md'), 'w') as f:
        f.write(text)
    print(text)
    plot(all_scores, os.path.join(args.results, 'figures'))


if __name__ == '__main__':
    main()
