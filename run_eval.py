"""
Main experiment: answer every benchmark question under every (method, budget) and score the results.

Each image is encoded ONCE; the reduced token sets are then fed to the language model one after another,
so all methods see exactly the same image features. Predictions are appended to a JSONL file after every
question, so an interrupted run resumes where it left off.

  python run_eval.py --model llava-ov-0.5b --task pope --n 900
  python run_eval.py --model llava-1.5-7b  --task textvqa --n 500 --budgets 256 144 64

Outputs: results/<model>/<task>.jsonl (per question) and results/<model>/<task>_scores.json (summary).
"""
import argparse
import json
import os
import time

import torch
from tqdm import tqdm

from tokenbudget.data import LOADERS, TASKS
from tokenbudget.flops import kv_cache_bytes, llm_prefill_flops
from tokenbudget.metrics import SCORERS
from tokenbudget.models import MODELS, VLM
from tokenbudget.reducers import METHODS, NEEDS_TEXT_SCORE, NEEDS_VIS_SCORE, reduce_tokens

DEFAULT_BUDGETS = {'llava-ov-0.5b': [324, 169, 81], 'llava-1.5-7b': [256, 144, 64]}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=list(MODELS), default='llava-ov-0.5b')
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--n', type=int, default=None, help='number of questions (default: whole benchmark)')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    p.add_argument('--budgets', nargs='+', type=int, default=None, help='visual-token budgets (square numbers)')
    p.add_argument('--text_layer', type=int, default=2, help='LLM layer used by text_attn (FastV uses 2)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='results')
    p.add_argument('--vision_fp32', action='store_true', help='run the vision encoder in fp32 (fixes fp16 NaNs)')
    p.add_argument('--device', default=None)
    return p.parse_args(argv)


def configs(methods, budgets, n_full):
    """List of (method, budget) pairs; 'full' is run once with every token."""
    out = []
    for m in methods:
        out += [(m, n_full)] if m == 'full' else [(m, k) for k in budgets]
    return out


def score_file(path, task, model_name):
    rows = [json.loads(line) for line in open(path, encoding='utf-8')]
    keys = list(rows[0]['preds'])
    cfg = VLM_CONFIGS.get(model_name)
    summary = {}
    for key in keys:
        recs = [dict(id=r['id'], category=r['category'], answer=r['answer'], pred=r['preds'][key]) for r in rows]
        method, k = key.split('@')
        k = int(k)
        s = SCORERS[task](recs)
        if cfg is not None:
            n_text = sum(r['n_text_tokens'] for r in rows) / len(rows)
            s['llm_prefill_tflops'] = llm_prefill_flops(cfg, n_text + k) / 1e12
            s['kv_cache_mb'] = kv_cache_bytes(cfg, n_text + k) / 2 ** 20
        summary[key] = dict(method=method, tokens=k, **s)
    return dict(task=task, model=model_name, n=len(rows), results=summary)


VLM_CONFIGS = {}   # filled when a model is loaded, so scoring can compute FLOPs


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    budgets = args.budgets or DEFAULT_BUDGETS[args.model]
    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)
    pred_path = os.path.join(out_dir, f'{args.task}.jsonl')
    done = set()
    if os.path.exists(pred_path):
        done = {json.loads(line)['id'] for line in open(pred_path, encoding='utf-8')}
        print(f"resuming: {len(done)} questions already answered")

    vlm = VLM(args.model, device=args.device, vision_fp32=args.vision_fp32)
    VLM_CONFIGS[args.model] = vlm.llm_config
    need_vis = any(m in NEEDS_VIS_SCORE for m in args.methods)
    need_text = any(m in NEEDS_TEXT_SCORE for m in args.methods)

    start = time.time()
    with open(pred_path, 'a', encoding='utf-8') as fout:
        for s in tqdm(LOADERS[args.task](n=args.n, seed=args.seed), total=args.n, desc=args.task):
            if s['id'] in done:
                continue
            enc = vlm.encode_image(s['image'], with_attention=need_vis)
            n_full = enc['feats'].shape[0]
            ids_full = vlm.prompt_ids(s['prompt'], n_full)
            text_score = vlm.text_scores(ids_full, enc['feats'], layer=args.text_layer) if need_text else None
            preds = {}
            for method, k in configs(args.methods, budgets, n_full):
                feats, _ = reduce_tokens(method, enc['feats'], k, enc['grid'], vis_score=enc['vis_score'],
                                         text_score=text_score, seed=args.seed)
                ids = ids_full if feats.shape[0] == n_full else vlm.prompt_ids(s['prompt'], feats.shape[0])
                preds[f'{method}@{k}'] = vlm.answer(ids, feats, max_new_tokens=s['max_new_tokens'])
            fout.write(json.dumps(dict(id=s['id'], category=s['category'], answer=s['answer'],
                                       n_text_tokens=int(ids_full.shape[1]) - n_full, preds=preds)) + '\n')
            fout.flush()
    print(f"inference time this session: {(time.time() - start) / 60:.1f} min")

    summary = score_file(pred_path, args.task, args.model)
    summary.update(methods=args.methods, budgets=budgets, seed=args.seed)
    score_path = os.path.join(out_dir, f'{args.task}_scores.json')
    with open(score_path, 'w') as f:
        json.dump(summary, f, indent=1)
    print(f"\n{args.model} / {args.task} (n={summary['n']}):  main metric per method@tokens")
    for key, r in summary['results'].items():
        print(f"  {key:<16} {r['main']:8.2f}   LLM prefill {r.get('llm_prefill_tflops', 0):.3f} TFLOPs")
    print(f"saved {score_path}")
    return summary


if __name__ == '__main__':
    main()
