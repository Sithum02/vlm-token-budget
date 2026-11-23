"""
Real-hardware cost of every method x budget (RQ4).

For a few POPE images, measures (batch size 1, median over images):
  vision      vision encoder + projector (the same for every method: pre-LLM reduction does not shrink it)
  scoring     extra work to decide which tokens to keep (vision-attention recompute, or the shallow LLM pass)
  prefill     LLM forward over the prompt (this is what token reduction shrinks)
  ttft        time to first token = vision + scoring + reduction + prefill
  generate    end-to-end answer time with exactly 16 new tokens
  peak_mem    peak GPU memory during generation
plus analytic LLM prefill FLOPs and the vision encoder's FLOPs.

  python tools/benchmark.py --model llava-ov-0.5b           # fits on a 4 GB GPU
  python tools/benchmark.py --model llava-1.5-7b --images 5
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_eval import DEFAULT_BUDGETS, configs
from tokenbudget.data import pope
from tokenbudget.flops import llm_prefill_flops
from tokenbudget.models import MODELS, VLM, _sync
from tokenbudget.reducers import METHODS, NEEDS_TEXT_SCORE, NEEDS_VIS_SCORE, reduce_tokens


def timed(fn, device):
    _sync(device)
    t = time.perf_counter()
    out = fn()
    _sync(device)
    return out, time.perf_counter() - t


def vision_flops(vlm, image):
    from torch.utils.flop_counter import FlopCounterMode
    pv = vlm.pixel_values(image)
    with FlopCounterMode(display=False) as c, torch.no_grad():
        vlm.vision(pv, output_hidden_states=True)
    return c.get_total_flops()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=list(MODELS), default='llava-ov-0.5b')
    p.add_argument('--images', type=int, default=8)
    p.add_argument('--new_tokens', type=int, default=16)
    p.add_argument('--out', default='results/benchmark')
    p.add_argument('--device', default=None)
    args = p.parse_args()

    vlm = VLM(args.model, device=args.device)
    dev = vlm.device
    gpu = torch.cuda.get_device_name(0) if dev.startswith('cuda') else 'cpu'
    samples = list(pope(n=args.images * 3, seed=0))[:args.images]
    rows = {}
    for i, s in enumerate(samples):
        enc, t_vis = timed(lambda: vlm.encode_image(s['image']), dev)
        n_full = enc['feats'].shape[0]
        ids_full = vlm.prompt_ids(s['prompt'], n_full)
        for method, k in configs(METHODS, DEFAULT_BUDGETS[args.model], n_full):
            t_score = 0.0
            vis_score = text_score = None
            if method in NEEDS_VIS_SCORE:   # cost of recomputing one ViT layer's attention map
                e2 = vlm.encode_image(s['image'], with_attention=True)
                vis_score, t_score = e2['vis_score'], e2['t_score']
            if method in NEEDS_TEXT_SCORE:
                text_score, t_score = timed(lambda: vlm.text_scores(ids_full, enc['feats']), dev)
            (feats, _), t_red = timed(lambda: reduce_tokens(method, enc['feats'], k, enc['grid'],
                                                            vis_score=vis_score, text_score=text_score), dev)
            ids = vlm.prompt_ids(s['prompt'], feats.shape[0])
            t_pre = vlm.time_prefill(ids, feats, repeats=3)
            if dev.startswith('cuda'):
                torch.cuda.reset_peak_memory_stats()
            emb = vlm.embed(ids, feats)
            _, t_gen = timed(lambda: vlm.model.generate(
                inputs_embeds=emb, attention_mask=torch.ones_like(ids), do_sample=False,
                max_new_tokens=args.new_tokens, min_new_tokens=args.new_tokens,
                pad_token_id=vlm.tok.pad_token_id or vlm.tok.eos_token_id), dev)
            mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.startswith('cuda') else float('nan')
            r = rows.setdefault(f'{method}@{k}', dict(method=method, tokens=k, n_text=int(ids.shape[1]) - k,
                                                      vision=[], scoring=[], reduce=[], prefill=[], generate=[],
                                                      peak_mem_mb=[]))
            for key, v in [('vision', t_vis), ('scoring', t_score), ('reduce', t_red), ('prefill', t_pre),
                           ('generate', t_vis + t_score + t_red + t_gen), ('peak_mem_mb', mem)]:
                r[key].append(v)
        print(f"image {i + 1}/{len(samples)} done")

    vflops = vision_flops(vlm, samples[0]['image'])
    summary = dict(model=args.model, device=gpu, new_tokens=args.new_tokens, images=len(samples),
                   vision_gflops=vflops / 1e9, results={})
    lines = [f"Device: {gpu}; {len(samples)} images; median times in ms; vision encoder {vflops / 1e9:.0f} GFLOPs",
             "", "| method@tokens | LLM prefill GFLOPs | vision | scoring | prefill | TTFT | generate 16 tok | peak MB |",
             "|---|---|---|---|---|---|---|---|"]
    for key, r in rows.items():
        med = {k: statistics.median(v) for k, v in r.items() if isinstance(v, list)}
        ttft = med['vision'] + med['scoring'] + med['reduce'] + med['prefill']
        gfl = llm_prefill_flops(vlm.llm_config, r['n_text'] + r['tokens']) / 1e9
        summary['results'][key] = dict(method=r['method'], tokens=r['tokens'], llm_prefill_gflops=gfl, ttft_ms=1e3 * ttft,
                                       **{f'{k}_ms' if k != 'peak_mem_mb' else k: (1e3 * v if k != 'peak_mem_mb' else v)
                                          for k, v in med.items()})
        lines.append(f"| {key} | {gfl:.0f} | {1e3 * med['vision']:.1f} | {1e3 * med['scoring']:.1f} | "
                     f"{1e3 * med['prefill']:.1f} | {1e3 * ttft:.1f} | {1e3 * med['generate']:.0f} | "
                     f"{med['peak_mem_mb']:.0f} |")
    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.model}_{gpu.replace(' ', '_')}"
    json.dump(summary, open(os.path.join(args.out, f'{tag}.json'), 'w'), indent=1)
    open(os.path.join(args.out, f'{tag}.md'), 'w').write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == '__main__':
    main()
