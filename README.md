# How Many Visual Tokens Does a Small VLM Need?

**A controlled, training-free study of visual-token reduction in a 0.5B vision-language model, with paired-bootstrap significance tests and real-hardware timing.**

A vision-language model (VLM) turns every image into hundreds of "visual tokens" before its language model reads them, and those tokens dominate the cost of the prompt. Many recent papers prune them. Most test on 7B+ models, and recent work warns that simple baselines are under-reported (Wen et al., 2025). This project compares **seven strategies at exactly matched token budgets** in **LLaVA-OneVision-0.5B** (SigLIP encoder, 729 tokens per image). It splits the results by ability (reading text, avoiding object hallucination, coarse perception), checks which differences are statistically real, and measures what is actually saved on a 4 GB laptop GPU.

Everything ran locally on an RTX 2050 (4 GB): 2,400 benchmark questions × 19 method/budget settings, about 75 minutes in total.

## Results at a glance

Main metric at each token budget, with the share of the all-token score kept in brackets:

| Method | POPE F1 (n = 900) | | | TextVQA acc. (n = 500) | | | MME perception (n = 1,000) | | |
|---|---|---|---|---|---|---|---|---|---|
| **visual tokens kept** | **324** | **169** | **81** | **324** | **169** | **81** | **324** | **169** | **81** |
| *all 729 tokens* | *85.7* | | | *56.8* | | | *1216* | | |
| `pool` (3×3 average, i.e. lower resolution) | 82.8 | 79.9 | 76.7 (90%) | 46.7 | 36.5 | 32.0 (56%) | 1177 | 1166 | 1071 (88%) |
| `random` | 83.7 | 80.1 | 73.0 (85%) | 44.7 | 37.6 | 28.9 (51%) | 1246 | 1155 | 1179 (97%) |
| `vis_attn` (vision-encoder attention) | **85.5** | **83.9** | 77.9 (91%) | **51.1** | 44.1 | **34.0 (60%)** | 1186 | 1117 | 1076 (88%) |
| `visionzip` (dominant + merged context) | 84.7 | 83.5 | 78.0 (91%) | 50.5 | **44.1** | 33.4 (59%) | 1180 | 1160 | 1035 (85%) |
| `divprune` (max-min diversity) | 84.6 | 82.1 | **79.3 (92%)** | 46.4 | 39.3 | 31.1 (55%) | 1178 | 1107 | 1106 (91%) |
| `text_attn` (question-guided, FastV signal) | 77.9 | 70.8 | 57.0 (66%) | 49.3 | 37.8 | 24.9 (44%) | 1151 | 1074 | 952 (78%) |
| *LLM prefill TFLOPs (all 729: 0.590)* | *0.261* | *0.143* | *0.078* | | | | | | |

Full tables: [results/summary.md](results/summary.md). Significance tests: [results/significance.md](results/significance.md). Timing: [results/benchmark/](results/benchmark/).

![Accuracy vs visual tokens](results/figures/accuracy_vs_tokens_llava-ov-0.5b.png)

![Which tokens each method keeps](results/figures/kept_tokens_pope4_llava-ov-0.5b_81.png)

*81 of 729 tokens kept (bright squares). Vision-attention methods spend part of the budget on blank background squares (bottom left). This matches the known high-norm "attention sink" tokens in ViTs (Darcet et al., 2024).*

## What I found

### RQ1. Does clever selection beat plain pooling? Only at moderate budgets.
Every method answers the same questions, so I used a **paired bootstrap** (2,000 resamples of questions; [tools/significance.py](tools/significance.py)) to test each method against `pool` at the same budget:
- At **324 and 169 tokens** (2.2× and 4.3× fewer), selecting by the vision encoder's own attention is significantly better than pooling: `vis_attn` +2.7 and +4.0 POPE F1, and +4.4 and +7.6 TextVQA points (95% intervals exclude 0). `visionzip` is close behind.
- At **81 tokens** (9× fewer), **no method is significantly better than pooling** on any benchmark. Every method has lost too much. `random` is significantly *worse* than pooling on POPE.
- **Diversity (`divprune`) is never significantly different from pooling.**

### RQ2. Which abilities break first? Reading text, by far.
At 81 tokens, the best method keeps **92% of POPE F1** and 85 to 97% of MME perception (depending on the method), but only **60% of TextVQA accuracy**. Even at 324 tokens TextVQA loses 10 to 21%. Small text needs its exact pixels; "is there a dog?" does not.

POPE also shows *how* the answers fail. Token reduction does **not** make the model invent objects: precision stays at 92 to 99%. It makes the model **miss** objects that are present. Recall falls from 77.9% (all tokens) to 64.8% (`vis_attn`, 81), and the model's answers shift towards "no".

### Question-guided selection (the FastV signal) is the worst method in this small model
Choosing tokens by how much the question attends to them in LLM layer 2 (the FastV criterion) is significantly worse than pooling on POPE at **every** budget: −4.9, −9.1 and −19.8 F1. At 81 tokens its POPE recall is 40% and it answers "yes" only 19.6% of the time, when half the true answers are yes. A plausible reason is that layer-2 attention in a 0.5B LLM concentrates on a few positional or "sink" tokens rather than on the queried object. Its one relative strength is TextVQA at 324 tokens (49.3, third best and ahead of pooling), where the question names what to read.

### MME is too noisy for fine rankings
With 1,000 questions over 14 subtasks, the 95% intervals for MME differences are about ±90 points, so most MME differences are not significant. The anomalies are informative but small-sample. Random beats every method at 81 tokens, and pooling loses 45% of the *colour* subtask score at 81 tokens while random loses nothing. Averaging 3×3 neighbourhoods blends neighbouring colours, which may explain it, but that subtask has only 26 questions here.

### RQ4. What is actually saved on real hardware? Much less than the FLOPs suggest.
RTX 2050, batch size 1, median over 8 POPE images ([results/benchmark/](results/benchmark/)):

| | all 729 tokens | `pool` 324 | `pool` 169 | `pool` 81 |
|---|---|---|---|---|
| LLM prefill FLOPs | 589 G | 261 G | 143 G | 78 G (−87%) |
| vision encoder (unchanged) | 98 ms | 98 ms | 98 ms | 98 ms |
| LLM prefill | 101 ms | 52 ms | 33 ms | 29 ms (3.5× faster) |
| **time to first token** | **199 ms** | 150 ms | 132 ms | **127 ms (1.57× faster)** |
| answer with 16 new tokens | 584 ms | 544 ms | 534 ms | 527 ms (−10%) |
| peak GPU memory | 1,773 MB | 1,753 MB | 1,744 MB | 1,742 MB (−2%) |

- **The vision encoder costs as much as the whole LLM prefill** (642 vs 589 GFLOPs at full tokens). Pruning *after* the encoder cannot touch it, so an 87% cut in prefill FLOPs gives only a 36% cut in time to first token.
- **Decoding barely speeds up.** Each new token is limited by reading the 0.5B weights from memory, and the KV cache is small (8.9 MB at 729 tokens, 1.3 MB at 81).
- **Selection has its own cost.** The question-guided pass adds 16 ms. DivPrune's greedy max-min selection adds about 60 ms at 324 tokens, which wipes out its prefill saving.

For a small VLM on a small GPU, the real bottleneck is the vision encoder. Cutting tokens *inside* or *before* the encoder (lower input resolution, early token merging) would save more than pruning the LLM's input.

### RQ3. Does this hold at 7B? Not run yet.
LLaVA-1.5-7B does not fit in 4 GB, even in 4-bit. A script for a 16 GB GPU such as a T4 is included ([scripts/run_llava15.sh](scripts/run_llava15.sh)). Published 7B results (VisionZip, FastV) report much smaller losses at similar budgets, so the expected answer is that a small LLM is *less* robust to token reduction, but that is untested here.

## Methods (all training-free, all applied before the LLM; [tokenbudget/reducers.py](tokenbudget/reducers.py))

| method | keeps | idea |
|---|---|---|
| `pool` | an s×s average-pooled grid | a lower-resolution view; what LLaVA-OneVision itself does for video frames |
| `random` | k random tokens | the sanity baseline |
| `vis_attn` | the k tokens receiving the most attention in the vision encoder's feature layer | FasterVLM / VisionZip's "dominant" tokens |
| `visionzip` | dominant tokens + a few merged "contextual" tokens | VisionZip (CVPR 2025) |
| `divprune` | a maximally diverse subset (greedy max-min distance) | DivPrune (CVPR 2025) |
| `text_attn` | the tokens the question attends to most in LLM layer 2 | the FastV criterion (ECCV 2024), applied before the LLM |

Budgets are square numbers (729 = 27² → 324 = 18², 169 = 13², 81 = 9²), so pooling can be compared at exactly the same count. Kept tokens stay in their original order.

## How to run

```bash
pip install -r requirements.txt
python -m tests.test_reducers                 # unit tests, no download
python -m tests.smoke_test                    # tiny end-to-end run (downloads the 0.5B model, ~1.8 GB)

# the study (each call encodes every image once and answers under all 19 method x budget settings)
python run_eval.py --model llava-ov-0.5b --task pope    --n 900    # ~25 min on an RTX 2050
python run_eval.py --model llava-ov-0.5b --task textvqa --n 500    # ~20 min
python run_eval.py --model llava-ov-0.5b --task mme     --n 1000   # ~30 min

python tools/summarize.py                     # tables + accuracy-vs-tokens figure
python tools/significance.py                  # paired bootstrap vs pool
python tools/benchmark.py --images 8          # timing, memory and FLOPs on the local GPU
python tools/visualize_tokens.py --pope_index 4 --budget 81    # which tokens each method keeps
```

Per-question predictions are saved (`results/<model>/<task>.jsonl`), so every number can be re-scored without the GPU, and interrupted runs resume. Benchmarks are the lmms-lab copies used by lmms-eval: POPE (300 questions from each of the random, popular and adversarial splits), TextVQA validation, and MME. Subsets are drawn with seed 0, and MME keeps both questions of every sampled image.

## Repository layout

```
tokenbudget/models.py     load the VLM; encode images (+ vision attention); answer from a reduced token set
tokenbudget/reducers.py   the 7 token-reduction methods
tokenbudget/data.py       POPE, TextVQA, MME loaders (lmms-eval prompts; works offline once cached)
tokenbudget/metrics.py    official-style scoring
tokenbudget/flops.py      analytic prefill FLOPs and KV-cache size
run_eval.py               main experiment script
tools/                    summarize, significance, benchmark, visualize_tokens
tests/                    unit tests and a CPU smoke test
scripts/                  the full 0.5B grid and the 7B run
```

## Limitations

- **One small model.** LLaVA-OneVision-0.5B only; the 7B check (RQ3) is still to do.
- **Single base view.** Only the base 384×384 view of each image is used, without AnyRes tiles, so absolute scores sit below the official ones. All methods share this setting.
- **Subsets, not full benchmarks.** 900 POPE, 500 TextVQA and 1,000 MME questions, with greedy decoding. The bootstrap intervals show how much that matters.
- **Applied before the LLM.** `text_attn` uses the FastV *signal* but removes tokens before the LLM, unlike FastV, which drops them inside the LLM after layer 2.
- **Timing setup.** Timing is on one laptop GPU at batch size 1; a server GPU with batching would shift the balance between encoder and LLM.

## Future work

- **Reduce tokens inside the vision encoder.** The encoder costs as much as the whole LLM prefill (642 vs 589 GFLOPs), so pruning after it cannot give more than about a 1.6× speed-up in time to first token. Merging tokens in the middle of the encoder would also cut its cost.
- **Text-aware budgets.** TextVQA collapses at small budgets while POPE and MME hold up, so a cheap "does this image contain text?" check could set the number of tokens per image.
- **Why the FastV signal fails at 0.5B.** Plot the layer-2 attention maps and check whether they concentrate on a few sink tokens.
- **Wider evaluation.** LLaVA-1.5-7B (RQ3), the full MME benchmark, and three seeds for `random`.

## References

1. B. Li et al. *LLaVA-OneVision: Easy Visual Task Transfer.* 2024.
2. L. Chen et al. *An Image is Worth 1/2 Tokens After Layer 2* (FastV). ECCV 2024.
3. S. Yang et al. *VisionZip: Longer is Better but Not Necessary in Vision Language Models.* CVPR 2025.
4. S. R. Alvar et al. *DivPrune: Diversity-based Visual Token Pruning for Large Multimodal Models.* CVPR 2025.
5. Z. Wen et al. *Token Pruning in Multimodal Large Language Models: Are We Solving the Right Problem?* Findings of ACL 2025.
6. T. Darcet et al. *Vision Transformers Need Registers.* ICLR 2024.
7. Y. Li et al. *Evaluating Object Hallucination in Large Vision-Language Models* (POPE). EMNLP 2023.
