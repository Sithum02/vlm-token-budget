"""
Visual-token reduction methods. All are training-free and run *before* the language model:
they take the N projected visual tokens of one image and return K of them (K <= N).

Every method receives the same inputs, so they can be compared at exactly the same token budget K:
    feats      (N, D)  visual tokens after the vision encoder + projector (what the LLM would see)
    grid       int     the tokens form a grid x grid square in raster order (N == grid * grid)
    k          int     token budget
    vis_score  (N,)    importance from the vision encoder's own attention   (needed by vis_attn, visionzip)
    text_score (N,)    importance from the LLM's attention to the question   (needed by text_attn)

Each function returns (kept_feats (K, D), kept_index (K,) or None). Kept tokens stay in their original
raster order, so the LLM still sees them top-left to bottom-right. kept_index is None when the output
tokens are new, merged tokens (pool), and is used only for visualisation.
"""
import torch
import torch.nn.functional as F

METHODS = ['full', 'pool', 'random', 'vis_attn', 'visionzip', 'divprune', 'text_attn']
NEEDS_VIS_SCORE = {'vis_attn', 'visionzip'}
NEEDS_TEXT_SCORE = {'text_attn'}


def _keep(feats, idx):
    idx = torch.sort(idx).values
    return feats[idx], idx


def full(feats, k, **_):
    return feats, torch.arange(feats.shape[0], device=feats.device)


def pool(feats, k, grid, **_):
    """Average-pool the token grid down to s x s (s = sqrt(k)). Equivalent to looking at a lower-resolution
    image, and the same operation LLaVA-OneVision itself applies to video frames. Needs k = s * s."""
    s = int(round(k ** 0.5))
    assert s * s == k, f"pool needs a square budget, got {k}"
    x = feats.T.reshape(1, -1, grid, grid)                      # (1, D, grid, grid)
    x = F.adaptive_avg_pool2d(x.float(), s).to(feats.dtype)      # (1, D, s, s)
    return x.reshape(feats.shape[1], -1).T, None                 # (s*s, D), raster order


def random(feats, k, seed=0, **_):
    """Keep k tokens chosen uniformly at random (a baseline that recent papers find surprisingly strong)."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(feats.shape[0], generator=g)[:k].to(feats.device)
    return _keep(feats, idx)


def vis_attn(feats, k, vis_score, **_):
    """Keep the k tokens the vision encoder attends to most (FasterVLM / VisionZip 'dominant' tokens).
    With a [CLS] token (CLIP) the score is the CLS->patch attention; without one (SigLIP) it is the
    average attention each patch receives from all patches."""
    return _keep(feats, torch.topk(vis_score, k).indices)


def visionzip(feats, k, vis_score, ctx_frac=0.15, **_):
    """VisionZip-style: keep (1 - ctx_frac) * k dominant tokens by vision attention, then merge all the
    remaining tokens into ctx_frac * k 'contextual' tokens so their information is not simply thrown away.
    Contextual tokens: evenly spaced anchors among the leftovers; every leftover token joins its most
    similar anchor (cosine similarity) and each group is averaged. (VisionZip uses the encoder's attention
    keys for similarity; here the projected features are used.)"""
    n = feats.shape[0]
    k_ctx = max(1, int(round(ctx_frac * k)))
    k_dom = k - k_ctx
    dom = torch.topk(vis_score, k_dom).indices
    rest_mask = torch.ones(n, dtype=torch.bool, device=feats.device)
    rest_mask[dom] = False
    rest = torch.nonzero(rest_mask).squeeze(1)
    anchors = rest[torch.linspace(0, len(rest) - 1, k_ctx, device=feats.device).long()]
    x_rest = F.normalize(feats[rest].float(), dim=-1)
    x_anc = F.normalize(feats[anchors].float(), dim=-1)
    assign = (x_rest @ x_anc.T).argmax(dim=1)                    # which anchor each leftover token joins
    ctx = torch.zeros(k_ctx, feats.shape[1], device=feats.device)
    ctx.index_add_(0, assign, feats[rest].float())
    counts = torch.bincount(assign, minlength=k_ctx).clamp(min=1).unsqueeze(1)
    kept, idx = _keep(feats, dom)
    return torch.cat([kept, (ctx / counts).to(feats.dtype)]), idx


def divprune(feats, k, **_):
    """Diversity-based (DivPrune / DART idea): greedily pick the token that is least similar to everything
    already picked (max-min cosine distance), so the kept set covers the image without duplicates."""
    x = F.normalize(feats.float(), dim=-1)
    dist = 1 - x @ x.T                                           # (N, N) cosine distance
    first = dist.mean(dim=1).argmax()                            # start from the most "unusual" token
    chosen = [first]
    min_dist = dist[first].clone()
    min_dist[first] = -1
    for _ in range(k - 1):
        j = min_dist.argmax()
        chosen.append(j)
        min_dist = torch.minimum(min_dist, dist[j])
        min_dist[torch.stack(chosen)] = -1
    return _keep(feats, torch.stack(chosen))


def text_attn(feats, k, text_score, **_):
    """Question-guided (FastV signal, applied at the input): keep the k image tokens that the last prompt
    token attends to most in a shallow LLM layer. Costs one extra pass through the first few LLM layers."""
    return _keep(feats, torch.topk(text_score, k).indices)


REGISTRY = {name: globals()[name] for name in METHODS}


def reduce_tokens(method, feats, k, grid, vis_score=None, text_score=None, seed=0):
    if method != 'full' and k >= feats.shape[0]:
        return full(feats, k)
    return REGISTRY[method](feats=feats, k=k, grid=grid, vis_score=vis_score, text_score=text_score, seed=seed)
