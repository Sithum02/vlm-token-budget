"""Unit tests for the token-reduction methods (no model download). Run: python -m tests.test_reducers"""
import torch

from tokenbudget.reducers import METHODS, reduce_tokens


def main():
    torch.manual_seed(0)
    grid, d = 27, 64
    n = grid * grid
    feats = torch.randn(n, d)
    vis = torch.rand(n)
    txt = torch.rand(n)
    for k in [729, 324, 169, 81]:
        for m in METHODS:
            out, idx = reduce_tokens(m, feats, k, grid, vis_score=vis, text_score=txt, seed=0)
            expect = n if m == 'full' else k
            assert out.shape == (expect, d), (m, k, out.shape)
            if idx is not None and m != 'visionzip':
                assert len(idx) == expect and len(set(idx.tolist())) == expect, (m, k)   # no duplicates
                assert torch.all(idx[1:] > idx[:-1]), (m, k)                              # raster order kept
                assert torch.equal(out, feats[idx]), (m, k)                               # real tokens, unchanged
    # pool on a constant grid returns the constant; random is reproducible with a seed
    assert torch.allclose(reduce_tokens('pool', torch.ones(n, d), 81, grid)[0], torch.ones(81, d))
    a = reduce_tokens('random', feats, 81, grid, seed=1)[1]
    b = reduce_tokens('random', feats, 81, grid, seed=1)[1]
    assert torch.equal(a, b)
    # vis_attn keeps exactly the top-k scored tokens
    top = set(torch.topk(vis, 81).indices.tolist())
    assert set(reduce_tokens('vis_attn', feats, 81, grid, vis_score=vis)[1].tolist()) == top
    # divprune never picks an exact duplicate while distinct tokens remain
    dup = torch.cat([feats[:100], feats[:100]])
    _, idx = reduce_tokens('divprune', dup, 50, grid)
    assert len({i % 100 for i in idx.tolist()}) == 50
    print("all reducer tests passed")


if __name__ == '__main__':
    main()
