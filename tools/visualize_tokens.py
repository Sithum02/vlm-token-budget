"""
Show which image patches each method keeps, and what the model answers with them.

  python tools/visualize_tokens.py --image photo.jpg --question "What does the sign say?" --budget 81
  python tools/visualize_tokens.py --pope_index 3 --budget 81          # use a POPE sample instead

Kept patches are shown at full brightness, dropped ones darkened. For 'pool' the coarse pooling grid is
drawn instead (every region is kept, but blurred); for 'visionzip' the extra merged context tokens are not
tied to one patch, so only its dominant tokens are shown.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenbudget.models import MODELS, VLM
from tokenbudget.reducers import METHODS, reduce_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=list(MODELS), default='llava-ov-0.5b')
    p.add_argument('--image', default=None)
    p.add_argument('--question', default=None)
    p.add_argument('--pope_index', type=int, default=None)
    p.add_argument('--budget', type=int, default=81)
    p.add_argument('--out', default='results/figures')
    args = p.parse_args()

    if args.pope_index is not None:
        from tokenbudget.data import pope
        s = list(pope(n=args.pope_index * 3 + 3, seed=0))[args.pope_index]
        image, question = s['image'], s['prompt']
    else:
        image, question = Image.open(args.image).convert('RGB'), args.question + "\nAnswer the question using a single word or phrase."

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    vlm = VLM(args.model)
    enc = vlm.encode_image(image, with_attention=True)
    n, g = enc['feats'].shape[0], enc['grid']
    ids_full = vlm.prompt_ids(question, n)
    text_score = vlm.text_scores(ids_full, enc['feats'])
    size = 384
    base = np.asarray(image.resize((size, size))).astype(float) / 255     # what the model sees (base view)
    cell = size / g

    fig, axes = plt.subplots(1, len(METHODS), figsize=(2.6 * len(METHODS), 3.2))
    for ax, m in zip(axes, METHODS):
        k = n if m == 'full' else args.budget
        feats, idx = reduce_tokens(m, enc['feats'], k, g, vis_score=enc['vis_score'], text_score=text_score)
        ans = vlm.answer(vlm.prompt_ids(question, feats.shape[0]), feats, max_new_tokens=8)
        shown = base.copy()
        if idx is not None:
            keep = np.zeros(n, dtype=bool)
            keep[idx.cpu().numpy()] = True
            mask = np.kron(keep.reshape(g, g), np.ones((int(np.ceil(cell)), int(np.ceil(cell)))))[:size, :size]
            shown = shown * (0.25 + 0.75 * mask[..., None])
        ax.imshow(shown)
        if m == 'pool':
            s = int(round(k ** 0.5))
            for t in np.linspace(0, size, s + 1):
                ax.axhline(t, color='yellow', lw=0.4)
                ax.axvline(t, color='yellow', lw=0.4)
        ax.set_title(f"{m} ({feats.shape[0]})\n\"{ans[:22]}\"", fontsize=8)
        ax.axis('off')
    fig.suptitle(question.split('\n')[0], fontsize=9)
    fig.tight_layout()
    os.makedirs(args.out, exist_ok=True)
    name = f"pope{args.pope_index}" if args.pope_index is not None else os.path.splitext(os.path.basename(args.image))[0]
    path = os.path.join(args.out, f"kept_tokens_{name}_{args.model}_{args.budget}.png")
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == '__main__':
    main()
