"""
Benchmarks, loaded from the Hugging Face Hub (the lmms-lab copies used by lmms-eval).

Each loader yields dicts: {'id', 'image' (PIL), 'prompt', 'answer', 'category', 'max_new_tokens'}.
Prompts follow lmms-eval's wording so numbers are comparable with published results.

  pope     object hallucination, yes/no questions about COCO images (3 splits: random, popular, adversarial)
  textvqa  reading text in natural images (OCR-heavy), open-ended short answers, 10 human answers each
  mme      14 perception/cognition subtasks, two yes/no questions per image
"""
import glob
import os
import random

from datasets import load_dataset
from huggingface_hub import snapshot_download

SHORT = "\nAnswer the question using a single word or phrase."
TASKS = ['pope', 'textvqa', 'mme']


def _hub_parquet(repo, pattern):
    """Download (or reuse from the local Hugging Face cache) only the parquet files matching `pattern`, then
    read them as local files. Works offline once the files are cached (set HF_HUB_OFFLINE=1)."""
    local = snapshot_download(repo, repo_type='dataset', allow_patterns=[pattern])
    files = sorted(glob.glob(os.path.join(local, pattern)))
    assert files, f"no files matching {pattern} in {repo}"
    return load_dataset('parquet', data_files={'data': files}, split='data')


def _rgb(img):
    return img.convert('RGB') if img.mode != 'RGB' else img


def pope(n=None, seed=0):
    """n questions split equally over the random / popular / adversarial subsets."""
    per_split = None if n is None else n // 3
    for split in ['random', 'popular', 'adversarial']:
        ds = _hub_parquet('lmms-lab-encoder/POPE', f'Full/{split}-*.parquet')
        if per_split is not None:
            ds = ds.shuffle(seed=seed).select(range(min(per_split, len(ds))))
        for r in ds:
            yield dict(id=f"{split}-{r['question_id']}", image=_rgb(r['image']), prompt=r['question'] + SHORT,
                       answer=r['answer'], category=split, max_new_tokens=4)


def textvqa(n=None, seed=0):
    # only the validation parquet files (~0.9 GB); the train split alone is ~6 GB
    ds = _hub_parquet('lmms-lab-encoder/textvqa', 'data/validation-*.parquet')
    if n is not None:
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    for r in ds:
        yield dict(id=str(r['question_id']), image=_rgb(r['image']), prompt=r['question'] + SHORT,
                   answer=r['answers'], category='textvqa', max_new_tokens=16)


def mme(n=None, seed=0):
    """MME has two questions per image (one 'Yes', one 'No'); both are kept together so the paired
    accuracy (acc+) can be computed. n counts questions."""
    ds = _hub_parquet('lmms-lab-encoder/MME', 'data/test-*.parquet')
    if n is not None:
        # sample whole images (each image id has two questions) so acc+ stays well defined
        images = sorted(set(ds['question_id']))
        random.Random(seed).shuffle(images)
        keep = set(images[:max(1, n // 2)])
        ds = ds.filter(lambda q: q in keep, input_columns='question_id')
    for i, r in enumerate(ds):
        yield dict(id=f"{r['question_id']}#{i}", image=_rgb(r['image']), prompt=r['question'],
                   answer=r['answer'], category=r['category'], max_new_tokens=4)


LOADERS = {'pope': pope, 'textvqa': textvqa, 'mme': mme}
