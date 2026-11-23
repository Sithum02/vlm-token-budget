"""
Scoring, following the official / lmms-eval definitions.

  POPE    accuracy, precision, recall, F1 for the answer 'yes', and the fraction of 'yes' answers
          (a model that hallucinates says 'yes' too often).
  TextVQA VQA accuracy: an answer counts as fully correct if at least 3 of the 10 humans gave it;
          averaged over the 10 leave-one-annotator-out subsets, after the standard answer normalisation.
  MME     per subtask: acc (per question) + acc+ (both questions of an image correct), each in %,
          summed -> max 200 per subtask; 'perception' = sum over the 10 perception subtasks.
"""
import re
from collections import defaultdict

# ----------------------------------------------------------------------------------------- yes / no

def yes_no(text):
    t = text.strip().lower()
    if t.startswith('yes'):
        return 'yes'
    if t.startswith('no'):
        return 'no'
    words = re.findall(r'[a-z]+', t)
    return 'yes' if 'yes' in words else 'no' if 'no' in words else 'other'


def score_pope(records):
    out = {}
    groups = defaultdict(list)
    for r in records:
        groups[r['category']].append(r)
        groups['all'].append(r)
    for name, rs in groups.items():
        tp = sum(yes_no(r['pred']) == 'yes' and r['answer'] == 'yes' for r in rs)
        fp = sum(yes_no(r['pred']) == 'yes' and r['answer'] == 'no' for r in rs)
        fn = sum(yes_no(r['pred']) != 'yes' and r['answer'] == 'yes' for r in rs)
        correct = sum(yes_no(r['pred']) == r['answer'] for r in rs)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[name] = dict(acc=100 * correct / len(rs), precision=100 * prec, recall=100 * rec,
                         f1=100 * (2 * prec * rec / (prec + rec) if prec + rec else 0.0),
                         yes_ratio=100 * sum(yes_no(r['pred']) == 'yes' for r in rs) / len(rs), n=len(rs))
    return {'main': out['all']['f1'], **out}

# ------------------------------------------------------------------------------------------ TextVQA
# Standard VQA answer normalisation (compact version of the official EvalAI answer processor).
_CONTRACTIONS = {"dont": "don't", "doesnt": "doesn't", "isnt": "isn't", "arent": "aren't", "cant": "can't",
                 "wont": "won't", "im": "i'm", "ive": "i've", "youre": "you're", "thats": "that's",
                 "whats": "what's", "wasnt": "wasn't", "werent": "weren't", "didnt": "didn't"}
_NUMBERS = {'none': '0', 'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
            'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10'}
_ARTICLES = {'a', 'an', 'the'}
_PUNCT = [';', '/', '[', ']', '"', '{', '}', '(', ')', '=', '+', '\\', '_', '-', '>', '<', '@', '`', ',',
          '?', '!']


def normalize_answer(ans):
    ans = ans.replace('\n', ' ').replace('\t', ' ').strip().lower()
    for p in _PUNCT:
        if (p + ' ' in ans or ' ' + p in ans) or re.search(r'(\d)(,)(\d)', ans) is not None:
            ans = ans.replace(p, '')
        else:
            ans = ans.replace(p, ' ')
    ans = re.sub(r'(?!<=\d)(\.)(?!\d)', '', ans)                  # drop periods not inside numbers
    words = []
    for w in ans.split():
        w = _NUMBERS.get(w, w)
        if w not in _ARTICLES:
            words.append(_CONTRACTIONS.get(w, w))
    return ' '.join(words)


def vqa_accuracy(pred, gts):
    pred = normalize_answer(pred)
    gts = [normalize_answer(g) for g in gts]
    accs = []
    for i in range(len(gts)):
        others = gts[:i] + gts[i + 1:]
        accs.append(min(1.0, sum(g == pred for g in others) / 3))
    return sum(accs) / len(accs)


def score_textvqa(records):
    acc = 100 * sum(vqa_accuracy(r['pred'], r['answer']) for r in records) / len(records)
    return {'main': acc, 'all': dict(acc=acc, n=len(records))}

# ---------------------------------------------------------------------------------------------- MME
MME_PERCEPTION = ['existence', 'count', 'position', 'color', 'posters', 'celebrity', 'scene', 'landmark',
                  'artwork', 'OCR']
MME_COGNITION = ['commonsense_reasoning', 'numerical_calculation', 'text_translation', 'code_reasoning']


def score_mme(records):
    by_cat = defaultdict(lambda: defaultdict(list))               # category -> image -> [correct, ...]
    for r in records:
        image = r['id'].split('#')[0]
        by_cat[r['category']][image].append(yes_no(r['pred']) == r['answer'].strip().lower())
    out = {}
    for cat, images in by_cat.items():
        answers = [c for v in images.values() for c in v]
        acc = 100 * sum(answers) / len(answers)
        acc_plus = 100 * sum(all(v) for v in images.values()) / len(images)
        out[cat] = dict(acc=acc, acc_plus=acc_plus, score=acc + acc_plus, n=len(answers))
    perception = sum(out[c]['score'] for c in MME_PERCEPTION if c in out)
    cognition = sum(out[c]['score'] for c in MME_COGNITION if c in out)
    return {'main': perception, 'perception': perception, 'cognition': cognition, **out}


SCORERS = {'pope': score_pope, 'textvqa': score_textvqa, 'mme': score_mme}
