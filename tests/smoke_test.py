"""
End-to-end smoke test on CPU: 3 POPE questions, all 7 methods, one budget.
Downloads LLaVA-OneVision-0.5B (~1.8 GB) and the POPE parquet files on first use. Takes a few minutes on CPU.

  python -m tests.smoke_test
"""
import json
import os
import shutil
import tempfile

import run_eval


def main():
    out = tempfile.mkdtemp(prefix='tokenbudget_smoke_')
    try:
        summary = run_eval.main(['--model', 'llava-ov-0.5b', '--task', 'pope', '--n', '3', '--budgets', '81',
                                 '--out', out, '--device', 'cpu'])
        keys = set(summary['results'])
        assert keys == {'full@729', 'pool@81', 'random@81', 'vis_attn@81', 'visionzip@81', 'divprune@81',
                        'text_attn@81'}, keys
        rows = [json.loads(l) for l in open(os.path.join(out, 'llava-ov-0.5b', 'pope.jsonl'), encoding='utf-8')]
        assert len(rows) == 3 and all(len(r['preds']) == 7 for r in rows)
        # resuming must not repeat finished questions
        run_eval.main(['--model', 'llava-ov-0.5b', '--task', 'pope', '--n', '3', '--budgets', '81',
                       '--out', out, '--device', 'cpu'])
        assert len(open(os.path.join(out, 'llava-ov-0.5b', 'pope.jsonl'), encoding='utf-8').readlines()) == 3
        full, small = summary['results']['full@729'], summary['results']['pool@81']
        assert small['llm_prefill_tflops'] < full['llm_prefill_tflops']
        print("smoke test passed")
    finally:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == '__main__':
    main()
