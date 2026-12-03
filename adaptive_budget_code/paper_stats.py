"""Statistics reported in the paper, computed from archived results.

1. Paired tests (t-test, exact Wilcoxon, sign count) for the allocation ablation.
2. Mean validation accuracy over the last 3 rounds for the main experiments.
Note: with n=5 seeds the smallest attainable two-sided Wilcoxon p is 0.0625.
Each output folder may hold one summary.csv or per-seed subfolders (the Colab runs); all are merged.
"""
import csv
import json
import statistics as st
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / 'parallel_5seeds_r10' / 'all_results.json'
PAIRS = {
    'noniid_cpu': [('rank_reverse', 'uniform_matched'), ('rank_reverse', 'replay_adaptive'),
                   ('rank_reverse', 'rank_adaptive'), ('reverse_matched', 'replay_adaptive'),
                   ('rank_adaptive', 'uniform_matched')],
    'noniid_fixed30_cpu': [('rank_reverse', 'uniform_matched'), ('rank_reverse', 'rank_adaptive'),
                           ('rank_adaptive', 'uniform_matched')],
    'iid_rank_cpu': [('rank_reverse', 'uniform_matched'), ('rank_adaptive', 'uniform_matched'),
                     ('rank_reverse', 'rank_adaptive')],
    'noniid_fixed30_colab': [('rank_reverse', 'uniform_matched'), ('rank_reverse', 'rank_adaptive'),
                             ('reweight_high', 'uniform_matched'), ('rank_reverse', 'reweight_high'),
                             ('rank_adaptive', 'uniform_matched')],
}


def paired():
    for folder, pairs in PAIRS.items():
        files = sorted((HERE / 'output' / folder).rglob('summary.csv'))
        if not files:
            continue
        rows = [r for f in files for r in csv.DictReader(f.open(newline=''))]
        acc = {}
        for r in rows:
            acc.setdefault(r['method'], {})[r['seed']] = 100 * float(r['test_accuracy'])
        for a, b in pairs:
            seeds = sorted(acc.get(a, {}).keys() & acc.get(b, {}).keys(), key=int)  # finished seeds only
            if len(seeds) < 2:
                continue
            diff = [acc[a][s] - acc[b][s] for s in seeds]
            n = len(diff)
            t = stats.ttest_rel([acc[a][s] for s in seeds], [acc[b][s] for s in seeds]).pvalue
            w = stats.wilcoxon(diff).pvalue
            wins = sum(d > 0 for d in diff)
            print(f'{folder:20s} {a:16s} - {b:16s} mean {st.mean(diff):+.3f} pp  '
                  f'wins {wins}/{n}  t p={t:.3f}  wilcoxon p={w:.4f}  per-seed '
                  + ' '.join(f'{s}:{d:+.2f}' for s, d in zip(seeds, diff)))


def last3():
    by = {}
    for r in json.loads(MAIN.read_text()):
        h = r['history']
        assert len(h) == 10
        by.setdefault((r['spec']['setting'], r['spec']['method']), []).append(
            100 * st.mean(x['val_accuracy'] for x in h[-3:]))
    for (setting, method), v in sorted(by.items()):
        assert len(v) == 5
        print(f'{setting:7s} {method:9s} last-3 val {st.mean(v):.3f} +- {st.stdev(v):.3f}')


if __name__ == '__main__':
    paired()
    last3()
