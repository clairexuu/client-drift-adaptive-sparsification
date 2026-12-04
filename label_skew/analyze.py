"""Summarise the label-skew sweep. Works on partial results.

Reads label_skew/output/**/result.json plus, read-only, the main experiment's IID and
2-shard non-IID runs (adaptive/matched/fixed10/fixed30 at τ=0.5) as the two ends of the skew axis.
Writes runs.csv, table.csv, paired.csv, similarity.csv and label_skew.png into label_skew/.
"""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / 'parallel_5seeds_r10'
BASE = json.loads((MAIN / 'config.json').read_text())
ORDER = ['noniid', 'dir0.1', 'dir0.3', 'dir1', 'dir10', 'iid']  # most to least skewed
LABEL = {'noniid': '2-shard', 'dir0.1': 'α=0.1', 'dir0.3': 'α=0.3', 'dir1': 'α=1', 'dir10': 'α=10', 'iid': 'IID'}
PAIRS = [('adaptive', 'matched'), ('quantile', 'quantile_matched')]
METHODS = ['adaptive', 'matched', 'quantile', 'quantile_matched', 'fixed10', 'fixed30']


def row(r):
    s, cfg = r['spec'], r['spec']['cfg']
    out = {'setting': s['setting'], 'seed': s['seed'], 'method': s['method'],
           'test_acc': r['final_test_accuracy'],
           'last3_val': sum(h['val_accuracy'] for h in r['history'][-3:]) / 3,
           'uplink_mb': r['uplink_bytes'] / 1e6,
           'mean_k_frac': sum(c['fraction'] for c in r['clients']) / len(r['clients'])}
    scored = [c for c in r['clients'] if c['similarity'] is not None]
    if s['method'] in ('adaptive', 'quantile') and scored:
        high = math.ceil(cfg['high_rate'] * r['dimension'])
        rounds = {}
        for c in scored:
            rounds.setdefault(c['round'], set()).add(c['k'])
        out['high_share'] = sum(c['k'] == high for c in scored) / len(scored)
        out['mixed_rounds'] = sum(len(v) > 1 for v in rounds.values())
    return out


def similarities(r):
    return [{'setting': r['spec']['setting'], 'seed': r['spec']['seed'], 'round': c['round'],
             'client': c['client'], 'similarity': c['similarity']}
            for c in r['clients'] if c['similarity'] is not None]


def load():
    rows, sims = [], []
    for p in sorted(HERE.glob('output/**/result.json')):
        r = json.loads(p.read_text())
        if r['spec']['cfg']['rounds'] == BASE['rounds'] and not r['spec']['cfg']['max_train']:  # skips pilots
            rows.append(row(r))
            if r['spec']['method'] == 'adaptive':
                sims += similarities(r)
    for p in sorted(MAIN.glob('seed_*/*/result.json')):
        r = json.loads(p.read_text())
        if r['spec']['cfg'] == BASE and r['spec']['method'] in METHODS:
            rows.append(row(r))
            if r['spec']['method'] == 'adaptive':
                sims += similarities(r)
    return pd.DataFrame(rows), pd.DataFrame(sims)


def main():
    df, sims = load()
    df.to_csv(HERE / 'runs.csv', index=False)
    table = (df.groupby(['setting', 'method'])
               .agg(n=('seed', 'nunique'), test_mean=('test_acc', 'mean'), test_std=('test_acc', 'std'),
                    last3_val=('last3_val', 'mean'), uplink_mb=('uplink_mb', 'mean'),
                    mean_k_frac=('mean_k_frac', 'mean'), high_share=('high_share', 'mean'),
                    mixed_rounds=('mixed_rounds', 'mean')).reset_index())
    table.to_csv(HERE / 'table.csv', index=False, float_format='%.4f')

    # Each similarity rule vs. its own budget-matched constant k, paired by seed.
    key = ['setting', 'seed']
    paired = []
    for rule, ref in PAIRS:
        both = df[df.method == rule].set_index(key).join(
            df[df.method == ref].set_index(key), lsuffix='_a', rsuffix='_m', how='inner')
        both['diff'] = both.test_acc_a - both.test_acc_m
        both['last3_diff'] = both.last3_val_a - both.last3_val_m
        g = (both.groupby('setting')
                 .agg(n=('diff', 'size'), test_diff_mean=('diff', 'mean'), test_diff_std=('diff', 'std'),
                      rule_wins=('diff', lambda x: int((x > 0).sum())),
                      last3_diff_mean=('last3_diff', 'mean'), high_share=('high_share_a', 'mean'),
                      mixed_rounds=('mixed_rounds_a', 'mean')).reset_index())
        g.insert(1, 'rule', rule)
        paired.append(g)
    paired = pd.concat(paired)
    paired['order'] = paired.setting.map(ORDER.index)
    paired = paired.sort_values(['rule', 'order']).drop(columns='order')
    paired.to_csv(HERE / 'paired.csv', index=False, float_format='%.4f')
    print(paired.to_string(index=False))

    # Distribution of s (rounds >= 2, adaptive runs) per skew level: what a fixed τ cuts through.
    sim = (sims.groupby('setting').similarity
               .describe(percentiles=[.1, .25, .5, .75, .9]).reset_index())
    sim['below_tau'] = sims.groupby('setting').similarity.apply(lambda s: (s < BASE['tau']).mean()).values
    sim['order'] = sim.setting.map(ORDER.index)
    sim = sim.sort_values('order').drop(columns='order')
    sim.to_csv(HERE / 'similarity.csv', index=False, float_format='%.4f')
    print()
    print(sim.to_string(index=False))

    present = [s for s in ORDER if s in set(df.setting)]
    x = range(len(present))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    ax = axes[0]
    for method, style in [('adaptive', 'o-'), ('matched', 'o--'), ('quantile', 's-'),
                          ('quantile_matched', 's--'), ('fixed10', 'v:'), ('fixed30', '^:')]:
        g = table[table.method == method].set_index('setting').reindex(present)
        ax.errorbar(x, g.test_mean, g.test_std, fmt=style, capsize=2, label=method)
    ax.set(xticks=list(x), xticklabels=[LABEL[s] for s in present], ylabel='final test accuracy',
           title='accuracy vs. label skew (more skewed → left)')
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.boxplot([sims[sims.setting == s].similarity for s in present], positions=list(x), widths=.5)
    ax.axhline(BASE['tau'], color='gray', ls='--', lw=1, label=f"τ={BASE['tau']}")
    ax.set(xticks=list(x), xticklabels=[LABEL[s] for s in present], ylabel='cosine similarity s',
           title='client–global similarity (rounds ≥ 2)')
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.savefig(HERE / 'label_skew.png', dpi=200)


if __name__ == '__main__':
    main()
