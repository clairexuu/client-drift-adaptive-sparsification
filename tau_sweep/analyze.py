"""Summarise the τ sweep. Works on partial results.

Reads tau_sweep/output/**/result.json plus, read-only, the original main experiment
(τ=0.5 adaptive/matched and the τ-independent dense/fixed10/fixed30 baselines).
Writes runs.csv, table.csv, paired.csv and accuracy_vs_uplink.png into tau_sweep/.
"""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / 'parallel_5seeds_r10'
BASE = json.loads((MAIN / 'config.json').read_text())


def without_tau(cfg):
    return {k: v for k, v in cfg.items() if k != 'tau'}


def row(r):
    s, cfg = r['spec'], r['spec']['cfg']
    out = {'setting': s['setting'], 'seed': s['seed'], 'method': s['method'],
           'tau': cfg['tau'] if s['method'] in ('adaptive', 'matched') else math.nan,
           'test_acc': r['final_test_accuracy'],
           'last3_val': sum(h['val_accuracy'] for h in r['history'][-3:]) / 3,
           'uplink_mb': r['uplink_bytes'] / 1e6,
           'mean_k_frac': sum(c['fraction'] for c in r['clients']) / len(r['clients'])}
    if s['method'] == 'adaptive':
        scored = [c for c in r['clients'] if c['similarity'] is not None]
        rounds = {}
        for c in scored:
            rounds.setdefault(c['round'], set()).add(c['k'])
        # How often quotas differ: share of client-rounds sent at the high rate, and
        # rounds whose clients did not all get the same quota.
        out['high_share'] = sum(c['similarity'] < cfg['tau'] for c in scored) / len(scored)
        out['mixed_rounds'] = sum(len(v) > 1 for v in rounds.values())
        out['scored_rounds'] = len(rounds)
    return out


def load():
    rows = []
    for p in sorted(HERE.glob('output/**/result.json')):
        r = json.loads(p.read_text())
        if without_tau(r['spec']['cfg']) == without_tau(BASE):  # skips pilot runs
            rows.append(row(r))
    for p in sorted(MAIN.glob('seed_*/*/result.json')):
        r = json.loads(p.read_text())
        if r['spec']['cfg'] == BASE:
            rows.append(row(r))
    return pd.DataFrame(rows)


def main():
    df = load()
    df.to_csv(HERE / 'runs.csv', index=False)
    table = (df.groupby(['setting', 'method', 'tau'], dropna=False)
               .agg(n=('seed', 'nunique'), test_mean=('test_acc', 'mean'), test_std=('test_acc', 'std'),
                    last3_val=('last3_val', 'mean'), uplink_mb=('uplink_mb', 'mean'),
                    mean_k_frac=('mean_k_frac', 'mean'), high_share=('high_share', 'mean'),
                    mixed_rounds=('mixed_rounds', 'mean')).reset_index())
    table.to_csv(HERE / 'table.csv', index=False, float_format='%.4f')

    # Adaptive vs matched at the same τ and seed (matched uplink differs by < 0.01%).
    key = ['setting', 'tau', 'seed']
    a = df[df.method == 'adaptive'].set_index(key)
    m = df[df.method == 'matched'].set_index(key)
    both = a.join(m, lsuffix='_a', rsuffix='_m', how='inner')
    both['diff'] = both.test_acc_a - both.test_acc_m
    both['last3_diff'] = both.last3_val_a - both.last3_val_m
    paired = (both.groupby(['setting', 'tau'])
                  .agg(n=('diff', 'size'), test_diff_mean=('diff', 'mean'), test_diff_std=('diff', 'std'),
                       adaptive_wins=('diff', lambda x: int((x > 0).sum())),
                       last3_diff_mean=('last3_diff', 'mean'), high_share=('high_share_a', 'mean'),
                       mixed_rounds=('mixed_rounds_a', 'mean')).reset_index())
    paired.to_csv(HERE / 'paired.csv', index=False, float_format='%.4f')
    print(paired.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    for ax, setting in zip(axes, ['iid', 'noniid']):
        t = table[table.setting == setting]
        for method, style in [('adaptive', 'o-'), ('matched', 's--')]:
            g = t[t.method == method].sort_values('tau')
            ax.errorbar(g.uplink_mb, g.test_mean, g.test_std, fmt=style, capsize=2, label=method)
            if method == 'adaptive':
                for _, r in g.iterrows():
                    ax.annotate(f'τ={r.tau:g}', (r.uplink_mb, r.test_mean), fontsize=7,
                                xytext=(3, 4), textcoords='offset points')
        for method, marker in [('fixed10', 'v'), ('fixed30', '^')]:
            g = t[t.method == method]
            ax.errorbar(g.uplink_mb, g.test_mean, g.test_std, fmt=marker, color='gray', capsize=2, label=method)
        ax.set(title=setting, xlabel='uplink (MB, 10 rounds)', ylabel='final test accuracy')
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.savefig(HERE / 'accuracy_vs_uplink.png', dpi=200)


if __name__ == '__main__':
    main()
