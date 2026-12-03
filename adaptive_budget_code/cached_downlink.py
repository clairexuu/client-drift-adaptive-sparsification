"""Re-account archived runs as if clients cached w_{t-1} and computed g_{t-1} = w_t - w_{t-1}.

Training is unchanged (float32 reconstruction error ~1e-6 relative); only the extra dense
g_{t-1} broadcast disappears, so every method's downlink becomes rounds * clients * (4d + 13).
Writes output/cached_downlink.csv and Experiments_plots/communication_breakdown_v2.png.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
D, CLIENTS, ROUNDS = 105866, 5, 10
DOWN = ROUNDS * CLIENTS * (4 * D + 13)  # 21,173,850 bytes


def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def main():
    rows = []
    for r in read(PROJECT / 'parallel_5seeds_r10' / 'table_mean_std.csv'):
        up = float(r['uplink_mean'])
        assert float(r['downlink_mean']) in (DOWN, DOWN + (ROUNDS - 1) * CLIENTS * (4 * D + 13))
        rows.append({'experiment': 'main', 'setting': r['setting'], 'method': r['method'],
                     'uplink_mb': up / 1e6, 'downlink_mb': DOWN / 1e6, 'total_mb': (up + DOWN) / 1e6,
                     'old_total_mb': float(r['total_mean']) / 1e6})
    for folder in ('noniid_cpu', 'iid_rank_cpu', 'noniid_fixed30_cpu'):
        by_method = {}
        for r in read(HERE / 'output' / folder / 'summary.csv'):
            by_method.setdefault(r['method'], []).append(r)
        for method, rs in by_method.items():
            up = sum(int(r['uplink_bytes']) for r in rs) / len(rs)
            old = sum(int(r['total_bytes']) for r in rs) / len(rs)
            rows.append({'experiment': folder, 'setting': rs[0]['setting'], 'method': method,
                         'uplink_mb': up / 1e6, 'downlink_mb': DOWN / 1e6, 'total_mb': (up + DOWN) / 1e6,
                         'old_total_mb': old / 1e6})
    out = HERE / 'output' / 'cached_downlink.csv'
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(out.read_text())
    plot([r for r in rows if r['experiment'] == 'main'])


def plot(rows):
    methods = ['adaptive', 'dense', 'fixed10', 'fixed30', 'matched']
    names = ['Adaptive\n(ours)', 'Dense', 'Fixed10', 'Fixed30', 'Matched']
    colors = ['#c44536', '#52637a', '#2a8a84', '#c49530', '#8566a3']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout='constrained')
    for ax, setting, title in zip(axes, ('iid', 'noniid'), ('IID', 'Non-IID')):
        get = {r['method']: r for r in rows if r['setting'] == setting}
        for i, m in enumerate(methods):
            up, down = get[m]['uplink_mb'], get[m]['downlink_mb']
            ax.bar(i, up, 0.62, color=colors[i])
            ax.bar(i, down, 0.62, bottom=up, color=colors[i], alpha=0.3, hatch='//', edgecolor='white')
            ax.text(i, up + down + 0.6, f'{up + down:.2f}', ha='center', fontsize=9)
        ax.set_xticks(range(5), names)
        ax.get_xticklabels()[0].set_fontweight('bold')
        ax.set_title(title, fontsize=12)
        ax.grid(axis='y', alpha=0.25)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Mean cumulative communication (MB)')
    axes[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color='#52637a', label='Uplink'),
                            plt.Rectangle((0, 0), 1, 1, facecolor='#52637a', alpha=0.3, hatch='//',
                                          edgecolor='white', label='Downlink')], loc='upper right')
    fig.savefig(PROJECT / 'Experiments_plots' / 'communication_breakdown_v2.png', dpi=200, facecolor='white')


if __name__ == '__main__':
    main()
