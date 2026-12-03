import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
PANELS = (
    ('iid_rank_cpu', "IID\nAdaptive's budget"),
    ('noniid_cpu', "Non-IID\nAdaptive's budget"),
    ('noniid_fixed30_colab', 'Non-IID, Preset 30%\n15 seeds'),
)
LABELS = {
    'adaptive': 'Adaptive',
    'reverse_matched': 'Reverse\nAdaptive',
    'uniform_matched': 'Uniform',
    'rank_adaptive': 'Divergent',
    'rank_reverse': 'Aligned',
    'reweight_high': 'Reweight\naligned',
}
COLORS = ('#596477', '#7a6895', '#657486', '#a86727', '#176783', '#8a8f3c')


def main(fs=1.0, name='allocation_accuracy_v2.png', size=(11, 3.25)):
    main = [r for r in csv.DictReader((ROOT.parent / 'parallel_5seeds_r10' / 'summary.csv').open(newline=''))
            if r['setting'] == 'noniid' and r['method'] == 'adaptive']
    fig, axes = plt.subplots(1, 3, figsize=size, layout='constrained')
    for ax, (folder, title) in zip(axes, PANELS):
        # Colab runs are split across worker_* subfolders.
        rows = [r for f in sorted((ROOT / 'output' / folder).rglob('summary.csv'))
                for r in csv.DictReader(f.open(newline=''))
                if r['method'] != 'replay_adaptive']
        if folder == 'noniid_cpu':
            rows += main  # Adaptive at its own budget is the main-experiment run.
        methods = [m for m in LABELS if any(row['method'] == m for row in rows)]
        for index, method in enumerate(methods):
            scores = [100 * float(row['test_accuracy']) for row in rows if row['method'] == method]
            assert len(scores) in (5, 15)
            color = COLORS[list(LABELS).index(method)]
            offsets = [0.3 * (i / (len(scores) - 1) - 0.5) for i in range(len(scores))]
            ax.scatter([index + offset for offset in offsets], scores, s=18, color=color,
                       alpha=0.46, linewidths=0, zorder=3)
            ax.errorbar(index, statistics.mean(scores), yerr=statistics.stdev(scores),
                        fmt='D', color=color, markersize=4.5, capsize=3,
                        markeredgecolor='white', markeredgewidth=0.6, zorder=4)
        ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods], fontsize=8 * fs)
        ax.set_title(title, fontsize=11 * fs)
        ax.set_ylabel('Final test accuracy (%)', fontsize=9 * fs)
        ax.tick_params(axis='y', labelsize=8 * fs)
        ax.grid(axis='y', alpha=0.23)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_ylim((85.98, 86.42) if folder == 'iid_rank_cpu' else (46, 73))
    fig.savefig(ROOT.parent / 'v2' / 'Experiments_plots' / name,
                dpi=260, facecolor='white')


if __name__ == '__main__':
    main()
    main(fs=1.45, name='allocation_accuracy_slides_v2.png', size=(14, 3.6))  # larger text for slide 9
