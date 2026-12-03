"""Regenerate the paper's figures in a single-column (3.35 in wide) layout.

Outputs go to v2/Experiments_plots/*_v2.png. Data comes from the archived runs:
  ../parallel_5seeds_r10/{summary,curves}.csv          (main experiment, GPU)
Communication uses reference-update caching: downlink = one dense broadcast
(4d+13 bytes) per client per round for every method, as reported in the paper.
"""
import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'Experiments_plots'
W = 3.35  # column width, inches

plt.rcParams.update({
    'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#8a8a85', 'axes.labelcolor': '#333333',
    'xtick.color': '#555555', 'ytick.color': '#555555',
})

# Fixed categorical order (validated: dataviz validate_palette.js, light mode).
SLOTS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
MAIN = ['adaptive', 'dense', 'fixed10', 'fixed30', 'matched']
MAIN_LABEL = {'adaptive': 'Adaptive\n(ours)', 'dense': 'Dense', 'fixed10': 'Fixed10',
              'fixed30': 'Fixed30', 'matched': 'Matched'}
MAIN_COLOR = dict(zip(MAIN, SLOTS))
SETTINGS = [('iid', 'IID'), ('noniid', 'Non-IID')]
DOWNLINK_MB = 5 * 10 * (4 * 105866 + 13) / 1e6  # cached: 21.17 MB for every method


def rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.grid(axis='y', color='#e4e4e0', linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, facecolor='white')
    plt.close(fig)


def dots(ax, groups, labels, colors):
    """Per-seed dots plus mean +/- sample SD diamond."""
    for i, (scores, color) in enumerate(zip(groups, colors)):
        off = np.linspace(-0.15, 0.15, len(scores))
        ax.scatter(i + off, scores, s=9, color=color, alpha=0.5, linewidths=0, zorder=3)
        ax.errorbar(i, statistics.mean(scores), yerr=statistics.stdev(scores), fmt='D',
                    color=color, markersize=4, capsize=2.5, elinewidth=1,
                    markeredgecolor='white', markeredgewidth=0.6, zorder=4)
    ax.set_xticks(range(len(labels)), labels)
    style(ax)


summary = rows(ROOT / 'parallel_5seeds_r10' / 'summary.csv')
curves = rows(ROOT / 'parallel_5seeds_r10' / 'curves.csv')
seeds = sorted({int(r['seed']) for r in summary})


def acc(setting, method):
    return [100 * float(r['test_accuracy']) for r in summary
            if r['setting'] == setting and r['method'] == method]


# Fig. 1: final test accuracy, mean +/- SD with per-seed dots.
fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), layout='constrained')
for ax, (setting, title) in zip(axes, SETTINGS):
    dots(ax, [acc(setting, m) for m in MAIN], [MAIN_LABEL[m] for m in MAIN],
         [MAIN_COLOR[m] for m in MAIN])
    ax.set_title(title, loc='left')
    ax.set_ylabel('Test accuracy (%)')
save(fig, 'accuracy_mean_std_v2.png')

# Fig. 2: uplink (solid) + cached downlink (hatched), total labeled.
fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), layout='constrained', sharey=True)
for ax, (setting, title) in zip(axes, SETTINGS):
    for i, m in enumerate(MAIN):
        up = statistics.mean(float(r['uplink_bytes']) for r in summary
                             if r['setting'] == setting and r['method'] == m) / 1e6
        ax.bar(i, up, width=0.62, color=MAIN_COLOR[m], edgecolor='white', linewidth=1)
        ax.bar(i, DOWNLINK_MB, bottom=up, width=0.62, color=MAIN_COLOR[m], alpha=0.28,
               hatch='////', edgecolor='white', linewidth=1)
        ax.text(i, up + DOWNLINK_MB + 0.8, f'{up + DOWNLINK_MB:.2f}', ha='center',
                va='bottom', fontsize=6, color='#333333')
    ax.set_xticks(range(len(MAIN)), [MAIN_LABEL[m] for m in MAIN])
    ax.set_title(title, loc='left')
    ax.set_ylabel('Communication (MB)')
    ax.set_ylim(0, 50)
    style(ax)
axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color='#777777'),
                        plt.Rectangle((0, 0), 1, 1, color='#777777', alpha=0.28, hatch='////')],
               labels=['Uplink', 'Downlink'], loc='upper right', frameon=False, ncol=2)
save(fig, 'communication_breakdown_v2.png')

# Fig. 3: per-seed heatmap (sequential blue, one scale per panel).
fig, axes = plt.subplots(2, 1, figsize=(W, 2.9), layout='constrained')
for ax, (setting, title) in zip(axes, SETTINGS):
    grid = np.array([[next(100 * float(r['test_accuracy']) for r in summary
                           if r['setting'] == setting and r['method'] == m and int(r['seed']) == s)
                      for m in MAIN] for s in seeds])
    im = ax.imshow(grid, cmap='Blues', aspect='auto')
    mid = (grid.min() + grid.max()) / 2
    for (y, x), v in np.ndenumerate(grid):
        ax.text(x, y, f'{v:.2f}', ha='center', va='center', fontsize=6,
                color='white' if v > mid else '#222222')
    ax.set_xticks(range(len(MAIN)), [MAIN_LABEL[m] for m in MAIN])
    ax.set_yticks(range(len(seeds)), seeds)
    ax.set_ylabel('Seed')
    ax.set_title(title, loc='left')
    ax.spines[['left', 'bottom']].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02).ax.tick_params(labelsize=6)
save(fig, 'accuracy_per_seed_v2.png')

# Figs. 4-5: validation accuracy vs round and vs cumulative uplink (mean over seeds).
for setting, title in SETTINGS:
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), layout='constrained')
    for m in MAIN:
        sel = [r for r in curves if r['setting'] == setting and r['method'] == m]
        rounds = sorted({int(r['round']) for r in sel})
        val = [100 * statistics.mean(float(r['val_accuracy']) for r in sel if int(r['round']) == t)
               for t in rounds]
        up = [statistics.mean(float(r['uplink_bytes']) for r in sel if int(r['round']) == t) / 1e6
              for t in rounds]
        kw = dict(color=MAIN_COLOR[m], linewidth=1.4,
                  label=MAIN_LABEL[m].replace('\n', ' '))
        axes[0].plot(rounds, val, **kw)
        axes[1].plot(up, val, **kw)
    axes[0].set_xlabel('Communication round')
    axes[0].set_xticks(range(1, 11))
    axes[1].set_xlabel('Cumulative uplink (MB)')
    for ax in axes:
        ax.set_ylabel('Val. accuracy (%)')
        style(ax)
    axes[0].set_title(title, loc='left')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center',
               frameon=False, ncol=3)
    save(fig, f'{"iid" if setting == "iid" else "noniid"}AccuracyPlots_v2.png')

# Slide version of Figs. 4-5: 2x2 grid (rows IID / non-IID; cols round / cumulative uplink).
fig, axes = plt.subplots(2, 2, figsize=(10, 4.6), layout='constrained')
for row, (setting, title) in zip(axes, SETTINGS):
    for m in MAIN:
        sel = [r for r in curves if r['setting'] == setting and r['method'] == m]
        rounds = sorted({int(r['round']) for r in sel})
        val = [100 * statistics.mean(float(r['val_accuracy']) for r in sel if int(r['round']) == t)
               for t in rounds]
        up = [statistics.mean(float(r['uplink_bytes']) for r in sel if int(r['round']) == t) / 1e6
              for t in rounds]
        kw = dict(color=MAIN_COLOR[m], linewidth=1.6, label=MAIN_LABEL[m].replace('\n', ' '))
        row[0].plot(rounds, val, **kw)
        row[1].plot(up, val, **kw)
    row[0].set_title(title, loc='left', fontsize=10)
    row[0].set_xticks(range(1, 11))
    for ax in row:
        ax.set_ylabel('Val. accuracy (%)', fontsize=9)
        ax.tick_params(labelsize=8.5)
        style(ax)
axes[1, 0].set_xlabel('Communication round', fontsize=9)
axes[1, 1].set_xlabel('Cumulative uplink (MB)', fontsize=9)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside right center',
           frameon=False, fontsize=9)
save(fig, 'accuracy_curves_slides_v2.png')

# Slide versions of Figs. 1-3: IID and non-IID side by side.
with plt.rc_context({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5}):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), layout='constrained')
    for ax, (setting, title) in zip(axes, SETTINGS):
        dots(ax, [acc(setting, m) for m in MAIN], [MAIN_LABEL[m] for m in MAIN],
             [MAIN_COLOR[m] for m in MAIN])
        ax.set_title(title, loc='left')
    axes[0].set_ylabel('Test accuracy (%)')
    save(fig, 'accuracy_mean_std_slides_v2.png')

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), layout='constrained', sharey=True)
    for ax, (setting, title) in zip(axes, SETTINGS):
        for i, m in enumerate(MAIN):
            up = statistics.mean(float(r['uplink_bytes']) for r in summary
                                 if r['setting'] == setting and r['method'] == m) / 1e6
            ax.bar(i, up, width=0.62, color=MAIN_COLOR[m], edgecolor='white', linewidth=1)
            ax.bar(i, DOWNLINK_MB, bottom=up, width=0.62, color=MAIN_COLOR[m], alpha=0.28,
                   hatch='////', edgecolor='white', linewidth=1)
            ax.text(i, up + DOWNLINK_MB + 0.8, f'{up + DOWNLINK_MB:.1f}', ha='center',
                    va='bottom', fontsize=6.5, color='#333333')
        ax.set_xticks(range(len(MAIN)), [MAIN_LABEL[m] for m in MAIN])
        ax.set_title(title, loc='left')
        ax.set_ylim(0, 56)
        style(ax)
    axes[0].set_ylabel('Communication (MB)')
    axes[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color='#777777'),
                            plt.Rectangle((0, 0), 1, 1, color='#777777', alpha=0.28, hatch='////')],
                   labels=['Uplink', 'Downlink'], loc='upper right', frameon=False, ncol=2)
    save(fig, 'communication_breakdown_slides_v2.png')

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0), layout='constrained')
    for ax, (setting, title) in zip(axes, SETTINGS):
        grid = np.array([[next(100 * float(r['test_accuracy']) for r in summary
                               if r['setting'] == setting and r['method'] == m and int(r['seed']) == s)
                          for m in MAIN] for s in seeds])
        im = ax.imshow(grid, cmap='Blues', aspect='auto')
        mid = (grid.min() + grid.max()) / 2
        for (y, x), v in np.ndenumerate(grid):
            ax.text(x, y, f'{v:.2f}', ha='center', va='center', fontsize=7.5,
                    color='white' if v > mid else '#222222')
        ax.set_xticks(range(len(MAIN)), [MAIN_LABEL[m] for m in MAIN])
        ax.set_yticks(range(len(seeds)), seeds)
        ax.set_title(title, loc='left')
        ax.spines[['left', 'bottom']].set_visible(False)
        ax.tick_params(length=0)
        fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02).ax.tick_params(labelsize=7)
    axes[0].set_ylabel('Seed')
    save(fig, 'accuracy_per_seed_slides_v2.png')

# Fig. 6 (allocation ablation) stays full-width; see ../adaptive_budget_code/plot_budget_ablation.py.

if __name__ == '__main__':
    print('wrote figures to', OUT)
