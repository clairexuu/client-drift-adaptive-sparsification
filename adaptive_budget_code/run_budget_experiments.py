import argparse
import csv
import json
import math
from pathlib import Path

import torch
import torchvision

from fl_parallel_worker import SmallCNN, allocate, atomic_json, load_data, partition, reweight, run_one


METHODS = ('replay_adaptive', 'reverse_matched', 'uniform_matched', 'rank_adaptive', 'rank_reverse')
RANK_METHODS = ('uniform_matched', 'rank_adaptive', 'rank_reverse')
# fixed30 adds an aggregation-weight control with uniform quotas.
FIXED_METHODS = RANK_METHODS + ('reweight_high',)


def check_allocations():
    scores = [-0.6, 0.2, 0.8, -0.2, 0.5]
    reference = [30, 30, 10, 30, 10]
    assert allocate('reverse_matched', reference, scores, 100) == [10, 30, 30, 10, 30]
    for method in METHODS:
        assert allocate(method, [20] * 5, [None] * 5, 100) == [20] * 5
        assigned = allocate(method, reference, scores, 100)
        assert sum(assigned) == sum(reference) and all(1 <= k <= 100 for k in assigned)
    forward = allocate('rank_adaptive', reference, scores, 100)
    reverse = allocate('rank_reverse', reference, scores, 100)
    assert sorted(forward) == sorted(reverse) and forward[0] > forward[2] == reverse[0]
    assert allocate('reweight_high', reference, scores, 100) == allocate('uniform_matched', reference, scores, 100)
    w = reweight('reweight_high', [0.2] * 5, scores)
    assert all(abs(x - y) < 1e-12 for x, y in zip(w, [0.15, 0.2, 0.25, 0.2, 0.2]))
    assert reweight('reweight_high', [0.2] * 5, [None] * 5) == [0.2] * 5


def budget_schedule(reference, cfg):
    rounds = []
    for history in reference['history']:
        rows = sorted(
            (row for row in reference['clients'] if row['round'] == history['round']),
            key=lambda row: row['client'],
        )
        assert [row['client'] for row in rows] == list(range(cfg['clients']))
        rounds.append([row['k'] for row in rows])
    assert len(rounds) == cfg['rounds']
    return rounds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--setting', choices=['iid', 'noniid'], default='noniid')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--cache-reference', action='store_true',
                        help='clients derive g_{t-1} from cached models; no extra downlink')
    parser.add_argument('--comparison', choices=['original', 'ranking', 'fixed30'],
                        default='original')
    args = parser.parse_args()
    check_allocations()
    fixed = args.comparison == 'fixed30'
    methods = METHODS if args.comparison == 'original' else FIXED_METHODS if fixed else RANK_METHODS
    dimension = sum(parameter.numel() for parameter in SmallCNN().parameters())
    baseline = json.loads(Path(__file__).with_name('baseline.json').read_text())
    refs = {
        row['spec']['seed']: row for row in baseline
        if row['spec']['method'] == 'adaptive' and row['spec']['setting'] == args.setting
    }
    seeds = args.seeds or list(refs)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'environment.json', {
        'torch': torch.__version__,
        'torchvision': torchvision.__version__,
        'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'pilot': args.pilot,
        'comparison': args.comparison,
        'setting': args.setting,
    })
    summary = []
    for seed in seeds:
        # local_delta seeds numpy with seed*1e6 + round*100 + client, which must stay below 2**32.
        if seed * 1000000 + 100 * 100 >= 2**32:
            raise SystemExit(f'seed {seed} too large: use seeds <= 4294')
        reference = refs.get(seed)
        if reference is None and not fixed:
            raise SystemExit(f'seed {seed} has no archived Adaptive budget; only --comparison fixed30 supports new seeds')
        # All archived runs share one config; new fixed30 seeds borrow it.
        cfg = dict((reference or next(iter(refs.values())))['spec']['cfg'])
        if args.pilot:
            cfg.update(rounds=2, max_train=500, max_eval=200)
        if args.cache_reference:
            cfg['cache_reference'] = True
        data = load_data(cfg, seed, str(args.data))
        parts = partition(data[1], data[2], cfg['clients'], args.setting, seed)
        if args.pilot and not fixed:
            reference = run_one(cfg, seed, args.setting, 'adaptive', data, parts, args.output)
        if fixed:
            k = math.ceil(0.30 * dimension)
            budget = [[k] * cfg['clients'] for _ in range(cfg['rounds'])]
        else:
            budget = budget_schedule(reference, cfg)
        expected_uplink = 0
        cumulative_uplink = []
        for quotas in budget:
            expected_uplink += 13 * len(quotas) + 8 * sum(quotas)
            cumulative_uplink.append(expected_uplink)
        if not fixed:
            assert cumulative_uplink == [row['uplink_bytes'] for row in reference['history']]
        for method in methods:
            result = run_one(cfg, seed, args.setting, method, data, parts, args.output, budget=budget)
            assert [row['uplink_bytes'] for row in result['history']] == cumulative_uplink
            extra = method != 'uniform_matched' and not args.cache_reference
            broadcasts = cfg['rounds'] + (cfg['rounds'] - 1 if extra else 0)
            assert result['downlink_bytes'] == broadcasts * cfg['clients'] * (13 + 4 * dimension)
            if method == methods[0]:
                first_round = result['history'][0]['val_accuracy']
            elif args.comparison != 'original':
                assert result['history'][0]['val_accuracy'] == first_round
            new = result['final_test_accuracy']
            original = None if fixed else reference['final_test_accuracy']
            if method == methods[0]:
                local_control = new
            assignments = {
                (row['round'], row['client']): row['k'] for row in result['clients']
            }
            changed_rounds = len({
                round_id for round_id, quotas in enumerate(budget, 1)
                if any(assignments[(round_id, client)] != k for client, k in enumerate(quotas))
            })
            summary.append({
                'seed': seed, 'setting': args.setting, 'method': method,
                'test_accuracy': new, 'adaptive_accuracy': original,
                'delta_pp': None if fixed else 100 * (new - original),
                'local_replay_accuracy': local_control if args.comparison == 'original' else None,
                'delta_vs_local_replay_pp': 100 * (new - local_control) if args.comparison == 'original' else None,
                'local_control_method': methods[0], 'local_control_accuracy': local_control,
                'delta_vs_local_control_pp': 100 * (new - local_control),
                'changed_rounds': changed_rounds, 'uplink_bytes': result['uplink_bytes'],
                'downlink_bytes': result['downlink_bytes'], 'total_bytes': result['total_bytes'],
            })
            with (args.output / 'summary.csv').open('w', newline='') as out:
                writer = csv.DictWriter(out, fieldnames=list(summary[0]))
                writer.writeheader()
                writer.writerows(summary)


if __name__ == '__main__':
    main()
