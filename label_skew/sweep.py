"""Label-skew sweep: Dirichlet(α) partitions, fixed-τ vs. quantile quota rule.

For each α in ALPHAS and one seed, runs six methods on the same partition:
  adaptive          s < τ -> high_rate, else low_rate (τ=0.5, the main experiment's rule)
  matched           constant k = adaptive's mean k
  quantile          each round the `quantile_high` lowest-similarity clients get high_rate, the rest low_rate
  quantile_matched  constant k = quantile's mean k
  fixed10, fixed30
Round 1 has no g_{t-1}, so adaptive and quantile send default_rate there.

Data loading, local training, similarity, the wire format and accuracy come from
../parallel_5seeds_r10/fl_parallel_worker.py (imported read-only). run_one below is that
worker's run_one with the per-round quota choice moved after all clients have trained,
which the quantile rule needs. Its adaptive/matched/fixed path is checked to be identical.

  python sweep.py SEED OUT_DIR [JSON_OVERRIDES]   # one seed, all α (Colab, Drive mounted)
  python sweep.py --selfcheck                      # synthetic data, CPU, ~10 s
JSON_OVERRIDES updates the config, e.g. '{"rounds":2,"max_train":5000,"max_eval":1000,"alphas":[0.3]}'.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / 'parallel_5seeds_r10'
sys.path.insert(0, str(MAIN))
import fl_parallel_worker as W  # noqa: E402

ALPHAS = [0.1, 0.3, 1.0, 10.0]
EXTRA = {'quantile_high': 2, 'min_client_size': 500}
SIMILARITY_METHODS = {'adaptive', 'quantile'}


def dirichlet_partition(ids, labels, n, alpha, seed, min_size):
    """Per class, split its samples over n clients with proportions ~ Dir(alpha).
    Redraw until every client has at least min_size samples."""
    rng = np.random.default_rng(seed)
    ids, labels = np.asarray(ids), np.asarray(labels)
    for _ in range(1000):
        parts = [[] for _ in range(n)]
        for c in np.unique(labels):
            members = rng.permutation(ids[labels == c])
            cuts = (np.cumsum(rng.dirichlet([alpha] * n))[:-1] * len(members)).astype(int)
            for client, chunk in enumerate(np.split(members, cuts)):
                parts[client].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            flat = np.concatenate(parts)
            assert len(flat) == len(ids) and len(np.unique(flat)) == len(ids)
            return parts
    raise RuntimeError(f'No Dirichlet({alpha}) draw gave every client >= {min_size} samples')


def quotas(method, scores, cfg, d, matched_k):
    rate = lambda r: max(1, math.ceil(d * r))
    if method == 'fixed10':
        return [rate(.10)] * len(scores)
    if method == 'fixed30':
        return [rate(.30)] * len(scores)
    if method in ('matched', 'quantile_matched'):
        return [int(matched_k)] * len(scores)
    if any(s is None for s in scores):
        return [rate(cfg['default_rate'])] * len(scores)
    if method == 'adaptive':
        return [rate(cfg['low_rate'] if s >= cfg['tau'] else cfg['high_rate']) for s in scores]
    if method == 'quantile':
        high = set(sorted(range(len(scores)), key=lambda i: (scores[i], i))[:cfg['quantile_high']])
        return [rate(cfg['high_rate'] if i in high else cfg['low_rate']) for i in range(len(scores))]
    raise ValueError(method)


def run_one(cfg, seed, setting, method, data, parts, root, matched_k=None):
    full, _, _, val, test = data
    spec = {'cfg': cfg, 'seed': seed, 'setting': setting, 'method': method, 'matched_k': matched_k,
            'version': 'label_skew-1'}
    tag = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    dest = Path(root) / f'{setting}_seed{seed}_{method}_{tag}'
    dest.mkdir(parents=True, exist_ok=True)
    final, checkpoint = dest / 'result.json', dest / 'checkpoint.pt'
    if final.exists():
        return json.loads(final.read_text())
    W.seed_all(seed)
    w = W.vector(W.SmallCNN())
    d = len(w)
    residual = [torch.zeros_like(w) for _ in parts]
    previous, history, client_log, up, down, start = None, [], [], 0, 0, 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        w, residual, previous = state['w'], state['residual'], state['previous']
        history, client_log = state['history'], state['client_log']
        up, down, start = state['up'], state['down'], state['next_round']
        print('Resuming', dest.name, 'round', start + 1, flush=True)
    weights = np.array([len(p) for p in parts], dtype=float)
    weights /= weights.sum()
    for t in range(start, cfg['rounds']):
        tick = time.time()
        agg = torch.zeros_like(w)
        deltas = [W.local_delta(w, Subset(full, p), cfg, seed * 1000000 + t * 100 + i) for i, p in enumerate(parts)]
        scores = [W.similarity(delta, previous) for delta in deltas]
        for i, (delta, s, k) in enumerate(zip(deltas, scores, quotas(method, scores, cfg, d, matched_k))):
            u = delta + residual[i]
            sent, nbytes = W.encode_update(u, k, t, i)
            residual[i] = u - sent
            agg.add_(sent, alpha=float(weights[i]))
            up += nbytes
            client_log.append({'round': t + 1, 'client': i, 'similarity': s, 'k': k, 'fraction': k / d,
                               'uplink_bytes': nbytes})
        down += len(parts) * (13 + 4 * d)  # full model to every client
        if method in SIMILARITY_METHODS and previous is not None:
            down += len(parts) * (13 + 4 * d)  # explicit g_{t-1}, as in the main experiment
        w = w + agg
        previous = agg.clone()
        if not torch.isfinite(w).all():
            raise RuntimeError('Non-finite global model; inspect learning rate')
        row = {'round': t + 1, 'val_accuracy': W.accuracy(w, val), 'uplink_bytes': up,
               'downlink_bytes': down, 'total_bytes': up + down, 'seconds': time.time() - tick}
        history.append(row)
        W.atomic_json(dest / 'progress.json', {'spec': spec, 'history': history, 'clients': client_log})
        tmp = dest / 'checkpoint.tmp'
        torch.save({'w': w, 'residual': residual, 'previous': previous, 'history': history,
                    'client_log': client_log, 'up': up, 'down': down, 'next_round': t + 1}, tmp)
        tmp.replace(checkpoint)
        print(f'{setting} seed={seed} {method} {t + 1}/{cfg["rounds"]} val={row["val_accuracy"]:.3f} '
              f'up={up / 1e6:.2f} MB', flush=True)
    result = {'spec': spec, 'dimension': d, 'history': history, 'clients': client_log,
              'client_sizes': [len(p) for p in parts], 'final_test_accuracy': W.accuracy(w, test),
              'uplink_bytes': up, 'downlink_bytes': down, 'total_bytes': up + down}
    W.atomic_json(final, result)
    return result


def mean_k(r):
    return round(np.mean([c['k'] for c in r['clients']]))


def sweep(seed, cfg, root, data, alphas=ALPHAS):
    results = []
    for alpha in alphas:
        parts = dirichlet_partition(data[1], data[2], cfg['clients'], alpha, seed, cfg['min_client_size'])
        setting = f'dir{alpha:g}'
        run = lambda method, k=None: run_one(cfg, seed, setting, method, data, parts, root, k)
        a, q = run('adaptive'), run('quantile')
        results += [a, run('matched', mean_k(a)), q, run('quantile_matched', mean_k(q)),
                    run('fixed10'), run('fixed30')]
    return results


def selfcheck():
    import tempfile
    from torch.utils.data import TensorDataset
    W.require_drive = lambda: None  # atomic_json refuses to write without Drive
    W.seed_all(1)
    n = 60
    ds = TensorDataset(torch.randn(n, 1, 28, 28), torch.arange(n) % 10)
    ids = np.arange(n)
    data = (ds, ids, ids % 10, ds, ds)
    cfg = dict(json.loads((MAIN / 'config.json').read_text()), **EXTRA)
    cfg.update(rounds=3, batch_size=4, min_client_size=5)

    # Partition: complete, disjoint, min size, deterministic; small alpha is more skewed than large.
    def skew(alpha):
        parts = dirichlet_partition(ids, ids % 10, 5, alpha, 7, 5)
        assert sorted(sum(parts, [])) == ids.tolist()
        assert parts == dirichlet_partition(ids, ids % 10, 5, alpha, 7, 5)
        return np.mean([len(set(np.asarray(p) % 10)) for p in parts])
    assert skew(0.1) < skew(100.0)

    # Quota rules on hand-made scores.
    d = 1000
    assert quotas('quantile', [0.9, 0.1, 0.5, -0.2, 0.3], cfg, d, None) == [100, 300, 100, 300, 100]
    assert quotas('adaptive', [0.9, 0.1, 0.5, -0.2, 0.3], cfg, d, None) == [100, 300, 100, 300, 300]
    assert quotas('quantile', [None] * 5, cfg, d, None) == [200] * 5

    with tempfile.TemporaryDirectory() as tmp:
        # Same partition through the original worker and through run_one here: identical runs.
        parts = dirichlet_partition(ids, ids % 10, 5, 0.3, 1, 5)
        base = {k: v for k, v in cfg.items() if k not in EXTRA}
        for method, k in [('adaptive', None), ('matched', 3000), ('fixed10', None)]:
            ours = run_one(cfg, 1, 'x', method, data, parts, Path(tmp) / 'ours', k)
            ref = W.run_one(base, 1, 'x', method, data, parts, Path(tmp) / 'ref', k)
            assert ours['final_test_accuracy'] == ref['final_test_accuracy'], method
            assert [c['k'] for c in ours['clients']] == [c['k'] for c in ref['clients']], method
            assert (ours['uplink_bytes'], ours['downlink_bytes']) == (ref['uplink_bytes'], ref['downlink_bytes'])

        out = sweep(1, cfg, tmp, data, alphas=[0.3])
        q = out[2]
        dim = q['dimension']
        for t in (2, 3):  # exactly quantile_high clients at the high rate once scores exist
            ks = [c['k'] for c in q['clients'] if c['round'] == t]
            assert sorted(ks) == [math.ceil(.1 * dim)] * 3 + [math.ceil(.3 * dim)] * 2
        assert {c['k'] for c in out[3]['clients']} == {mean_k(q)}
        assert sweep(1, cfg, tmp, data, alphas=[0.3]) == out  # finished runs are reused
    print('Self-check passed (synthetic data, not results).')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selfcheck']:
        selfcheck()
        sys.exit()
    seed, root = int(sys.argv[1]), Path(sys.argv[2])
    cfg = dict(json.loads((MAIN / 'config.json').read_text()), **EXTRA)
    extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    alphas = extra.pop('alphas', ALPHAS)
    cfg.update(extra)
    W.require_drive()
    root.mkdir(parents=True, exist_ok=True)
    sweep(seed, cfg, root, W.load_data(cfg, seed), alphas)
    print(f'COMPLETE seed={seed}', flush=True)
