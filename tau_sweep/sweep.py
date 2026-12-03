"""τ sweep of the main experiment: `adaptive` and `matched` at each τ.

Everything except τ comes from ../parallel_5seeds_r10/config.json, and training uses that
folder's fl_parallel_worker.py unchanged (imported read-only). τ=0.5 is not rerun: its
adaptive/matched runs and the τ-independent dense/fixed10/fixed30 runs are read from
../parallel_5seeds_r10 by analyze.py.

  python sweep.py SEED OUT_DIR [JSON_OVERRIDES]   # one seed, both settings, all τ (Colab, Drive mounted)
  python sweep.py --selfcheck                      # synthetic data, CPU, a few seconds
JSON_OVERRIDES updates the config, e.g. '{"rounds":2,"max_train":5000,"max_eval":1000,"taus":[0.3]}'.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / 'parallel_5seeds_r10'
sys.path.insert(0, str(MAIN))
import fl_parallel_worker as W  # noqa: E402

TAUS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8]


def sweep(seed, cfg, root, data, taus=TAUS):
    results = []
    for setting in cfg['settings']:
        parts = W.partition(data[1], data[2], cfg['clients'], setting, seed)
        for tau in taus:
            c = dict(cfg, tau=tau)
            a = W.run_one(c, seed, setting, 'adaptive', data, parts, root)
            # Same matched-k rule as the original train_seed.
            k = round(np.mean([r['k'] for r in a['clients']]))
            results += [a, W.run_one(c, seed, setting, 'matched', data, parts, root, k)]
    return results


def selfcheck():
    import tempfile
    import torch
    from torch.utils.data import TensorDataset
    W.require_drive = lambda: None  # atomic_json refuses to write without Drive
    W.seed_all(1)
    ds = TensorDataset(torch.randn(20, 1, 28, 28), torch.arange(20) % 10)
    ids = np.arange(20)
    data = (ds, ids, ids % 10, ds, ds)
    cfg = dict(json.loads((MAIN / 'config.json').read_text()), rounds=3, batch_size=4, settings=['iid'])
    with tempfile.TemporaryDirectory() as tmp:
        adaptive_low, _, adaptive_high, matched_high = sweep(1, cfg, tmp, data, taus=[-1.0, 2.0])
        d = adaptive_low['dimension']
        ks = lambda r, t: {c['k'] for c in r['clients'] if c['round'] == t}
        assert ks(adaptive_low, 1) == ks(adaptive_high, 1) == {math.ceil(.2 * d)}  # no g_{t-1} yet
        assert ks(adaptive_low, 3) == {math.ceil(.1 * d)}   # s >= -1 always -> low rate
        assert ks(adaptive_high, 3) == {math.ceil(.3 * d)}  # s < 2 always -> high rate
        assert ks(matched_high, 2) == {round(np.mean([c['k'] for c in adaptive_high['clients']]))}
        assert adaptive_low['spec']['cfg']['tau'] == -1.0
        again = sweep(1, cfg, tmp, data, taus=[-1.0, 2.0])  # finished runs are reused
        assert again[0] == adaptive_low
    print('Self-check passed (synthetic data, not results).')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selfcheck']:
        selfcheck()
        sys.exit()
    seed, root = int(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads((MAIN / 'config.json').read_text())
    extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    taus = extra.pop('taus', TAUS)
    cfg.update(extra)
    W.require_drive()
    root.mkdir(parents=True, exist_ok=True)
    sweep(seed, cfg, root, W.load_data(cfg, seed), taus)
    print(f'COMPLETE seed={seed}', flush=True)
