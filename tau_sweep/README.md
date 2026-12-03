# τ sweep (main-experiment extension)

Does the similarity threshold τ matter? For each τ ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8},
run `adaptive` and `matched` (constant k = adaptive's mean k, same uplink within 0.01%) on the
5 original seeds, IID and non-IID. Everything else is identical to `../parallel_5seeds_r10`
(its `config.json` and `fl_parallel_worker.py` are imported read-only; nothing there is modified).
τ=0.5 and the dense/fixed10/fixed30 baselines are reused from that folder.

| File | Purpose |
|---|---|
| `colab_tau_sweep.ipynb` | Colab entry: self-check, pilot, 5 background workers, monitor, analysis |
| `sweep.py` | `python sweep.py SEED OUT_DIR` runs one seed; `--selfcheck` tests on synthetic data |
| `analyze.py` | → `runs.csv`, `table.csv`, `paired.csv`, `accuracy_vs_uplink.png` |
| `output/seed_*/` | Run folders (`result.json`, `progress.json`, `checkpoint.pt`) and logs |

Metrics per (setting, τ):
- `high_share`: share of client-rounds (rounds ≥ 2) with s < τ, i.e. sent at 30%.
- `mixed_rounds`: rounds (of 9 per run) in which clients received different quotas.
- `test_diff_mean`, `adaptive_wins`: adaptive − matched final test accuracy, paired by seed.

Expected degenerate ends (sanity checks): IID τ ≤ 0.5 ≈ fixed10; non-IID τ ≥ 0.6 ≈ fixed30.
