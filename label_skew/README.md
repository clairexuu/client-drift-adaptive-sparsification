# Label skew (Dirichlet α sweep)

Does similarity-based quota allocation help at any degree of label skew? The τ sweep showed that,
under the main experiment's 2-shard split, `adaptive` never beats a budget-matched constant k.
This sweep varies skew continuously and also replaces the fixed τ, whose meaning shifts with skew,
by a rank rule with a constant per-round budget.

Partition: for each class, its samples are split over the 5 clients with proportions ~ Dir(α);
redrawn until every client has ≥ 500 samples. α ∈ {0.1, 0.3, 1, 10}, seeds 256/512/1024/2048/4096.
At Fashion-MNIST scale a client holds about 1–5 classes above 5% at α=0.1, 3–7 at α=0.3, 5–8 at α=1,
8–10 at α=10. The 2-shard split (2 classes per client) is more skewed than α=0.1.

| Method | Quota per client and round (round 1: 20% for adaptive/quantile, no g_{t-1} yet) |
|---|---|
| `adaptive` | s < τ=0.5 → 30%, else 10% (main experiment's rule) |
| `matched` | constant k = `adaptive`'s mean k |
| `quantile` | the 2 lowest-s clients → 30%, other 3 → 10% (18% per round at every α) |
| `quantile_matched` | constant k = `quantile`'s mean k |
| `fixed10`, `fixed30` | 10%, 30% |

Everything else (5 clients, 10 rounds, lr 0.03, batch 64, 1 local epoch, Top-k + error feedback,
uplink/downlink accounting) is `../parallel_5seeds_r10/config.json` and `fl_parallel_worker.py`,
imported read-only. `sweep.py` has its own `run_one` only because the quantile rule must see all
clients' similarities before choosing quotas; its self-check asserts that for adaptive/matched/fixed
it produces bit-identical runs to the original worker.

| File | Purpose |
|---|---|
| `colab_label_skew.ipynb` | Colab entry: self-check, pilot, 5 background workers, monitor, analysis |
| `sweep.py` | `python sweep.py SEED OUT_DIR` runs one seed (4 α × 6 methods); `--selfcheck` tests on synthetic data |
| `analyze.py` | → `runs.csv`, `table.csv`, `paired.csv`, `similarity.csv`, `label_skew.png` |
| `output/seed_*/` | Run folders (`result.json`, `progress.json`, `checkpoint.pt`) and logs |

Outputs. Settings `noniid` (2-shard) and `iid` are the main experiment's runs (no quantile there).
- `paired.csv`: per setting and rule, rule − its matched constant-k final test accuracy, paired by seed
  (`rule_wins` of n), plus `high_share` (client-rounds at 30%) and `mixed_rounds` (of 9).
- `similarity.csv`: distribution of s (rounds ≥ 2) per setting and the share below τ=0.5.
- `label_skew.png`: accuracy vs. skew for all methods; boxplots of s with τ=0.5 marked.
