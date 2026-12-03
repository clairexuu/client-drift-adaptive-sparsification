# CS 260D · Adaptive Top-k budget allocation

This experiment reuses the team's Fashion-MNIST worker, full-run configuration,
and per-client integer budgets. The reference is the team's
[shared results folder](https://drive.google.com/drive/folders/1uN_j138kT1WWKPNooy-4-UZumXa8JBdN).
`baseline.json` keeps the original configurations, round histories, final measurements,
and the Adaptive client logs used to reproduce each reference budget.

## Run

Use Python with a compatible PyTorch and torchvision installation. A GPU is
recommended for the full runs. Run these commands from the extracted directory.
The worker downloads Fashion-MNIST into `data` if necessary.

```sh
python run_budget_experiments.py --pilot --seeds 2048 --output output/pilot
python run_budget_experiments.py --seeds 2048 1024 256 512 4096 --output output/noniid
python run_budget_experiments.py --comparison ranking --setting iid --seeds 2048 1024 256 512 4096 --output output/iid_rank
python run_budget_experiments.py --comparison fixed30 --setting noniid --seeds 2048 1024 256 512 4096 --output output/noniid_fixed30
```

The pilot uses a subset and two rounds to exercise training and byte checks.
Every formal run uses all training and evaluation data and ten rounds.
Repeat the same command and output path after an interruption to reuse finished
runs and resume incomplete ones. Use separate output paths for different hardware.

## Comparisons

The `ranking` and `fixed30` comparisons run only the uniform and two ranking
methods. The IID ranking run uses the archived Adaptive budget totals. The
fixed-budget run sets each round's total to `5 * ceil(0.30 * dimension)`
and does not use archived client quotas. Both runs use the local uniform
test accuracy as the paired control.

- `replay_adaptive` assigns the archived Adaptive quotas to their original clients.
  It measures a local control using the same hardware as the new policies.
- `reverse_matched` assigns that round's archived quota multiset in increasing
  order of cosine similarity. Undefined scores receive the default quota when
  available. Client ID breaks ties.
- `uniform_matched` divides the round's exact total quota equally up to integer rounding.
- `rank_adaptive` transfers one quarter of the mean quota, rounded down and
  clipped to valid bounds, from the highest- to the lowest-similarity client.
- `rank_reverse` uses the same quota construction and reverses the endpoint assignments.
- `reweight_high` (fixed30 only) keeps uniform quotas but moves a quarter of the mean
  aggregation weight from the lowest- to the highest-similarity client. It tests whether
  the ranking gain comes from down-weighting divergent clients rather than from quotas.

`--cache-reference` makes clients derive `g_{t-1} = w_t - w_{t-1}` from cached broadcasts,
so similarity methods add no downlink (valid under full participation). `fixed30` accepts
seeds without archived budgets. `colab_fixed30_seeds.ipynb` runs 15 seeds on Colab, and
`paper_stats.py` computes the paired tests.

All methods preserve the exact per-round encoded uplink. Similarity-based methods
use the original model-plus-reference downlink accounting. The uniform control
needs only the model broadcast. Round and client histories are in individual
`result.json` files. The paired accuracy differences, changed-round counts, and
communication costs are in `summary.csv`. `environment.json` records the runtime.
The original Colab and local runs may use different PyTorch builds and hardware.
