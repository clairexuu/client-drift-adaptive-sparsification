# 实验代码索引

两个原始实验目录**不要改动**（结果已归档，后续脚本按相对路径 `../parallel_5seeds_r10/` 读取）。新实验另开目录。

## 1. 原始主实验 — `parallel_5seeds_r10/`

Fashion-MNIST · SmallCNN (d=105,866) · 5 clients · 10 rounds · seeds 256/512/1024/2048/4096 · IID + non-IID
配置见 `config.json`（lr=0.03，low/high/default = 10%/30%/20%，τ=0.5）。

| 文件 | 作用 |
|---|---|
| `../CS260D_Client_Drift_Adaptive_Sparsification.ipynb` | **主实验 Colab 入口**（见下） |
| `fl_parallel_worker.py` | 核心 FL：划分、余弦相似度、Top-k + error feedback 编码、`run_one`、`train_seed` |
| `fl_parallel_launcher.py` | 在 notebook 内 `exec`，每个 seed 起一个 worker 进程并汇总 |
| `summary.csv` / `curves.csv` / `clients.csv` / `table_mean_std.csv` / `all_results.json` | 汇总结果 |
| `seed_*/<setting>_seed<S>_<method>_<hash>/` | 单次运行的 `result.json` / `progress.json` / `checkpoint.pt` |

方法：`adaptive`、`dense`、`fixed10`、`fixed30`、`matched`（常数 k = adaptive 的平均 k）。

### Notebook 做什么
1. 打印环境（T4、PyTorch 版本）。
2. 挂载 Drive，结果写到 `MyDrive/CS260D_Client_Drift_FL/results_v2`。
3. 内联一份**早期单进程版** worker（多了 `run_suite`/`report`，少了 Drive 检查）。
4. `self_check()`：在合成数据上断言编码字节数、相似度、划分、断点续跑。
5. Pilot（2 rounds、子集，默认关闭）。
6. **正式实验**：上传 `fl_parallel_worker.py` + `fl_parallel_launcher.py`，执行 launcher → 产出本目录。
7. 可选：打包下载结果。

注意：launcher 依赖 notebook 里的全局变量 `OUTPUT_ROOT` 和 `load_data`，不能单独运行。

## 2. 原始消融实验 — `adaptive_budget_code/`

问题：给定相同的每轮总预算，按相似度分配 quota 本身有没有用？

| 文件 | 作用 |
|---|---|
| `fl_parallel_worker.py` | 主实验 worker 的扩展版：`allocate`、`reweight`、`budget`、可配 `data_root` |
| `run_budget_experiments.py` | CLI 入口；`--comparison original/ranking/fixed30`，`--cache-reference` |
| `colab_fixed30_seeds.ipynb` | Colab 上跑 non-IID fixed30，15 seeds |
| `baseline.json` | 主实验归档的 adaptive 每客户端每轮 k（`original`/`ranking` 用） |
| `paper_stats.py` | 配对 t / Wilcoxon / 符号检验；主实验最后 3 轮均值 |
| `plot_budget_ablation.py` | → `v2/Experiments_plots/allocation_accuracy_v2.png` |
| `cached_downlink.py` | 不重训，按缓存 g_{t-1} 重算下行 → `output/cached_downlink.csv`、根目录 `Experiments_plots/communication_breakdown_v2.png` |
| `output/{noniid_cpu, iid_rank_cpu, noniid_fixed30_cpu, noniid_fixed30_colab}/` | 结果 |

方法：`replay_adaptive`、`reverse_matched`、`uniform_matched`、`rank_adaptive`、`rank_reverse`、`reweight_high`（仅 fixed30）。

## 3. τ sweep（主实验拓展）— `tau_sweep/`

τ ∈ {0.0,…,0.8}（0.5 复用原结果），每个 τ 跑 `adaptive` + `matched`，5 seeds × IID/non-IID，共 160 runs。
只读复用 `parallel_5seeds_r10/` 的 worker 与 config。入口 `colab_tau_sweep.ipynb`，详见 `tau_sweep/README.md`。

### 结果（2026-12-03 跑完，160/160）

`analyze.py` 的输出（`runs.csv`/`table.csv`/`paired.csv`/`accuracy_vs_uplink.png`）已从 Drive 拷到本地 `tau_sweep/`。各 run 的原始数据 `output/seed_*/` 只在 Drive 上。
下表是 `paired.csv`：adaptive − matched 的最终测试准确率，按 seed 配对，n=5。
`high_share` = 以 30% 发送的 client-round 占比（s < τ）；`mixed_rounds` = 每个 run 9 个打分轮中，client 额度不一样的轮数。

| setting | τ | test_diff_mean | std | adaptive_wins | last3_diff | high_share | mixed_rounds |
|---|---|---|---|---|---|---|---|
| iid | 0.0–0.5 | +0.00014 | 0.00064 | 3/5 | +0.00008 | 0.00 | 0.0 |
| iid | 0.6 | +0.00030 | 0.00041 | 3/5 | −0.00029 | 0.31 | 1.0 |
| iid | 0.7 | +0.00036 | 0.00043 | 4/5 | +0.00005 | 0.59 | 1.2 |
| iid | 0.8 | −0.00004 | 0.00049 | 1/5 | −0.00016 | 0.87 | 1.6 |
| noniid | 0.0 | −0.03352 | 0.02855 | 1/5 | −0.05541 | 0.23 | 4.8 |
| noniid | 0.1 | −0.05046 | 0.03816 | 0/5 | −0.03683 | 0.39 | 6.8 |
| noniid | 0.2 | −0.00598 | 0.04278 | 4/5 | −0.02240 | 0.61 | 8.4 |
| noniid | 0.3 | −0.00818 | 0.02423 | 3/5 | −0.02708 | 0.74 | 7.6 |
| noniid | 0.4 | −0.00478 | 0.02981 | 2/5 | −0.02696 | 0.90 | 4.2 |
| noniid | 0.5 | −0.00262 | 0.02808 | 3/5 | −0.00412 | 0.98 | 1.0 |
| noniid | 0.6–0.8 | +0.00926 | 0.01575 | 4/5 | +0.00081 | 1.00 | 0.0 |

结论：
- **在任何 τ 下，adaptive 都没有稳定优于同上行量的 matched。** 在测试的 τ 范围内，相似度分配本身没有带来收益。
- **IID 下 adaptive 基本不起作用。** τ ≤ 0.5 时没有 client 低于阈值，结果等价于 fixed10。τ ≥ 0.6 时只有约 1.5 轮出现额度不同，差异小于 0.0005，在噪声范围内。
- **non-IID 下，只要 adaptive 真的在区分 client（τ 0.0–0.4，mixed_rounds 4–8），它都输给 matched。** τ=0.1 时 0/5 胜，平均低 5 个点；τ=0.0 时低 3.4 个点。也就是说，给"漂移"的 client 更多额度、给其他 client 更少，不如所有 client 平均分配同样的总预算。这和 `adaptive_budget_code/` 消融实验问的是同一个问题，可以对照着看。
- **non-IID τ ≥ 0.6 的 +0.009 不算 adaptive 的收益。** 这时所有 client 都发 30%，退化成 fixed30。0.6–0.8 三行完全相同，t ≈ 1.3，不显著。剩下的差异可能来自第 1 轮：adaptive 第 1 轮还没有相似度，用默认的 20%；matched 每轮都用平均 k。
- 两端的退化与 README 的预期一致（IID τ ≤ 0.5 ≈ fixed10，non-IID τ ≥ 0.6 ≈ fixed30），说明 sweep 本身没有跑错。

### 运行记录
- 中途 Colab 账号的 GPU 额度用完，runtime 被回收，当时完成了 104/160。之后换了另一个 Google 账号，通过共享文件夹并添加到 MyDrive 的快捷方式，继续跑完剩下的部分。
- runtime 重置后，除了第 1、4 节，**还要重新运行第 2 节**：`/content/fashion_mnist` 会被清空。notebook 开头只写了第 1、4 节，这一点不全。
- Drive 上的 notebook 里，`REPO` 路径是 `MyDrive/client-drift-adaptive-sparsification`，和本地副本不一样。

## 4. Label skew（Dirichlet α）— `label_skew/`

问题：label skew 程度不同时，相似度分配是否有用？τ sweep 只覆盖了最极端的 2-shard 划分，所以这里把 skew 程度作为连续变量来扫。
另外，固定 τ 的含义会随 skew 程度变化（同样 τ=0.5，IID 下没有 client 低于阈值，2-shard 下几乎全部低于阈值），所以同时跑一个预算固定的分位数规则作对照。

- 划分：对每个类别，按 Dir(α) 抽出的比例把该类样本分给 5 个 client；如果有 client 少于 500 个样本，就重新抽。α ∈ {0.1, 0.3, 1, 10}；IID 和 2-shard 两端直接复用主实验的结果。
- 方法：`adaptive`（τ=0.5）、`matched`、`quantile`（每轮相似度最低的 2 个 client 用 30%，其余用 10%，每轮预算恒为 18%）、`quantile_matched`、`fixed10`、`fixed30`。
- 参数沿用 `config.json`：5 seeds、10 rounds，共 4×6×5 = 120 runs，T4 上约 4.5 小时。
- `sweep.py` 只读复用主实验的 worker。它有自己的 `run_one`，因为分位数规则要在所有 client 训练完之后才能决定额度；self-check 断言 adaptive/matched/fixed 三种方法的结果和原 worker 逐位一致。
- 入口是 `colab_label_skew.ipynb`，详见 `label_skew/README.md`。

### 结果（2026-12-04 跑完，120/120）

`analyze.py` 的输出（`runs.csv`/`table.csv`/`paired.csv`/`similarity.csv`/`label_skew.png`）已从 Drive 拷到本地 `label_skew/`。各 run 的原始数据 `output/seed_*/` 只在 Drive 上。
2-shard 和 IID 两端是主实验的结果（没有 quantile）。
下表来自 `paired.csv`：规则 − 对应 matched 的最终测试准确率，按 seed 配对，n=5。
`below_tau` 来自 `similarity.csv`，是 s < 0.5 的 client-round 占比；`mixed` 是 9 个打分轮中 client 额度不一样的轮数。

| 划分 | below_tau | adaptive − matched | wins | mixed | quantile − q_matched | wins |
|---|---|---|---|---|---|---|
| 2-shard | 0.98 | −0.0026 | 3/5 | 1.0 | — | — |
| α=0.1 | 0.81 | **−0.0230** | 1/5 | 6.2 | −0.0001 | 3/5 |
| α=0.3 | 0.69 | −0.0057 | 2/5 | 6.8 | +0.0002 | 2/5 |
| α=1 | 0.40 | −0.0006 | 2/5 | 6.4 | −0.0005 | 1/5 |
| α=10 | 0.13 | +0.0009 | 4/5 | 2.0 | −0.0011 | 2/5 |
| IID | 0.00 | +0.0001 | 3/5 | 0.0 | — | — |

结论：
- **固定 τ 的含义确实随 skew 变化。** s 的中位数从 0.18（2-shard）单调升到 0.63（IID），低于 τ=0.5 的比例从 98% 降到 0%。所以在两端，adaptive 几乎不区分 client。
- **adaptive 在任何 skew 下都没有稳定优于 matched。** 它真正在区分 client 的 α=0.1/0.3（mixed 6–7 轮），恰恰是它输得最多的地方（α=0.1 低 2.3 个点，1/5 胜）。这和 τ sweep 的结论一致。
- **分位数规则每轮都在区分 client（mixed=9），但和 quantile_matched 没有差别。** 所有 |diff| ≤ 0.0011，胜场 1–3/5。换成预算固定、含义不随 skew 变化的规则，也没有带来收益。
- **上行预算本身对准确率影响也很小。** 10 轮内 fixed10 和 fixed30 只差 0.2–0.6 个点（α=0.1：0.750 vs 0.756），所以不管怎么分配，可提升的空间都很小。这是对整个负结果的一个重要限定：结论只适用于这个 10 轮、5 client 的设置。

### 运行记录
- 第一个账号（clairexu414）跑到 35/120 时 GPU 额度用完。之后换到另一个账号（Colab `authuser=1`），重新运行第 1、2、4 节，未完成的 run 从 checkpoint 续跑。
- 中途浏览器因为长时间不活动断开过一次（80/120）。点"重新连接"后还是同一个 runtime，worker 仍在跑，所以只重跑了第 5 节，没有重跑第 4 节。
- 在新账号里打开共享的 notebook 时，Colab 会弹出"此笔记本并非由 Google 创建"的警告，需要点"仍然运行"。

## 5. 作图 / 论文

- `v2/make_figures_v2.py`：读主实验 csv → `v2/Experiments_plots/*_v2.png`（论文 v2 用）。
- `v1/`、`v2/`：论文、slides、讲稿。
- 根目录 `Experiments_plots/`：v1 旧图 + `cached_downlink.py` 的输出。
- `adaptive_budget_code.zip`：消融代码的打包副本。

## 依赖关系

```
parallel_5seeds_r10/  ──(summary/curves/table/all_results)──▶ v2/make_figures_v2.py
        │                                                  ├─▶ adaptive_budget_code/paper_stats.py
        │                                                  ├─▶ adaptive_budget_code/plot_budget_ablation.py
        │                                                  └─▶ adaptive_budget_code/cached_downlink.py
        └─(adaptive client k 存档)─▶ adaptive_budget_code/baseline.json ─▶ run_budget_experiments.py
```
