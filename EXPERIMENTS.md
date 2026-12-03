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

## 4. 作图 / 论文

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
