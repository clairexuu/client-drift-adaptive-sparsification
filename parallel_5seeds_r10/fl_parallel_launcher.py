import os, sys, json, time, subprocess
from pathlib import Path
import pandas as pd
from google.colab import files
from IPython.display import display, clear_output

SEEDS = [256, 512, 1024, 2048, 4096]
FULL = dict(clients=5, rounds=10, local_epochs=1, batch_size=64, lr=0.03,
            low_rate=0.10, high_rate=0.30, default_rate=0.20, tau=0.5,
            seeds=SEEDS, settings=['iid', 'noniid'], max_train=None, max_eval=None)
ROOT = Path(OUTPUT_ROOT) / 'parallel_5seeds_r10'
if not os.path.ismount('/content/drive'):
    raise RuntimeError('请先运行第 2 节，成功挂载 Google Drive。')
if not ROOT.resolve().is_relative_to(Path('/content/drive/MyDrive')):
    raise RuntimeError('OUTPUT_ROOT 必须位于 /content/drive/MyDrive 下。')
ROOT.mkdir(parents=True, exist_ok=True)

WORKER = Path('/content/fl_parallel_worker.py')
if not WORKER.exists():
    uploaded = files.upload()
    WORKER.write_bytes(uploaded['fl_parallel_worker.py'])
config = ROOT / 'config.json'
config.write_text(json.dumps(FULL, indent=2))
load_data(FULL, SEEDS[0])  # 先下载数据，避免进程同时下载

def collect():
    rows = []
    for seed in SEEDS:
        p = ROOT / f'seed_{seed}' / 'all_results.json'
        if p.exists():
            rows.extend(r for r in json.loads(p.read_text())
                        if r['spec']['cfg'] == FULL)
    return rows

def save_results(rows):
    if not os.path.ismount('/content/drive'):
        raise RuntimeError('Google Drive 已断开。')
    p = ROOT / 'all_results.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, indent=2))
    tmp.replace(p)

jobs, logs = {}, []
try:
    for seed in SEEDS:
        folder = ROOT / f'seed_{seed}'
        folder.mkdir(exist_ok=True)
        log = (folder / 'worker.log').open('a')
        logs.append(log)
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        jobs[seed] = subprocess.Popen(
            [sys.executable, '-u', str(WORKER), str(config), str(seed), str(folder)],
            stdout=log, stderr=subprocess.STDOUT, env=env)
    while True:
        full_results = collect()
        save_results(full_results)
        status = []
        for seed, proc in jobs.items():
            code = proc.poll()
            if code is not None and code != 0:
                tail = (ROOT / f'seed_{seed}' / 'worker.log').read_text()[-4000:]
                raise RuntimeError(f'seed={seed} 失败，日志：\n{tail}')
            done = sum(r['spec']['seed'] == seed for r in full_results)
            status.append(dict(seed=seed, completed=f'{done}/10',
                               status='完成' if code == 0 else '训练中'))
        clear_output(wait=True)
        display(pd.DataFrame(status))
        if all(p.poll() == 0 for p in jobs.values()):
            break
        time.sleep(15)
finally:
    for p in jobs.values():
        if p.poll() is None:
            p.terminate()
    for p in jobs.values():
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    for log in logs:
        log.close()

full_results = collect()
assert len(full_results) == 50, f'只完成 {len(full_results)}/50 次实验'
save_results(full_results)
full_summary = report(full_results, ROOT)
table = full_summary.groupby(['setting', 'method']).agg(
    n_seeds=('seed', 'nunique'), test_mean=('test_accuracy', 'mean'),
    test_std=('test_accuracy', 'std'), uplink_mean=('uplink_bytes', 'mean'),
    downlink_mean=('downlink_bytes', 'mean'), total_mean=('total_bytes', 'mean'))
table.to_csv(ROOT / 'table_mean_std.csv')
display(table)
print('结果已保存：', ROOT)
