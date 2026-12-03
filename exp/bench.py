"""CPU efficiency benchmark for one saved ASTD model, run in a fresh process.
Single-thread inference. Reports on-disk model size, memory added by loading the
model, peak resident memory, per-tweet latency (batch = 1, including
preprocessing and tokenization/vectorization) and batch throughput.
Sizes and memory are reported in MiB (2**20 bytes)."""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import time, json, gc, platform
import numpy as np, psutil, joblib
import torch; torch.set_num_threads(1)
import fasttext
from common import *
from models_nn import load_torch, FastTextModel

def cpu_name():
    try:
        for l in open('/proc/cpuinfo'):
            if l.startswith('model name'): return l.split(':', 1)[1].strip()
    except OSError: pass
    return platform.processor() or platform.machine()

def peak_rss_bytes(proc):
    try:
        import resource  # POSIX only
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r if sys.platform == 'darwin' else r * 1024
    except ImportError:
        mi = proc.memory_info()
        return getattr(mi, 'peak_wset', mi.rss)  # Windows peak working set

name = sys.argv[1]
MODELS = os.path.join(ROOT, 'models')
ds = load_astd(); labels = labels_of(ds)
Xraw, y = ds['test'][0], ds['test'][1]
proc = psutil.Process()
gc.collect(); rss0 = proc.memory_info().rss

if name.startswith('fastText'):
    path = os.path.join(MODELS, f'astd__{name}.ftz' if name.endswith('-q') else f'astd__{name}.bin')
    m = FastTextModel(); m.m = fasttext.load_model(path)
elif name in ('BiLSTM', 'CNN', 'Transformer-tiny'):
    path = os.path.join(MODELS, f'astd__{name}.pt'); m = load_torch(path)
else:
    path = os.path.join(MODELS, f'astd__{name}.joblib'); m = joblib.load(path)
size = os.path.getsize(path)

predict = lambda xs: list(m.predict([preprocess(x) for x in xs]))
predict(Xraw[:10])  # warm-up
gc.collect(); rss1 = proc.memory_info().rss

lat = []
for rep in range(3):
    ts = []
    for x in Xraw[:500]:
        t0 = time.perf_counter(); predict([x]); ts.append((time.perf_counter() - t0) * 1000)
    lat.append(ts)
lat = np.array(lat)
tp = []
for rep in range(3):
    t0 = time.perf_counter(); pred = predict(Xraw); tp.append(len(Xraw) / (time.perf_counter() - t0))
out = {'model': name, 'file': os.path.basename(path), 'size_bytes': size, 'size_mib': size / 2**20,
       'load_mem_mib': (rss1 - rss0) / 2**20, 'peak_rss_mib': peak_rss_bytes(proc) / 2**20, 'base_rss_mib': rss0 / 2**20,
       'lat_median_ms': float(np.median(np.median(lat, 1))), 'lat_p95_ms': float(np.median(np.percentile(lat, 95, axis=1))),
       'throughput_tps': float(max(tp)), 'macro_f1': scores(y, pred, labels)['macro_f1'],
       'cpu': cpu_name(), 'threads': 1, 'python': platform.python_version(), 'os': platform.platform()}
if name in ('BiLSTM', 'CNN', 'Transformer-tiny'): out['params'] = int(sum(p.numel() for p in m.net.parameters()))
print(json.dumps(out))
