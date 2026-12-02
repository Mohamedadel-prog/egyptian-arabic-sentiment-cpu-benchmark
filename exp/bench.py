"""CPU efficiency benchmark for one saved ASTD model, run in a fresh process.
Single-thread inference; reports load memory, peak memory, model size,
per-tweet latency (batch=1) and batch throughput."""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'
import time, json, pickle, resource, gc
import numpy as np, psutil, joblib
import torch; torch.set_num_threads(1)
import fasttext
from common import *
from models_nn import load_torch, FastTextModel
import sklearn

name = sys.argv[1]
MODELS = os.path.join(ROOT, 'models')
ds = load_astd(); labels = labels_of(ds)
Xraw, y = ds['test'][0], ds['test'][1]
proc = psutil.Process()
gc.collect(); rss0 = proc.memory_info().rss

if name.startswith('fastText'):
    base = name.replace('-q', '')
    ftm = fasttext.load_model(os.path.join(MODELS, f'astd__{base}.bin'))
    if name.endswith('-q'):
        ftm.quantize(qnorm=True, cutoff=0, retrain=False)
        path = os.path.join(MODELS, f'astd__{name}.ftz'); ftm.save_model(path)
    else:
        path = os.path.join(MODELS, f'astd__{base}.bin')
    m = FastTextModel(); m.m = ftm
    size = os.path.getsize(path)
elif name in ('BiLSTM', 'CNN', 'Transformer-tiny'):
    path = os.path.join(MODELS, f'astd__{name}.pt'); m = load_torch(path); size = os.path.getsize(path)
    params = sum(p.numel() for p in m.net.parameters())
else:
    m = joblib.load(os.path.join(MODELS, f'astd__{name}.joblib')); size = len(pickle.dumps(m, protocol=4))

predict = lambda xs: list(m.predict([preprocess(x) for x in xs]))
predict(Xraw[:10])  # warm-up
gc.collect(); rss1 = proc.memory_info().rss

# batch=1 latency on the first 500 test tweets (repeated 3x, median of medians)
lat = []
for rep in range(3):
    ts = []
    for x in Xraw[:500]:
        t0 = time.perf_counter(); predict([x]); ts.append((time.perf_counter() - t0) * 1000)
    lat.append(ts)
lat = np.array(lat)
# throughput: whole test set in one call, best of 3
tp = []
for rep in range(3):
    t0 = time.perf_counter(); pred = predict(Xraw); tp.append(len(Xraw) / (time.perf_counter() - t0))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
out = {'model': name, 'size_bytes': size, 'load_mem_mb': (rss1 - rss0) / 2**20, 'peak_rss_mb': peak / 2**20,
       'base_rss_mb': rss0 / 2**20,
       'lat_median_ms': float(np.median(np.median(lat, 1))), 'lat_p95_ms': float(np.median(np.percentile(lat, 95, axis=1))),
       'throughput_tps': float(max(tp)), 'macro_f1': scores(y, pred, labels)['macro_f1']}
if name in ('BiLSTM', 'CNN', 'Transformer-tiny'): out['params'] = int(params)
print(json.dumps(out))
