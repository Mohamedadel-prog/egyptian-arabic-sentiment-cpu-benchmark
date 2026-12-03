import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from common import *
import run_classical as RC
ds = load_arsarcasm_egy(); labels = labels_of(ds)
raw = np.array(ds['train'][0] + ds['val'][0] + ds['test'][0], dtype=object)
y = np.array(ds['train'][1] + ds['val'][1] + ds['test'][1])
skf = StratifiedGroupKFold(5, shuffle=True, random_state=42)
_, groups = np.unique(np.array([preprocess(x) for x in raw], dtype=object).astype(str), return_inverse=True)
out = {}
for lv in LEVELS:
    X = np.array([preprocess(x, lv) for x in raw], dtype=object)
    for name in ('SVM-word', 'SVM-char'):
        fs = []
        for k, (tri, tei) in enumerate(skf.split(X, y, groups)):
            inner = StratifiedGroupKFold(10, shuffle=True, random_state=k)
            ai, vi = next(inner.split(X[tri], y[tri], groups[tri])); a, v = tri[ai], tri[vi]
            best = max(RC.GRID[name], key=lambda h: f1_score(y[v], RC.build(name, h).fit(list(X[a]), y[a]).predict(list(X[v])), labels=labels, average='macro'))
            m = RC.build(name, best).fit(list(X[a]), y[a])
            fs.append(f1_score(y[tei], m.predict(list(X[tei])), labels=labels, average='macro'))
        out[f'{lv}|{name}'] = {'mean': float(np.mean(fs)), 'std': float(np.std(fs))}
        print(lv, name, round(np.mean(fs), 4), round(np.std(fs), 4), flush=True)
save_json(out, 'ablation_cv.json')
