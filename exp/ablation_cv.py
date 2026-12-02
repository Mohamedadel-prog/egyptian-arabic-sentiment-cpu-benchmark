import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score
from common import *
import run_classical as RC
ds = load_arsarcasm_egy(); labels = labels_of(ds)
raw = np.array(ds['train'][0] + ds['val'][0] + ds['test'][0], dtype=object)
y = np.array(ds['train'][1] + ds['val'][1] + ds['test'][1])
skf = StratifiedKFold(5, shuffle=True, random_state=42)
out = {}
for lv in LEVELS:
    X = np.array([preprocess(x, lv) for x in raw], dtype=object)
    for name in ('SVM-word', 'SVM-char'):
        fs = []
        for k, (tri, tei) in enumerate(skf.split(X, y)):
            a, v = train_test_split(tri, test_size=0.1, stratify=y[tri], random_state=k)
            best = max(RC.GRID[name], key=lambda h: f1_score(y[v], RC.build(name, h).fit(list(X[a]), y[a]).predict(list(X[v])), labels=labels, average='macro'))
            m = RC.build(name, best).fit(list(X[a]), y[a])
            fs.append(f1_score(y[tei], m.predict(list(X[tei])), labels=labels, average='macro'))
        out[f'{lv}|{name}'] = {'mean': float(np.mean(fs)), 'std': float(np.std(fs))}
        print(lv, name, round(np.mean(fs), 4), round(np.std(fs), 4), flush=True)
save_json(out, 'ablation_cv.json')
