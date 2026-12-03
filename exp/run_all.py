"""Runs fastText + neural models on ASTD (5 seeds) and every model family on the
pooled Egyptian ArSarcasm-v2 subset (stratified 5-fold CV), plus the official
ArSarcasm-v2 split for the distribution-shift analysis."""
import sys, os, time, json, itertools
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split
from sklearn.metrics import f1_score
from common import *
from models_nn import FastTextModel, TorchModel
import run_classical as RC

MODELS = os.path.join(ROOT, 'models'); os.makedirs(MODELS, exist_ok=True)
FT_GRID = [(lr, ep) for lr in (0.1, 0.5) for ep in (10, 25)]
NN = ['BiLSTM', 'CNN', 'Transformer-tiny']
CLS = list(RC.GRID)

def mf1(y, p, labels): return f1_score(y, p, labels=labels, average='macro')

def fit_fasttext(sub, Xtr, ytr, Xva, yva, labels, seed):
    best = None
    for lr, ep in FT_GRID:
        m = FastTextModel(sub, lr, ep).fit(Xtr, ytr, seed=seed); f = mf1(yva, m.predict(Xva), labels)
        if best is None or f > best[0]: best = (f, lr, ep)
    t0 = time.perf_counter(); m = FastTextModel(sub, best[1], best[2]).fit(Xtr, ytr, seed=seed); tt = time.perf_counter() - t0
    return m, {'val_macro_f1': best[0], 'hparam': [best[1], best[2]], 'train_time_s': tt}

def fit_classical(name, Xtr, ytr, Xva, yva, labels):
    best = None
    for h in RC.GRID[name]:
        f = mf1(yva, RC.build(name, h).fit(Xtr, ytr).predict(Xva), labels)
        if best is None or f > best[0]: best = (f, h)
    t0 = time.perf_counter(); m = RC.build(name, best[1]).fit(Xtr, ytr); tt = time.perf_counter() - t0
    return m, {'val_macro_f1': best[0], 'hparam': best[1], 'train_time_s': tt}

def fit_nn(arch, Xtr, ytr, Xva, yva, seed):
    t0 = time.perf_counter(); m = TorchModel(arch).fit(Xtr, ytr, Xva, yva, seed=seed); tt = time.perf_counter() - t0
    return m, {'val_macro_f1': m.val_f1, 'best_epoch': m.best_epoch, 'train_time_s': tt}

def fit_any(name, Xtr, ytr, Xva, yva, labels, seed):
    if name in CLS: return fit_classical(name, Xtr, ytr, Xva, yva, labels)
    if name.startswith('fastText'): return fit_fasttext(name == 'fastText-subword', Xtr, ytr, Xva, yva, labels, seed)
    return fit_nn(name, Xtr, ytr, Xva, yva, seed)

def astd_seeds():
    ds = load_astd(); labels = labels_of(ds); P = lambda xs: [preprocess(x) for x in xs]
    Xtr, ytr = P(ds['train'][0]), ds['train'][1]; Xva, yva = P(ds['val'][0]), ds['val'][1]; Xte, yte = P(ds['test'][0]), ds['test'][1]
    res = {}
    for name in ['fastText-word', 'fastText-subword'] + NN:
        runs = []
        for seed in range(5):
            m, info = fit_any(name, Xtr, ytr, Xva, yva, labels, seed)
            pred = m.predict(Xte); r = scores(yte, pred, labels); r.update(info); r['seed'] = seed; runs.append(r)
            if seed == 0:
                ext = '.bin' if name.startswith('fastText') else '.pt'
                m.save(os.path.join(MODELS, f'astd__{name}{ext}'))
                np.save(os.path.join(RES, f'pred__astd__{name}.npy'), np.array(pred, dtype=object), allow_pickle=True)
                runs[-1]['ci95'] = bootstrap_ci(yte, pred, labels)
            print('astd', name, seed, f"val={info['val_macro_f1']:.4f} test={r['macro_f1']:.4f} t={info['train_time_s']:.1f}s", flush=True)
        res[name] = runs
    save_json(res, 'neural__astd.json')

def arsar_cv():
    ds = load_arsarcasm_egy(); labels = labels_of(ds)
    X = [preprocess(x) for x in ds['train'][0] + ds['val'][0] + ds['test'][0]]
    y = np.array(ds['train'][1] + ds['val'][1] + ds['test'][1])
    # sarcasm flags for pooled data (train/val flags from the csv)
    import pandas as pd
    tr = pd.read_csv(os.path.join(DATA, 'arsarcasm/ArSarcasm-v2/training_data.csv')); tr = tr[tr.dialect == 'egypt'].reset_index(drop=True)
    # reconstruct same val split as loader to align flags
    rng = np.random.RandomState(13); val_idx = []
    for lab, grp in tr.groupby('sentiment'):
        k = int(round(len(grp) * 0.1)); val_idx += list(rng.choice(grp.index.values, k, replace=False))
    trn_flags = [str(s).upper() == 'TRUE' for s in tr.drop(index=val_idx).sarcasm]
    val_flags = [str(s).upper() == 'TRUE' for s in tr.loc[sorted(val_idx)].sarcasm]
    sar = np.array(trn_flags + val_flags + ds['test_sarcasm'])
    assert len(sar) == len(y)
    X = np.array(X, dtype=object)
    # group identical tweets (after normalization) so that duplicates never cross folds
    _, groups = np.unique(X.astype(str), return_inverse=True)
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    names = CLS + ['fastText-word', 'fastText-subword'] + NN
    res = {n: {'folds': [], 'oof': [None] * len(y)} for n in names}
    for k, (tri, tei) in enumerate(skf.split(X, y, groups)):
        inner = StratifiedGroupKFold(10, shuffle=True, random_state=k)
        ai, vi = next(inner.split(X[tri], y[tri], groups[tri])); a, v = tri[ai], tri[vi]
        for name in names:
            m, info = fit_any(name, list(X[a]), list(y[a]), list(X[v]), list(y[v]), labels, seed=k)
            pred = m.predict(list(X[tei])); r = scores(y[tei], pred, labels); r.update(info); res[name]['folds'].append(r)
            for i, p in zip(tei, pred): res[name]['oof'][i] = p
            print('cv', k, name, f"test={r['macro_f1']:.4f}", flush=True)
    for name in names:
        oof = np.array(res[name]['oof'])
        res[name]['mean_macro_f1'] = float(np.mean([f['macro_f1'] for f in res[name]['folds']]))
        res[name]['std_macro_f1'] = float(np.std([f['macro_f1'] for f in res[name]['folds']]))
        res[name]['mean_acc'] = float(np.mean([f['acc'] for f in res[name]['folds']]))
        res[name]['oof_scores'] = scores(y, oof, labels)
        res[name]['sarcastic_macro_f1'] = scores(y[sar], oof[sar], labels)['macro_f1']
        res[name]['non_sarcastic_macro_f1'] = scores(y[~sar], oof[~sar], labels)['macro_f1']
        res[name]['sarcastic_acc'] = scores(y[sar], oof[sar], labels)['acc']
        res[name]['non_sarcastic_acc'] = scores(y[~sar], oof[~sar], labels)['acc']
        res[name]['oof'] = list(map(str, oof))
    res['_meta'] = {'n': int(len(y)), 'n_sarcastic': int(sar.sum()), 'labels': labels, 'cv': 'StratifiedGroupKFold(5), groups = identical normalized text',
                    'class_counts': {l: int((y == l).sum()) for l in labels},
                    'sent_by_sarcasm': {str(s): {l: int(((y == l) & (sar == s)).sum()) for l in labels} for s in (True, False)}}
    np.save(os.path.join(RES, 'arsar_pooled_y.npy'), y); np.save(os.path.join(RES, 'arsar_pooled_sar.npy'), sar)
    np.save(os.path.join(RES, 'arsar_pooled_X.npy'), X, allow_pickle=True)
    save_json(res, 'cv__arsar_egy.json')

def arsar_official():
    ds = load_arsarcasm_egy(); labels = labels_of(ds); P = lambda xs: [preprocess(x) for x in xs]
    Xtr, ytr = P(ds['train'][0]), ds['train'][1]; Xva, yva = P(ds['val'][0]), ds['val'][1]; Xte, yte = P(ds['test'][0]), ds['test'][1]
    res = {}
    for name in CLS + ['fastText-word', 'fastText-subword'] + NN:
        m, info = fit_any(name, Xtr, ytr, Xva, yva, labels, 0)
        pred = m.predict(Xte); r = scores(yte, pred, labels); r.update(info)
        np.save(os.path.join(RES, f'pred_official__arsar_egy__{name}.npy'), np.array(pred, dtype=object), allow_pickle=True)
        r['ci95'] = bootstrap_ci(yte, pred, labels)
        r['val_pred_macro_f1'] = float(mf1(yva, m.predict(Xva), labels))
        r['f1_pn'] = (r['per_class_f1']['POS'] + r['per_class_f1']['NEG']) / 2
        res[name] = r; print('official', name, f"val={r['val_pred_macro_f1']:.4f} test={r['macro_f1']:.4f}", flush=True)
    res['_meta'] = {'train': {l: ytr.count(l) for l in labels}, 'test': {l: yte.count(l) for l in labels}}
    save_json(res, 'official__arsar_egy.json')

if __name__ == '__main__':
    {'astd': astd_seeds, 'cv': arsar_cv, 'official': arsar_official}[sys.argv[1]]()
