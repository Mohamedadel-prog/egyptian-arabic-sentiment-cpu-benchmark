"""Additional statistics: Holm-corrected paired bootstrap tests on ASTD,
ASTD robustness to test tweets seen in training, official ArSarcasm-v2 test
CIs, and a class-controlled sarcasm analysis on the pooled CV predictions."""
import json, os, numpy as np
from sklearn.metrics import f1_score, recall_score
from common import *

ALL = ['NB-word', 'LR-word', 'SVM-word', 'LR-char', 'SVM-char', 'SVM-word+char',
       'fastText-word', 'fastText-subword', 'BiLSTM', 'CNN', 'Transformer-tiny']
out = {}

# ---------------- ASTD: paired bootstrap (two-sided) + Holm
ds = load_astd(); y = np.array(ds['test'][1]); labs = labels_of(ds)
P = {m: np.load(os.path.join(RES, f'pred__astd__{m}.npy'), allow_pickle=True).astype(str) for m in ALL}
f = lambda yy, pp: f1_score(yy, pp, labels=labs, average='macro')
best = max(ALL, key=lambda m: f(y, P[m]))
rng = np.random.RandomState(1); B = 5000; idx = [rng.randint(0, len(y), len(y)) for _ in range(B)]
raw = {}
for m in ALL:
    if m == best: continue
    d = np.array([f(y[i], P[best][i]) - f(y[i], P[m][i]) for i in idx])
    raw[m] = {'diff': float(f(y, P[best]) - f(y, P[m])), 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
              'p_two_sided': float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}
order = sorted(raw, key=lambda m: raw[m]['p_two_sided']); k = len(order); run = 0.0
for j, m in enumerate(order):  # Holm step-down adjusted p-values
    run = max(run, min(1.0, (k - j) * raw[m]['p_two_sided'])); raw[m]['p_holm'] = run
out['astd_best'] = best; out['astd_pairwise_vs_best'] = raw

# ---------------- ASTD: drop test tweets whose normalized text appears in train/val
trv = {preprocess(t) for t in ds['train'][0] + ds['val'][0]}
keep = np.array([preprocess(t) not in trv for t in ds['test'][0]])
out['astd_dedup_test'] = {'n_removed': int((~keep).sum()), 'n_kept': int(keep.sum()),
                          'macro_f1': {m: float(f(y[keep], P[m][keep])) for m in ALL},
                          'macro_f1_full': {m: float(f(y, P[m])) for m in ALL}}

# ---------------- official ArSarcasm-v2 Egyptian test: per-model bootstrap CI
e = load_arsarcasm_egy(); ye = np.array(e['test'][1]); le = labels_of(e)
off = {}
for m in ALL:
    p = os.path.join(RES, f'pred_official__arsar_egy__{m}.npy')
    if not os.path.exists(p): continue
    pr = np.load(p, allow_pickle=True).astype(str)
    off[m] = {'macro_f1': float(f1_score(ye, pr, labels=le, average='macro')), 'ci95': bootstrap_ci(ye, pr, le, n=2000)}
out['official_test_ci'] = off

# ---------------- sarcasm: per-class counts, recall, F1 and balanced accuracy
cv = json.load(open(os.path.join(RES, 'cv__arsar_egy.json')))
yy = np.load(os.path.join(RES, 'arsar_pooled_y.npy'), allow_pickle=True).astype(str)
sar = np.load(os.path.join(RES, 'arsar_pooled_sar.npy'))
sa = {'counts': {g: {l: int(((yy == l) & (sar == s)).sum()) for l in le} for g, s in (('sarcastic', True), ('non_sarcastic', False))}}
rng = np.random.RandomState(2)
for m in ALL:
    pp = np.array(cv[m]['oof']).astype(str); r = {}
    for g, s in (('sarcastic', True), ('non_sarcastic', False)):
        mask = sar == s
        rec = recall_score(yy[mask], pp[mask], labels=le, average=None, zero_division=0)
        f1c = f1_score(yy[mask], pp[mask], labels=le, average=None, zero_division=0)
        r[g] = {'recall': dict(zip(le, map(float, rec))), 'f1': dict(zip(le, map(float, f1c))), 'balanced_acc': float(rec.mean())}
    # distribution-matched: resample non-sarcastic tweets to the sarcastic class mix, 1000 times
    cnt = sa['counts']['sarcastic']; ns_idx = {l: np.where((yy == l) & ~sar)[0] for l in le}
    vals = []
    for _ in range(1000):
        ii = np.concatenate([rng.choice(ns_idx[l], cnt[l], replace=True) for l in le])
        vals.append(f1_score(yy[ii], pp[ii], labels=le, average='macro', zero_division=0))
    r['non_sarcastic_matched_macro_f1'] = {'mean': float(np.mean(vals)), 'ci95': [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
    r['sarcastic_macro_f1'] = float(f1_score(yy[sar], pp[sar], labels=le, average='macro', zero_division=0))
    sa[m] = r
out['sarcasm'] = sa
save_json(out, 'stats.json')
print('best', best)
for m, v in raw.items(): print(f"{m:18s} diff={v['diff']:.3f} p={v['p_two_sided']:.4f} holm={v['p_holm']:.4f}")
print('dedup', out['astd_dedup_test']['n_removed'], {m: round(x, 3) for m, x in out['astd_dedup_test']['macro_f1'].items()})
for m in ALL:
    s = sa[m]; print(f"{m:18s} sarc={s['sarcastic_macro_f1']:.3f} nonsarc_matched={s['non_sarcastic_matched_macro_f1']['mean']:.3f} balacc S={s['sarcastic']['balanced_acc']:.3f} NS={s['non_sarcastic']['balanced_acc']:.3f}")
