"""Builds LaTeX tables, figures and a facts file from the result JSONs."""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
from common import *

R = lambda n: json.load(open(os.path.join(RES, n)))
TEX = os.path.join(ROOT, 'tex'); os.makedirs(os.path.join(TEX, 'figs'), exist_ok=True)
CLS = ['NB-word', 'LR-word', 'SVM-word', 'LR-char', 'SVM-char', 'SVM-word+char']
STO = ['fastText-word', 'fastText-subword', 'BiLSTM', 'CNN', 'Transformer-tiny']
ALL = CLS + STO
FAM = {**{m: 'Sparse linear' for m in CLS}, 'fastText-word': 'fastText', 'fastText-subword': 'fastText',
       'BiLSTM': 'Neural (scratch)', 'CNN': 'Neural (scratch)', 'Transformer-tiny': 'Neural (scratch)'}
DISP = {'NB-word': 'CNB (word)', 'LR-word': 'LR (word)', 'SVM-word': 'SVM (word)', 'LR-char': 'LR (char)',
        'SVM-char': 'SVM (char)', 'SVM-word+char': 'SVM (word+char)', 'fastText-word': 'fastText (word)',
        'fastText-subword': 'fastText (subword)', 'BiLSTM': 'BiLSTM', 'CNN': 'CNN', 'Transformer-tiny': 'Tiny Transformer',
        'fastText-word-q': 'fastText (word, PQ)', 'fastText-subword-q': 'fastText (subword, PQ)'}
facts = {}
f3 = lambda x: f'{x:.3f}'
fl = lambda x: f'{x:.3f}' if x < 0.1 else f'{x:.2f}'

# ---------------- ASTD effectiveness
cl, nn = R('classical__astd.json'), R('neural__astd.json')
astd = {}
for m in CLS:
    r = cl[m]; astd[m] = dict(mf1=r['macro_f1'], sd=None, acc=r['acc'], pc=r['per_class_f1'], ci=r['ci95'])
for m in STO:
    runs = nn[m]; a = lambda k: np.mean([x[k] for x in runs])
    astd[m] = dict(mf1=a('macro_f1'), sd=float(np.std([x['macro_f1'] for x in runs])), acc=a('acc'),
                   pc={c: float(np.mean([x['per_class_f1'][c] for x in runs])) for c in runs[0]['per_class_f1']}, ci=runs[0]['ci95'])
best_astd = max(astd, key=lambda m: astd[m]['mf1'])
rows = []
for m in ALL:
    r = astd[m]; mf = f3(r['mf1']) + (f'$\\pm${r["sd"]:.3f}' if r['sd'] is not None else '')
    if m == best_astd: mf = '\\textbf{' + mf + '}'
    rows.append(f"{DISP[m]} & {mf} & [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] & {f3(r['acc'])} & {f3(r['pc']['NEG'])} & {f3(r['pc']['NEUTRAL'])} & {f3(r['pc']['OBJ'])} & {f3(r['pc']['POS'])} \\\\")
    if m in ('SVM-word+char', 'fastText-subword'): rows.append('\\midrule')
open(os.path.join(TEX, 'tab_astd.tex'), 'w').write('\n'.join(rows))
facts['astd'] = astd; facts['best_astd'] = best_astd

# seed-0 predictions (used for the confusion matrix); significance tests live in stats.py
ds = load_astd(); y = np.array(ds['test'][1]); labs = labels_of(ds)
P = {m: np.load(os.path.join(RES, f'pred__astd__{m}.npy'), allow_pickle=True).astype(str) for m in ALL}

# ---------------- ArSarcasm-Egy CV + official
cv, off = R('cv__arsar_egy.json'), R('official__arsar_egy.json')
best_cv = max(ALL, key=lambda m: cv[m]['mean_macro_f1'])
rows = []
for m in ALL:
    r = cv[m]; o = off[m]
    pn = (r['oof_scores']['per_class_f1']['POS'] + r['oof_scores']['per_class_f1']['NEG']) / 2
    mf = f"{r['mean_macro_f1']:.3f}$\\pm${r['std_macro_f1']:.3f}"
    if m == best_cv: mf = '\\textbf{' + mf + '}'
    ci = R('stats.json')['official_test_ci'][m]['ci95']
    rows.append(f"{DISP[m]} & {mf} & {f3(r['mean_acc'])} & {f3(pn)} & {f3(o['val_pred_macro_f1'])} & {f3(o['macro_f1'])} & [{ci[0]:.3f}, {ci[1]:.3f}] \\\\")
    if m in ('SVM-word+char', 'fastText-subword'): rows.append('\\midrule')
open(os.path.join(TEX, 'tab_arsar.tex'), 'w').write('\n'.join(rows))
facts['cv'] = {m: {k: cv[m][k] for k in ('mean_macro_f1', 'std_macro_f1', 'mean_acc', 'sarcastic_macro_f1', 'non_sarcastic_macro_f1', 'sarcastic_acc', 'non_sarcastic_acc')} for m in ALL}
facts['cv_meta'] = cv['_meta']; facts['best_cv'] = best_cv
facts['official'] = {m: {k: off[m][k] for k in ('macro_f1', 'val_pred_macro_f1', 'f1_pn', 'acc', 'per_class_f1')} for m in ALL}
facts['official_meta'] = off['_meta']

# ---------------- efficiency
B_ = [json.loads(l) for l in open(os.path.join(RES, 'bench.jsonl')) if l.strip()]
eff = {b['model']: b for b in B_}
rows = []
order = CLS + ['fastText-word', 'fastText-word-q', 'fastText-subword', 'fastText-subword-q', 'BiLSTM', 'CNN', 'Transformer-tiny']
for m in order:
    if m not in eff: continue
    b = eff[m]
    rows.append(f"{DISP[m]} & {b['size_mib']:.1f} & {b['load_mem_mib']:.1f} & {fl(b['lat_median_ms'])} & {fl(b['lat_p95_ms'])} & {b['throughput_tps']:,.0f} & {f3(b['macro_f1'])} \\\\".replace(',', '{,}'))
    if m in ('SVM-word+char', 'fastText-subword-q'): rows.append('\\midrule')
open(os.path.join(TEX, 'tab_eff.tex'), 'w').write('\n'.join(rows))
facts['eff'] = eff

# ---------------- ablation
ab = R('ablation.json'); abcv = R('ablation_cv.json'); rows = []
prev = None
for lv in LEVELS:
    cells = [f3(ab[f'astd|{lv}']['SVM-word']['macro_f1']), f3(ab[f'astd|{lv}']['SVM-char']['macro_f1']),
             f"{abcv[f'{lv}|SVM-word']['mean']:.3f}", f"{abcv[f'{lv}|SVM-char']['mean']:.3f}"]
    nm = {'P0_raw': 'P0: raw text', 'P1_clean': 'P1: + cleaning', 'P2_orth': 'P2: + orth.\\ normalization', 'P3_elong': 'P3: + elongation', 'P4_emoji': 'P4: + emoji isolation'}[lv]
    rows.append(nm + ' & ' + ' & '.join(cells) + ' \\\\')
open(os.path.join(TEX, 'tab_ablation.tex'), 'w').write('\n'.join(rows))
facts['ablation_cv'] = abcv
facts['ablation'] = ab

# ---------------- figures
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'Sparse linear': '#1f5fa8', 'fastText': '#c0392b', 'Neural (scratch)': '#6b6b6b'}
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for m in order:
    if m not in eff: continue
    fam = FAM.get(m.replace('-q', ''), 'fastText'); b = eff[m]
    ax.scatter(b['lat_median_ms'], b['macro_f1'], s=12 + 6 * np.sqrt(b['size_mib']), color=COL[fam],
               alpha=0.8, edgecolor='white', linewidth=0.5, marker='s' if m.endswith('-q') else 'o', zorder=3)
    off = {'CNN': (-4, -8), 'Transformer-tiny': (3, -8), 'NB-word': (3, -7), 'BiLSTM': (-10, 4)}.get(m, (3, 2))
    ax.annotate(DISP[m], (b['lat_median_ms'], b['macro_f1']), fontsize=5.5, xytext=off, textcoords='offset points')
ax.set_xscale('log'); ax.set_xlabel('Median latency per tweet, batch = 1 (ms, log scale)'); ax.set_ylabel('Macro-F1 (ASTD test)')
for fam, c in COL.items(): ax.scatter([], [], color=c, label=fam, s=20)
ax.legend(frameon=False, fontsize=6, loc='upper left'); ax.grid(alpha=0.25, lw=0.4); ax.set_ylim(0.355, 0.46)
fig.tight_layout(); fig.savefig(os.path.join(TEX, 'figs/pareto.pdf')); plt.close(fig)

# confusion matrix of best ASTD model
names = {'NEG': 'NEG', 'NEUTRAL': 'MIX', 'OBJ': 'OBJ', 'POS': 'POS'}
cm = confusion_matrix(y, P[best_astd], labels=labs); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(2.4, 2.1)); im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
for i in range(len(labs)):
    for j in range(len(labs)):
        ax.text(j, i, f'{cmn[i,j]:.2f}\n({cm[i,j]})', ha='center', va='center', fontsize=5.5, color='white' if cmn[i, j] > 0.55 else 'black')
ax.set_xticks(range(len(labs))); ax.set_xticklabels([names[l] for l in labs]); ax.set_yticks(range(len(labs))); ax.set_yticklabels([names[l] for l in labs])
ax.set_xlabel('Predicted'); ax.set_ylabel('Gold'); fig.tight_layout(); fig.savefig(os.path.join(TEX, 'figs/cm_astd.pdf')); plt.close(fig)
facts['cm_best_astd'] = cm.tolist()

# sarcasm bars (non-sarcastic resampled to the sarcastic class mix)
st = R('stats.json'); sa = st['sarcasm']
fig, ax = plt.subplots(figsize=(3.4, 2.1)); x = np.arange(len(ALL)); w = 0.38
ax.bar(x - w / 2, [sa[m]['non_sarcastic_matched_macro_f1']['mean'] for m in ALL], w, color='#1f5fa8', label='Non-sarcastic (class-matched)')
ax.bar(x + w / 2, [sa[m]['sarcastic_macro_f1'] for m in ALL], w, color='#c0392b', label='Sarcastic')
ax.set_xticks(x); ax.set_xticklabels([DISP[m] for m in ALL], rotation=55, ha='right', fontsize=5.5); ax.set_ylabel('Macro-F1')
ax.legend(frameon=False, fontsize=6, ncol=2, loc='upper right'); ax.set_ylim(0, 0.72); ax.grid(axis='y', alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig(os.path.join(TEX, 'figs/sarcasm.pdf')); plt.close(fig)
rows = []
for m in ALL:
    r = sa[m]; nm = r['non_sarcastic_matched_macro_f1']
    rows.append(f"{DISP[m]} & {nm['mean']:.3f} & {r['sarcastic_macro_f1']:.3f} & {r['non_sarcastic']['balanced_acc']:.3f} & {r['sarcastic']['balanced_acc']:.3f} \\\\")
    if m in ('SVM-word+char', 'fastText-subword'): rows.append('\\midrule')
open(os.path.join(TEX, 'tab_sarcasm.tex'), 'w').write('\n'.join(rows))
facts['stats'] = st
json.dump(facts, open(os.path.join(RES, 'facts.json'), 'w'), indent=1, default=float)
print('best_astd', best_astd, astd[best_astd]['mf1'], 'best_cv', best_cv, cv[best_cv]['mean_macro_f1'])
