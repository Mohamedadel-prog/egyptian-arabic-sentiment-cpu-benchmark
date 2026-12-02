"""Classical sparse models: tune on validation, refit on train, evaluate on test.
Also runs the preprocessing ablation for word-SVM and char-SVM."""
import sys, time, os, itertools, joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import f1_score
from common import *

MODELS = os.path.join(ROOT, 'models'); os.makedirs(MODELS, exist_ok=True)

def word_vec():
    return TfidfVectorizer(tokenizer=tokenize, preprocessor=None, lowercase=False, token_pattern=None,
                           ngram_range=(1, 2), min_df=1, sublinear_tf=True)
def char_vec():
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=False)

def build(name, h):
    if name == 'NB-word':
        return Pipeline([('v', word_vec()), ('c', ComplementNB(alpha=h))])
    if name == 'LR-word':
        return Pipeline([('v', word_vec()), ('c', LogisticRegression(C=h, max_iter=3000, class_weight='balanced'))])
    if name == 'SVM-word':
        return Pipeline([('v', word_vec()), ('c', LinearSVC(C=h, class_weight='balanced'))])
    if name == 'LR-char':
        return Pipeline([('v', char_vec()), ('c', LogisticRegression(C=h, max_iter=3000, class_weight='balanced'))])
    if name == 'SVM-char':
        return Pipeline([('v', char_vec()), ('c', LinearSVC(C=h, class_weight='balanced'))])
    if name == 'SVM-word+char':
        return Pipeline([('v', FeatureUnion([('w', word_vec()), ('ch', char_vec())])), ('c', LinearSVC(C=h, class_weight='balanced'))])
    raise ValueError(name)

GRID = {'NB-word': [0.1, 0.3, 1.0], 'LR-word': [1, 3, 10, 30], 'SVM-word': [0.03, 0.1, 0.3, 1],
        'LR-char': [1, 3, 10, 30], 'SVM-char': [0.03, 0.1, 0.3, 1], 'SVM-word+char': [0.03, 0.1, 0.3, 1]}

def run(dsname, level='P4_emoji', models=GRID, save=True):
    ds = DATASETS[dsname](); labels = labels_of(ds)
    P = lambda xs: [preprocess(x, level) for x in xs]
    Xtr, ytr = P(ds['train'][0]), ds['train'][1]
    Xva, yva = P(ds['val'][0]), ds['val'][1]
    Xte, yte = P(ds['test'][0]), ds['test'][1]
    out = {}
    for name in models:
        best = None
        for h in GRID[name]:
            m = build(name, h).fit(Xtr, ytr)
            f = f1_score(yva, m.predict(Xva), labels=labels, average='macro')
            if best is None or f > best[0]: best = (f, h)
        t0 = time.perf_counter(); m = build(name, best[1]).fit(Xtr, ytr); tt = time.perf_counter() - t0
        pred = list(m.predict(Xte))
        r = scores(yte, pred, labels); r.update(val_macro_f1=best[0], hparam=best[1], train_time_s=tt, level=level,
                                               ci95=bootstrap_ci(yte, pred, labels))
        if dsname == 'arsar_egy':
            sar = np.array(ds['test_sarcasm'])
            r['sarcastic'] = scores(np.array(yte)[sar], np.array(pred)[sar], labels)['macro_f1']
            r['non_sarcastic'] = scores(np.array(yte)[~sar], np.array(pred)[~sar], labels)['macro_f1']
        out[name] = r
        if save:
            joblib.dump(m, os.path.join(MODELS, f'{dsname}__{name}.joblib'), compress=3)
            np.save(os.path.join(RES, f'pred__{dsname}__{name}.npy'), np.array(pred, dtype=object), allow_pickle=True)
        print(dsname, level, name, f"val={best[0]:.4f} test={r['macro_f1']:.4f} acc={r['acc']:.4f} h={best[1]} t={tt:.1f}s", flush=True)
    return out

if __name__ == '__main__':
    if sys.argv[1] == 'main':
        for d in DATASETS:
            save_json(run(d), f'classical__{d}.json')
    elif sys.argv[1] == 'ablation':
        res = {}
        for d in DATASETS:
            for lv in LEVELS:
                res[f'{d}|{lv}'] = run(d, lv, models=['SVM-word', 'SVM-char'], save=False)
        save_json(res, 'ablation.json')
