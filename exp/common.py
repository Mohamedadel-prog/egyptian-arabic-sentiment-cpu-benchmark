"""Shared data loading, preprocessing and evaluation for the Egyptian Arabic
lightweight sentiment benchmark."""
import re, json, os, random
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RES = os.path.join(ROOT, 'results')
os.makedirs(RES, exist_ok=True)

# ---------------------------------------------------------------- data
def load_astd():
    lines = open(os.path.join(DATA, 'astd/data/Tweets.txt'), encoding='utf-8').read().split('\n')
    lines = [l for l in lines if l.strip()]
    text, lab = [], []
    for l in lines:
        parts = l.rstrip().split('\t')
        text.append(parts[0].strip()); lab.append(parts[-1].strip())
    text, lab = np.array(text, dtype=object), np.array(lab)
    def ids(name):
        return [int(x) for x in open(os.path.join(DATA, f'astd/data/4class-unbalanced-{name}.txt')).read().split()]
    out = {}
    for split in ('train', 'validation', 'test'):
        i = ids(split)
        out[{'validation': 'val'}.get(split, split)] = (list(text[i]), list(lab[i]))
    return out

def load_arsarcasm_egy(seed=13, val_frac=0.1):
    base = os.path.join(DATA, 'arsarcasm/ArSarcasm-v2')
    tr = pd.read_csv(os.path.join(base, 'training_data.csv'))
    te = pd.read_csv(os.path.join(base, 'testing_data.csv'))
    tr = tr[tr.dialect == 'egypt'].reset_index(drop=True)
    te = te[te.dialect == 'egypt'].reset_index(drop=True)
    clean = lambda s: str(s).strip().strip('"')
    # stratified validation split from train
    rng = np.random.RandomState(seed)
    val_idx = []
    for lab, grp in tr.groupby('sentiment'):
        k = int(round(len(grp) * val_frac))
        val_idx += list(rng.choice(grp.index.values, k, replace=False))
    val = tr.loc[sorted(val_idx)]
    trn = tr.drop(index=val_idx)
    f = lambda d: ([clean(x) for x in d.tweet], list(d.sentiment))
    out = {'train': f(trn), 'val': f(val), 'test': f(te)}
    out['test_sarcasm'] = [str(x).upper() == 'TRUE' for x in te.sarcasm]
    return out

DATASETS = {'astd': load_astd, 'arsar_egy': load_arsarcasm_egy}

# ---------------------------------------------------------------- preprocessing
URL = re.compile(r'https?://\S+|www\.\S+')
MENTION = re.compile(r'@\w+')
DIAC = re.compile(r'[ؐ-ًؚ-ٰٟۖ-ۭ]')
TATWEEL = 'ـ'
EMOJI = re.compile('[\U0001F000-\U0001FAFF☀-➿⬀-⯿️]')
PUNCT = re.compile(r'[•·"\'“”«»()\[\]{}<>…،؛؟?!.,:;|/\\*~^=+\-]')
ELONG = re.compile(r'(.)\1{2,}')

def normalize_orth(s):
    s = DIAC.sub('', s).replace(TATWEEL, '')
    s = re.sub('[إأآٱ]', 'ا', s)
    s = s.replace('ى', 'ي').replace('ة', 'ه').replace('ؤ', 'و').replace('ئ', 'ي')
    return s

# cumulative preprocessing levels used in the ablation
LEVELS = ['P0_raw', 'P1_clean', 'P2_orth', 'P3_elong', 'P4_emoji']

def preprocess(s, level='P4_emoji'):
    k = LEVELS.index(level)
    if k >= 1:
        s = URL.sub(' URL ', s)
        s = MENTION.sub(' USER ', s)
        s = s.replace('#', ' ').replace('_', ' ')
        s = PUNCT.sub(' ', s)
    if k >= 2:
        s = normalize_orth(s)
    if k >= 3:
        s = ELONG.sub(r'\1', s)
    if k >= 4:
        s = EMOJI.sub(lambda m: ' ' + m.group(0) + ' ', s)
    return re.sub(r'\s+', ' ', s).strip()

def tokenize(s):
    return s.split()

# ---------------------------------------------------------------- eval
def scores(y, p, labels):
    return {
        'macro_f1': float(f1_score(y, p, labels=labels, average='macro')),
        'acc': float(accuracy_score(y, p)),
        'weighted_f1': float(f1_score(y, p, labels=labels, average='weighted')),
        'per_class_f1': {l: float(v) for l, v in zip(labels, f1_score(y, p, labels=labels, average=None))},
    }

def bootstrap_ci(y, p, labels, n=1000, seed=0):
    y, p = np.array(y), np.array(p)
    rng = np.random.RandomState(seed); vals = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        vals.append(f1_score(y[i], p[i], labels=labels, average='macro'))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def set_seed(s):
    random.seed(s); np.random.seed(s)
    try:
        import torch; torch.manual_seed(s)
    except ImportError:
        pass

def save_json(obj, name):
    with open(os.path.join(RES, name), 'w') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)

def labels_of(ds):
    return sorted(set(ds['train'][1]))
