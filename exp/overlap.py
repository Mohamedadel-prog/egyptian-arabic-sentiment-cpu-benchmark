"""Duplicate and cross-dataset overlap statistics reported in the paper.
Texts are compared exactly (after stripping whitespace) and after the paper's
full preprocessing (level P4)."""
import collections, json, numpy as np
from common import *

def norm_raw(s): return s.strip()
def norm_p4(s): return preprocess(s, 'P4_emoji')

def dup_stats(texts, splits, f):
    k = [f(t) for t in texts]; c = collections.Counter(k)
    groups = [g for g, n in c.items() if n > 1]
    idx = collections.defaultdict(list)
    for i, g in enumerate(k): idx[g].append(i)
    cross = sum(1 for g in groups if len({splits[i] for i in idx[g]}) > 1)
    return {'dup_groups': len(groups), 'tweets_in_dup_groups': sum(c[g] for g in groups), 'cross_split_groups': cross}

out = {}
a = load_astd(); e = load_arsarcasm_egy()
at = a['train'][0] + a['val'][0] + a['test'][0]; asp = ['train'] * len(a['train'][0]) + ['val'] * len(a['val'][0]) + ['test'] * len(a['test'][0])
et = e['train'][0] + e['val'][0] + e['test'][0]; esp = ['train'] * (len(e['train'][0]) + len(e['val'][0])) + ['test'] * len(e['test'][0])
ey = e['train'][1] + e['val'][1] + e['test'][1]
for nm, f in (('exact', norm_raw), ('normalized', norm_p4)):
    out[f'astd_duplicates_{nm}'] = dup_stats(at, asp, f)
    out[f'arsar_egy_duplicates_{nm}'] = dup_stats(et, esp, f)
    k = [f(t) for t in et]; c = collections.Counter(k)
    out[f'arsar_egy_label_conflict_groups_{nm}'] = sum(1 for g, n in c.items() if n > 1 and len({ey[i] for i in range(len(k)) if k[i] == g}) > 1)
    A = {f(t) for t in at}
    ov = [f(t) in A for t in et]
    ntr = len(e['train'][0]) + len(e['val'][0])
    out[f'arsar_egy_in_astd_{nm}'] = {'official_train': int(sum(ov[:ntr])), 'official_train_total': ntr,
                                       'official_test': int(sum(ov[ntr:])), 'official_test_total': len(et) - ntr}
# ASTD test tweets whose normalized text also occurs in ASTD train/val
trv = {norm_p4(t) for t in a['train'][0] + a['val'][0]}
out['astd_test_seen_in_trainval_normalized'] = int(sum(norm_p4(t) in trv for t in a['test'][0]))
save_json(out, 'overlap.json'); print(json.dumps(out, indent=1))
