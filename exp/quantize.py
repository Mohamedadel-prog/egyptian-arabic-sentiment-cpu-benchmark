"""Writes product-quantized copies (.ftz) of the seed-0 ASTD fastText models."""
import os, fasttext
from common import ROOT
M = os.path.join(ROOT, 'models')
for base in ('fastText-word', 'fastText-subword'):
    m = fasttext.load_model(os.path.join(M, f'astd__{base}.bin'))
    m.quantize(qnorm=True, cutoff=0, retrain=False)
    m.save_model(os.path.join(M, f'astd__{base}-q.ftz')); print('saved', base)
