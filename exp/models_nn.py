"""fastText and small from-scratch neural models (CPU) with a common interface."""
import os, time, tempfile, collections
import numpy as np
from sklearn.metrics import f1_score
from common import tokenize, set_seed

# ------------------------------------------------------------------ fastText
class FastTextModel:
    def __init__(self, subword=False, lr=0.5, epoch=25, dim=100):
        self.subword, self.lr, self.epoch, self.dim = subword, lr, epoch, dim
    def fit(self, X, y, seed=0):
        import fasttext
        set_seed(seed)
        # random oversampling to balance classes (same spirit as class_weight='balanced')
        cnt = collections.Counter(y); mx = max(cnt.values()); rng = np.random.RandomState(seed)
        X, y = list(X), list(y); idx = {c: [i for i, l in enumerate(y) if l == c] for c in cnt}
        extra = [i for c in cnt for i in rng.choice(idx[c], mx - cnt[c], replace=True)] if mx else []
        rows = [f'__label__{y[i]} {X[i]}' for i in list(range(len(y))) + list(extra)]
        rng.shuffle(rows)
        f = tempfile.NamedTemporaryFile('w', delete=False, suffix='.txt', encoding='utf-8'); f.write('\n'.join(rows)); f.close()
        kw = dict(lr=self.lr, epoch=self.epoch, dim=self.dim, wordNgrams=2, bucket=200000, loss='softmax', thread=1, seed=seed, verbose=0)
        kw.update(minn=2, maxn=5) if self.subword else kw.update(minn=0, maxn=0)
        self.m = fasttext.train_supervised(f.name, **kw); os.unlink(f.name)
        return self
    def predict(self, X):
        labs, _ = self.m.predict([x if x else ' ' for x in X], k=1)
        return [l[0].replace('__label__', '') for l in labs]
    def save(self, path):
        self.m.save_model(path); return path

# ------------------------------------------------------------------ torch models
import torch, torch.nn as nn

class Vocab:
    def __init__(self, texts, min_freq=2, max_size=30000):
        c = collections.Counter(t for x in texts for t in tokenize(x))
        self.itos = ['<pad>', '<unk>'] + [w for w, n in c.most_common(max_size) if n >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
    def encode(self, texts, maxlen=64):
        out = np.zeros((len(texts), maxlen), dtype=np.int64)
        for i, x in enumerate(texts):
            ids = [self.stoi.get(t, 1) for t in tokenize(x)][:maxlen]
            if not ids: ids = [1]
            out[i, :len(ids)] = ids
        return torch.from_numpy(out)

class BiLSTM(nn.Module):
    def __init__(self, V, C, emb=128, hid=128):
        super().__init__(); self.e = nn.Embedding(V, emb, padding_idx=0); self.r = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.d = nn.Dropout(0.3); self.o = nn.Linear(2 * hid, C)
    def forward(self, x):
        m = (x != 0).unsqueeze(-1).float(); h, _ = self.r(self.e(x))
        h = (h * m).sum(1) / m.sum(1).clamp(min=1)  # mean pooling over tokens
        return self.o(self.d(h))

class TextCNN(nn.Module):
    def __init__(self, V, C, emb=128, nf=100, ks=(2, 3, 4)):
        super().__init__(); self.e = nn.Embedding(V, emb, padding_idx=0)
        self.cs = nn.ModuleList([nn.Conv1d(emb, nf, k, padding=k // 2) for k in ks]); self.d = nn.Dropout(0.5); self.o = nn.Linear(nf * len(ks), C)
    def forward(self, x):
        e = self.e(x).transpose(1, 2)
        h = torch.cat([torch.relu(c(e)).max(-1).values for c in self.cs], 1)
        return self.o(self.d(h))

class TinyTransformer(nn.Module):
    def __init__(self, V, C, d=128, heads=4, layers=2, maxlen=64):
        super().__init__(); self.e = nn.Embedding(V, d, padding_idx=0); self.p = nn.Embedding(maxlen, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.2, batch_first=True)
        self.t = nn.TransformerEncoder(layer, layers); self.o = nn.Linear(d, C)
    def forward(self, x):
        pad = x == 0; pos = torch.arange(x.size(1)).unsqueeze(0)
        h = self.t(self.e(x) + self.p(pos), src_key_padding_mask=pad)
        m = (~pad).unsqueeze(-1).float(); h = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.o(h)

ARCH = {'BiLSTM': BiLSTM, 'CNN': TextCNN, 'Transformer-tiny': TinyTransformer}

class TorchModel:
    def __init__(self, arch, maxlen=64, max_epochs=15, patience=3, bs=64, lr=1e-3):
        self.arch, self.maxlen, self.max_epochs, self.patience, self.bs, self.lr = arch, maxlen, max_epochs, patience, bs, lr
    def fit(self, X, y, Xva, yva, seed=0):
        set_seed(seed); torch.set_num_threads(2)
        self.labels = sorted(set(y)); li = {l: i for i, l in enumerate(self.labels)}
        self.vocab = Vocab(X)
        Xt, yt = self.vocab.encode(X, self.maxlen), torch.tensor([li[l] for l in y])
        Xv = self.vocab.encode(Xva, self.maxlen)
        self.net = ARCH[self.arch](len(self.vocab.itos), len(self.labels))
        cnt = np.bincount(yt.numpy(), minlength=len(self.labels)); w = torch.tensor(len(yt) / (len(self.labels) * cnt), dtype=torch.float)
        lossf = nn.CrossEntropyLoss(weight=w); opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best, bad, state = -1, 0, None; g = torch.Generator().manual_seed(seed)
        for ep in range(self.max_epochs):
            self.net.train(); perm = torch.randperm(len(yt), generator=g)
            for i in range(0, len(yt), self.bs):
                b = perm[i:i + self.bs]; opt.zero_grad(); l = lossf(self.net(Xt[b]), yt[b]); l.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step()
            f = f1_score(yva, self._pred_enc(Xv), labels=self.labels, average='macro')
            if f > best: best, bad, state = f, 0, {k: v.clone() for k, v in self.net.state_dict().items()}; self.best_epoch = ep + 1
            else:
                bad += 1
                if bad >= self.patience: break
        self.net.load_state_dict(state); self.val_f1 = best
        return self
    def _pred_enc(self, Xe):
        self.net.eval()
        with torch.no_grad():
            out = torch.cat([self.net(Xe[i:i + 512]).argmax(-1) for i in range(0, len(Xe), 512)])
        return [self.labels[i] for i in out.tolist()]
    def predict(self, X):
        return self._pred_enc(self.vocab.encode(X, self.maxlen))
    def save(self, path):
        torch.save({'arch': self.arch, 'state': self.net.state_dict(), 'itos': self.vocab.itos, 'labels': self.labels, 'maxlen': self.maxlen}, path)
        return path

def load_torch(path):
    ck = torch.load(path, weights_only=False)
    m = TorchModel(ck['arch'], maxlen=ck['maxlen']); m.labels = ck['labels']
    m.vocab = Vocab([]); m.vocab.itos = ck['itos']; m.vocab.stoi = {w: i for i, w in enumerate(ck['itos'])}
    m.net = ARCH[ck['arch']](len(ck['itos']), len(ck['labels'])); m.net.load_state_dict(ck['state']); m.net.eval()
    return m
