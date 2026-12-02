import json, numpy as np, os
from common import *
from models_nn import FastTextModel
ds=load_astd(); labels=labels_of(ds); P=lambda xs:[preprocess(x) for x in xs]
Xtr,ytr=P(ds['train'][0]),ds['train'][1]; Xte,yte=P(ds['test'][0]),ds['test'][1]
nn=json.load(open(os.path.join(RES,'neural__astd.json')))
out={}
for name,sub in [('fastText-word',False),('fastText-subword',True)]:
    res=[]
    for seed in range(5):
        lr,ep=nn[name][seed]['hparam']
        m=FastTextModel(sub,lr,ep).fit(Xtr,ytr,seed=seed)
        f0=scores(yte,m.predict(Xte),labels)['macro_f1']
        m.m.quantize(qnorm=True,cutoff=0,retrain=False)
        f1=scores(yte,m.predict(Xte),labels)['macro_f1']
        res.append((f0,f1)); print(name,seed,round(f0,4),round(f1,4),flush=True)
    a=np.array(res); out[name]={'full_mean':a[:,0].mean(),'full_std':a[:,0].std(),'pq_mean':a[:,1].mean(),'pq_std':a[:,1].std()}
save_json(out,'pq_seeds.json'); print(out)
