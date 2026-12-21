import json, os, itertools, numpy as np
def sm(l):
    l=l-l.max(1,keepdims=True); e=np.exp(l); return e/e.sum(1,keepdims=True)
def f1s(pred,y,n):
    out={}
    for c in range(n):
        s=(y==c).sum()
        if s==0: continue
        tp=((pred==c)&(y==c)).sum(); p=(pred==c).sum()
        pr=tp/p if p else 0; rc=tp/s; out[c]=2*pr*rc/(pr+rc) if pr+rc else 0
    return out
def rep(lab,P,y,n):
    pred=P.argmax(1); f=f1s(pred,y,n); fin=y<61
    t3=(np.argsort(-P,1)[:,:3]==y[:,None]).any(1)
    print(f"{lab:40} 전체F1 {np.mean(list(f.values())):.4f} 금융F1 {np.mean([v for c,v in f.items() if c<61]):.4f} 새F1 {np.mean([v for c,v in f.items() if c>=61]):.4f} 금융top1 {(pred[fin]==y[fin]).mean():.4f} 금융top3 {t3[fin].mean():.4f} 전체top1 {(pred==y).mean():.4f}",flush=True)
names={"T42":"v2transformer_pre_s42","G42":"v2gru_pre_s42","C42":"v2cnn1d_pre_s42","Tw":"v2transformer_pre_weight_s42","Ta":"v2transformer_pre_aug_s42","Ts":"v2transformer_pre_sampler_s42","T43":"v2transformer_pre_s43","G43":"v2gru_pre_s43"}
P={}
for k,d in names.items():
    f="models/"+d+"/val_outputs.npz"
    if os.path.exists(f):
        z=np.load(f); P[k]=sm(z["logits"]); y=z["y"]
n=P["T42"].shape[1]
for k in P: rep("단일 "+k,P[k],y,n)
for combo in [("T42","G42"),("T42","G42","C42"),("T42","C42"),("G42","C42"),("T42","G42","Tw"),("T42","G42","Ta"),("T42","G42","Ts"),("Tw","G42"),("Ta","G42"),("Ts","G42"),("T42","Tw","Ta","Ts","G42"),("T42","G42","C42","Tw","Ta","Ts"),("T42","T43","G42","G43")]:
    if all(c in P for c in combo): rep("앙상블 "+"+".join(combo),np.mean([P[c] for c in combo],0),y,n)
