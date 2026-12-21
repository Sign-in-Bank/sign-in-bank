"""Colab에서 v2 모델들의 검증 출력(val_outputs.npz)을 모아 앙상블·금융 가산점·빈도 보정을 비교한다.

/content/sb 에서 PYTHONPATH=. python 으로 실행. 시험 자료는 쓰지 않는다.
"""
import json, glob, csv, numpy as np
from collections import Counter
from src.extract.make_split import read_split
def sm(l):
    l=l-l.max(1,keepdims=True); e=np.exp(l); return e/e.sum(1,keepdims=True)
def load(d):
    z=np.load("models/"+d+"/val_outputs.npz"); return z["logits"],z["y"]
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
    top3=np.argsort(-P,1)[:,:3]; t3=(top3==y[:,None]).any(1)
    print(f"{lab:34} 전체F1 {np.mean(list(f.values())):.4f} 금융F1 {np.mean([v for c,v in f.items() if c<61]):.4f} 새F1 {np.mean([v for c,v in f.items() if c>=61]):.4f} 금융top1 {(pred[fin]==y[fin]).mean():.4f} 금융top3 {t3[fin].mean():.4f} 전체top1 {(pred==y).mean():.4f}",flush=True)
vocab=json.load(open("models/v2transformer_pre_s42/vocab.json",encoding="utf-8")); n=len(vocab)
sp=read_split("data/splits/split_v1.csv"); cnt=np.zeros(n)
for r in csv.DictReader(open("data/keypoints/index_v2.csv",encoding="utf-8")):
    w=r["word"]
    if w in vocab and (r["source"]=="team" or sp.get((r["source"],r["person_id"]))=="train"): cnt[vocab.index(w)]+=1
prior=(cnt+1)/(cnt+1).sum()
P={}
for k in ("transformer","gru"):
    for s in (42,43,44):
        try: L,y=load(f"v2{k}_pre_s{s}"); P[(k,s)]=sm(L)
        except Exception as e: print("없음",k,s,e)
for key,p in P.items(): rep(f"단일 {key[0]} s{key[1]}",p,y,n)
T=[p for (k,s),p in P.items() if k=="transformer"]; G=[p for (k,s),p in P.items() if k=="gru"]
cands={"Transformer %d개"%len(T):np.mean(T,0),"GRU %d개"%len(G):np.mean(G,0),"Transformer+GRU %d개"%(len(T)+len(G)):np.mean(T+G,0)}
for lab,p in cands.items():
    rep("앙상블 "+lab,p,y,n)
    for tau in (0.25,0.5,1.0):
        q=np.log(p+1e-12)-tau*np.log(prior); rep(f"  +빈도보정 tau {tau}",sm(q),y,n)
    for b in (1,2):
        q=np.log(p+1e-12); q[:,:61]+=b; rep(f"  +금융가산점 {b}",sm(q),y,n)
