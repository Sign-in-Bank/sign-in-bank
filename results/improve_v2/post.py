import json, numpy as np
from src.recognition import context_full as cf
from src.recognition.metrics import per_class, topk_acc
from src.recognition.calibrate import softmax
def load(m):
    F="models/"+m
    with np.load(F+"/val_outputs.npz") as z: return z["logits"], z["y"]
lt,y=load("v2transformer_pre_s42"); lg,yg=load("v2gru_pre_s42"); assert (y==yg).all()
n=lt.shape[1]
def score(lo,label):
    p=softmax(lo,1.0); per=per_class(p,y); pred=p.argmax(1)
    f1=lambda S:float(np.mean([per[c][1] for c in per if c in S]))
    fin=y<61
    print(f"{label:38} 전체F1 {f1(set(range(n))):.4f} 금융F1 {f1(set(range(61))):.4f} 새F1 {f1(set(range(61,n))):.4f} 금융top1 {float((pred[fin]==y[fin]).mean()):.4f} 금융top3 {topk_acc(p[fin],y[fin],3):.4f} 전체top1 {float((pred==y).mean()):.4f}")
score(lt,"Transformer 기본")
score(lg,"GRU 기본")
# 금융 가산점
for b in (0.5,1,1.5,2,3):
    add=np.zeros(n); add[:61]=b; score(lt+add,f"Transformer 금융 가산점 +{b}")
# 두 모델 앙상블 (확률 평균)
pe=(softmax(lt,1.0)+softmax(lg,1.0))/2; le=np.log(pe+1e-12)
score(le,"Transformer+GRU 앙상블")
for b in (1,2):
    add=np.zeros(n); add[:61]=b; score(le+add,f"앙상블 + 금융 가산점 +{b}")
