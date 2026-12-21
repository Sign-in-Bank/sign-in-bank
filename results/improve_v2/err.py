import numpy as np
from collections import Counter
from src.recognition import context_full as cf
F="models/v2transformer_pre_s42"
probs,y,people,src,vocab,cal=cf.load_split_outputs(F,"val",index="data/keypoints/index_v2.csv")
pred=probs.argmax(1); n=len(vocab)
fin=y<61; new=~fin
print("val",len(y),"금융",int(fin.sum()),"새",int(new.sum()))
for name,m in (("금융 샘플",fin),("새 단어 샘플",new)):
    wrong=m&(pred!=y)
    print(f"[{name}] 틀림 {int(wrong.sum())}/{int(m.sum())} ({wrong.sum()/m.sum():.1%})")
    to_fin=wrong&(pred<61); to_new=wrong&(pred>=61)
    print("  틀린 것이 간 곳: 금융 단어",int(to_fin.sum()),f"({to_fin.sum()/wrong.sum():.0%})","새 단어",int(to_new.sum()),f"({to_new.sum()/wrong.sum():.0%})")
for s in sorted(set(src)):
    m=fin&(src==s); print("금융 샘플",s,int(m.sum()),"top1 정답률",round(float((pred[m]==y[m]).mean()),3))
# 금융 -> 새 단어로 샘플
wrong=fin&(pred>=61)
c=Counter((vocab[a],vocab[b]) for a,b in zip(y[wrong],pred[wrong]))
print("금융->새 단어 많은 쌍:",[(a,b,k) for (a,b),k in c.most_common(12)])
wrong=fin&(pred<61)&(pred!=y)
c=Counter((vocab[a],vocab[b]) for a,b in zip(y[wrong],pred[wrong]))
print("금융->금융 많은 쌍:",[(a,b,k) for (a,b),k in c.most_common(8)])
# 새 -> 금융 (금융 정밀도 저하)
wrong=new&(pred<61)
c=Counter(vocab[b] for b in pred[wrong]); print("새->금융로 가장 많이 빨려간 금융 단어:",c.most_common(8),"합",int(wrong.sum()))
# 금융 단어별 재현율
rec=[(vocab[w],int((y==w).sum()),float((pred[y==w]==w).mean())) for w in range(61) if (y==w).any()]
rec.sort(key=lambda t:t[2]); print("재현율 낮은 금융 단어:",[(a,k,round(b,2)) for a,k,b in rec[:12]])
print("금융 단어 재현율 평균",round(float(np.mean([r[2] for r in rec])),3))
# 금융 정밀도: 금융로 예측된 것 중 정답 비율
pf=pred<61; print("금융으로 예측한 샘플",int(pf.sum()),"그중 정답",round(float((pred[pf]==y[pf]).mean()),3),"그중 실제 새 단어",int((pf&new).sum()))
