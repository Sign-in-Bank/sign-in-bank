"""v2 채택 앙상블(Transformer+GRU 평균) 기준 헷갈리는 단어 CSV. 검증 출력만 쓴다(시험 아님).
규칙은 src/recognition/confusion.py와 같다(min_rate 0.05, min_count 3)."""
import json, sys
import numpy as np
from collections import Counter
sys.path.insert(0, ".")
from src.recognition.calibrate import softmax
from src.recognition.confusion import confused_pairs
from src.utils import write_csv

C = "C:/repos/sign-in-bank/results/improve_v2/"
vocab = json.load(open("C:/repos/sign-in-bank/models/v2transformer_pre_s42/vocab.json", encoding="utf-8"))
a, b = np.load(C + "logits_T42.npz"), np.load(C + "logits_G42.npz")
print(a.files)
ka = [k for k in a.files if k.startswith("val") or k == "logits"][0]
y = a["y"]; assert (y == b["y"]).all()
p = (softmax(a[ka], 1.0) + softmax(b[ka], 1.0)) / 2
pred = p.argmax(1)
rows = confused_pairs(pred, y, vocab, 0.05, 3)
out = "C:/repos/sign-in-bank/results/confused_words_v2_ensemble_T_GRU.csv"
write_csv(out, ["word", "confused_with"], rows)
fin = set(vocab[:61])
print(len(y), "샘플", len(rows), "쌍; 금융 단어 기준", sum(r["word"] in fin for r in rows), "쌍,",
      "금융끼리", sum(r["word"] in fin and r["confused_with"] in fin for r in rows),
      "금융->새", sum(r["word"] in fin and r["confused_with"] not in fin for r in rows),
      "새->금융", sum(r["word"] not in fin and r["confused_with"] in fin for r in rows),
      "새->새", sum(r["word"] not in fin and r["confused_with"] not in fin for r in rows))
print("단어 수", len({r['word'] for r in rows}))
