import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from src.recognition import context_full as cf
from src.recognition.calibrate import softmax
CACHE = Path("C:/repos/sign-in-bank/results/improve_v2")
L = {k: np.load(CACHE / f"logits_{k}.npz") for k in ("T42", "G42", "C42")}
y = L["T42"]["y"]; fin = y < 61
vocab = json.loads(Path("C:/repos/sign-in-bank/models/v2transformer_pre_s42/vocab.json").read_text(encoding="utf-8"))
cooc = json.loads(Path("data/context/cooc_v2.json").read_text(encoding="utf-8"))
seqs = [l.split() for l in open("data/context/sequences_consult_VL.csv", encoding="utf-8-sig").read().splitlines()[1:]]
def lp(ms, w): return np.log(np.mean([softmax(L[m][w], 1.0) for m in ms], 0) + 1e-12)
def fit_t(l):
    return min(np.arange(0.5, 3.01, 0.05), key=lambda t: -np.log(softmax(l / t, 1.0)[np.arange(len(y)), y] + 1e-12).mean())
rows = []
for label, ms in (("기준 Transformer", ["T42"]), ("2 Transformer+GRU", ["T42", "G42"]), ("5 세 구조 앙상블", ["T42", "G42", "C42"])):
    T = fit_t(lp(ms, "val")); pv = softmax(lp(ms, "val"), T); po = softmax(lp(ms, "out"), T)
    conf, pred = pv.max(1), pv.argmax(1); ok = pred == y; co = po.max(1)
    grid = np.round(np.arange(0.30, 1.0, 0.01), 2)
    th = max(t for t in grid if (conf >= t).sum() and ((~ok[conf >= t]).mean() <= .03) and ((~ok[(conf >= t) & fin]).mean() <= .03))
    # 확정 비율이 가장 큰 값 = 조건을 만족하는 가장 낮은 값
    th = min(t for t in grid if (conf >= t).sum() and ((~ok[conf >= t]).mean() <= .03) and ((~ok[(conf >= t) & fin]).mean() <= .03))
    rj = max(r for r in np.round(np.arange(0.10, 0.60, 0.01), 2) if (conf < r).mean() <= .02 and (conf[fin] < r).mean() <= .03)
    c = conf >= th; cf_ = c & fin
    cal = {"threshold": float(th), "reject_threshold": float(rj)}
    mask = cf.candidate_mask(pv, cal)
    inst, npos, _ = cf.build_instances(seqs, vocab, y, mask)
    h1, h3 = cf.hits(inst, pv, y, vocab, cooc, configs=[(0, "previous"), (0.25, "previous"), (0.5, "previous")])
    ip = np.array([p for p, *_ in inst]); yy = np.array([y[i] for *_, i in inst])
    g = {}
    for n_, sel in (("전체", np.ones(len(inst), bool)), ("금융", yy < 61)):
        b = cf.position_mean(h3[:, sel], ip[sel], npos, np.ones(int(sel.sum()))); g[n_] = (b[1] - b[0], b[2] - b[0])
    top3 = (np.argsort(-pv, 1)[:, :3] == y[:, None]).any(1)
    cand = (conf >= rj) & (conf < th)
    print(f"{label}: 온도 {T:.2f} 확정 {th:.2f} 알수없음 {rj:.2f} | 확정비율 {c.mean():.3f} (금융 {cf_.sum()/fin.sum():.3f}) 확정오류 {(~ok[c]).mean():.4f} (금융 {(~ok[cf_]).mean():.4f}) | 후보화면 {cand.mean():.3f} 후보화면 top3 {top3[cand].mean():.3f} | 잘못거름 {(conf<rj).mean():.4f} (금융 {(conf[fin]<rj).mean():.4f}) | 목록밖 잘못확정 {(co>=th).mean():.3f} 알수없음 {(co<rj).mean():.3f} 후보 {((co>=rj)&(co<th)).mean():.3f} | 맥락 λ0.25 전체 {g['전체'][0]:+.4f} 금융 {g['금융'][0]:+.4f} / λ0.5 전체 {g['전체'][1]:+.4f} 금융 {g['금융'][1]:+.4f}")
