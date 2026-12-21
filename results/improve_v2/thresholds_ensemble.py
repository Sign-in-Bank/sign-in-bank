"""채택 후보(기준 Transformer, 시도 2 Transformer+GRU, 시도 5 세 구조 앙상블)의 기준값을 검증으로 다시 잰다.
시험 자료는 쓰지 않는다. 캐시(logits_*.npz)를 쓴다. 저장소(sign-in-bank-v2) 맨 위 폴더에서 실행."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.recognition import context_full as cf
from src.recognition.calibrate import softmax

CACHE = Path("C:/repos/sign-in-bank/results/improve_v2")
L = {k: np.load(CACHE / f"logits_{k}.npz") for k in ("T42", "G42", "C42")}
y = L["T42"]["y"]
vocab = json.loads(Path("C:/repos/sign-in-bank/models/v2transformer_pre_s42/vocab.json").read_text(encoding="utf-8"))
fin = y < 61


def fit_t(lp):
    best = None
    for t in np.arange(0.5, 3.01, 0.05):
        q = softmax(lp / t, 1.0)
        nll = -np.log(q[np.arange(len(y)), y] + 1e-12).mean()
        if best is None or nll < best[0]:
            best = (nll, float(t))
    return best[1]


def lp_of(members, which):
    p = np.mean([softmax(L[m][which], 1.0) for m in members], axis=0)
    return np.log(p + 1e-12)


cooc = json.loads(Path("data/context/cooc_v2.json").read_text(encoding="utf-8"))
seqs = [l.split() for l in open("data/context/sequences_consult_VL.csv", encoding="utf-8-sig").read().splitlines()[1:]]

for label, members in (("기준 Transformer", ["T42"]), ("2 Transformer+GRU", ["T42", "G42"]),
                       ("5 세 구조 앙상블", ["T42", "G42", "C42"])):
    lpv, lpo = lp_of(members, "val"), lp_of(members, "out")
    T = fit_t(lpv)
    pv, po = softmax(lpv, T), softmax(lpo, T)
    conf, pred = pv.max(1), pv.argmax(1)
    ok = pred == y
    co = po.max(1)
    print(f"\n===== {label} (온도 {T:.2f}) =====")
    print("[확정 기준값] t: 확정비율 / 확정오류(전체) / 확정비율(금융) / 확정오류(금융) / 목록 밖 잘못 확정")
    pick = {}
    for t in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        c = conf >= t
        cfin = c & fin
        print(f"  {t:.2f}: {c.mean():.3f} / {(~ok[c]).mean():.4f} / {cfin.sum()/fin.sum():.3f} / {(~ok[cfin]).mean():.4f} / {(co >= t).mean():.3f}")
    # 오류 3% 이하(전체와 금융 둘 다) 중 확정 비율이 가장 큰 값
    cand = []
    for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
        c = conf >= t
        cfin = c & fin
        if c.sum() and cfin.sum() and (~ok[c]).mean() <= 0.03 and (~ok[cfin]).mean() <= 0.03:
            cand.append((c.mean(), t))
    thr = max(cand)[1] if cand else None
    print("  오류 3% 이하(전체와 금융 모두)를 지키는 가장 낮은 기준값:", min(t for _, t in cand) if cand else None,
          "→ 확정 비율 최대인 값", thr)
    print("[알 수 없는 단어 기준값] r: 검증에서 잘못 거름(전체) / 금융 / 목록 밖에서 거른 비율")
    for r in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        print(f"  {r:.2f}: {(conf < r).mean():.4f} / {(conf[fin] < r).mean():.4f} / {(co < r).mean():.3f}")
    use_t = thr if thr else 0.8
    cal = {"threshold": use_t, "reject_threshold": 0.3}
    mask = cf.candidate_mask(pv, cal)
    lams = [0, 0.1, 0.25, 0.5]
    configs = [(l, "previous") for l in lams]
    inst, npos, _ = cf.build_instances(seqs, vocab, y, mask)
    h1, h3 = cf.hits(inst, pv, y, vocab, cooc, configs=configs)
    ip = np.array([p for p, *_ in inst])
    yy = np.array([y[i] for *_, i in inst])
    print(f"[맥락 lambda] 확정 기준 {use_t}, 알 수 없는 0.3, 후보 화면 샘플 {int(mask.sum())}, 상담 순서 4,442개, top3 증가")
    for g, sel in (("전체", np.ones(len(inst), bool)), ("금융", yy < 61), ("새", yy >= 61)):
        b = cf.position_mean(h3[:, sel], ip[sel], npos, np.ones(int(sel.sum())))
        print(f"  {g}: " + "  ".join(f"λ{l}: {b[i]-b[0]:+.4f}" for i, l in enumerate(lams) if i))
