"""v2 개선 시도 1~5의 지표를 한 번에 잰다. 검증(val)과 목록 밖(AI Hub val 사람, 목록에 없는 단어)만 쓴다. 시험 자료는 쓰지 않는다.

실행(저장소 맨 위 폴더에서):
  python -m src.recognition.improve_eval_v2 [--models-dir models] [--cache results/improve_v2]
모델 폴더는 v2transformer_pre_s42 등 8개가 있어야 한다. 처음 돌릴 때 각 모델의 검증/목록 밖 출력을
cache에 저장하고 다음부터 재사용한다. 결과는 cache/improve_all.json.
"""
import json
import os
import random
import shutil
import argparse
import sys
from pathlib import Path

import numpy as np

from src.recognition import context_full as cf
from src.recognition.calibrate import ece, softmax
from src.recognition.data import load_arrays
from src.recognition.predict import load_model
from src.recognition.train import predict_logits
from src.extract.make_split import read_split
from src.recognition.data import select_rows
from src.utils import read_csv

M = Path("models")
NAMES = {"T42": "v2transformer_pre_s42", "G42": "v2gru_pre_s42", "C42": "v2cnn1d_pre_s42",
         "Tw": "v2transformer_pre_weight_s42", "Ta": "v2transformer_pre_aug_s42",
         "Ts": "v2transformer_pre_sampler_s42", "T43": "v2transformer_pre_s43",
         "T44": "v2transformer_pre_s44"}
INDEX = "data/keypoints/index_v2.csv"
SPLIT = "data/splits/split_v1.csv"
OUT_INDEX = "data/keypoints/index_outside_v2.csv"
CACHE = Path("results/improve_v2")


def get_logits(key):
    d = M / NAMES[key]
    f = CACHE / f"logits_{key}.npz"
    if f.exists():
        z = np.load(f)
        return z["val"], z["y"], z["out"]
    if not (d / "calibration.json").exists():
        shutil.copy(M / "v2transformer_pre_s42" / "calibration.json", d / "calibration.json")
    model, vocab, config, _ = load_model(str(d))
    rows = select_rows(read_csv(INDEX)[1], read_split(SPLIT), "val", vocab)
    X, y = load_arrays(rows, vocab, config)
    val = predict_logits(model, X, "cpu")
    orows = read_csv(OUT_INDEX)[1]
    Xo, _ = load_arrays([{**r, "word": vocab[0]} for r in orows], vocab, config)
    out = predict_logits(model, Xo, "cpu")
    np.savez(f, val=val, y=y, out=out)
    print("계산", key, val.shape, out.shape, flush=True)
    return val, y, out


def fit_t(lp, y):
    best = None
    for t in np.arange(0.5, 3.01, 0.05):
        q = softmax(lp / t, 1.0)
        nll = -np.log(q[np.arange(len(y)), y] + 1e-12).mean()
        if best is None or nll < best[0]:
            best = (nll, float(t))
    return best[1]


def f1_macro(pred, y, n, lo, hi):
    v = []
    for c in range(lo, hi):
        s = (y == c).sum()
        if s == 0:
            continue
        tp = ((pred == c) & (y == c)).sum()
        p = (pred == c).sum()
        pr = tp / p if p else 0
        rc = tp / s
        v.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return float(np.mean(v))


def main(argv=None):
    global M, CACHE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--cache", default="results/improve_v2")
    args = ap.parse_args(argv)
    M, CACHE = Path(args.models_dir), Path(args.cache)
    CACHE.mkdir(parents=True, exist_ok=True)
    L = {k: get_logits(k) for k in NAMES}
    y = L["T42"][1]
    for k in L:
        assert (L[k][1] == y).all(), k
    vocab = json.loads((M / NAMES["T42"] / "vocab.json").read_text(encoding="utf-8"))
    n = len(vocab)
    # 학습 단어 빈도(빈도 보정용)
    sp = read_split(SPLIT)
    cnt = np.zeros(n)
    for r in read_csv(INDEX)[1]:
        if r["word"] in vocab and (r["source"] == "team" or sp.get((r["source"], r["person_id"])) == "train"):
            cnt[vocab.index(r["word"])] += 1
    prior = (cnt + 1) / (cnt + 1).sum()

    def build(members, bias=0.0, tau=0.0):
        def f(which):  # which: 0 val, 2 out
            p = np.mean([softmax(L[m][which], 1.0) for m in members], axis=0)
            lp = np.log(p + 1e-12)
            if tau:
                lp = lp - tau * np.log(prior)
            if bias:
                lp = lp.copy()
                lp[:, :61] += bias
            return lp
        return f(0), f(2)

    attempts = [
        ("기준 Transformer s42", ["T42"], 0, 0),
        ("1 금융 가산점 +2", ["T42"], 2, 0),
        ("2 Transformer+GRU", ["T42", "G42"], 0, 0),
        ("3a Transformer seed 3개", ["T42", "T43", "T44"], 0, 0),
        ("3b 빈도 보정 tau 0.25", ["T42"], 0, 0.25),
        ("4w 가중 손실", ["Tw"], 0, 0),
        ("4a 증강", ["Ta"], 0, 0),
        ("4s 샘플러", ["Ts"], 0, 0),
        ("5 세 구조 앙상블", ["T42", "G42", "C42"], 0, 0),
    ]
    cooc = json.loads(Path("data/context/cooc_v2.json").read_text(encoding="utf-8"))
    seqs = [l.split() for l in open("data/context/sequences_consult_VL.csv", encoding="utf-8-sig").read().splitlines()[1:]]
    fin = y < 61
    rows_out = []
    for label, members, bias, tau in attempts:
        lpv, lpo = build(members, bias, tau)
        T = fit_t(lpv, y)
        pv, po = softmax(lpv, T), softmax(lpo, T)
        pred, conf = pv.argmax(1), pv.max(1)
        ok = conf >= 0.8
        top3 = (np.argsort(-pv, 1)[:, :3] == y[:, None]).any(1)
        co = po.max(1)
        cal = {"threshold": 0.8, "reject_threshold": 0.3}
        mask = cf.candidate_mask(pv, cal)
        inst, npos, _ = cf.build_instances(seqs, vocab, y, mask)
        h1, h3 = cf.hits(inst, pv, y, vocab, cooc, configs=[(0, "previous"), (0.25, "previous")])
        ip = np.array([p for p, *_ in inst])
        yy = np.array([y[i] for *_, i in inst])
        ctx = {}
        for g, sel in (("전체", np.ones(len(inst), bool)), ("금융", yy < 61), ("새", yy >= 61)):
            b = cf.position_mean(h3[:, sel], ip[sel], npos, np.ones(int(sel.sum())))
            ctx[g] = float(b[1] - b[0])
        r = {
            "시도": label, "T": round(T, 2),
            "전체F1": f1_macro(pred, y, n, 0, n), "금융F1": f1_macro(pred, y, n, 0, 61), "새F1": f1_macro(pred, y, n, 61, n),
            "금융top1": float((pred[fin] == y[fin]).mean()), "금융top3": float(top3[fin].mean()),
            "확정비율": float(ok.mean()), "확정오류": float((pred[ok] != y[ok]).mean()),
            "ECE": float(ece(pv, y)),
            "목록밖_잘못확정": float((co >= 0.8).mean()), "목록밖_알수없음": float((co < 0.3).mean()),
            "맥락_전체": ctx["전체"], "맥락_금융": ctx["금융"], "맥락_새": ctx["새"],
        }
        rows_out.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    Path(CACHE / "improve_all.json").write_text(json.dumps(rows_out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
