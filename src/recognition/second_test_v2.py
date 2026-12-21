"""v2 두 번째 시험. assets/v2_second_test.json의 고정값으로 후보들을 시험 자료에 한 번 돌린다.

실행(저장소 맨 위 폴더에서): python -m src.recognition.second_test_v2 --models-dir <모델 폴더> --cache <캐시 폴더>
값은 JSON에서만 읽는다. 시험 결과를 보고 바꾸는 입력은 없다.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from src.extract.make_split import read_split
from src.recognition import context_full as cf
from src.recognition.calibrate import ece, softmax
from src.recognition.data import load_arrays, select_rows
from src.recognition.predict import load_model
from src.recognition.train import predict_logits
from src.recognition.words_v2 import group_scores, v2_groups
from src.utils import read_csv

INDEX = "data/keypoints/index_v2.csv"
SPLIT = "data/splits/split_v1.csv"


def logits_for(models, key, cache, vocab, test_rows, outside_rows):
    f = cache / f"second_test_logits_{key}.npz"
    if f.exists():
        z = np.load(f)
        return z["test"], z["y"], z["out"]
    d = models / key
    model, v, config, _ = load_model(str(d))
    assert v == vocab, key
    X, y = load_arrays(test_rows, vocab, config)
    test = predict_logits(model, X, "cpu")
    Xo, _ = load_arrays([{**r, "word": vocab[0]} for r in outside_rows], vocab, config)
    out = predict_logits(model, Xo, "cpu")
    np.savez(f, test=test, y=y, out=out)
    print("계산", key, test.shape, out.shape, flush=True)
    return test, y, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--cache", default="results/improve_v2")
    ap.add_argument("--plan", default="assets/v2_second_test.json")
    ap.add_argument("--out", default="results/improve_v2/second_test.json")
    args = ap.parse_args(argv)
    models, cache = Path(args.models_dir), Path(args.cache)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    for name, want in plan["model_sha256_prefix"].items():
        got = hashlib.sha256((models / name / "model.pt").read_bytes()).hexdigest()[:16]
        if got != want:
            raise SystemExit(f"모델 파일이 고정 기록과 다름: {name} {got} != {want}")
    vocab = json.loads((models / "v2transformer_pre_s42" / "vocab.json").read_text(encoding="utf-8"))
    sp = read_split(SPLIT)
    test_rows = select_rows(read_csv(INDEX)[1], sp, "test", vocab)
    words = set(vocab)
    pool = [a for a in read_csv(INDEX)[1]
            if a["source"] == "aihub" and sp.get((a["source"], a["person_id"])) == "test" and a["word"] not in words]
    random.seed(42)
    outside_rows = random.sample(pool, 2000)
    keys = sorted({m for c in plan["candidates"] for m in c["members"]})
    L = {k: logits_for(models, k, cache, vocab, test_rows, outside_rows) for k in keys}
    y = L[keys[0]][1]
    for k in keys:
        assert (L[k][1] == y).all(), k
    # 샘플별 출처와 사람(첫 번째 시험과 같은 순서)
    _, y_ref, people, src, _, _ = cf.load_split_outputs(str(models / "v2transformer_pre_s42"), "test", index=INDEX)
    assert (y_ref == y).all()
    G = v2_groups(len(vocab))
    fin = y < 61
    cooc = json.loads(Path(plan["test"]["cooc"]).read_text(encoding="utf-8"))
    scen = [r["words"].split() for r in read_csv("assets/scenarios/sequences.csv")[1] if r["use"] == "eval"]
    consult = [l.split() for l in open("data/context/sequences_consult_VL.csv", encoding="utf-8-sig").read().splitlines()[1:]]
    results = []
    for cand in plan["candidates"]:
        ms = cand["members"]
        T, th, rj, lam = cand["temperature"], cand["confirm"], cand["reject"], cand["lambda"]

        def prob(which):
            p = np.mean([softmax(L[m][which], 1.0) for m in ms], axis=0)
            return softmax(np.log(p + 1e-12), T)

        pv, po = prob(0), prob(2)
        conf, pred = pv.max(1), pv.argmax(1)
        ok = conf >= th
        res = {"후보": cand["name"], "확정": th, "알수없음": rj, "온도": T, "lambda": lam, "n": int(len(y)), "ECE": ece(pv, y)}
        gs = group_scores(pv, y, G)
        for g, sc in gs.items():
            gm = np.isin(y, sorted(G[g]))
            res[g] = {**{k: float(v) for k, v in sc.items()},
                      "확정비율": float(ok[gm].mean()), "확정오류": float((pred[ok & gm] != y[ok & gm]).mean()),
                      "잘못거름": float((conf[gm] < rj).mean())}
        for s in sorted(set(src)):
            m = src == s
            sub = group_scores(pv[m], y[m], {"금융61": G["finance61"]})["금융61"] if (m & fin).any() else None
            res["출처_" + s] = {"n": int(m.sum()), "금융n": int((m & fin).sum()),
                                "금융top1": sub["top1_acc"] if sub else None, "금융macro_f1": sub["macro_f1"] if sub else None,
                                "확정오류": float((pred[ok & m] != y[ok & m]).mean())}
        co = po.max(1)
        res["목록밖"] = {"n": int(len(co)), "잘못확정": float((co >= th).mean()), "알수없음": float((co < rj).mean()),
                      "후보": float(((co >= rj) & (co < th)).mean())}
        mask = cf.candidate_mask(pv, {"threshold": th, "reject_threshold": rj})
        res["후보화면"] = {"비율": float(mask.mean()), "n": int(mask.sum())}
        ctx = {}
        for name, seqs in (("시나리오12", scen), ("상담순서", consult)):
            inst, npos, _ = cf.build_instances(seqs, vocab, y, mask)
            h1, h3 = cf.hits(inst, pv, y, vocab, cooc, configs=[(0, "previous"), (lam, "previous")])
            ip = np.array([p for p, *_ in inst])
            yy = np.array([y[i] for *_, i in inst])
            for g, sel in (("전체", np.ones(len(inst), bool)), ("금융", yy < 61), ("새", yy >= 61)):
                if sel.sum() == 0:
                    ctx[f"{name}_{g}"] = None
                    continue
                b = cf.position_mean(h3[:, sel], ip[sel], npos, np.ones(int(sel.sum())))
                ctx[f"{name}_{g}"] = {"샘플": int(sel.sum()), "증가": float(b[1] - b[0])}
        res["맥락"] = ctx
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
