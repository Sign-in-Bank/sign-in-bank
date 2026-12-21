"""서비스 검증(환경 차이): 웹캠으로 촬영한 평가용 좌표를 v2 앙상블에 넣어 채점한다.

촬영 데이터는 평가에만 쓴다. 학습 폴더(data/team)와 섞이지 않게 --out data/service_eval로 촬영한다.

하위 명령 (저장소 맨 위 폴더에서)
  baseline  시험 자료(말뭉치, AI Hub)에서 단어별 top-1, top-3를 저장된 출력으로 계산한다
  run       촬영한 좌표를 한 개씩 predict_ensemble에 넣어 샘플별 결과표를 만든다
  summary   조건별, 단어별 점수와 시험 자료 대비 하락 폭을 만든다
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.extract import joints as J
from src.extract.to_common import mediapipe_to_common
from src.recognition.segment import find_segments
from src.utils import read_csv, write_csv

ROOT_DEFAULT = "data/service_eval"
RECIPE = "models/v2_ensemble.json"
SAMPLES_CSV = "results/service_env_samples.csv"
BASELINE_CSV = "results/service_env_baseline.csv"
SUMMARY_CSV = "results/service_env_summary.csv"
LOGITS_DIR = "results/improve_v2"
INDEX_V2 = "data/keypoints/index_v2.csv"

SAMPLE_COLUMNS = ["sample_id", "person_id", "condition", "word", "rep", "n_frames", "fps",
                  "segment_sec", "hand_ratio", "status", "pred", "conf", "top3",
                  "top1_ok", "top3_ok", "confirmed_wrong", "latency_ms", "note"]


def hand_ratio(clip):
    """구간 안에서 두 손 중 하나라도 잡힌 프레임의 비율 (원인 분석용)."""
    hands = clip[:, J.LEFT_HAND.start:J.RIGHT_HAND.stop, :]
    seen = np.isfinite(hands).any(axis=(1, 2))
    return float(seen.mean())


def cut_clip(kp, fps):
    """학습 로더가 팀 영상을 자르는 방식 그대로: 가장 긴 동작 구간. 없으면 None."""
    segments = find_segments(kp, fps)
    if not segments:
        return None
    first, last = max(segments, key=lambda s: s[1] - s[0])
    return kp[first:last + 1]


def ece_from(conf, correct, bins=10):
    """보정 오차. calibrate.ece와 같은 계산이지만 1등 확신도와 맞음 여부만 받는다."""
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=bool)
    if len(conf) == 0:
        return float("nan")
    which = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in np.unique(which):
        m = which == b
        total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def score_sample(row, result, clip, vocab_words):
    """샘플 하나의 결과표 한 줄. result는 predict_ensemble의 결과."""
    top3 = [t["word"] for t in result["top5"][:3]]
    word = row["word"]
    return {
        "status": result["status"], "pred": result["top5"][0]["word"],
        "conf": round(result["top5"][0]["prob"], 4), "top3": "|".join(top3),
        "top1_ok": int(top3[0] == word), "top3_ok": int(word in top3),
        "confirmed_wrong": int(result["status"] == "confirmed" and result["word"] != word),
        "latency_ms": result["latency_ms"],
    }


def run_samples(root, recipe, predict=None, log=print):
    """root의 index.csv에 있는 촬영 샘플을 모두 채점한다. 목록에 없는 단어는 note에 적고 건너뛴다."""
    from src.record.storage import TeamStore
    if predict is None:
        from src.recognition.predict import load_ensemble, predict_ensemble
        vocab = set(load_ensemble(recipe)[2])
        predict = lambda kp: predict_ensemble(kp, None, recipe)  # noqa: E731
    else:
        vocab = None
    store = TeamStore(root)
    out = []
    for r in store.rows():
        base = {c: "" for c in SAMPLE_COLUMNS}
        base.update({k: r[k] for k in ("sample_id", "person_id", "condition", "word", "rep")})
        with np.load(store.root / r["path"]) as f:
            kp = mediapipe_to_common(f["raw"], int(f["width"]), int(f["height"]))
            fps = float(f["fps"])
        base.update(n_frames=len(kp), fps=round(fps, 1))
        if vocab is not None and r["word"] not in vocab:
            out.append({**base, "note": "word_not_in_vocab"})
            continue
        clip = cut_clip(kp, fps)
        if clip is None:
            out.append({**base, "status": "no_segment", "top1_ok": 0, "top3_ok": 0,
                        "confirmed_wrong": 0, "note": "no_segment"})
            continue
        base.update(segment_sec=round(len(clip) / fps, 2), hand_ratio=round(hand_ratio(clip), 3))
        try:
            result = predict(clip)
        except ValueError:
            out.append({**base, "status": "no_shoulders", "top1_ok": 0, "top3_ok": 0,
                        "confirmed_wrong": 0, "note": "no_shoulders"})
            continue
        out.append({**base, **score_sample(r, result, clip, vocab), "note": ""})
        log(f"{r['sample_id']}: {out[-1]['pred']} ({out[-1]['conf']}) 정답 {r['word']}")
    return out


def baseline_rows(words, recipe=RECIPE, logits_dir=LOGITS_DIR, index=INDEX_V2):
    """시험 자료(split test)에서 단어별 top-1, top-3. 출처(corpus, aihub, all)마다 한 줄.

    second_test_v2.py가 저장해 둔 멤버별 logits를 읽어 앙상블 확률을 다시 만든다.
    """
    from src.recognition import context_full as cf
    from src.recognition.calibrate import softmax
    spec = json.loads(Path(recipe).read_text(encoding="utf-8"))
    models = Path(recipe).parent
    logits, y = [], None
    for m in spec["members"]:
        z = np.load(Path(logits_dir) / f"second_test_logits_{m}.npz")
        logits.append(z["test"])
        y = z["y"]
    p = np.mean([softmax(l, 1.0) for l in logits], axis=0)
    probs = softmax(np.log(p + 1e-12), spec["temperature"])
    _, y_ref, _, src, vocab, _ = cf.load_split_outputs(str(models / spec["members"][0]), "test", index=index)
    assert (y_ref == y).all(), "정답 순서가 저장된 출력과 다름"
    top3 = np.argsort(-probs, axis=1)[:, :3]
    rows = []
    for w in words:
        if w not in vocab:
            rows.append({"word": w, "source": "all", "n": 0, "top1": "", "top3": "", "note": "word_not_in_vocab"})
            continue
        c = vocab.index(w)
        for name, mask in (("corpus", src == "corpus"), ("aihub", src == "aihub"), ("all", np.ones(len(y), bool))):
            sel = (y == c) & mask
            n = int(sel.sum())
            rows.append({"word": w, "source": name, "n": n,
                         "top1": round(float((probs[sel].argmax(1) == c).mean()), 4) if n else "",
                         "top3": round(float((top3[sel] == c).any(1).mean()), 4) if n else "",
                         "note": "" if n else "no_test_samples"})
    return rows


def _rate(rows, key):
    return float(np.mean([int(r[key]) for r in rows])) if rows else float("nan")


MIN_REF_N = 10  # 시험 자료에 이만큼 이상 있는 단어만 하락 폭 비교에 쓴다


def hand_bin(ratio):
    """손이 잡힌 프레임 비율 구간 이름 (원인 분석: 손이 덜 잡힐수록 점수가 떨어지는지)."""
    if ratio < 0.5:
        return "a_0.00-0.50"
    if ratio < 0.7:
        return "b_0.50-0.70"
    if ratio < 0.85:
        return "c_0.70-0.85"
    return "d_0.85-1.00"


def summarize(samples, baseline, min_ref_n=MIN_REF_N):
    """조건별, 단어별 점수. baseline 줄 중 source=all을 시험 자료 점수로 쓴다.

    하락 폭 = (촬영한 샘플의 단어별 시험 점수를 샘플 수로 가중 평균) - (촬영 점수). 양수면 떨어진 것이다.
    시험 자료에 min_ref_n개 미만인 단어는 기준이 흔들려서 하락 폭 계산에서 뺀다(촬영 점수는 그대로 센다).
    """
    base = {r["word"]: r for r in baseline
            if r["source"] == "all" and r["top1"] != "" and int(r["n"]) >= min_ref_n}
    groups = defaultdict(list)
    for s in samples:
        if s["note"] == "word_not_in_vocab":
            continue
        groups[("전체", "")].append(s)
        groups[("조건", s["condition"])].append(s)
        groups[("사람", s["person_id"])].append(s)
        groups[("단어", s["word"])].append(s)
        if s["hand_ratio"] != "":
            groups[("손잡힘", hand_bin(float(s["hand_ratio"])))].append(s)
    out = []
    for (kind, key), rows in sorted(groups.items()):
        confirmed = [r for r in rows if r["status"] == "confirmed"]
        scored = [r for r in rows if r["word"] in base]
        hands = [float(r["hand_ratio"]) for r in rows if r["hand_ratio"] != ""]
        row = {"group": kind, "key": key, "n": len(rows),
               "no_segment": sum(r["status"] == "no_segment" for r in rows),
               "top1": round(_rate(rows, "top1_ok"), 4), "top3": round(_rate(rows, "top3_ok"), 4),
               "ece": round(ece_from([float(r["conf"] or 0) for r in rows], [int(r["top1_ok"]) for r in rows]), 4),
               "confirm_rate": round(len(confirmed) / len(rows), 4),
               "confirm_error": round(_rate(confirmed, "confirmed_wrong"), 4) if confirmed else "",
               "hand_ratio": round(float(np.mean(hands)), 3) if hands else "",
               "ref_top1": "", "ref_top3": "", "drop_top1": "", "drop_top3": "",
               "note": "n<10: 보정 오차는 참고용" if len(rows) < 10 else ""}
        if len(scored) < len(rows):
            row["note"] = (row["note"] + " " if row["note"] else "") + \
                f"하락 폭은 기준 있는 {len(scored)}개만"
        if scored:
            ref1 = float(np.mean([float(base[r["word"]]["top1"]) for r in scored]))
            ref3 = float(np.mean([float(base[r["word"]]["top3"]) for r in scored]))
            row.update(ref_top1=round(ref1, 4), ref_top3=round(ref3, 4),
                       drop_top1=round(ref1 - _rate(scored, "top1_ok"), 4),
                       drop_top3=round(ref3 - _rate(scored, "top3_ok"), 4))
        out.append(row)
    return out


SUMMARY_COLUMNS = ["group", "key", "n", "no_segment", "top1", "top3", "ece", "confirm_rate",
                   "confirm_error", "hand_ratio", "ref_top1", "ref_top3", "drop_top1", "drop_top3", "note"]
BASELINE_COLUMNS = ["word", "source", "n", "top1", "top3", "note"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--words", required=True, help="쉼표로 구분한 시연 단어")
    b.add_argument("--recipe", default=RECIPE)
    b.add_argument("--out", default=BASELINE_CSV)
    r = sub.add_parser("run")
    r.add_argument("--root", default=ROOT_DEFAULT)
    r.add_argument("--recipe", default=RECIPE)
    r.add_argument("--out", default=SAMPLES_CSV)
    s = sub.add_parser("summary")
    s.add_argument("--samples", default=SAMPLES_CSV)
    s.add_argument("--baseline", default=BASELINE_CSV)
    s.add_argument("--out", default=SUMMARY_CSV)
    args = ap.parse_args(argv)

    if args.cmd == "baseline":
        words = [w.strip() for w in args.words.split(",") if w.strip()]
        rows = baseline_rows(words, args.recipe)
        write_csv(args.out, BASELINE_COLUMNS, rows)
        print(f"저장: {args.out} ({len(rows)}줄)")
    elif args.cmd == "run":
        rows = run_samples(args.root, args.recipe)
        write_csv(args.out, SAMPLE_COLUMNS, rows)
        print(f"저장: {args.out} ({len(rows)}개)")
    else:
        rows = summarize(read_csv(args.samples)[1], read_csv(args.baseline)[1])
        write_csv(args.out, SUMMARY_COLUMNS, rows)
        for r in rows:
            if r["group"] in ("전체", "조건"):
                print(f"{r['group']} {r['key'] or '-':<14} n={r['n']:<3} top1={r['top1']} top3={r['top3']} "
                      f"ECE={r['ece']} 하락(top1)={r['drop_top1']}")
        print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
