"""저장된 촬영 좌표를 웹캠처럼 프레임 단위로 흘려 보내 자르기부터 인식까지 돌려 본다.

프론트나 웹캠 없이 "연속 영상에서 단어를 알아서 잘라 인식하는" 전체 길을 시험한다.
촬영 단어 영상 여러 개를 이어 붙여 문장 하나처럼 만들고, 프레임을 하나씩 StreamSegmenter에 넣는다.

사용 (저장소 맨 위 폴더에서)
  python -m src.experiments.replay_stream --root data/team --words 보내다,여기,통장
  python -m src.experiments.replay_stream --root data/service_eval --words 카드,정지 --person P05 --no-model
"""
import argparse

import numpy as np

from src.extract.to_common import mediapipe_to_common
from src.recognition.segment import DEFAULTS, StreamSegmenter

RECIPE = "models/v2_ensemble.json"


def load_clip(store, row):
    """촬영 샘플 하나를 (공통 관절 좌표, fps)로 읽는다."""
    with np.load(store.root / row["path"]) as f:
        kp = mediapipe_to_common(f["raw"], int(f["width"]), int(f["height"]))
        return kp, float(f["fps"])


def pick_rows(rows, words, person=None, condition=None):
    """단어마다 조건에 맞는 첫 샘플을 고른다. 없으면 어떤 단어가 없는지 알려 준다."""
    chosen, missing = [], []
    for w in words:
        found = [r for r in rows if r["word"] == w
                 and (person is None or r["person_id"] == person)
                 and (condition is None or r["condition"] == condition)]
        (chosen.append(found[0]) if found else missing.append(w))
    if missing:
        raise SystemExit(f"촬영본에 없는 단어: {', '.join(missing)}")
    return chosen


def replay(kp, fps, predict=None, **params):
    """kp를 프레임 하나씩 넣어 구간을 찾고, predict가 있으면 구간마다 인식한다.

    돌려주는 목록의 한 줄: 구간 시작·끝(초), 닫힌 시각(초), 인식 결과(없으면 None).
    """
    seg = StreamSegmenter(fps, **params)
    out, prev = [], None

    def handle(found, now):
        nonlocal prev
        for s in found:
            result = None
            if predict is not None:
                try:
                    result = predict(s.kp, prev)
                except ValueError:
                    result = {"status": "no_shoulders", "word": None, "top5": []}
                if result["status"] == "confirmed":
                    prev = result["word"]
            out.append({"start_sec": s.first / fps, "end_sec": s.last / fps,
                        "closed_sec": now / fps, "result": result})

    for i, frame in enumerate(kp):
        handle(seg.push(frame), i)
    handle(seg.flush(), len(kp) - 1)
    return out


def describe(item):
    r = item["result"]
    head = (f"{item['start_sec']:.2f}~{item['end_sec']:.2f}초 "
            f"(길이 {item['end_sec'] - item['start_sec']:.2f}초, {item['closed_sec']:.2f}초에 확정)")
    if r is None:
        return head
    top = r["top5"][0] if r["top5"] else {"word": "-", "prob": 0.0}
    return f"{head} → {r['status']} {r['word'] or top['word']} ({top['prob']:.2f})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", default="data/team", help="촬영 폴더 (index.csv와 raw/가 있는 곳)")
    ap.add_argument("--words", required=True, help="이어 붙일 단어를 쉼표로 (순서대로)")
    ap.add_argument("--person", help="이 사람 영상만 쓴다")
    ap.add_argument("--condition", help="이 촬영 조건만 쓴다")
    ap.add_argument("--recipe", default=RECIPE)
    ap.add_argument("--no-model", action="store_true", help="자르기만 보고 인식은 안 한다")
    for key, value in DEFAULTS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=float, default=None,
                        help=f"자르기 기준값 (기본 {value})")
    a = ap.parse_args()

    from src.record.storage import TeamStore
    store = TeamStore(a.root)
    words = a.words.split(",")
    rows = pick_rows(store.rows(), words, a.person, a.condition)
    clips = [load_clip(store, r) for r in rows]
    fps_all = [f for _, f in clips]
    if max(fps_all) - min(fps_all) > 1.0:  # 30.0과 30.1처럼 측정 오차 정도는 같은 fps로 본다
        raise SystemExit(f"fps가 많이 다른 영상은 이어 붙일 수 없어요: {sorted(set(fps_all))}")
    fps = float(np.mean(fps_all))
    kp = np.concatenate([c for c, _ in clips])
    bounds = np.cumsum([0] + [len(c) for c, _ in clips]) / fps
    print(f"이어 붙인 영상: {len(kp)}프레임, {len(kp) / fps:.1f}초, fps {fps:.1f}")
    for w, a0, b0 in zip(words, bounds[:-1], bounds[1:]):
        print(f"  {w}: {a0:.2f}~{b0:.2f}초 영상")

    predict = None
    if not a.no_model:
        from src.recognition.predict import predict_ensemble
        predict = lambda k, prev: predict_ensemble(k, prev, a.recipe)  # noqa: E731

    params = {k: getattr(a, k) for k in DEFAULTS}
    items = replay(kp, fps, predict, **params)
    print(f"\n찾은 구간 {len(items)}개 (넣은 단어 {len(words)}개)")
    for n, item in enumerate(items, 1):
        print(f" {n}. {describe(item)}")
    if predict is not None and len(items) == len(words):
        got = [(i["result"]["word"] or (i["result"]["top5"][0]["word"] if i["result"]["top5"] else None))
               for i in items]
        right = sum(g == w for g, w in zip(got, words))
        print(f"\n순서대로 맞힌 단어 {right}/{len(words)}")


if __name__ == "__main__":
    main()
