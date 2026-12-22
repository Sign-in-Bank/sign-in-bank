"""인식 연결: 고객 패널의 좌표 -> 공통 형식 -> 인식 모델 v2 (predict_ensemble)

app.py가 부르는 함수
    warmup()                                   서버 시작 때 한 번. 모델·맥락 표를 미리 읽음
    recognize(segment, prev_word, context_words) word_segment 하나 인식
    rerank(top5, prev_word, context_words)       다른 칸이 바뀐 뒤 저장해 둔 top5로 후보만 다시 고름

파일 위치 (환경 변수로 바꿀 수 있음, 둘 다 GitHub에 올리지 않음)
    SIB_RECIPE   모델 묶음 설정. 기본 models/v2_ensemble.json  (팀 드라이브 09_모델)
                 temperature, threshold, reject_threshold, lambda, mix가 이 파일에 있음
    SIB_COOC     동시출현 표. 기본 data/context/cooc_v2.json   (팀 드라이브 08_맥락)
                 없으면 맥락 없이 동작 (후보는 모델 확률 순)
    SIB_BIGRAM   (선택) 앞 단어 표. 기본 없음
    SIB_FAKE_PREDICT=1  모델 없이 fake_predict로 (GUI 좌표만 먼저 연결해 볼 때)

정규화는 predict 안에서 하므로 여기서 하지 않는다 (src/recognition/README.md).
"""
import functools
import json
import os
from pathlib import Path

import numpy as np

from src.extract.to_common import mediapipe_to_common
from src.recognition import predict as rec

RECIPE = os.environ.get("SIB_RECIPE", "models/v2_ensemble.json")
COOC_PATH = os.environ.get("SIB_COOC", os.path.join("data", "context", "cooc_v2.json"))
BIGRAM_PATH = os.environ.get("SIB_BIGRAM")
USE_FAKE = os.environ.get("SIB_FAKE_PREDICT") == "1"

N_POINTS, N_DIMS = 75, 3  # MediaPipe 몸 33 + 왼손 21 + 오른손 21, (x, y, z)
CALIBRATION_KEYS = ("threshold", "reject_threshold", "lambda", "mix")

_ctx = {"ready": False, "cooc": None, "bigram": None, "calibration": {}}

# predict_ensemble은 부를 때마다 load_ensemble(recipe)을 부른다.
# 모델을 매번 다시 읽지 않도록, 캐시가 없으면 같은 recipe는 한 번만 읽게 감싼다.
if not hasattr(rec.load_ensemble, "cache_info"):
    rec.load_ensemble = functools.lru_cache(maxsize=4)(rec.load_ensemble)


def _read_json(path, what):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"[handlers] {what} 파일이 없어요: {p}  (맥락 없이 동작)")
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _load_context():
    if _ctx["ready"]:
        return
    _ctx["cooc"] = _read_json(COOC_PATH, "동시출현 표(cooc)")
    _ctx["bigram"] = _read_json(BIGRAM_PATH, "앞 단어 표(bigram)")
    _ctx["ready"] = True


def warmup():
    """맥락 표와 모델을 미리 읽는다. 모델이 없으면 FileNotFoundError (app.py가 안내만 출력)"""
    _load_context()
    if USE_FAKE:
        print("[handlers] SIB_FAKE_PREDICT=1: 모델 없이 fake_predict 사용")
        return
    spec, members, vocab = rec.load_ensemble(RECIPE)
    _ctx["calibration"] = {k: spec.get(k) for k in CALIBRATION_KEYS}
    print(f"[handlers] 모델 {len(members)}개, 단어 {len(vocab)}개, "
          f"맥락 표 {'있음' if _ctx['cooc'] else '없음'}, 설정 {_ctx['calibration']}")


def to_keypoints(segment):
    """word_segment의 frames (T, 75, 3, 못 찾은 점은 null) -> 공통 좌표 (T, 48, 2) 픽셀"""
    frames = segment.get("frames")
    try:
        raw = np.array(frames, dtype=np.float32)  # null(None) -> NaN
    except (TypeError, ValueError):
        raise ValueError("frames의 모양이 고르지 않아요 (프레임마다 75점 x 3값이어야 함)")
    if raw.ndim != 3 or raw.shape[1:] != (N_POINTS, N_DIMS) or len(raw) == 0:
        raise ValueError(f"frames 모양이 (T, 75, 3)이 아니에요: {raw.shape}")
    width, height = segment.get("width"), segment.get("height")
    if not (isinstance(width, (int, float)) and isinstance(height, (int, float))
            and width > 0 and height > 0):
        raise ValueError(f"width, height가 올바르지 않아요: {width}, {height}")
    return mediapipe_to_common(raw, width, height)


def recognize(segment, prev_word=None, context_words=None):
    """단어 한 구간 인식. 반환은 predict 결과 그대로 (src/recognition/README.md)
    좌표 문제는 ValueError, 모델 파일이 없으면 FileNotFoundError를 그대로 올린다"""
    _load_context()
    keypoints = to_keypoints(segment)
    if USE_FAKE:
        return rec.fake_predict(keypoints, prev_word=prev_word)
    return rec.predict_ensemble(keypoints, prev_word=prev_word, recipe=RECIPE,
                                bigram=_ctx["bigram"], cooc=_ctx["cooc"],
                                context_words=context_words)


def rerank(top5, prev_word=None, context_words=None):
    """저장해 둔 top5로 후보 3개를 다시 고른다 (모델은 다시 안 돌림).
    1번 후보는 그대로 모델 1등이고, 나머지 2개가 바뀐 맥락으로 다시 정해진다"""
    _load_context()
    return rec.decide(top5, prev_word, _ctx["calibration"], _ctx["bigram"], _ctx["cooc"],
                      context_words)
