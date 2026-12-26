"""서버와 인식·LLM 코드를 잇는 곳

app.py가 부르는 함수
    warmup()                                      서버 시작 때 한 번. 모델·맥락 표를 읽고, LLM은 뒤에서 미리 부름
    recognize(segment, prev_word, context_words)  word_segment 하나 인식 (frames가 (T, 75, 3))
    recognize_keypoints(kp, prev_word, context_words)  공통 좌표 (T, 48, 2)로 인식 (실시간 자르기에서)
    rerank(top5, prev_word, context_words)        다른 칸이 바뀐 뒤 저장해 둔 top5로 후보만 다시 고름
    frame_to_common(landmarks, width, height)     프레임 하나 (75, 3) -> (48, 2)
    new_segmenter(fps)                            실시간 자르기 (src/recognition/segment.py)
    summarize(words)                              LLM 문장 정리 (src/llm/service.py). 못 읽으면 이 함수가 없음

파일 위치 (환경 변수로 바꿀 수 있음, 둘 다 GitHub에 올리지 않음)
    SIB_RECIPE   모델 묶음 설정. 기본: models/demo500b_ensemble.json이 있으면 그것, 없으면 models/v2_ensemble.json
                 (팀 드라이브 09_모델. 켤 때 로그에 어느 묶음인지 찍힘)
                 temperature, threshold, reject_threshold, lambda, mix가 이 파일에 있음
    SIB_COOC     동시출현 표. 기본 data/context/cooc_v2.json   (팀 드라이브 08_맥락)
                 없으면 맥락 없이 동작 (후보는 모델 확률 순)
    SIB_BIGRAM   (선택) 앞 단어 표. 기본 없음
    SIB_FAKE_PREDICT=1  모델 없이 fake_predict로 (GUI 좌표만 먼저 연결해 볼 때)
    SIB_FAKE_LLM=1      LLM 없이 서버의 가짜 문장으로

정규화는 predict 안에서 하므로 여기서 하지 않는다 (src/recognition/README.md).
"""
import functools
import json
import os
import threading
from pathlib import Path

import numpy as np

from src.extract.to_common import mediapipe_to_common
from src.recognition import predict as rec

DEMO_RECIPE = os.path.join("models", "demo500b_ensemble.json")  # 시연용 (#84, 단어 500개)
BASE_RECIPE = os.path.join("models", "v2_ensemble.json")
RECIPE = os.environ.get("SIB_RECIPE") or (DEMO_RECIPE if os.path.exists(DEMO_RECIPE) else BASE_RECIPE)
COOC_PATH = os.environ.get("SIB_COOC", os.path.join("data", "context", "cooc_v2.json"))
BIGRAM_PATH = os.environ.get("SIB_BIGRAM")
USE_FAKE = os.environ.get("SIB_FAKE_PREDICT") == "1"
USE_FAKE_LLM = os.environ.get("SIB_FAKE_LLM") == "1"

N_POINTS, N_DIMS = 75, 3  # MediaPipe 몸 33 + 왼손 21 + 오른손 21, (x, y, z)
CALIBRATION_KEYS = ("threshold", "reject_threshold", "lambda", "mix")

_ctx = {"ready": False, "cooc": None, "bigram": None, "calibration": {}}

# predict_ensemble은 부를 때마다 load_ensemble(recipe)을 부른다.
# 모델을 매번 다시 읽지 않도록, 캐시가 없으면 같은 recipe는 한 번만 읽게 감싼다.
if not hasattr(rec.load_ensemble, "cache_info"):
    rec.load_ensemble = functools.lru_cache(maxsize=4)(rec.load_ensemble)

# LLM은 kiwipiepy, Ollama 같은 것이 필요하다. 못 읽어도 인식은 돌아가야 하므로 따로 읽는다.
llm = None
if not USE_FAKE_LLM:
    try:
        from src.llm import service as llm
    except Exception as e:
        print(f"[handlers] LLM을 쓰지 못해서 가짜 문장으로 동작해요: {type(e).__name__}: {e}")
        llm = None


# ---------- 준비 ----------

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


def _warm_llm():
    try:
        llm.warmup()
        print("[handlers] LLM 준비 끝")
    except Exception as e:
        print(f"[handlers] LLM을 미리 부르지 못했어요 (보낼 때 다시 시도): {type(e).__name__}: {e}")


def warmup():
    """맥락 표와 모델을 미리 읽는다. LLM은 오래 걸릴 수 있어 뒤에서 따로 부른다.
    모델이 없으면 FileNotFoundError (app.py가 안내만 출력)"""
    if llm is not None:
        threading.Thread(target=_warm_llm, daemon=True).start()
    _load_context()
    if USE_FAKE:
        print("[handlers] SIB_FAKE_PREDICT=1: 모델 없이 fake_predict 사용")
        return
    spec, members, vocab = rec.load_ensemble(RECIPE)
    _ctx["calibration"] = {k: spec.get(k) for k in CALIBRATION_KEYS}
    print(f"[handlers] 모델 묶음 {os.path.basename(RECIPE)}, 모델 {len(members)}개, 단어 {len(vocab)}개, "
          f"맥락 표 {'있음' if _ctx['cooc'] else '없음'}, 설정 {_ctx['calibration']}")


# ---------- 좌표 변환 ----------

def _check_size(width, height):
    if not (isinstance(width, (int, float)) and isinstance(height, (int, float))
            and width > 0 and height > 0):
        raise ValueError(f"width, height가 올바르지 않아요: {width}, {height}")


def to_keypoints(segment):
    """word_segment의 frames (T, 75, 3, 못 찾은 점은 null) -> 공통 좌표 (T, 48, 2) 픽셀"""
    try:
        raw = np.array(segment.get("frames"), dtype=np.float32)  # null(None) -> NaN
    except (TypeError, ValueError):
        raise ValueError("frames의 모양이 고르지 않아요 (프레임마다 75점 x 3값이어야 함)")
    if raw.ndim != 3 or raw.shape[1:] != (N_POINTS, N_DIMS) or len(raw) == 0:
        raise ValueError(f"frames 모양이 (T, 75, 3)이 아니에요: {raw.shape}")
    _check_size(segment.get("width"), segment.get("height"))
    return mediapipe_to_common(raw, segment["width"], segment["height"])


def frame_to_common(landmarks, width, height):
    """프레임 하나 (75, 3) -> 공통 좌표 (48, 2) 픽셀"""
    try:
        raw = np.array([landmarks], dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("프레임 모양이 고르지 않아요 (75점 x 3값이어야 함)")
    if raw.shape != (1, N_POINTS, N_DIMS):
        raise ValueError(f"프레임 모양이 (75, 3)이 아니에요: {raw.shape[1:]}")
    _check_size(width, height)
    return mediapipe_to_common(raw, width, height)[0]


def new_segmenter(fps):
    """실시간 자르기. push(공통 좌표 프레임)가 끝난 단어 구간 목록을 돌려준다"""
    from src.recognition.segment import StreamSegmenter
    if not (isinstance(fps, (int, float)) and fps > 0):
        raise ValueError(f"fps가 올바르지 않아요: {fps}")
    return StreamSegmenter(fps)


# ---------- 인식 ----------

def recognize_keypoints(keypoints, prev_word=None, context_words=None):
    """공통 좌표 (T, 48, 2)로 인식. 반환은 predict 결과 그대로 (src/recognition/README.md)
    좌표 문제는 ValueError, 모델 파일이 없으면 FileNotFoundError를 그대로 올린다"""
    _load_context()
    if USE_FAKE:
        return rec.fake_predict(keypoints, prev_word=prev_word)
    return rec.predict_ensemble(keypoints, prev_word=prev_word, recipe=RECIPE,
                                bigram=_ctx["bigram"], cooc=_ctx["cooc"],
                                context_words=context_words)


def recognize(segment, prev_word=None, context_words=None):
    """word_segment 하나 인식"""
    return recognize_keypoints(to_keypoints(segment), prev_word, context_words)


def rerank(top5, prev_word=None, context_words=None):
    """저장해 둔 top5로 후보 3개를 다시 고른다 (모델은 다시 안 돌림).
    1번 후보는 그대로 모델 1등이고, 나머지 2개가 바뀐 맥락으로 다시 정해진다"""
    _load_context()
    return rec.decide(top5, prev_word, _ctx["calibration"], _ctx["bigram"], _ctx["cooc"],
                      context_words)


# ---------- 문장 정리 (LLM) ----------

if llm is not None:
    def summarize(words):
        """고객이 확인한 단어 -> {"guard", "sentence", "source", "gen_ms"} (src/llm/service.py)"""
        return llm.summarize(words)
