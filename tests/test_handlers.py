"""src/server/handlers.py 연결 테스트 (모델 파일 없이 돌아감)

- 좌표 변환: frames(T, 75, 3, null 포함) -> (T, 48, 2)
- predict_ensemble에 prev_word, cooc, context_words가 제대로 넘어가는지 (진짜 모델 대신 가짜로 바꿔 끼움)
- 후보 다시 고르기: 저장한 top5로 decide를 불러 1번 후보가 모델 1등인지

실행 (sign-in-bank 폴더에서): python -m pytest tests/test_handlers.py -q
"""
import numpy as np
import pytest

from src.server import handlers


def frames(t=4, missing_left_hand=True):
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.2, 0.8, size=(t, 75, 3)).tolist()
    if missing_left_hand:
        for f in raw:
            for i in range(33, 54):  # 왼손 21점을 못 찾음
                f[i] = [None, None, None]
    return raw


def segment(**kw):
    return {"type": "word_segment", "frames": frames(), "fps": 30, "width": 1280, "height": 720, **kw}


def test_to_keypoints_shape_and_null():
    kp = handlers.to_keypoints(segment())
    assert kp.shape == (4, 48, 2)
    assert np.isnan(kp).any()          # 못 찾은 왼손은 NaN으로
    assert np.isfinite(kp).any()       # 나머지는 값이 있음


@pytest.mark.parametrize("bad", [
    {"frames": []},
    {"frames": [[[0.1, 0.2, 0.3]] * 74]},            # 점이 75개가 아님
    {"frames": [[[0.1, 0.2]] * 75]},                 # x, y, z가 아님
    {"frames": [[[0.1, 0.2, 0.3]] * 75, [[0.1]]]},   # 프레임마다 모양이 다름
    {"width": 0},
    {"height": None},
])
def test_to_keypoints_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        handlers.to_keypoints(segment(**bad))


def test_recognize_passes_context(monkeypatch):
    seen = {}

    def fake_ensemble(keypoints, prev_word=None, recipe=None, bigram=None, cooc=None, context_words=None):
        seen.update(shape=keypoints.shape, prev=prev_word, recipe=recipe, cooc=cooc, ctx=context_words)
        return {"status": "candidates", "word": None, "candidates": [], "top5": [],
                "context_used": False, "threshold": None, "model_version": "t", "latency_ms": 0}

    monkeypatch.setattr(handlers.rec, "predict_ensemble", fake_ensemble)
    monkeypatch.setattr(handlers, "USE_FAKE", False)
    monkeypatch.setitem(handlers._ctx, "ready", True)
    monkeypatch.setitem(handlers._ctx, "cooc", {"vocab": ["카드"], "count": {}})

    handlers.recognize(segment(), prev_word="카드", context_words=["카드", "어제"])
    assert seen["shape"] == (4, 48, 2)
    assert seen["prev"] == "카드" and seen["ctx"] == ["카드", "어제"]
    assert seen["recipe"] == handlers.RECIPE and seen["cooc"] is not None


def test_rerank_keeps_model_top1():
    top5 = [{"word": w, "prob": p} for w, p in
            (("잃어버리다", 0.46), ("멈추다", 0.21), ("카드", 0.10), ("돈", 0.08), ("어제", 0.05))]
    result = handlers.rerank(top5, prev_word="카드", context_words=["카드"])
    assert result["candidates"][0]["word"] == "잃어버리다"
    assert len(result["candidates"]) == 3
