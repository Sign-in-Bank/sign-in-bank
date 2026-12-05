"""단어 한 구간의 좌표 -> 인식 결과. 서버는 predict 또는 fake_predict를 부른다."""
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.preprocess.normalize import preprocess_with_config
from src.recognition.calibrate import softmax
from src.recognition.context import rerank


def decide(top5, previous, calibration, bigram=None, cooc=None, context_words=None):
    """확정 여부는 모델 1등 확률로, 맥락은 나머지 후보 두 개를 고를 때만 쓴다.

    context_words(함께 인식한 다른 단어들)를 주면 상담 데이터 표는 그 단어들을 모두 본다.
    나중에 단어가 늘면 저장해 둔 top5로 이 함수를 다시 불러 후보를 새로 고를 수 있다.
    """
    lam = calibration.get("lambda") or 0
    words = [previous] if context_words is None else context_words
    used = bool(lam and ((bigram and previous) or (cooc and any(words))))
    candidates = rerank(top5, previous, lam if used else 0, bigram, cooc,
                        calibration.get("mix") or 0, others=context_words)
    best = top5[0]
    threshold = calibration.get("threshold")
    reject = calibration.get("reject_threshold")
    status, word = "candidates", None
    if threshold is not None and best["prob"] >= threshold:
        status, word = "confirmed", best["word"]
    elif reject is not None and best["prob"] < reject:
        status = "unknown"
    return {"status": status, "word": word, "candidates": candidates, "top5": top5,
            "context_used": used, "threshold": threshold}


def fake_predict(keypoints=None, prev_word=None, model_dir=None, bigram=None, cooc=None,
                 context_words=None, status="candidates"):
    """모델 없이 정해진 값. status를 바꿔 세 화면을 모두 시험한다. 단어와 숫자는 가짜.

    predict와 같은 인자를 받으므로 서버는 함수 이름만 바꾸면 된다.
    keypoints, model_dir, bigram, cooc, context_words는 쓰지 않는다.
    """
    probs = {"confirmed": [0.93, 0.03, 0.02, 0.01, 0.01],
             "candidates": [0.46, 0.31, 0.12, 0.06, 0.05],
             "unknown": [0.12, 0.11, 0.10, 0.09, 0.08]}[status]
    words = ["잃어버리다", "없다", "보내다", "카드", "어제"]
    top5 = [{"word": w, "prob": p} for w, p in zip(words, probs)]
    result = decide(top5, prev_word, {"threshold": 0.8, "reject_threshold": 0.2})
    return {**result, "model_version": "fake", "latency_ms": 0}


@lru_cache(maxsize=2)
def load_model(model_dir):
    """모델은 한 번만 읽고 다시 쓴다."""
    import torch

    from src.recognition.encoders import SignModel

    folder = Path(model_dir)

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    vocab, config = read("vocab.json"), read("config.json")
    model = SignModel(config["encoder"], len(vocab))
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()
    return model, vocab, config["preprocess"], read("calibration.json")


def predict(keypoints, prev_word=None, model_dir="models/current", bigram=None, cooc=None,
            context_words=None):
    """keypoints: 공통 관절 (T, 48, 2) 정규화 전. 정규화는 여기서 한다."""
    import torch

    start = time.perf_counter()
    model, vocab, config, calibration = load_model(str(model_dir))
    x = preprocess_with_config(keypoints, config)
    with torch.no_grad():
        logits = model(torch.from_numpy(x.reshape(1, len(x), -1))).numpy()
    probs = softmax(logits, calibration["temperature"])[0]
    top5 = [{"word": vocab[i], "prob": float(probs[i])} for i in np.argsort(-probs)[:5]]
    result = decide(top5, prev_word, calibration, bigram, cooc, context_words)
    return {**result, "model_version": Path(model_dir).name,
            "latency_ms": round((time.perf_counter() - start) * 1000)}
