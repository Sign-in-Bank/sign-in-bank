"""실시간 확인 도구: 자르기 -> 인식 -> 저장 흐름을 가짜 좌표로 시험한다."""
import numpy as np

from src.experiments.live_check import LiveSession
from src.extract import joints as J
from src.record.record_keypoints import KEY_SPACE
from src.record.storage import TeamStore

SIZE, FPS = (1280, 720), 20.0


def frame(up):
    """어깨는 고정, 손목만 올리거나 내린 원좌표 한 프레임."""
    raw = np.full((J.MP_RAW_POINTS, 3), 0.5, dtype=np.float32)
    raw[11, :2], raw[12, :2] = (0.6, 0.5), (0.4, 0.5)
    y = 0.4 if up else 0.99
    raw[13:23, 1] = y
    raw[J.MP_RAW_LEFT_HAND.start:J.MP_RAW_RIGHT_HAND.stop, 1] = y
    return raw


def fake_predict(kp):
    words = ["카드", "어제", "없다", "보내다", "통장"]
    return {"status": "confirmed", "word": "카드",
            "top5": [{"word": w, "prob": p} for w, p in zip(words, [0.9, 0.04, 0.03, 0.02, 0.01])]}


def make(tmp_path):
    return LiveSession(TeamStore(tmp_path), "P01", "front", ["카드"], 5, fake_predict)


def feed(session, pattern):
    for up, count in pattern:
        for _ in range(count):
            session.add_frame(frame(up), SIZE, FPS)


def test_sign_is_recognized_and_saved(tmp_path):
    session = make(tmp_path)
    session.handle_key(KEY_SPACE)
    feed(session, [(False, 10), (True, 20), (False, 30)])
    assert session.score("카드") == (1, 1, 1)
    row = session.store.rows()[0]
    with np.load(tmp_path / row["path"]) as f:
        assert f["raw"].shape == (28, 75, 3)  # 올림 20 + 앞뒤 여유 4
    assert (tmp_path / "live_log.csv").is_file()


def test_paused_and_hand_already_up_are_ignored(tmp_path):
    session = make(tmp_path)
    feed(session, [(False, 10), (True, 20), (False, 30)])  # 멈춘 상태
    session.handle_key(KEY_SPACE)
    feed(session, [(True, 20), (False, 30)])               # 시작할 때 이미 손이 올라가 있음
    assert session.store.rows() == []


def test_delete_removes_from_score(tmp_path):
    session = make(tmp_path)
    session.handle_key(KEY_SPACE)
    feed(session, [(False, 10), (True, 20), (False, 30)])
    session.handle_key(ord("d"))
    assert session.score("카드") == (0, 0, 0) and session.store.rows() == []
