"""실시간 자르기 서버 처리: 연결이 끊길 때 정리, 몸이 안 보일 때 no_body 알림.

실행 (sign-in-bank 폴더에서): python -m pytest tests/test_stream_cleanup.py -q
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.recognition.segment import StreamSegmenter
from src.server import app as A
from src.server import event_log

FPS, W, H = 20, 640, 480
START = {"type": "stream_start", "fps": FPS, "width": W, "height": H}
EMPTY = [[None, None, None]] * 75  # 몸이 하나도 안 잡힌 프레임


def body_frame():
    """두 어깨(MediaPipe 몸 11, 12번)만 잡힌 프레임"""
    f = [[None, None, None] for _ in range(75)]
    f[11], f[12] = [0.6, 0.4, 0.0], [0.4, 0.4, 0.0]
    return f


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "rooms", {})  # 테스트마다 빈 상담방에서 시작 (주소에 room이 없으면 default 방)
    monkeypatch.setattr(event_log, "ENABLED", False)
    return TestClient(A.app)  # with를 쓰지 않아 모델을 미리 읽지 않는다


def drain(ws):
    """stream_end가 돌려주는 state까지 받은 메시지를 모은다"""
    out = []
    while True:
        m = ws.receive_json()
        out.append(m)
        if m.get("type") == "state":
            return out


def test_segmenter_counts_frames_without_shoulders():
    seg = StreamSegmenter(FPS)
    f = np.full((48, 2), np.nan)
    for _ in range(5):
        seg.push(f)
    assert seg.body_lost_frames == 5
    f[0], f[1] = (400, 300), (500, 300)  # 어깨가 다시 잡힘
    seg.push(f)
    assert seg.body_lost_frames == 0


def test_no_body_is_sent_once_after_2_seconds_and_cleared_when_seen_again(client):
    with client.websocket_connect("/ws/customer") as ws:
        ws.receive_json()
        ws.send_json(START)
        ws.receive_json()
        ws.send_json({"type": "stream_frames", "frames": [EMPTY] * 39})  # 1.95초: 아직 아님
        ws.send_json({"type": "stream_frames", "frames": [EMPTY] * 30})  # 40프레임을 넘김
        ws.send_json({"type": "stream_frames", "frames": [EMPTY] * 30})  # 계속 안 보여도 또 보내지 않음
        ws.send_json({"type": "stream_frames", "frames": [body_frame()] * 3})
        ws.send_json({"type": "stream_end"})
        got = [m for m in drain(ws) if m["type"] == "no_body"]
    assert got == [{"type": "no_body", "lost": True}, {"type": "no_body", "lost": False}]


def test_no_alert_when_body_is_visible(client):
    with client.websocket_connect("/ws/customer") as ws:
        ws.receive_json()
        ws.send_json(START)
        ws.receive_json()
        ws.send_json({"type": "stream_frames", "frames": [body_frame()] * 100})
        ws.send_json({"type": "stream_end"})
        assert not [m for m in drain(ws) if m["type"] == "no_body"]


def test_disconnect_drops_the_half_done_stream_but_keeps_recognized_words(client):
    A.get_room(A.DEFAULT_ROOM).session.add_word({"status": "confirmed", "word": "카드", "candidates": []})
    with client.websocket_connect("/ws/customer") as ws:
        ws.receive_json()
        ws.send_json(START)
        ws.receive_json()
        ws.send_json({"type": "stream_frames", "frames": [body_frame()] * 10})
    assert A.get_room(A.DEFAULT_ROOM).stream is None  # 하던 단어는 버렸다
    with client.websocket_connect("/ws/customer") as ws:
        first = ws.receive_json()  # 새로 접속하면 지금까지의 단어 목록을 받는다
        assert [w["word"] for w in first["words"]] == ["카드"]
        ws.send_json({"type": "stream_frames", "frames": [body_frame()]})  # stream_start 없이
        assert ws.receive_json()["code"] == "bad_state"


def test_old_connection_closing_late_does_not_drop_the_new_stream(client):
    old = client.websocket_connect("/ws/customer")
    old_ws = old.__enter__()
    old_ws.receive_json()
    old_ws.send_json(START)
    old_ws.receive_json()
    with client.websocket_connect("/ws/customer") as new_ws:  # 새로고침: 새 연결이 먼저 스트림을 시작
        new_ws.receive_json()
        new_ws.send_json(START)
        new_ws.receive_json()
        old.__exit__(None, None, None)  # 그다음 옛 연결이 닫힌다
        assert A.get_room(A.DEFAULT_ROOM).stream is not None  # 새 스트림은 그대로
        new_ws.send_json({"type": "stream_frames", "frames": [body_frame()] * 3})
        new_ws.send_json({"type": "stream_end"})
        drain(new_ws)
