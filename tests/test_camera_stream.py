"""화면이 바뀌면 서버가 실시간 자르기를 멈추는지 (state.camera, stream_stop)

실행 (sign-in-bank 폴더에서): python -m pytest tests/test_camera_stream.py -q
"""
import pytest
from fastapi.testclient import TestClient

from src.server import app as A
from src.server import event_log
from src.server.session import Session

START = {"type": "stream_start", "fps": 20, "width": 640, "height": 480}
CARD = {"id": "T-button", "kind": "decision", "question": "멈출까요?"}


def frame(raised):
    """두 어깨 + 손목. raised면 손목이 어깨 위로"""
    f = [[None, None, None] for _ in range(75)]
    f[11], f[12] = [0.6, 0.4, 0.0], [0.4, 0.4, 0.0]
    y = 0.3 if raised else 0.9
    f[15], f[16] = [0.6, y, 0.0], [0.4, y, 0.0]
    return f


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(A, "session", Session())
    monkeypatch.setattr(A, "stream", None)
    monkeypatch.setattr(A, "stopped", False)
    monkeypatch.setattr(A, "load_cards", lambda: [CARD])
    monkeypatch.setattr(event_log, "ENABLED", False)
    return TestClient(A.app)


def until(ws, kind):
    """kind 메시지가 올 때까지 받은 것을 모은다"""
    out = []
    while True:
        m = ws.receive_json()
        out.append(m)
        if m["type"] == kind:
            return out


def test_done_while_hand_is_up_stops_stream_and_drops_the_motion(client):
    A.session.add_word({"status": "confirmed", "word": "카드", "candidates": []})
    with client.websocket_connect("/ws/customer") as ws:
        assert ws.receive_json()["camera"] == "on"
        ws.send_json(START)
        ws.receive_json()
        ws.send_json({"type": "stream_frames", "frames": [frame(False)] * 3 + [frame(True)] * 10})
        assert ws.receive_json() == {"type": "motion", "in_motion": True}
        ws.send_json({"type": "done"})
        got = until(ws, "state")
        assert {"type": "stream_stop", "reason": "done"} in got
        assert got[-1]["camera"] == "button" and [w["word"] for w in got[-1]["words"]] == ["카드"]
        assert A.stream is None

        # 멈춘 뒤 늦게 온 프레임과 stream_end는 오류 없이 버린다
        ws.send_json({"type": "stream_frames", "frames": [frame(True)] * 3})
        ws.send_json({"type": "stream_end"})
        ws.send_json({"type": "word_pick", "index": 9, "word": "x"})  # 다음 답이 이 오류여야 함
        m = ws.receive_json()
        assert m["type"] == "error" and m["code"] == "bad_input"


def test_button_card_stops_stream_and_refuses_new_stream(client):
    s = A.session
    s.add_word({"status": "confirmed", "word": "카드", "candidates": []})
    s.done(); s.start_send(); s.finish_send({"guard": "pass", "sentence": "문장"})
    with client.websocket_connect("/ws/customer") as c, client.websocket_connect("/ws/staff") as st:
        c.receive_json(); st.receive_json(); st.receive_json()
        c.send_json(START)          # SENT(button)에서 고객이 직접 켬
        c.receive_json()
        st.send_json({"type": "card", "card_id": "T-button"})
        got = until(c, "state")
        assert {"type": "stream_stop", "reason": "card"} in got and got[-1]["camera"] == "off"
        c.send_json(START)          # 버튼 화면에서는 시작할 수 없음
        m = c.receive_json()
        assert m["type"] == "error" and m["code"] == "bad_state"


def test_frames_without_start_are_still_an_error(client):
    with client.websocket_connect("/ws/customer") as ws:
        ws.receive_json()
        ws.send_json({"type": "stream_frames", "frames": [frame(False)]})
        assert ws.receive_json()["code"] == "bad_state"
