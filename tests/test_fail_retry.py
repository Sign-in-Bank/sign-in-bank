"""연달아 3번 알아듣지 못하면 그림 버튼 화면으로 (프론트 기획)

[다 말했어요] 때 단어가 하나도 없거나 전부 미인식이면 실패 1번.
1·2번째는 retry(다시 하기), 3번째는 fallback(그림 버튼). 단어가 하나라도 인식되면 0으로.
일부만 미인식, 후보를 안 고름, 문장 생성 실패는 세지 않음.

실행 (sign-in-bank 폴더에서): python -m pytest tests/test_fail_retry.py -q
"""
import pytest
from fastapi.testclient import TestClient

from src.server import app as A
from src.server import event_log
from src.server.session import FAIL_LIMIT, Session, SessionError, State


def ok(word):
    return {"status": "confirmed", "word": word, "candidates": [{"word": word, "prob": 0.9, "score": 0.9}]}


UNKNOWN = {"status": "unknown", "word": None, "candidates": [{"word": "카드", "prob": 0.2, "score": 0.2}]}
CANDS = {"status": "candidates", "word": None, "candidates": [{"word": "카드", "prob": 0.5, "score": 0.5}]}


def test_limit_is_three():
    assert FAIL_LIMIT == 3


def test_all_unknown_is_a_fail_and_clears_words():
    s = Session()
    s.add_word(UNKNOWN); s.add_word(UNKNOWN)
    r = s.done()
    assert r == {"type": "retry", "fails": 1, "fail_limit": 3, "reason": "all_unknown"}
    assert s.words == [] and s.state == State.INPUT and s.camera_mode() == "on"


def test_some_unknown_is_not_a_fail():
    s = Session()
    s.add_word(ok("카드")); s.add_word(UNKNOWN)
    assert s.done()["type"] == "review" and s.fails == 0


def test_candidates_count_as_recognized():
    s = Session()
    s.add_word(CANDS)
    assert s.done()["type"] == "review" and s.fails == 0


def test_third_fail_switches_to_picture_buttons():
    s = Session()
    assert s.done()["fails"] == 1                    # 단어 없음
    s.add_word(UNKNOWN)
    assert s.done()["fails"] == 2                    # 전부 미인식
    r = s.done()
    assert r == {"type": "fallback", "mode": "buttons", "fails": 3, "reason": "no_words"}
    assert s.fallback == "buttons" and s.camera_mode() == "off"
    assert s.snapshot()["fallback"] == "buttons"
    with pytest.raises(SessionError):
        s.check_segment()                            # 그림 버튼 화면에서는 수어를 받지 않음
    with pytest.raises(SessionError):
        s.done()


def test_success_resets_the_count():
    s = Session()
    s.done(); s.done()
    assert s.fails == 2
    s.add_word(ok("카드"))
    s.done()
    assert s.fails == 0


def test_llm_fail_is_not_counted():
    s = Session()
    s.add_word(ok("카드")); s.done(); s.start_send()
    s.finish_send({"guard": "fail"})
    assert s.fails == 0


def test_picking_intent_goes_to_staff():
    s = Session()
    s.done(); s.done(); s.done()
    summary = s.pick_intent("카드 분실", "카드를 잃어버렸어요")
    assert summary["intent"] == {"value": "카드 분실", "text": "카드를 잃어버렸어요"}
    assert summary["words"] == [] and summary["source"] == "button"
    assert s.state == State.SENT and s.fallback is None and s.fails == 0
    with pytest.raises(SessionError):
        s.pick_intent("카드 분실")                   # 그림 버튼 화면이 아님


def test_fail_in_a_later_round():
    s = Session()
    s.add_word(ok("카드")); s.done(); s.start_send(); s.finish_send({"guard": "pass", "sentence": "카드"})
    r = s.done()                                     # 다음 답변에서 아무것도 인식 안 됨
    assert r["type"] == "retry" and s.state == State.SENT and s.words[0]["word"] == "카드"


# ---------- app ----------

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(A, "session", Session())
    monkeypatch.setattr(A, "stream", None)
    monkeypatch.setattr(A, "stopped", False)
    monkeypatch.setattr(event_log, "ENABLED", False)
    return TestClient(A.app)


def until(ws, kind):
    while True:
        m = ws.receive_json()
        if m["type"] == kind:
            return m


def test_three_fails_then_intent_over_websocket(client):
    with client.websocket_connect("/ws/customer") as c, client.websocket_connect("/ws/staff") as s:
        c.receive_json(); s.receive_json(); s.receive_json()
        for n in (1, 2):
            c.send_json({"type": "done"})
            assert until(c, "retry")["fails"] == n
            assert until(s, "retry")["fails"] == n       # 직원도 봄
        c.send_json({"type": "done"})
        assert until(c, "fallback")["mode"] == "buttons"
        assert until(c, "state")["camera"] == "off"
        c.send_json({"type": "intent", "value": "적금 해지", "text": "적금을 깨고 싶어요"})
        summary = until(s, "summary")
        assert summary["intent"]["value"] == "적금 해지"
        assert until(c, "sent")["guard"] == "none"
        assert A.session.state == State.SENT
