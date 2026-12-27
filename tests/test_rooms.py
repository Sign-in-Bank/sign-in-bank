"""상담방(room): 여러 사람이 동시에 체험해도 상담이 섞이지 않는지

실행 (sign-in-bank 폴더에서): python -m pytest tests/test_rooms.py -q
"""
import pytest
from fastapi.testclient import TestClient

from src.server import app as A
from src.server import event_log

ROOM_A = "aaaaaaaa-1111"
ROOM_B = "bbbbbbbb-2222"
WORD = {"type": "word_segment", "frames": [], "fps": 20, "width": 640, "height": 480,
        "test": "confirmed", "test_word": "카드"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(A, "rooms", {})
    monkeypatch.setattr(A, "PUBLIC", False)
    monkeypatch.setattr(A, "handlers", None)  # 켤 때 모델을 미리 읽지 않게 (warmup 건너뜀)
    monkeypatch.setattr(event_log, "ENABLED", False)
    # with로 열어서 진짜 서버처럼 모든 연결이 한 이벤트 루프를 같이 쓰게 한다.
    # (with 없이 쓰면 연결마다 루프가 따로 생겨서 다른 연결로 보내는 메시지가 멈출 수 있음)
    with TestClient(A.app) as c:
        yield c


def until(ws, kind, limit=20):
    """kind 메시지가 올 때까지 받는다 (안 오면 멈추지 않고 실패하도록 limit개까지만)"""
    seen = []
    for _ in range(limit):
        m = ws.receive_json()
        if m["type"] == kind:
            return m
        seen.append(m["type"])
        if m["type"] == "error":
            raise AssertionError(f"{kind} 대신 오류: {m}")
    raise AssertionError(f"{kind}가 안 옴: {seen}")


def words(state):
    return [w["word"] for w in state["words"]]


def test_two_rooms_do_not_share_words(client):
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as a:
        a.receive_json()
        with client.websocket_connect(f"/ws/customer?room={ROOM_B}") as b:
            b.receive_json()
            a.send_json(WORD)
            assert words(until(a, "state")) == ["카드"]
            b.send_json({"type": "word_pick", "index": 0, "word": "x"})  # B 방에는 칸이 없음 → 오류
            assert b.receive_json()["type"] == "error"
    assert words(A.rooms[ROOM_A].session.snapshot()) == ["카드"]
    assert words(A.rooms[ROOM_B].session.snapshot()) == []


def test_staff_sees_only_its_own_room(client):
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as a:
        a.receive_json()
        with client.websocket_connect(f"/ws/staff?room={ROOM_A}") as sa:
            sa.receive_json(); sa.receive_json()  # state + card_list
            with client.websocket_connect(f"/ws/staff?room={ROOM_B}") as sb:
                sb.receive_json(); sb.receive_json()
                a.send_json(WORD)
                assert words(until(sa, "state")) == ["카드"]   # 같은 방 직원은 봄
                sb.send_json({"type": "handoff"})              # 다른 방 직원이 넘겨도
                assert until(sb, "state")["state"] == "HANDOFF"
                a.send_json({"type": "done"})
                assert until(a, "review")["type"] == "review"  # A 방은 그대로 이어짐
    assert A.rooms[ROOM_A].session.state.name == "REVIEW"


def test_reset_only_clears_that_room(client):
    A.get_room(ROOM_A).session.add_word({"status": "confirmed", "word": "카드", "candidates": []})
    A.get_room(ROOM_B).session.add_word({"status": "confirmed", "word": "통장", "candidates": []})
    assert client.post(f"/reset?room={ROOM_A}").json() == {"ok": True}
    assert words(A.rooms[ROOM_A].session.snapshot()) == []
    assert words(A.rooms[ROOM_B].session.snapshot()) == ["통장"]


def test_no_room_uses_default_room(client):
    with client.websocket_connect("/ws/customer") as ws:
        ws.receive_json()
        ws.send_json(WORD)
        until(ws, "state")
    assert words(A.rooms[A.DEFAULT_ROOM].session.snapshot()) == ["카드"]


def test_public_mode_needs_a_room(client, monkeypatch):
    monkeypatch.setattr(A, "PUBLIC", True)
    with client.websocket_connect("/ws/customer") as ws:
        assert ws.receive_json()["code"] == "bad_room"
    with client.websocket_connect("/ws/customer?room=default") as ws:
        assert ws.receive_json()["code"] == "bad_room"
    assert client.post("/reset").status_code == 400
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as ws:
        assert ws.receive_json()["type"] == "state"


def test_bad_room_format_is_refused(client):
    for bad in ("short", "has space here", "../../etc", "x" * 65):
        with client.websocket_connect(f"/ws/customer?room={bad}") as ws:
            assert ws.receive_json()["code"] == "bad_room"
    assert not A.rooms


def test_too_many_rooms_is_busy(client, monkeypatch):
    monkeypatch.setattr(A, "MAX_ROOMS", 1)
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as a:
        a.receive_json()
        with client.websocket_connect(f"/ws/customer?room={ROOM_B}") as b:
            m = b.receive_json()
            assert m["code"] == "busy" and m["retry"] is True


def test_idle_rooms_are_removed(client, monkeypatch):
    monkeypatch.setattr(A, "MAX_ROOMS", 1)
    monkeypatch.setattr(A, "ROOM_IDLE_SEC", 0)
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as a:
        a.receive_json()
    with client.websocket_connect(f"/ws/customer?room={ROOM_B}") as b:  # A가 비어서 지워지고 자리가 남
        assert b.receive_json()["type"] == "state"
    assert ROOM_A not in A.rooms


def test_refresh_keeps_the_room(client):
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as ws:
        ws.receive_json()
        ws.send_json(WORD)
        until(ws, "state")
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as ws:  # 같은 번호로 다시 접속
        assert words(ws.receive_json()) == ["카드"]


def test_too_big_message(client, monkeypatch):
    monkeypatch.setattr(A, "MAX_MSG_CHARS", 100)
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as ws:
        ws.receive_json()
        ws.send_text("{" + '"a":1,' * 50 + '"b":2}')
        assert ws.receive_json()["code"] == "too_big"


def test_room_count_hides_contents(client):
    A.get_room(ROOM_A)
    got = client.get("/rooms").json()
    assert got["rooms"] == 1 and set(got) == {"rooms", "active", "max"}


def test_full_server_drops_empty_room_first(client, monkeypatch):
    """빈 방이 10분을 다 기다리지 않았어도, 자리가 꽉 차면 지우고 새 사람을 들인다"""
    monkeypatch.setattr(A, "MAX_ROOMS", 1)
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as a:
        a.receive_json()
    assert ROOM_A in A.rooms  # 새로고침을 기다리며 남아 있음
    with client.websocket_connect(f"/ws/customer?room={ROOM_B}") as b:
        assert b.receive_json()["type"] == "state"
    assert ROOM_A not in A.rooms


def test_full_server_keeps_active_rooms(client, monkeypatch):
    """쓰고 있는 방은 닫지 않는다 → 새 사람은 busy"""
    monkeypatch.setattr(A, "MAX_ROOMS", 1)
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as a:
        a.receive_json()
        with client.websocket_connect(f"/ws/customer?room={ROOM_B}") as b:
            assert b.receive_json()["code"] == "busy"
    assert ROOM_A in A.rooms


def test_reset_while_making_sentence_drops_the_late_result(monkeypatch):
    """문장을 만드는 동안 [처음으로](/reset)를 누르면, 늦게 온 결과가 새 상담에 들어가지 않는다"""
    import asyncio
    monkeypatch.setattr(A, "rooms", {})
    monkeypatch.setattr(event_log, "ENABLED", False)
    room = A.get_room(ROOM_A)
    room.session.add_word({"status": "confirmed", "word": "카드", "candidates": []})
    room.session.done()

    async def sent_to(r, role, message):
        pass

    async def slow_summary(fn, *args, timeout):
        room.reset()  # 만드는 도중에 처음으로
        return {"guard": "pass", "sentence": "카드를 잃어버렸어요.", "source": "llm", "gen_ms": 1}

    async def no_classify(words):
        return None

    monkeypatch.setattr(A, "send_to", sent_to)
    monkeypatch.setattr(A, "run", slow_summary)
    monkeypatch.setattr(A, "classify_safely", no_classify)
    asyncio.run(A.handle(room, "customer", {"type": "send"}))
    state = room.session.snapshot()
    assert state["state"] == "WAITING" and state["words"] == [] and state["camera"] == "on"


def test_reset_over_websocket_runs_after_earlier_messages(client):
    """웹소켓 reset은 앞에 보낸 메시지를 다 처리한 뒤 지운다 → 늦게 들어온 단어도 남지 않음"""
    with client.websocket_connect(f"/ws/customer?room={ROOM_A}") as ws:
        ws.receive_json()
        ws.send_json(WORD)
        ws.send_json({"type": "reset"})
        while True:
            m = ws.receive_json()
            if m["type"] == "state" and m["words"] == [] and m["state"] == "WAITING":
                break
    assert words(A.rooms[ROOM_A].session.snapshot()) == []
    assert A.rooms[ROOM_A].session.camera_mode() == "on"


def test_staff_can_reset_over_websocket(client):
    """직원 [상담 끝내기]도 같은 방을 처음으로"""
    A.get_room(ROOM_A).session.add_word({"status": "confirmed", "word": "카드", "candidates": []})
    with client.websocket_connect(f"/ws/staff?room={ROOM_A}") as st:
        st.receive_json(); st.receive_json()
        st.send_json({"type": "reset"})
        assert words(until(st, "state")) == []
