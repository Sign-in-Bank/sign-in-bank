"""src/server/session.py 상태 관리 테스트

실행 (sign-in-bank 폴더에서): python -m pytest tests/test_session.py -q
"""
import pytest

from src.server.session import Session, SessionError, State

CARD = {"id": "D-card-stop", "kind": "decision", "question": "지금 카드를 멈출까요?"}


def ok(word, cands=None):
    return {"status": "confirmed", "word": word, "candidates": cands or []}


def unrec():
    # unknown이어도 후보는 채워져 있다 (recognition/README.md)
    return {"status": "unknown", "word": None,
            "candidates": [{"word": "돈", "prob": 0.2, "score": 0.2}]}


def cands(*words):
    return {"status": "candidates", "word": None,
            "candidates": [{"word": w, "score": 0.3} for w in words]}


def make(*words):
    s = Session()
    for w in words:
        s.add_word(ok(w))
    return s


def summary_pass():
    return {"guard": "pass", "sentence": "문장", "source": "llm", "gen_ms": 10}


def test_normal_flow():
    s = make("카드", "잃어버리다")
    assert s.state == State.INPUT and s.round == 1
    review = s.done()
    assert [w["word"] for w in review["words"]] == ["카드", "잃어버리다"]
    assert s.start_send() == ["카드", "잃어버리다"]
    summary = s.finish_send(summary_pass())
    assert s.state == State.SENT
    assert summary["sentence"] == "문장" and summary["words"] == ["카드", "잃어버리다"]

    card = s.send_card(CARD)["card"]
    assert [o["value"] for o in card["options"]] == ["yes", "no"]
    assert s.state == State.CARD
    answer = s.answer_card("D-card-stop", "yes")
    assert answer["text"] == "예" and s.state == State.SENT


def test_failed_guard_sends_words_only():
    s = make("카드")
    s.add_word(unrec())
    s.done()
    assert s.start_send() == ["카드", None]
    summary = s.finish_send({"guard": "blocked", "sentence": "보이면 안 됨"})
    assert summary["sentence"] is None
    assert summary["words"] == ["카드", None] and summary["unknown"] == [1]


def test_error_result_still_delivers():
    s = make("돈")
    s.done()
    s.start_send()
    summary = s.finish_send({})  # 함수 오류
    assert summary["guard"] == "error" and summary["words"] == ["돈"] and s.state == State.SENT


def test_done_without_words():
    s = Session()
    with pytest.raises(SessionError) as e:
        s.done()
    assert e.value.code == "bad_state"  # 아직 입력 전


def test_send_twice_is_blocked():
    s = make("카드")
    s.done()
    s.start_send()
    with pytest.raises(SessionError) as e:
        s.start_send()
    assert e.value.code == "already_sent"
    s.finish_send(summary_pass())
    with pytest.raises(SessionError) as e:
        s.start_send()
    assert e.value.code == "already_sent"


def test_send_before_done_is_blocked():
    s = make("카드")
    with pytest.raises(SessionError) as e:
        s.start_send()
    assert e.value.code == "bad_state"


def test_insert_keeps_order():
    s = make("카드", "멈추다")
    idx = s.add_word(ok("잃어버리다"), insert_index=1)
    assert idx == 1
    assert [w["word"] for w in s.words] == ["카드", "잃어버리다", "멈추다"]


def test_edit_one_word_keeps_others():
    s = make("카드", "잃어버리다", "멈추다")
    s.add_word(ok("어제"), edit_index=1)
    assert [w["word"] for w in s.words] == ["카드", "어제", "멈추다"]


def test_pick_candidate():
    s = make("카드")
    s.add_word(cands("통장", "돈"))
    s.pick(1, "돈")
    assert s.words[1]["word"] == "돈" and s.words[1]["status"] == "picked"
    assert s.words[0]["word"] == "카드"
    with pytest.raises(SessionError):
        s.pick(1, "엔화")  # 후보에 없음


def test_delete_word():
    s = make("카드", "어제", "잃어버리다")
    s.edit("delete", 1)
    assert [w["word"] for w in s.words] == ["카드", "잃어버리다"]


def test_bad_index():
    s = make("카드")
    with pytest.raises(SessionError) as e:
        s.add_word(ok("돈"), edit_index=3)
    assert e.value.code == "bad_input"
    assert len(s.words) == 1


def test_prev_word():
    s = make("카드", "잃어버리다")
    assert s.prev_word() == "잃어버리다"
    assert s.prev_word(insert_index=1) == "카드"
    assert s.prev_word(insert_index=0) is None


def test_editing_in_review_stays_in_review():
    s = make("카드", "어제")
    s.done()
    s.add_word(ok("오늘"), edit_index=1)
    assert s.state == State.REVIEW
    assert [w["word"] for w in s.words] == ["카드", "오늘"]


def test_wrong_card_answer():
    s = make("카드")
    s.done()
    s.start_send()
    s.finish_send(summary_pass())
    s.send_card(CARD)
    with pytest.raises(SessionError):
        s.answer_card("other-card", "yes")
    with pytest.raises(SessionError):
        s.answer_card("D-card-stop", "maybe")
    assert s.state == State.CARD


def test_card_before_send_is_blocked():
    s = make("카드")
    with pytest.raises(SessionError):
        s.send_card(CARD)


def test_next_round_after_card():
    s = make("카드")
    s.done()
    s.start_send()
    s.finish_send(summary_pass())
    s.send_card(CARD)
    s.answer_card("D-card-stop", "no")
    s.add_word(ok("통장"))
    assert s.round == 2 and s.state == State.INPUT
    assert [w["word"] for w in s.words] == ["통장"]
    assert len(s.history) == 1 and s.history[0]["cards"][0]["answer"] == "no"


def test_handoff_from_any_state():
    s = make("카드")
    s.done()
    assert s.handoff("staff")["by"] == "staff"
    assert s.state == State.HANDOFF
    with pytest.raises(SessionError):
        s.add_word(ok("돈"))


def test_pick_from_unknown_candidates():
    s = make("카드")
    s.add_word(unrec())
    s.pick(1, "돈")
    assert s.words[1]["word"] == "돈" and s.words[1]["status"] == "picked"
    s.done()
    assert s.start_send() == ["카드", "돈"]
