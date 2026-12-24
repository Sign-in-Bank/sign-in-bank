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
    r = s.done()  # 아직 아무것도 인식 안 됨 → 오류가 아니라 실패 1번 (test_fail_retry.py)
    assert r["type"] == "retry" and r["reason"] == "no_words" and s.state == State.WAITING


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


# ---------- 맥락 (context_words, prev_word, 후보 다시 고르기) ----------

def with_top5(result, *words):
    return {**result, "top5": [{"word": w, "prob": 0.5 - 0.1 * i} for i, w in enumerate(words)]}


def test_context_words_only_certain():
    s = make("카드")                               # 확정
    s.add_word(cands("통장", "돈"))                # 아직 안 고름 -> 제외
    s.add_word(unrec())                           # 미인식 -> 제외
    s.add_word(cands("어제", "오늘"))
    s.pick(3, "어제")                              # 고객이 고름 -> 포함
    assert s.context_words() == ["카드", "어제"]
    assert s.context_words(edit_index=0) == ["어제"]   # 지금 다시 하는 칸은 뺌


def test_prev_word_only_certain():
    s = make("카드")
    s.add_word(cands("통장", "돈"))
    assert s.prev_word() is None                   # 바로 앞 칸이 아직 안 고른 후보
    s.pick(1, "돈")
    assert s.prev_word() == "돈"
    assert s.prev_word(insert_index=1) == "카드"


def test_context_empty_on_new_round():
    s = make("카드")
    s.done()
    s.start_send()
    s.finish_send(summary_pass())
    assert s.context_words() == [] and s.prev_word() is None


def test_rerank_inputs_and_apply():
    s = Session()
    s.add_word(with_top5(ok("카드"), "카드", "통장"))
    s.add_word(with_top5(cands("잃어버리다", "멈추다"), "잃어버리다", "멈추다", "돈"))
    s.add_word(ok("어제"))                         # top5 없는 칸은 다시 고르지 않음
    inputs = {x["index"]: x for x in s.rerank_inputs()}
    assert set(inputs) == {0, 1}
    assert inputs[1]["prev_word"] == "카드"
    assert inputs[1]["context_words"] == ["카드", "어제"]
    assert inputs[0]["context_words"] == ["어제"]

    s.pick(1, "멈추다")
    s.apply_rerank(1, {"candidates": [{"word": "잃어버리다"}, {"word": "돈"}, {"word": "멈추다"}],
                       "context_used": True})
    assert s.words[1]["word"] == "멈추다" and s.words[1]["status"] == "picked"  # 고객 선택 유지
    assert [c["word"] for c in s.words[1]["candidates"]] == ["잃어버리다", "돈", "멈추다"]


# ---------- 카메라 (버튼 화면에서는 수어를 받지 않음) ----------

SIGN_CARD = {"id": "S1-5", "text": "새 카드도 필요하세요?", "sign": True,
             "options": [{"value": "stop_only", "text": "멈추기만 할래요"}]}


def sent_session():
    s = make("카드", "잃어버리다")
    s.done()
    s.start_send()
    s.finish_send(summary_pass())
    return s


def test_camera_modes():
    s = Session()
    assert s.camera_mode() == "on"                     # 처음 화면 (공통-0)
    s.add_word(ok("카드"))
    assert s.camera_mode() == "on"                     # 입력 중
    s.done()
    assert s.camera_mode() == "button"                 # 마지막 확인: + 다시 촬영할 때만
    s.start_send()
    assert s.camera_mode() == "off"                    # 보내는 중
    s.finish_send(summary_pass())
    assert s.camera_mode() == "button"                 # 직원 답 기다림
    s.send_card(CARD)
    assert s.camera_mode() == "off"                    # 버튼 카드
    s.answer_card("D-card-stop", "yes")
    s.send_card(SIGN_CARD)
    assert s.camera_mode() == "on"                     # 수어로 답하는 카드
    s.handoff("customer")
    assert s.camera_mode() == "off"
    assert s.snapshot()["camera"] == "off"


def test_button_card_refuses_sign():
    s = sent_session()
    s.send_card(CARD)
    with pytest.raises(SessionError) as e:
        s.check_segment()
    assert e.value.code == "bad_state"
    with pytest.raises(SessionError):
        s.add_word(ok("카드"))
    assert s.state == State.CARD and s.pending_card["id"] == "D-card-stop"


def test_sign_card_answer_starts_new_round():
    s = sent_session()
    s.send_card(SIGN_CARD)
    s.add_word(ok("새롭다"))
    assert s.state == State.INPUT and s.round == 2
    assert s.pending_card is None and s.reply_to == "S1-5"
    assert s.prev_word() is None or s.prev_word() == "새롭다"
    s.add_word(ok("카드"))
    s.done()
    s.start_send()
    summary = s.finish_send(summary_pass())
    assert summary["reply_to"] == "S1-5" and summary["words"] == ["새롭다", "카드"]
    assert {"card_id": "S1-5", "answer": "sign"} in s.history[0]["cards"]


def test_sign_card_context_starts_empty():
    s = sent_session()
    s.send_card({**SIGN_CARD, "sign": None, "answer": {"type": "choice", "sign": True}})
    assert s.camera_mode() == "on"
    assert s.prev_word() is None and s.context_words() == []


def test_new_round_from_sent_has_no_reply_to():
    s = sent_session()
    s.add_word(ok("어제"))
    assert s.reply_to is None and s.round == 2
