"""상담 한 건의 상태와 단어 목록을 관리한다.

입출력(WebSocket, 인식·문장 함수 호출)은 하지 않고 상태만 바꾼다. 그래서 테스트하기 쉽다.
app.py가 메시지를 받으면 여기서 지금 단계에 할 수 있는지 확인하고 상태를 바꾼다.

단계
    WAITING -> INPUT -> REVIEW -> SENT <-> CARD
    SENT에서 다시 단어를 입력하면 새 회차(INPUT)
    수어로 답할 수 있는 카드(CARD)에서 수어를 하면 그 카드에 대한 답으로 새 회차(INPUT)
    어느 단계에서든 handoff -> HANDOFF

카메라 (camera_mode)
    on      수어 화면. 카메라를 켜고 프레임을 보냄 (WAITING, INPUT, 수어로 답하는 카드)
    button  카메라를 꺼 둠. 고객이 [수어로 말하기]·[+ 다시 촬영]을 누를 때만 켬 (REVIEW, SENT)
    off     버튼·입력 화면. 카메라를 끄고 프레임을 받지 않음 (버튼 카드, 보내는 중, HANDOFF)
"""
import os
from enum import Enum


class State(Enum):
    WAITING = "대기"
    INPUT = "입력 중"
    REVIEW = "마지막 확인"
    SENT = "문장 전달"
    CARD = "카드 응답 대기"
    HANDOFF = "넘김"


class SessionError(Exception):
    """화면에 보여 줄 오류. code는 messages.md의 오류 표와 같다"""

    def __init__(self, code, message, retry=False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry = retry

    def to_message(self):
        return {"type": "error", "code": self.code, "message": self.message, "retry": self.retry}


CERTAIN = ("confirmed", "picked")  # 맥락으로 쓸 수 있는 상태

# 연달아 이만큼 실패하면 그림 버튼 화면으로 (프론트 규칙. 인식 정확도를 보고 2로 줄일 수 있음)
FAIL_LIMIT = int(os.environ.get("SIB_FAIL_LIMIT", "3"))

DEFAULT_OPTIONS = {
    "decision": [{"value": "yes", "text": "예"}, {"value": "no", "text": "아니요"}],
    "response": [{"value": "ok", "text": "알겠어요"}, {"value": "unclear", "text": "모르겠어요"}],
}


def card_options(card):
    """카드의 선택지. options가 없으면 종류별 기본 선택지"""
    opts = card.get("options")
    if opts:
        return [{"value": o.get("value", o.get("text")), "text": o.get("text", o.get("value"))}
                for o in opts]
    return DEFAULT_OPTIONS.get(card.get("kind"), DEFAULT_OPTIONS["response"])


def card_allows_sign(card):
    """수어로도 답할 수 있는 카드인지 (카드의 "sign": true 또는 "answer": {"sign": true})"""
    if not card:
        return False
    answer = card.get("answer") if isinstance(card.get("answer"), dict) else {}
    return bool(card.get("sign") or answer.get("sign"))


class Session:
    def __init__(self, sid="s01"):
        self.sid = sid
        self.state = State.WAITING
        self.round = 0
        self.words = []          # [{"word", "status", "candidates"}] 순서 = 고객이 말한 순서
        self.sending = False     # send 처리 중 (중복 send 막기)
        self.pending_card = None
        self.reply_to = None     # 이번 회차가 수어로 답한 카드 id
        self.history = []        # 회차별 기록 (보낸 단어, 카드, 답)
        self.fails = 0           # 연달아 실패한 횟수 ([다 말했어요] 때 단어가 없거나 전부 미인식)
        self.fallback = None     # "buttons"면 그림 버튼 화면 (수어를 받지 않음)

    # ---------- 공통 ----------

    def _need(self, *states):
        if self.state not in states:
            raise SessionError("bad_state", f"지금 단계({self.state.value})에서는 할 수 없어요")

    def _check_index(self, index, size, allow_end=False):
        limit = size if allow_end else size - 1
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index <= limit:
            raise SessionError("bad_input", f"단어 칸 번호가 맞지 않아요: {index}")

    def _sign_card_waiting(self):
        return self.state == State.CARD and card_allows_sign(self.pending_card)

    def _starts_new_round(self):
        return self.state in (State.WAITING, State.SENT) or self._sign_card_waiting()

    def camera_mode(self):
        """고객 화면의 카메라를 켤지: on / button / off (맨 위 설명)"""
        if self.sending or self.state == State.HANDOFF or self.fallback:
            return "off"
        if self.state in (State.WAITING, State.INPUT):
            return "on"
        if self.state == State.CARD:
            return "on" if self._sign_card_waiting() else "off"
        return "button"  # REVIEW, SENT

    def words_view(self):
        return [{"index": i, "word": w["word"], "status": w["status"], "candidates": w["candidates"]}
                for i, w in enumerate(self.words)]

    def snapshot(self):
        return {"type": "state", "state": self.state.name, "label": self.state.value,
                "round": self.round, "words": self.words_view(), "pending_card": self.pending_card,
                "camera": self.camera_mode(), "reply_to": self.reply_to,
                "fails": self.fails, "fail_limit": FAIL_LIMIT, "fallback": self.fallback}

    # ---------- 단어 입력 ----------

    def check_segment(self, insert_index=None, edit_index=None):
        """word_segment를 받을 수 있는지 미리 확인 (인식 함수 부르기 전에)"""
        if self.sending:
            raise SessionError("already_sent", "직원에게 보내는 중이에요")
        if self.fallback:
            raise SessionError("bad_state", "지금은 그림 버튼으로 골라 주세요. 수어는 받지 않아요")
        if self.state == State.CARD and not self._sign_card_waiting():
            raise SessionError("bad_state", "지금은 버튼으로 답하는 화면이에요. 수어는 받지 않아요")
        self._need(State.WAITING, State.INPUT, State.REVIEW, State.SENT, State.CARD)
        if insert_index is not None and edit_index is not None:
            raise SessionError("bad_input", "insert_index와 edit_index는 함께 쓸 수 없어요")
        size = 0 if self._starts_new_round() else len(self.words)
        if edit_index is not None:
            self._check_index(edit_index, size)
        if insert_index is not None:
            self._check_index(insert_index, size, allow_end=True)

    # ---------- 맥락 (src/recognition/README.md) ----------
    # 확정됐거나 고객이 고른 단어만 맥락으로 쓴다. 아직 안 고른 후보·미인식은 넣지 않는다.

    def _certain_word(self, i):
        if 0 <= i < len(self.words):
            w = self.words[i]
            if w["status"] in CERTAIN and w["word"]:
                return w["word"]
        return None

    def _others(self, skip=None):
        return [w["word"] for i, w in enumerate(self.words)
                if i != skip and w["status"] in CERTAIN and w["word"]]

    def prev_word(self, insert_index=None, edit_index=None):
        """인식에 넘길 바로 앞 단어. 앞 칸이 확정·선택된 단어가 아니면 None"""
        if self._starts_new_round():
            return None
        pos = edit_index if edit_index is not None else insert_index
        if pos is None:
            pos = len(self.words)
        return self._certain_word(pos - 1)

    def context_words(self, insert_index=None, edit_index=None):
        """인식에 넘길 다른 단어 목록 (지금 인식할 칸은 뺌)"""
        if self._starts_new_round():
            return []
        return self._others(skip=edit_index)

    def rerank_inputs(self):
        """다른 칸이 바뀐 뒤 후보를 다시 고를 칸들. top5가 저장된 칸만"""
        return [{"index": i, "top5": w["top5"], "prev_word": self._certain_word(i - 1),
                 "context_words": self._others(skip=i)}
                for i, w in enumerate(self.words) if w.get("top5")]

    def apply_rerank(self, index, result):
        """다시 고른 후보만 바꾼다. 단어와 상태(고객이 고른 것 포함)는 그대로 둔다"""
        if 0 <= index < len(self.words) and result.get("candidates"):
            self.words[index]["candidates"] = list(result["candidates"])
            self.words[index]["context_used"] = bool(result.get("context_used"))

    def add_word(self, result, insert_index=None, edit_index=None):
        """인식 결과를 단어 목록에 넣고 들어간 칸 번호를 돌려준다"""
        self.check_segment(insert_index, edit_index)
        if self._starts_new_round():
            # 수어로 답하는 카드에서 수어를 하면 그 카드에 대한 답 (버튼은 사라짐)
            self.reply_to = self.pending_card["id"] if self._sign_card_waiting() else None
            if self.reply_to and self.history:
                self.history[-1]["cards"].append({"card_id": self.reply_to, "answer": "sign"})
            self.round += 1
            self.words = []
            self.pending_card = None
        item = {"word": result.get("word"), "status": result["status"],
                "candidates": list(result.get("candidates") or []),
                "top5": list(result.get("top5") or []),  # 나중에 후보를 다시 고를 때 씀
                "context_used": bool(result.get("context_used"))}
        if edit_index is not None:
            self.words[edit_index] = item
            index = edit_index
        elif insert_index is not None:
            self.words.insert(insert_index, item)
            index = insert_index
        else:
            self.words.append(item)
            index = len(self.words) - 1
        if self.state != State.REVIEW:
            self.state = State.INPUT
        return index

    def _choose(self, index, word):
        self._need(State.INPUT, State.REVIEW)
        self._check_index(index, len(self.words))
        item = self.words[index]
        allowed = {c.get("word") for c in item["candidates"]}
        if item["word"]:
            allowed.add(item["word"])
        if word not in allowed:
            raise SessionError("bad_input", f"'{word}'은(는) 이 칸의 후보가 아니에요")
        item["word"] = word
        item["status"] = "picked"

    def pick(self, index, word):
        self._choose(index, word)

    def edit(self, op, index, word=None):
        if op == "replace":
            self._choose(index, word)
        elif op == "delete":
            self._need(State.INPUT, State.REVIEW)
            self._check_index(index, len(self.words))
            del self.words[index]
        else:
            raise SessionError("bad_input", f"op는 replace나 delete여야 해요: {op}")

    # ---------- 확인과 전달 ----------

    def done(self):
        """[다 말했어요]. 단어가 없거나 전부 미인식이면 실패 1번 → retry, FAIL_LIMIT번째면 fallback.
        단어가 하나라도 인식됐으면 실패 횟수를 0으로 하고 마지막 확인(review)으로"""
        if self.fallback:
            raise SessionError("bad_state", "지금은 그림 버튼으로 골라 주세요")
        if self.state in (State.INPUT, State.REVIEW):
            words = self.words
        elif self.state in (State.WAITING, State.SENT) or self._sign_card_waiting():
            words = []  # 이번 답변에서 아직 인식된 단어가 없음
        else:
            raise SessionError("bad_state", f"지금 단계({self.state.value})에서는 할 수 없어요")
        if not words or all(w["status"] == "unknown" for w in words):
            return self._attempt_failed("no_words" if not words else "all_unknown")
        self.fails = 0
        self.state = State.REVIEW
        return {"type": "review", "words": self.words_view()}

    def _attempt_failed(self, reason):
        """이번 입력은 알아들은 게 없음. 미인식 칸은 비우고 다시 하게 한다"""
        self.fails += 1
        if self.state in (State.INPUT, State.REVIEW):
            self.words = []
            self.state = State.INPUT
        if self.fails >= FAIL_LIMIT:
            self.fallback = "buttons"
            return {"type": "fallback", "mode": "buttons", "fails": self.fails, "reason": reason}
        return {"type": "retry", "fails": self.fails, "fail_limit": FAIL_LIMIT, "reason": reason}

    def pick_intent(self, value, text=None):
        """그림 버튼 화면에서 고른 용건 → 직원에게 보낼 summary (단어 없이)"""
        if not self.fallback:
            raise SessionError("bad_state", "그림 버튼 화면이 아니에요")
        if not isinstance(value, str) or not value.strip() or len(value) > 50:
            raise SessionError("bad_input", "고른 용건(value)이 비었거나 너무 길어요")
        text = text if isinstance(text, str) and text.strip() else value
        self.round += 1
        self.words = []
        self.pending_card = None
        self.reply_to = None
        self.fallback = None
        self.fails = 0
        summary = {"type": "summary", "round": self.round, "reply_to": None,
                   "words": [], "unknown": [], "guard": "none", "sentence": None,
                   "source": "button", "gen_ms": None,
                   "intent": {"value": value.strip(), "text": text.strip()[:100]}}
        self.state = State.SENT
        self.history.append({"round": self.round, "summary": summary, "cards": []})
        return summary

    def start_send(self):
        """보낼 단어 목록 (미인식은 None). 이미 보냈거나 보내는 중이면 오류"""
        if self.sending or self.state in (State.SENT, State.CARD):
            raise SessionError("already_sent", "이미 직원에게 보냈어요")
        self._need(State.REVIEW)
        if not self.words:
            raise SessionError("no_words", "보낼 단어가 없어요")
        self.sending = True
        return [w["word"] if w["status"] != "unknown" else None for w in self.words]

    def finish_send(self, result):
        """문장 정리 결과로 직원에게 보낼 summary를 만든다. 실패해도 원래 단어는 보낸다"""
        words = [w["word"] if w["status"] != "unknown" else None for w in self.words]
        guard = result.get("guard", "error")
        summary = {
            "type": "summary", "round": self.round, "reply_to": self.reply_to,
            "words": words,
            "unknown": [i for i, w in enumerate(self.words) if w["status"] == "unknown"],
            "guard": guard,
            "sentence": result.get("sentence") if guard == "pass" else None,
            "source": result.get("source", "none"),
            "gen_ms": result.get("gen_ms"),
        }
        self.sending = False
        self.state = State.SENT
        self.history.append({"round": self.round, "summary": summary, "cards": []})
        return summary

    # ---------- 카드 ----------

    def send_card(self, card):
        self._need(State.SENT, State.CARD)
        self.pending_card = {**card, "options": card_options(card)}
        if self.history and self.history[-1]["cards"]:
            last = self.history[-1]["cards"][-1]
            choices = card.get("terms_by_previous_answer", {}).get(last["card_id"], {})
            if last["answer"] in choices:
                self.pending_card["terms"] = choices[last["answer"]]
        self.state = State.CARD
        return {"type": "card", "card": self.pending_card}

    def answer_card(self, card_id, answer):
        self._need(State.CARD)
        card = self.pending_card
        if card_id != card["id"]:
            raise SessionError("bad_input", "지금 답할 카드가 아니에요")
        option = next((o for o in card["options"] if o["value"] == answer), None)
        if option is None:
            raise SessionError("bad_input", f"없는 선택지예요: {answer}")
        if self.history:
            self.history[-1]["cards"].append({"card_id": card_id, "answer": answer})
        self.pending_card = None
        self.state = State.SENT
        return {"type": "card_answer", "card_id": card_id, "answer": answer, "text": option["text"]}

    # ---------- 넘김 ----------

    def handoff(self, by):
        self.state = State.HANDOFF
        self.sending = False
        self.pending_card = None
        self.fallback = None
        return {"type": "handoff", "by": by}
