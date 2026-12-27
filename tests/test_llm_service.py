"""가짜 생성 함수만 쓰는 시험. 서버 약속 형식을 지키는지 본다."""
from src.llm.service import summarize


def fake(sentence, source="llm"):
    return lambda words, rejected=None: {"sentence": sentence, "source": source, "gen_ms": 5}


def test_pass_keeps_sentence():
    result = summarize(["카드", "잃어버리다"], make=fake("카드를 잃어버렸어요."))
    assert result == {"guard": "pass", "sentence": "카드를 잃어버렸어요.",
                      "source": "llm", "gen_ms": 5}


def test_blocked_has_no_sentence():
    result = summarize(["카드"], make=fake("통장을 잃어버렸어요."))
    assert result["guard"] == "blocked" and result["sentence"] is None and result["gen_ms"] == 10


def test_failed_generation():
    result = summarize(["카드"], make=fake("", "failed"))
    assert result == {"guard": "fail", "sentence": None, "source": "none", "gen_ms": 5}


def test_unknown_word_never_calls_model():
    def must_not_call(words, rejected=None):
        raise AssertionError("미인식이 있으면 부르지 않음")
    result = summarize(["카드", None], make=must_not_call)
    assert result == {"guard": "blocked", "sentence": None, "source": "none", "gen_ms": 0}


def test_blocked_is_retried_once_with_reason():
    calls = []

    def make(words, rejected=None):
        calls.append(rejected)
        sentence = "카드를 잃어버렸어요." if rejected else "통장을 잃어버렸어요."
        return {"sentence": sentence, "source": "llm", "gen_ms": 5}

    result = summarize(["카드", "잃어버리다"], make=make)
    assert result == {"guard": "pass", "sentence": "카드를 잃어버렸어요.", "source": "llm", "gen_ms": 10}
    assert calls[0] is None and calls[1][0] == "통장을 잃어버렸어요." and calls[1][1] and len(calls) == 2
