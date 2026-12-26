"""가짜 응답과 만든 예문만 쓰는 시험. 모델 성능이 아니라 코드의 동작을 본다."""
import io
import json

import pytest

from src.llm import generate as G
from src.llm.prompt import SYSTEM, build_messages, clean_gloss, load_pairs

WORDS = ["어제", "카드", "분실"]
GOOD = {"sentence": "어제 카드를 잃어버렸어요."}


def reply(text):
    return lambda messages: (text, 1.0, 2.0)


def broken(error):
    def call(messages):
        raise error
    return call


def test_good_json_comes_from_llm():
    result = G.make_sentence(WORDS, call=reply(json.dumps(GOOD, ensure_ascii=False)))
    assert result == {**GOOD, "source": "llm", "gen_ms": result["gen_ms"]}


def test_extra_keys_are_dropped():
    """모델이 다른 칸을 덧붙여도 sentence만 넘긴다."""
    text = json.dumps({**GOOD, "when": "2023-09"}, ensure_ascii=False)
    result = G.make_sentence(WORDS, call=reply(text))
    assert set(result) == {"sentence", "source", "gen_ms"}


@pytest.mark.parametrize("call", [
    reply("JSON이 아닌 답"),
    reply('{"when": "sentence 칸이 없음"}'),
    reply('{"sentence": "  "}'),
    reply('{"sentence": 3}'),
    reply('{"sentence": "중간에 잘린'),
    reply("[1, 2]"),
    broken(OSError("Ollama가 꺼져 있음")),
    broken(TimeoutError()),
    broken(RuntimeError("모델 없음")),
])
def test_failure_leaves_sentence_empty(call):
    result = G.make_sentence(WORDS, call=call)
    assert result == {"sentence": "", "source": "failed", "gen_ms": result["gen_ms"]}


def test_messages_put_examples_before_the_input():
    messages = build_messages(["카드"], [(["통장"], "통장이요.")])
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[0]["content"] == SYSTEM and messages[-1]["content"] == "카드"
    assert json.loads(messages[2]["content"]) == {"sentence": "통장이요."}
    assert list(G.SCHEMA["properties"]) == G.SCHEMA["required"] == ["sentence"]


def test_clean_gloss():
    assert clean_gloss("카드1") == "카드" and clean_gloss("100") == "100"


def test_load_pairs_reads_only_the_asked_use(tmp_path):
    path = tmp_path / "pairs.jsonl"
    rows = [{"use": use, "glosses": ["카드1", "분실2"], "korean": use}
            for use in ["dev", "dev", "eval", "fewshot"]]
    rows.append({"use": "dev", "glosses": ["하나"], "korean": "단어가 하나라 제외"})
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                    encoding="utf-8")
    assert load_pairs("dev", 2, path=path) == [(["카드", "분실"], "dev")] * 2
    with pytest.raises(ValueError):
        load_pairs("dev", 3, path=path)


def test_call_ollama_sends_settings_and_joins_pieces(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent.update(url=request.full_url, body=json.loads(request.data), timeout=timeout)
        pieces = [{"message": {"content": "안녕"}}, {"message": {"content": "하세요"}},
                  {"message": {"content": ""}, "done": True}]
        return io.BytesIO("\n".join(json.dumps(p) for p in pieces).encode("utf-8"))

    monkeypatch.setattr(G.urllib.request, "urlopen", fake_urlopen)
    text, first, total = G.call_ollama(build_messages(WORDS), model="m", seed=7)
    assert text == "안녕하세요" and 0 <= first <= total
    assert sent["url"].startswith("http://localhost:11434/")  # 외부로 보내지 않음
    assert sent["body"]["options"] == {"temperature": 0, "seed": 7,
                                       "num_predict": G.MAX_TOKENS}
    assert sent["body"]["format"] == G.SCHEMA and sent["body"]["stream"] is True


def test_total_time_limit_even_if_pieces_keep_coming(monkeypatch):
    """조각이 계속 와서 연결 대기 제한에 안 걸려도, 전체 시간을 넘기면 끊고 실패 처리."""
    clock = {"now": 0.0}

    def pieces():
        while True:
            clock["now"] += 10  # 조각 하나에 10초
            yield json.dumps({"message": {"content": "가"}}).encode("utf-8")

    class Endless:
        def __enter__(self):
            return pieces()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(G.urllib.request, "urlopen", lambda request, timeout: Endless())
    monkeypatch.setattr(G.time, "perf_counter", lambda: clock["now"])
    with pytest.raises(TimeoutError):
        G.call_ollama(build_messages(WORDS), timeout=30)
    assert clock["now"] == 40  # 30초를 처음 넘긴 조각에서 멈춤
    assert G.make_sentence(WORDS)["source"] == "failed"


def test_rejected_sentence_and_reason_are_sent_back():
    seen = []

    def call(messages):
        seen.extend(messages)
        return json.dumps(GOOD, ensure_ascii=False), 1.0, 2.0

    G.make_sentence(WORDS, call=call, rejected=("통장이요.", "카드가 빠짐"))
    assert [m["role"] for m in seen] == ["system", "user", "assistant", "user"]
    assert json.loads(seen[2]["content"]) == {"sentence": "통장이요."}
    assert seen[3]["content"] == "틀렸다. 카드가 빠짐. 고쳐서 다시."
