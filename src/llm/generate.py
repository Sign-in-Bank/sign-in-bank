"""확정 단어 목록 -> 한국어 문장. 내 노트북의 Ollama만 부른다."""
import json
import time
import urllib.request

from src.llm.prompt import FIELDS, build_messages

URL = "http://localhost:11434/api/chat"
MODEL = "d5a"  # Midm 2.0 Mini 로라 학습 모델. 등록 방법은 src/llm/finetune/README.md
SCHEMA = {"type": "object",
          "properties": {name: {"type": "string"} for name in FIELDS},
          "required": FIELDS}
MAX_TOKENS = 200  # 답 길이 제한(제안값). 길게 이어 쓰는 답을 끊으면 JSON이 깨져 실패 처리됨


def call_ollama(messages, model=MODEL, timeout=30, seed=42):
    """(답 글자, 첫 글자까지 ms, 전체 ms). timeout초를 넘기면 TimeoutError."""
    body = {"model": model, "messages": messages, "format": SCHEMA, "stream": True,
            "options": {"temperature": 0, "seed": seed, "num_predict": MAX_TOKENS}}
    request = urllib.request.Request(URL, json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
    start, first, parts = time.perf_counter(), None, []
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:  # 한 줄에 JSON 조각 하나
            if time.perf_counter() - start > timeout:  # 조각이 계속 와도 전체 시간을 넘기면 끊음
                raise TimeoutError(f"생성이 {timeout}초를 넘김")
            piece = json.loads(line)
            if "error" in piece:
                raise RuntimeError(piece["error"])
            text = piece.get("message", {}).get("content", "")
            if text and first is None:
                first = (time.perf_counter() - start) * 1000
            parts.append(text)
    return "".join(parts), first, (time.perf_counter() - start) * 1000


def parse_answer(text):
    answer = json.loads(text)
    if not isinstance(answer, dict) or not all(isinstance(answer.get(k), str) for k in FIELDS):
        raise ValueError("JSON 칸이 빠졌거나 글자가 아님")
    if not answer["sentence"].strip():
        raise ValueError("문장이 비어 있음")
    return {k: answer[k] for k in FIELDS}


def make_sentence(words, examples=(), call=call_ollama, rejected=None):
    """{"sentence", "source", "gen_ms"}. rejected를 주면 이유를 알려 주고 다시 만든다. 실패하면 sentence는 비우고 source는 "failed".

    원래 단어는 서버가 따로 보관해 항상 직원에게 보여 주고, 실패 안내 문구는 화면에서 만든다.
    source가 "llm"인 문장도 가드레일을 통과한 뒤에만 직원에게 보낸다.
    """
    start = time.perf_counter()
    messages = build_messages(words, examples)
    if rejected:  # (검사에 막힌 문장, 막힌 이유). temperature 0이라 그냥 다시 부르면 같은 문장이 나온다
        sentence, reason = rejected
        messages += [{"role": "assistant", "content": json.dumps({"sentence": sentence}, ensure_ascii=False)},
                     {"role": "user", "content": f"틀렸다. {reason}. 고쳐서 다시."}]
    try:
        text, _, _ = call(messages)
        answer, source = parse_answer(text), "llm"
    except (OSError, ValueError, RuntimeError):
        answer, source = {"sentence": ""}, "failed"
    return {**answer, "source": source, "gen_ms": round((time.perf_counter() - start) * 1000)}
