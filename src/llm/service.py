"""서버가 부르는 입구: 단어 목록 -> 생성 -> 검사 -> 서버 약속(messages.md) 형식."""
from src.llm.generate import make_sentence
from src.llm.guardrail import check
from src.llm.prompt import load_pairs

SHOTS = 0  # 예시 수. 단계 4에서 정한 값으로 바꾼다
_examples = None


def examples():
    """예시는 처음 한 번만 읽는다. 말뭉치 파일이 없는 노트북에서는 예시 없이 만든다."""
    global _examples
    if _examples is None:
        try:
            _examples = load_pairs("fewshot", SHOTS) if SHOTS else []
        except FileNotFoundError:
            print("[llm] 예시 파일이 없어 예시 0개로 만든다")
            _examples = []
    return _examples


def _result(guard, sentence, source, gen_ms):
    return {"guard": guard, "sentence": sentence, "source": source, "gen_ms": gen_ms}


def summarize(words, make=make_sentence, guard=check):
    """words: 고객이 확인한 단어. 미인식은 None.

    guard가 pass일 때만 sentence가 있다. 원래 단어는 서버가 따로 직원에게 보여 준다.
    """
    if not words or any(w is None for w in words):
        return _result("blocked", None, "none", 0)  # 빠진 뜻이 있으면 문장을 만들지 않음
    made = make(words, examples())
    if made["source"] != "llm":
        return _result("fail", None, "none", made["gen_ms"])
    if not guard(words, made["sentence"])["passed"]:
        return _result("blocked", None, "llm", made["gen_ms"])
    return _result("pass", made["sentence"], "llm", made["gen_ms"])


def warmup():
    """모델을 미리 불러 둔다. 실패해도 서버는 시작한다."""
    examples()
    make_sentence(["카드"], examples())
