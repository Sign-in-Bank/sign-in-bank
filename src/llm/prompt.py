"""LLM에게 보낼 지시문과 예시."""
import json
import random
import re

FIELDS = ["sentence"]
SYSTEM = (
    "너는 은행 창구에 온 청각장애인 고객의 수어 단어를, 고객이 직원에게 하는 말 한 문장으로 옮긴다. "
    "수어 단어에는 조사와 어미가 없고 순서가 한국어와 다를 수 있다. 창구에서 가장 자연스러운 뜻으로 잇는다.\n"
    "규칙:\n"
    "- 말하는 사람은 고객이다. 도난, 분실, 사기 단어가 있으면 고객은 피해자다.\n"
    "- 주어진 뜻을 모두 담고, 없는 사실(시간, 금액, 사람, 상품, 이미 한 일)을 더하지 않는다.\n"
    "- '원하다'는 '~고 싶어요'. '신청'처럼 아직 안 한 일은 과거형으로 쓰지 않는다.\n"
    "- '가능'은 '~할 수 있나요?'라고 묻는다. '가능 아니다'는 묻지 않고 '~이 안 돼요'.\n"
    "- '왜', '언제', '얼마'가 있으면 그 말을 넣어 묻는다.\n"
    "- '아니다', '없다', '모르다'는 '안 ~', '없어요', '모르겠어요'로 살린다.\n"
    "- 단어를 사전형 그대로 늘어놓지 말고 한자를 섞지 않는다. 해요체로 쓴다.\n"
    "JSON으로만 답한다: sentence")


def clean_gloss(gloss):
    """'카드1' -> '카드'. 숫자만 있는 글로스는 그대로 둔다."""
    return re.sub(r"\d+$", "", gloss) or gloss


def load_pairs(use, n, path="data/corpus/pairs_ALL.jsonl", seed=42):
    """use가 같은 짝 중 단어 2~6개짜리를 n개 고른다. [(단어 목록, 한국어 문장)]"""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rows = [r for r in rows if r["use"] == use and 2 <= len(r["glosses"]) <= 6]
    picked = random.Random(seed).sample(rows, n)
    return [([clean_gloss(g) for g in r["glosses"]], r["korean"]) for r in picked]


def build_messages(words, examples=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for example_words, sentence in examples:
        answer = {"sentence": sentence}
        messages.append({"role": "user", "content": " / ".join(example_words)})
        messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
    messages.append({"role": "user", "content": " / ".join(words)})
    return messages
