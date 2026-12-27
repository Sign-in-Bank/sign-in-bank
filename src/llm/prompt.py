"""LLM에게 보낼 지시문과 예시."""
import json
import random
import re

FIELDS = ["sentence"]
# d5a 학습 때 쓴 지시문(src/llm/finetune/train.py의 SYSTEM). 바꾸면 모델 점수가 달라진다
SYSTEM = "수어 단어를 은행 고객이 직원에게 하는 말 한 문장으로 옮긴다. JSON으로만 답한다: sentence"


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
