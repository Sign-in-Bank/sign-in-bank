"""LLM 문장에 고객이 말하지 않은 내용이 들어갔는지, 말한 내용이 빠졌는지 검사한다.

확인: check(["카드", "잃어버리다"], "카드를 분실했어요.")
단어별 허용 표현과 부정·질문 단어는 assets/guardrail_words.json에서 고친다.
"""
import json
import re
from pathlib import Path

from kiwipiepy import Kiwi

ROOT = Path(__file__).resolve().parents[2]
RULES = json.loads((ROOT / "assets" / "guardrail_words.json").read_text(encoding="utf-8"))
KIWI = Kiwi()
for _word in RULES["user_words"]:  # 쪼개지면 안 되는 금융 용어
    KIWI.add_user_word(_word, "NNG")
CONTENT_TAGS = {"NNG", "NNP", "VV", "VA", "XR", "MAG"}
EXTRA_CONTENT = {tuple(pair) for pair in RULES["extra_content"]}  # 품사 목록 밖에서 더 검사할 것
NEGATION = {tuple(pair) for pair in RULES["negation"]}


def tokens(text):
    """(글자, 품사) 목록. 불규칙 표시(VV-I 등)는 뗀다."""
    return [(t.form, t.tag.split("-")[0]) for t in KIWI.tokenize(text)]


def content_words(toks):
    return {form for form, tag in toks
            if tag in CONTENT_TAGS or (form, tag) in EXTRA_CONTENT}


def alternatives(word):
    """이 단어가 문장에 들어갔다고 볼 표현들. 표에 없으면 단어를 그대로 쪼갠 것."""
    if word in RULES["expressions"]:
        return [set(forms) for forms in RULES["expressions"][word]]
    found = content_words(tokens(word))
    return [found] if found else []  # '아니다'처럼 비면 부정 검사만 한다


def has_negation(toks):
    return any(t in NEGATION for t in toks)


def is_question(sentence):
    if sentence.strip().endswith("?"):
        return True
    endings = [form for form, tag in tokens(sentence) if tag == "EF"]
    return bool(endings) and endings[-1] in RULES["question_endings"]


def is_echo(words, sentence):
    """단어를 문장으로 만들지 않고 그대로 늘어놓은 답."""
    bare = re.sub(r"[\s/,.·]", "", sentence)
    return len(words) > 1 and bare == "".join(words)


def check(words, sentence):
    """{"passed", "missing", "extra", "negation_ok", "question_ok", "reason"}"""
    toks = tokens(sentence)
    in_sentence = content_words(toks)
    allowed = set(RULES["allow"])
    missing = []
    for word in words:
        options = alternatives(word)
        for option in options:
            allowed |= option
        if options and not any(option <= in_sentence for option in options):
            missing.append(word)
    negation_forms = {form for form, _ in NEGATION}
    extra = sorted(in_sentence - allowed - negation_forms)
    negation_ok = any(w in RULES["negation_inputs"] for w in words) == has_negation(toks)
    question_ok = any(w in RULES["question_inputs"] for w in words) == is_question(sentence)
    reasons = []
    if not sentence.strip():
        reasons.append("문장이 비어 있음")
    if is_echo(words, sentence):
        reasons.append("단어를 그대로 늘어놓음")
    if extra:
        reasons.append("입력에 없는 단어: " + ", ".join(extra))
    if missing:
        reasons.append("빠진 단어: " + ", ".join(missing))
    if not negation_ok:
        reasons.append("부정 표현이 입력과 다름")
    if not question_ok:
        reasons.append("질문 여부가 입력과 다름")
    return {"passed": not reasons, "missing": missing, "extra": extra,
            "negation_ok": negation_ok, "question_ok": question_ok,
            "reason": " / ".join(reasons)}
