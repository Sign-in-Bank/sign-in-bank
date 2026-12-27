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
ACTIONS = set(RULES["actions"])
PAST_CUES = set(RULES["past_cues"])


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
    return any(t in NEGATION for t in toks) or ("불", "XPN") in toks  # 불가능


def can_index(toks):
    """'~ㄹ 수 있다/없다'에서 있·없의 위치. 없으면 None."""
    for i, (form, tag) in enumerate(toks):
        if (form, tag) != ("수", "NNB"):
            continue
        j = i + 1
        while j < len(toks) and toks[j][1].startswith("J"):
            j += 1
        if j < len(toks) and toks[j][0] in ("있", "없"):
            return j
    return None


def all_can(toks):
    """모든 '~ㄹ 수 있다/없다'의 있·없 위치."""
    found, rest, base = set(), toks, 0
    while (i := can_index(rest)) is not None:
        found.add(base + i)
        base, rest = base + i + 1, rest[i + 1:]
    return found


def says_must(toks):
    """'~해야 해요/돼요'처럼 필요를 말하는지."""
    return any(a[0] in ("어야", "아야") and b[0] in ("하", "되") for a, b in zip(toks, toks[1:]))


def is_question(sentence):
    if sentence.strip().endswith("?"):
        return True
    endings = [form for form, tag in tokens(sentence) if tag == "EF"]
    return bool(endings) and endings[-1] in RULES["question_endings"]


def is_echo(words, sentence):
    """단어를 문장으로 만들지 않고 그대로 늘어놓은 답."""
    bare = re.sub(r"[\s/,.·]", "", sentence)
    return len(words) > 1 and bare == "".join(words)


def has_modifier(toks, stem, noun=None):
    """'모르는 사람', '다른 번호'처럼 stem이 뒤 말을 꾸미는지."""
    for i in range(len(toks) - 1):
        if toks[i][0] == stem and toks[i + 1][1] == "ETM":
            if noun is None or (i + 2 < len(toks) and toks[i + 2][0] == noun):
                return True
    return ("다른", "MM") in toks if stem == "다르" and noun is None else False


def asks_favor(toks):
    """'~해 주세요'처럼 해 달라고 하는 말."""
    return any(a == ("주", "VX") and b[0] in ("시", "세요", "어요") for a, b in zip(toks, toks[1:]))


def meaning_errors(words, toks, sentence):
    """단어가 다 있어도 뜻이 달라지는 모양. 이유 목록을 돌려준다."""
    found = []
    pairs = list(zip(words, words[1:]))
    if ("모르다", "사람") in pairs and not has_modifier(toks, "모르", "사람"):
        found.append("'모르는 사람'이 아님")
    if "다르다" in words and not has_modifier(toks, "다르"):
        found.append("'다른 ~'이 아님")
    wish = [i for i, t in enumerate(toks) if t == ("싶", "VX")]
    if any(i >= 2 and toks[i - 2][0] in ("원하", "주") for i in wish):
        found.append("바라는 말이 겹치거나 방향이 뒤바뀜")
    if says_must(toks) and is_question(sentence) and not {"필요", "방법"} & set(words):
        found.append("해야 하는지 묻는 말로 바뀜")
    if asks_favor(toks) and not {"원하다", "부탁", "방법", "신청", "반환", *ACTIONS} & set(words):
        found.append("해 달라는 말을 지어냄")
    if "바꾸다" in words and re.search(r"(일본|미국|대만|홍콩|중국)(에서|으로|에)\s*돈", sentence):
        found.append("나라 돈이 아니라 장소가 됨")
    if re.search(r"돈(을|은)?\s*(해지|해약)", sentence):
        found.append("돈은 해지할 수 없음")
    if re.search(r"(핸드폰|휴대폰)\s*(적금|예금|통장)", sentence):
        found.append("'핸드폰 적금'처럼 붙은 말")
    if "필요" in words and any(
            t[1] == "EC" and t[0] in ("어야", "아야") and i + 1 < len(toks) and toks[i + 1][0] not in ("하", "되")
            for i, t in enumerate(toks)):
        found.append("'~려면'이 '~어야'로 바뀜")
    if "여기" in words and not re.search(r"여기|이곳", sentence):
        found.append("빠진 단어: 여기")
    if "여행" in words and re.search(r"(일본|미국|대만|홍콩|중국)\s*카드", sentence):
        found.append("내 카드가 그 나라 카드가 됨")
    return found


def made_past(words, toks, sentence):
    """창구에서 하려는 일을 '해지했어요'처럼 이미 한 일로 말했는지."""
    if is_question(sentence) or set(words) & PAST_CUES:
        return False
    end = max((i for i, t in enumerate(toks) if t[1] == "EF"), default=0)
    if end < 2 or toks[end - 1] not in (("었", "EP"), ("았", "EP")):
        return False
    stem = toks[end - 2]
    if stem[0] in ("하", "되") and end >= 3:  # 조회 + 하 + 었
        stem = toks[end - 3]
    return stem[0] in ACTIONS


def question_matches(words, toks, sentence, request):
    """물어야 할 입력이면 질문인지, 아니면 진술인지. 둘 다 자연스러운 경우는 통과."""
    asks = any(w in RULES["question_inputs"] for w in words)
    forms = {form for form, _ in toks}
    if asks and "모르다" in words:  # "언제인지 모르겠어요"
        return True
    if "왜" in words and forms & {"모르", "궁금하"}:  # "왜 그런지 모르겠어요"
        return True
    if "혹시" in words and "필요" not in words:  # "혹시 ~해요?"와 진술 둘 다 자연스러움
        return True
    if asks or ("가능" in words and "아니다" not in words):
        return is_question(sentence)
    how = {"방법", "방식"} & set(words) and (forms & {"뭐", "무엇", "어떻"} or can_index(toks) is not None)
    if how or request:  # "방법이 뭐예요?", "만들 수 있나요?"(원하다)
        return True
    return not (is_question(sentence) or "?" in sentence)  # 중간에 물어도 질문


def check(words, sentence):
    """{"passed", "missing", "extra", "negation_ok", "question_ok", "reason"}"""
    toks = tokens(sentence)
    can = can_index(toks)
    wants = "원하다" in words or "부탁" in words
    asks = any(w in RULES["question_inputs"] for w in words)
    # '수 있다'의 있은 가능·요청·질문 입력에서만 지어낸 말로 보지 않는다
    drop = (all_can(toks) if "알다" in words else {can}) if wants or asks or "가능" in words else set()
    in_sentence = content_words([t for i, t in enumerate(toks) if i not in drop])
    offer = any(form == "드리" and tag == "VX" for form, tag in toks)  # "바꿔드릴 수 있나요"는 직원이 할 말
    request = wants and not offer and can is not None and is_question(sentence)
    implied = set()  # 다른 말로 뜻이 들어간 입력 단어
    if "가능" in words and (can is not None or ("아니다" in words and has_negation(toks))):
        implied.add("가능")
    if "필요" in words and says_must(toks):
        implied.add("필요")
    if request or asks_favor(toks):
        implied |= {"원하다", "부탁"}
    if "돌려받" in in_sentence:
        implied.add("다시")
    if "왜" in words and "이유" in in_sentence:
        implied.add("왜")
    when = "시간" in words and "언제" in in_sentence  # "영업은 언제 끝나요?"
    if when:
        implied.add("시간")
    how_long = "시간" in words and "걸리" in in_sentence  # "시간이 얼마나 걸려요?"
    if how_long and "얼마나" in in_sentence:
        implied.add("얼마")
    how = "방법" in words and "어떻" in in_sentence  # "어떻게 해지해요?"
    if how:
        implied.add("방법")
    changed = "바꾸다" in words and "바뀌" in in_sentence and set(words) & {"이름", "전화번호", "번호", "주소"}
    if changed:
        implied.add("바꾸다")
    method = "방식" in words and "어떻" in in_sentence  # "어떻게 신청해요?"
    if method:
        implied.add("방식")
    past_end = any(a[1] == "EP" and a[0] in ("었", "았") and b[1] == "EF" for a, b in zip(toks, toks[1:]))
    if "완료" in words and past_end:  # "반환했어요"
        implied.add("완료")
    if "이해" in words and "이해" in in_sentence and has_negation(toks):  # "이해가 안 돼요"
        implied.add("어렵다")
    if "여행" in words and "여행" in in_sentence:  # "여행 계획"
        implied.add("가다")
    if "신청" in words and asks_favor(toks):  # "바꿔 주세요"
        implied.add("신청")
    allowed = set(RULES["allow"]) | ({"어떻"} if how or method else set()) | ({"바뀌"} if changed else set())
    # "알다 + 없다"는 "모르겠어요"가 맞는 말이다
    unknown = ("알다" in words and "모르" in in_sentence and not has_negation(toks)
               and any(w in RULES["negation_inputs"] for w in words))
    if unknown:
        implied |= {"알다", *RULES["negation_inputs"]}
        allowed.add("모르")
    for word, extra_forms in RULES["allow_with"].items():
        if word in words:
            allowed |= set(extra_forms)
    if when:
        allowed.add("언제")
    if how_long:
        allowed |= {"걸리", "얼마나"}
    if says_must(toks):  # "해야 돼요"
        allowed.add("되")
    missing = []
    for word in words:
        options = alternatives(word)
        for option in options:
            allowed |= option
        if word not in implied and options and not any(option <= in_sentence for option in options):
            missing.append(word)
    negation_forms = {form for form, _ in NEGATION}
    extra = sorted(in_sentence - allowed - negation_forms)
    hard = "이해" in words and "어렵다" in words and has_negation(toks)
    negation_ok = hard or unknown or any(w in RULES["negation_inputs"] for w in words) == has_negation(toks)
    question_ok = question_matches(words, toks, sentence, request) or (when and is_question(sentence))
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
    reasons += meaning_errors(words, toks, sentence)
    if made_past(words, toks, sentence):
        reasons.append("하려는 일을 이미 한 일로 말함. '~해 주세요'처럼 부탁하는 말로")
    return {"passed": not reasons, "missing": missing, "extra": extra,
            "negation_ok": negation_ok, "question_ok": question_ok,
            "reason": " / ".join(reasons)}
