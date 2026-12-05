"""만든 예문만 쓰는 시험. 실제 모델 문장을 얼마나 막는지는 실험에서 잰다."""
import pytest

from src.llm.guardrail import check

PASS = [
    (["카드", "잃어버리다"], "카드를 잃어버렸어요."),
    (["카드", "잃어버리다"], "카드를 분실했어요."),
    (["어제", "카드", "잃어버리다"], "어제 카드를 잃어버렸어요."),
    (["돈", "잘못", "보내다"], "돈을 잘못 보냈어요."),
    (["돈", "잘못", "보내다"], "돈을 잘못 송금했어요."),
    (["오늘", "보내다", "막히다"], "오늘 이체가 막혔어요."),
    (["일본", "돈", "바꾸다", "원하다"], "일본 돈으로 환전하고 싶어요."),
    (["적금", "해지", "원하다"], "적금을 해지하고 싶어요."),
    (["새롭다", "통장", "만들다", "원하다"], "새 통장을 만들고 싶어요."),
    (["다르다", "사람", "보내다"], "다른 사람에게 보냈어요."),
    (["급하다", "돈", "필요"], "급하게 돈이 필요해요."),
    (["신청"], "신청을 해요."),
    (["핸드폰", "잃어버리다"], "휴대폰을 잃어버렸어요."),
    (["카드", "없다"], "카드가 없어요."),
    (["카드", "아니다"], "카드가 아니에요."),
    (["얼마"], "얼마예요?"),
    (["언제", "보내다"], "언제 보냈나요?"),
]
BLOCK = [
    (["카드", "잃어버리다"], "카드와 통장을 잃어버렸어요.", "extra"),
    (["어제", "카드", "잃어버리다"], "카드를 잃어버렸어요.", "missing"),
    (["적금", "해지"], "적금을 해지하고 싶어요.", "extra"),  # 원함을 지어냄
    (["적금", "해지"], "적금을 해지 안 할 거예요.", "negation_ok"),
    (["적금", "해지"], "적금을 해지하지 못했어요.", "negation_ok"),
    (["카드", "아니다"], "카드예요.", "negation_ok"),
    (["카드", "없다"], "카드가 없나요?", "question_ok"),
    (["카드", "정지"], "카드를 정지할까요?", "question_ok"),
    (["언제", "보내다"], "언제 보냈어요.", "question_ok"),
    (["적금", "해지"], "예금을 해지해요.", "extra"),  # 다른 상품
    (["돈", "보내다"], "돈을 받았어요.", "missing"),
    (["카드"], "", "reason"),
    (["카드", "잃어버리다"], "카드 / 잃어버리다", "reason"),
    (["다르다", "사람", "보내다"], "다르다, 사람, 보내다", "reason"),
]


@pytest.mark.parametrize("words, sentence", PASS)
def test_pass(words, sentence):
    result = check(words, sentence)
    assert result["passed"], result["reason"]


@pytest.mark.parametrize("words, sentence, why", BLOCK)
def test_block(words, sentence, why):
    result = check(words, sentence)
    assert not result["passed"]
    if why in ("negation_ok", "question_ok"):
        assert result[why] is False
    else:
        assert result[why]
