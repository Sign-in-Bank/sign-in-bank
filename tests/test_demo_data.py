"""시연용 가상 고객 데이터가 카드에 알맞게 붙는지

실행 (sign-in-bank 폴더에서): python -m pytest tests/test_demo_data.py -q
"""
import json

from src.server import demo_data
from src.server.session import Session, State

DATA = {"cards": [{"text": "체크카드", "last4": "1234"}, {"text": "신용카드", "last4": "5678"}],
        "transfer": {"recipient": "김하늘", "amount": 500000},
        "savings": {"text": "청년 적금", "early_payout": 3012000}}


def test_lines_for_each_step():
    assert demo_data.examples_for({"step": "S1-3"}, DATA) == ["체크카드 · 끝자리 1234", "신용카드 · 끝자리 5678"]
    assert demo_data.examples_for({"id": "decision_confirmation", "step": "S1-4"}, DATA)[0] == "체크카드 · 끝자리 1234"
    assert demo_data.examples_for({"step": "S3-6"}, DATA) == ["받는 분: 김하늘", "보낼 금액: 500,000원"]
    assert demo_data.examples_for({"step": "S5-5"}, DATA) == ["청년 적금 · 중도해지하면 받는 돈: 3,012,000원"]
    assert demo_data.examples_for({"step": "S1-5"}, DATA) == []      # 예시가 없는 카드


def test_missing_or_broken_data_gives_no_lines(tmp_path):
    assert demo_data.load(tmp_path / "없음.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{ 깨진 파일", encoding="utf-8")
    assert demo_data.load(bad) == {}
    assert demo_data.examples_for({"step": "S1-3"}, {}) == []
    assert demo_data.examples_for({"step": "S1-3"}, {"cards": [{"text": "체크카드"}]}) == []  # last4 없음


def test_repo_file_reads():
    data = demo_data.load()
    assert data, "assets/demo_customer.json이 있어야 해요"
    assert demo_data.examples_for({"step": "S3-6"}, data)


def test_example_goes_with_the_card():
    s = Session()
    s.state = State.SENT
    card = {"id": "S3-6", "step": "S3-6", "kind": "decision", "question": "받는 분 이름과 보낼 금액이 맞나요?"}
    shown = s.send_card({**card, "example": demo_data.examples_for(card, DATA)})
    assert shown["card"]["example"] == ["받는 분: 김하늘", "보낼 금액: 500,000원"]
    assert s.snapshot()["pending_card"]["example"] == shown["card"]["example"]  # 직원 화면도 봄
