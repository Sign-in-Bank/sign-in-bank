"""시연용 가상 고객 데이터를 카드에 붙인다 (본인 인증·실제 거래 없음).

assets/demo_customer.json 의 값을 카드 단계(step)에 맞춰 "보여 줄 글 몇 줄"로 바꾼다.
고객 화면과 직원 화면에 같은 글이 뜬다. 계산·선택 기능은 없다.

    S1-3, S1-4  카드 목록 (종류 + 끝자리)
    S3-6        받는 분 이름, 보낼 금액
    S5-5        중도해지하면 받는 돈

카드번호는 끝자리 4개만, 이름은 누가 봐도 예시인 이름만 쓴다 (실제 정보 X).
파일 위치를 바꾸려면 환경 변수 SIB_DEMO.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO_JSON = Path(os.environ.get("SIB_DEMO", ROOT / "assets" / "demo_customer.json"))


def load(path=None):
    """가상 데이터를 읽는다. 없거나 형식이 틀리면 빈 dict (예시 글 없이 카드만 보냄)"""
    path = Path(path or DEMO_JSON)
    if not path.exists():
        print(f"[demo_data] {path} 가 없어서 카드에 예시 글 없이 보내요")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("맨 바깥이 {...} 가 아니에요")
        return data
    except Exception as e:
        print(f"[demo_data] {path} 를 읽지 못해서 예시 글 없이 보내요: {type(e).__name__}: {e}")
        return {}


def won(n):
    return f"{int(n):,}원"


def _cards(data):
    return [f"{c['text']} · 끝자리 {c['last4']}" for c in data.get("cards", [])]


def _transfer(data):
    t = data.get("transfer") or {}
    lines = []
    if t.get("recipient"):
        lines.append(f"받는 분: {t['recipient']}")
    if t.get("amount") is not None:
        lines.append(f"보낼 금액: {won(t['amount'])}")
    return lines


def _savings(data):
    s = data.get("savings") or {}
    if s.get("early_payout") is None:
        return []
    name = f"{s['text']} · " if s.get("text") else ""
    return [f"{name}중도해지하면 받는 돈: {won(s['early_payout'])}"]


BY_STEP = {"S1-3": _cards, "S1-4": _cards, "S3-6": _transfer, "S5-5": _savings}


def examples_for(card, data):
    """이 카드에 함께 보여 줄 글 목록. 해당 없거나 값이 틀리면 []"""
    fn = BY_STEP.get(card.get("step") or card.get("id"))
    if not fn or not data:
        return []
    try:
        return fn(data)
    except (KeyError, TypeError, ValueError) as e:
        print(f"[demo_data] {card.get('step')} 예시 글을 만들지 못했어요: {type(e).__name__}: {e}")
        return []
