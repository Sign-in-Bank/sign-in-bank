import json
import shutil

from src.server.app import load_cards
from src.server.session import Session, State
from src.tools.check_cards import ROOT, validate


def test_catalog_and_all_answers():
    errors, stats = validate()
    assert not errors
    assert sum(v for k, v in stats.items() if not k.startswith(("card_", "term_"))) == 500
    cards = load_cards()
    assert {c["kind"] for c in cards} == {"decision", "meaning", "response"}
    assert len(cards) == 32
    assert len({w for card in cards for w in card["signs"]}) == 39
    by_step = {card["step"]: card for card in cards}
    assert by_step["S1-4"]["id"] == "decision_confirmation"
    assert by_step["S2-5"]["scenario"] == "착오송금"
    assert by_step["S6-3"]["scenario"] == "새 통장 개설"
    assert by_step["S5-5"]["picture_only"] == ["이자"]
    assert by_step["S2-6"]["sign_components"]["알려주다"] == ["알리다", "주다"]
    session = Session()
    session.state = State.SENT
    for card in cards:
        for option in card["options"]:
            assert session.send_card(card)["card"]["id"] == card["id"]
            reply = session.answer_card(card["id"], option["value"])
            assert reply["text"] == option["text"]
            assert session.state == State.SENT


def test_invalid_references(tmp_path):
    folder = tmp_path / "src/server/cards"
    shutil.copytree(ROOT / "src/server/cards", folder)
    (tmp_path / "assets").mkdir()
    for filename in ["terms.json", "words_v2.txt", "sign_sources.csv"]:
        shutil.copy(ROOT / "assets" / filename, tmp_path / "assets")
    path = folder / "cards.json"
    cards = json.loads(path.read_text(encoding="utf8"))
    cards[0].update(image="images/none.svg", terms=["없는 용어"], signs=["없는 단어"],
                    id=cards[1]["id"], options=[])
    del cards[0]["text"]
    path.write_text(json.dumps(cards), encoding="utf8")
    errors, _ = validate(tmp_path)
    for marker in ["그림 없음", "용어 참조", "수어 목록", "중복 ID", "선택지 부족", "text 누락", "잘못된 참조"]:
        assert any(marker in e for e in errors)


def test_video_probe_rejects_html(monkeypatch):
    from src.tools import check_cards
    monkeypatch.setattr(check_cards, "check_video", lambda url: False)
    errors, _ = validate(online=True)
    assert any("MP4" in e for e in errors)


def test_plan_sequences_and_display_vocabulary():
    import csv

    with (ROOT / "assets/scenarios/sequences_plan1204.csv").open(encoding="utf-8-sig") as f:
        sequences = list(csv.DictReader(f))
    vocab = set((ROOT / "assets/words_v2.txt").read_text(encoding="utf-8-sig").splitlines())
    cards = load_cards()
    assert {c["step"].split("-")[0] for c in cards} == {"공통"} | {s["scenario"] for s in sequences}
    assert len(sequences) == 36
    assert all(set(s["words"].split()) <= vocab for s in sequences)
    terms = set(json.loads((ROOT / "assets/terms.json").read_text(encoding="utf8")))
    linked = {name for c in cards for name in c["terms"]}
    for c in cards:
        for links in [c.get("option_terms", {}), *c.get("terms_by_previous_answer", {}).values()]:
            for names in links.values():
                linked.update(names)
    # 앱 한도 안내 선택지는 제거했지만 용어 사전 항목은 보존한다.
    assert linked == terms - {"이체한도 변경"}


def test_saving_terms_follow_previous_answer():
    cards = {c["step"]: c for c in load_cards()}
    for option, expected in [("a", ["일부해지"]), ("b", ["적금담보대출"]), ("d", [])]:
        session = Session()
        session.state = State.SENT
        session.history.append({"cards": []})
        session.send_card(cards["S5-5"])
        session.answer_card("S5-5", option)
        assert session.send_card(cards["S5-6"])["card"]["terms"] == expected
    assert cards["S5-6"]["terms"] == []
