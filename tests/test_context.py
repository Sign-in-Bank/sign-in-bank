"""가짜 데이터로 동시출현 표와 맥락 표를 시험한다. Kiwi는 설치하지 않고 띄어쓰기로 대신한다."""
import io
import json
import zipfile

import pytest

from src.extract.build_bigram import build_bigram, context_sequences
from src.extract.build_cooc import (
    count_cooc, load_excluded, load_rules, read_questions, remove_excluded, top_neighbors,
)
from src.utils import write_csv


def test_default_rules_load():
    words, mapping = load_rules()
    assert mapping["분실"] == "잃어버리다" and set(mapping.values()) == set(words)


def test_excluded_expression_is_removed():
    excluded = load_excluded()
    assert "자동이체" in excluded and "-" not in load_rules()[0]
    for text in ("자동이체 해지", "자동 이체 해지"):
        assert "이체" not in remove_excluded(text, excluded)
    assert "이체" in remove_excluded("계좌이체 해지", excluded)


@pytest.mark.parametrize("rows", [
    [{"word": "카드", "expressions": "카드"}, {"word": "카드", "expressions": "신용카드"}],
    [{"word": "적금", "expressions": "저축"}, {"word": "예금", "expressions": "저축"}],
    [{"word": "카드", "expressions": " "}],
])
def test_bad_rules(tmp_path, rows):
    path = tmp_path / "rules.csv"
    write_csv(path, ["word", "expressions"], rows)
    with pytest.raises(ValueError):
        load_rules(path)


def test_count_cooc_merges_and_counts_once():
    words = ["카드", "잃어버리다", "돈"]
    mapping = {"카드": "카드", "분실": "잃어버리다", "잃어버리다": "잃어버리다", "돈": "돈"}
    questions = ["카드 카드 분실 잃어버리다", "카드 분실", "돈", "상관없는 말"]
    table, singles, total = count_cooc(questions, words, mapping, str.split)
    assert total == 4
    assert table == {"vocab": words, "count": {"카드": {"잃어버리다": 2}, "잃어버리다": {"카드": 2}}}
    assert singles["카드"] == 2 and singles["돈"] == 1
    assert top_neighbors(table, "카드") == [("잃어버리다", 2)]
    assert "상관없는" not in json.dumps(table, ensure_ascii=False)


def inner_zip(*questions):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for i, question in enumerate(questions):
            data = {"qa_data": [{"input": {"question": question, "answer": "답"}}]}
            z.writestr(f"{i}.json", json.dumps(data, ensure_ascii=False).encode("utf-8-sig"))
    return buffer.getvalue()


def test_read_only_bank_labels_of_split(tmp_path):
    path = tmp_path / "consult.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("a/TL_bk_01.zip", inner_zip("학습1", "학습2"))
        z.writestr("a/VL_bk_01.zip", inner_zip("검증"))
        z.writestr("a/TS_bk_01.zip", inner_zip("원천"))
        z.writestr("a/TL_in_01.zip", inner_zip("보험"))
    assert list(read_questions(path, "TL")) == ["학습1", "학습2"]
    assert list(read_questions(path, "VL")) == ["검증"]


def row(words, use):
    return {"scenario": "s", "seq_id": "1", "words": words, "use": use}


def test_tune_and_eval_rows_are_excluded():
    rows = [row("어제 카드 잃어버리다", "context"), row("카드 어제 잃어버리다", "eval"),
            row("잃어버리다 카드", "tune")]
    table = build_bigram(context_sequences(rows), alpha=1.0, vocab=["돈"])
    prob = table["prob"]
    assert table["vocab"] == sorted(["어제", "카드", "잃어버리다", "돈"])
    assert prob["어제"]["카드"] == pytest.approx(2 / 5)
    assert prob["카드"]["어제"] == pytest.approx(1 / 5)  # eval의 순서는 세지 않음
    assert prob["잃어버리다"]["카드"] == pytest.approx(1 / 4)  # tune의 순서도 세지 않음
    assert all(sum(p.values()) == pytest.approx(1) for p in prob.values())


@pytest.mark.parametrize("rows", [
    [row("어제 카드", "context"), row("어제 카드", "eval")],
    [row("어제 카드", "context"), row("어제 카드", "tune")],
    [row("카드", "context"), row("어제 카드", "tune"), row("어제 카드", "eval")],
    [row("어제 카드", "tune")],
    [row("어제 카드", "evaluation")],
    [row("어제 카드", "eval")],
    [row(" ", "context")],
])
def test_bad_sequences(rows):
    with pytest.raises(ValueError):
        context_sequences(rows)
