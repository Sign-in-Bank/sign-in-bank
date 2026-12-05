"""가짜 응답만 쓰는 시험. 모델 성능이 아니라 실험 코드의 계산을 본다."""
import random

import pytest

from src.llm.experiment import (combine, make_inputs, make_sheet, metrics, perturb,
                                read_judgments, run_inputs)

PAIRS = [(["어제", "카드", "분실"], "어제 카드를 잃어버렸어요."),
         (["적금", "해지"], "적금을 해지하고 싶어요."),
         (["통장"], "통장이요.")]


def fake_call(messages, model, timeout):
    words = messages[-1]["content"]
    if "적금" in words:
        return "깨진 답", 1.0, 2.0
    return '{"when":"","what":"","event":"","sentence":"' + words + '"}', 1.0, 2.0


def fake_guard(words, sentence):
    ok = "통장" not in words
    return {"passed": ok, "reason": "" if ok else "시험"}


def test_perturb_changes_exactly_one_word():
    rng = random.Random(0)
    words = ["a", "b", "c"]
    assert perturb(words, "normal", [], None, rng) == (words, "normal")
    missing, name = perturb(words, "missing", [], None, rng)
    assert name == "missing" and len(missing) == 2 and set(missing) < set(words)
    swapped, name = perturb(words, "swapped", ["z"], None, rng)
    assert name == "swapped_artificial" and sum(a != b for a, b in zip(words, swapped)) == 1
    swapped, name = perturb(words, "swapped", [], {"b": ["y"]}, rng)
    assert name == "swapped" and swapped == ["a", "y", "c"]
    assert perturb(["a"], "missing", [], None, rng) == (None, None)


def test_inputs_are_repeatable_and_skip_impossible_conditions():
    first = make_inputs(PAIRS, ["normal", "missing"], seed=7)
    assert first == make_inputs(PAIRS, ["normal", "missing"], seed=7)
    assert len(first) == 5  # 단어가 하나인 입력은 빠진 조건을 만들지 않음


def test_bad_json_is_failed_and_blocked():
    rows = run_inputs(make_inputs(PAIRS, ["normal"]), "m", fake_call, fake_guard)
    assert [r["source"] for r in rows] == ["llm", "failed", "llm"]
    assert rows[1]["sentence"] == "" and rows[1]["json_valid"] == 0
    assert [r["guard_passed"] for r in rows] == [1, 0, 0]


def test_sheet_hides_model_and_merges_identical_sentences():
    rows = [{"row_id": i, "true_words": "a", "reference": "r", "sentence": s, "model": m}
            for i, (m, s) in enumerate([("m1", "같음"), ("m2", "같음"), ("m2", "다름")], 1)]
    sheet, mapping = make_sheet(rows, 42)
    assert len(sheet) == 2 and mapping["1"] == mapping["2"] != mapping["3"]
    assert all("model" not in row and "guard_passed" not in row for row in sheet)


def test_failed_rows_are_not_in_the_sheet():
    rows = [{"row_id": 1, "true_words": "a", "reference": "r", "sentence": ""},
            {"row_id": 2, "true_words": "a", "reference": "r", "sentence": "문장"}]
    sheet, mapping = make_sheet(rows, 42)
    assert len(sheet) == 1 and mapping == {"2": 1}


def test_judgments_reject_blank_cells():
    with pytest.raises(ValueError):
        read_judgments([{"item_id": "1", "meaning_ok": "1", "hallucination": "",
                         "polarity_flip": "0"}], "A")


def test_combine_keeps_agreement_before_discussion():
    a = {1: (1, 0, 0), 2: (0, 1, 0)}
    b = {1: (1, 0, 0), 2: (1, 0, 0)}
    final, agreement = combine(a, b)
    assert final == {1: (1, 0, 0)} and agreement["all"] == 0.5
    final, agreement = combine(a, b, {2: (0, 1, 0)})
    assert final[2] == (0, 1, 0) and agreement["all"] == 0.5


def test_metrics_by_hand():
    labels = {1: (1, 0, 0), 2: (0, 1, 0), 3: (0, 1, 1), 4: (1, 0, 0)}
    rows = [{"item_id": i, "source": "llm", "guard_passed": g}
            for i, g in [(1, 1), (2, 0), (3, 1), (4, 0)]]
    rows.append({"item_id": 9, "source": "llm", "guard_passed": 1})  # 판정 미정
    m = metrics(rows, labels)
    assert m["meaning_acc"] == (0.5, 4)
    assert m["wrong_blocked_rate"] == (0.5, 2)
    assert m["correct_blocked_rate"] == (0.5, 2)
    assert m["hallucination_rate_guard_off"] == (0.5, 4)
    assert m["hallucination_rate_guard_on"] == (0.5, 2)
    assert m["words_only_rate"] == (0.4, 5)
    assert m["wrong_delivered_rate"] == (0.25, 4)
