"""v2 단어 목록 도구를 가짜 데이터로 시험한다. Kiwi와 실제 데이터는 쓰지 않는다."""
import numpy as np

from src.recognition.words_v2 import (
    group_scores, v2_groups,
    LOAN_KEEP, LOAN_TERMS, TOTAL_ROW, exclusion_reason, macro_share, parse_learner_list,
    pick_consult, pick_daily, rename_index_rows, usable_words,
)

SHARDS = ["TL_bk_01", "TL_bk_02"]
TOTALS = {"TL_bk_01": 100, "TL_bk_02": 10}


def row(word, questions, a, b):
    return {"lemma": word, "questions": str(questions), "TL_bk_01": str(a), "TL_bk_02": str(b)}


def test_macro_share_balances_small_and_large_shards():
    # 큰 묶음에서만 나온 단어(20/100)보다 작은 묶음까지 고르게 나온 단어가 높다
    only_big = macro_share(row("대출", 20, 20, 0), SHARDS, TOTALS)
    even = macro_share(row("감사", 12, 10, 2), SHARDS, TOTALS)
    assert even > only_big


def test_usable_words_needs_samples_and_persons():
    cand = {
        "좋다": {"samples": "90", "val_persons": "3", "test_persons": "4"},
        "적다": {"samples": "60", "val_persons": "3", "test_persons": "4"},
        "한명": {"samples": "90", "val_persons": "2", "test_persons": "4"},
    }
    assert usable_words(cand) == {"좋다"}


def test_exclusion_reasons():
    assert "숫자" in exclusion_reason("삼")
    assert "고유명사" in exclusion_reason("삼성")
    assert exclusion_reason("감사") == ""
    assert exclusion_reason(LOAN_TERMS[0]) == ""            # 상한 안
    assert "대출 전용어" in exclusion_reason(LOAN_TERMS[LOAN_KEEP])  # 상한 밖


def test_pick_consult_filters_and_ranks():
    rows = [
        {"lemma": TOTAL_ROW, "questions": "110", "TL_bk_01": "100", "TL_bk_02": "10"},
        row("감사", 12, 10, 2), row("삼", 80, 40, 40), row("카드", 70, 35, 35),
        row("없음", 9, 9, 0), row("적다", 30, 20, 10),
    ]
    usable = {"감사", "삼", "카드", "적다"}  # "없음"은 AI Hub에 없음
    picked, excluded = pick_consult(rows, usable, known={"카드"}, min_questions=5, share=10,
                                    shard_names=SHARDS, totals=TOTALS)
    words = [x["word"] for x in picked]
    assert "카드" not in words and "없음" not in words      # 이미 학습 단어, 데이터 없음
    assert excluded == {"삼": "숫자(키패드 사용)"}
    assert words[0] == "감사" or words[0] == "적다"


def test_parse_learner_list_strips_homograph_numbers_and_keeps_best_rank():
    text = "순위\t단어\t품사\t풀이\t등급\n\n898\t가격03\t명\t價格\tB\n100\t가격04\t명\t\tA\n5\t가다\t동\t\tA\n"
    result = parse_learner_list(text)
    assert result["가격"] == (100, "A")
    assert result["가다"] == (5, "A")


def test_pick_daily_orders_by_grade_then_rank_and_skips_taken():
    learner = {"가다": (5, "A"), "오다": (3, "A"), "그립다": (3853, "B"), "삼": (1, "A"), "감사": (50, "A")}
    usable = set(learner)
    picked, rest = pick_daily(learner, usable, known=set(), taken={"감사"}, count=2)
    assert [w for _, _, w in picked] == ["오다", "가다"]    # 삼(숫자)과 감사(상담 몫)는 빠짐
    assert [w for _, _, w in rest] == ["그립다"]


def test_rename_index_rows_merges_same_name_and_keeps_known_words():
    rows = [
        {"sample_id": "a1", "source": "aihub", "word": "aihub_WORD0001"},
        {"sample_id": "a2", "source": "aihub", "word": "aihub_WORD0002"},   # 같은 이름의 다른 word_id
        {"sample_id": "a3", "source": "aihub", "word": "가능"},            # 이미 학습 단어
        {"sample_id": "c1", "source": "corpus", "word": "aihub_WORD0001"},  # AI Hub가 아님
        {"sample_id": "a4", "source": "aihub", "word": "aihub_WORD0003"},   # 새 단어가 아님
    ]
    meta = {"a1": "고민", "a2": "고민", "a3": "가능", "c1": "고민", "a4": "지명"}
    out, changed = rename_index_rows(rows, meta, new_words=["고민"], known_words=["가능"])
    assert [r["word"] for r in out] == ["고민", "고민", "가능", "aihub_WORD0001", "aihub_WORD0003"]
    assert changed == 2
    assert rows[0]["word"] == "aihub_WORD0001"  # 원본은 바뀌지 않음


def test_pick_consult_ties_are_ordered_by_questions_then_word():
    rows = [{"lemma": TOTAL_ROW, "questions": "110", "TL_bk_01": "100", "TL_bk_02": "10"},
            row("나비", 5, 5, 0), row("가방", 5, 5, 0), row("다리", 6, 6, 0)]
    usable = {"나비", "가방", "다리"}
    picked, _ = pick_consult(rows, usable, set(), 5, 10, SHARDS, TOTALS)
    assert [x["word"] for x in picked] == ["다리", "가방", "나비"]


def test_group_scores_split_by_word_group_and_match_all():
    from src.recognition.metrics import evaluate

    # 단어 4개(앞 2개는 금융, 뒤 2개는 새 단어). 샘플 6개
    y = np.array([0, 0, 1, 2, 3, 3])
    probs = np.eye(4)[[0, 1, 1, 2, 2, 3]] * 0.9 + 0.025   # 예측: 0, 1, 1, 2, 2, 3
    out = group_scores(probs, y, v2_groups(4, n_old=2))
    assert out["all"]["macro_f1"] == evaluate(probs, y)["macro_f1"]
    assert out["all"]["n"] == 6 and out["finance61"]["n"] == 3 and out["new"]["n"] == 3
    assert out["finance61"]["top1_acc"] == 2 / 3
    assert out["new"]["words"] == 2 and out["finance61"]["words"] == 2
