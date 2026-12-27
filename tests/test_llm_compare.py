"""모델 호출 없이 채점과 집계만 본다."""
from src.llm.compare import mark, summarize, unscored

ROWS = [{"case_id": "S1-1", "words": "카드 잃어버리다", "expected": "카드를 잃어버렸어요."},
        {"case_id": "N-01", "words": "통장 해지 원하다", "expected": "통장을 해지하고 싶어요."}]
RUN = {"model": "a", "ms": [10, 30],
       "sentences": {"S1-1": "카드를 잃어버렸어요.", "N-01": "통장을 만들고 싶어요."}}


def test_score_and_summarize():
    items = unscored(ROWS, [RUN, RUN], {})
    assert [i[0] for i in items] == ["S1-1", "N-01"]  # 같은 문장은 한 번만 채점
    scores = mark(items, [1], {})
    assert unscored(ROWS, [RUN], scores) == []
    result = summarize(ROWS, RUN, scores)
    assert (result["total"], result["scenario"], result["sent_right"], result["sent_wrong"]) == (1, 1, 1, 0)


def test_unscored_run_is_not_summarized():
    assert summarize(ROWS, RUN, {}) is None
