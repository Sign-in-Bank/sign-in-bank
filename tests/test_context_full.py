"""context_full의 자리 평균과 순서 단위 bootstrap을 가짜 값으로 시험한다."""
import numpy as np

from src.recognition import context_full as cf


def test_build_instances_uses_every_candidate_sample():
    vocab = ["a", "b"]
    y = np.array([0, 0, 1, 0])
    mask = np.array([True, False, True, True])
    inst, n_pos, seq_of = cf.build_instances([["a", "b"], ["a"]], vocab, y, mask)
    assert n_pos == 2 and seq_of == [0, 0]            # 단어 하나뿐인 순서는 뺌
    assert [i for *_, i in inst] == [0, 3, 2]
    assert inst[0][1] is None and inst[2][1] == "a"


def test_position_mean_averages_positions_equally():
    h = np.array([[1.0, 0.0, 0.0]])
    pos = np.array([0, 1, 1])
    assert cf.position_mean(h, pos, 2, np.ones(3))[0] == 0.5   # (1 + 0)/2, 샘플 수와 무관
    assert np.isnan(cf.position_mean(h, pos, 2, np.zeros(3))[0])


def test_sequence_bootstrap_shape_and_constant():
    h = np.ones((2, 4))
    inst = [(0, None, [], 0), (1, None, [], 1), (2, None, [], 2), (3, None, [], 3)]
    out = cf.sequence_bootstrap(h, inst, 4, [0, 0, 1, 1], n_boot=50)
    assert out.shape == (50, 2) and np.allclose(out, 1.0)


def test_confused_pairs_uses_rate_and_count():
    from src.recognition.confusion import confused_pairs
    vocab = ["a", "b", "c"]
    y = np.array([0] * 10 + [1] * 10)
    pred = np.array([0] * 6 + [2] * 4 + [1] * 9 + [0])
    rows = confused_pairs(pred, y, vocab, min_rate=0.05, min_count=3)
    assert rows == [{"word": "a", "confused_with": "c"}]   # b->a는 1개뿐이라 제외
