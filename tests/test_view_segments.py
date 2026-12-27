"""구간별 판정 도구와 구간표 반영을 시험한다."""
import numpy as np
import pytest

from src.extract.read_corpus import build_segments, numbered_segments
from src.extract.view_segments import (judge, order_segments, select_segments, skeleton_frames,
                                       summary)


def gloss(sentence, gloss_id, start, person="p1", code="IN", hand="strong"):
    return {"sentence_id": sentence, "person_id": person, "domain": "d", "gloss": gloss_id,
            "start_sec": start, "end_sec": start + 0.5, "hand": hand,
            "video_path": f"NIKL_2024_FI_{code}/{sentence}.mp4"}


ROWS = [gloss("s1", "펴다1", 0.0), gloss("s1", "카드1", 1.0), gloss("s1", "펴다1", 2.0),
        gloss("s2", "펴다1", 0.0, "p2", "BP"), gloss("s2", "펴다1", 1.0, "p2", "BP", "weak")]
MAP = [{"gloss": "카드1", "word": "카드"}]


def pick(sample_id, verdict="같음", word="통장", gloss_id="펴다1"):
    return {"sample_id": sample_id, "word": word, "gloss": gloss_id, "person_id": "p1",
            "source": "영상", "verdict": verdict}


def test_picks_add_only_same_segments():
    ids = [i for i, _ in numbered_segments(ROWS)]
    assert ids == ["corpus_s1_01", "corpus_s1_02", "corpus_s1_03", "corpus_s2_01"]
    picks = [pick("corpus_s1_03"), pick("corpus_s1_01", "다름"), pick("corpus_none_01")]
    rows = build_segments(ROWS, MAP, 0.2, picks)
    assert [(r["sample_id"], r["word"]) for r in rows] == [
        ("corpus_s1_02", "카드"), ("corpus_s1_03", "통장")]
    assert len(build_segments(ROWS, MAP, 0.2)) == 1


@pytest.mark.parametrize("picks", [
    [pick("corpus_s1_01", gloss_id="적금1")],
    [pick("corpus_s1_02", gloss_id="카드1")],
    [pick("corpus_s1_01"), pick("corpus_s1_01", word="적금")],
])
def test_picks_conflicts(picks):
    with pytest.raises(ValueError):
        build_segments(ROWS, MAP, 0.2, picks)


def test_select_and_order():
    picks = [pick("corpus_s1_01", "다름")]
    rows = select_segments(ROWS, ["펴다1"], MAP, picks, "통장")
    assert sorted(r["sample_id"] for r in rows) == ["corpus_s1_03", "corpus_s2_01"]
    assert [r["sample_id"] for r in select_segments(ROWS, ["펴다1"], MAP, [], "통장", ["BP"])] == [
        "corpus_s2_01"]
    with pytest.raises(ValueError):
        select_segments(ROWS, ["카드1"], MAP, [], "통장")
    many = [{"sample_id": f"a{n}", "gloss": "g", "person_id": "x"} for n in range(5)]
    many.append({"sample_id": "b0", "gloss": "g", "person_id": "y"})
    assert order_segments(many)[1]["person_id"] == "y"


class FakePlayer:
    def __init__(self, keys):
        self.keys = iter(keys)

    def source(self, row):
        return "좌표"

    def __call__(self, row, caption):
        return next(self.keys)


def test_judge_target_and_undo():
    segments = select_segments(ROWS, ["펴다1"], MAP, [], "통장")
    picks, saved = [], []
    judge(segments, picks, "통장", 2, lambda p: saved.append(len(p)),
          FakePlayer(["d", "b", "y", "s", "y"]))
    assert [p["verdict"] for p in picks] == ["같음", "같음"]
    assert saved == [1, 0, 1, 2]
    assert "같음 2 / 본 구간 2" in summary(picks, "통장")


def test_skeleton_frames(tmp_path):
    kp = np.random.default_rng(0).uniform(100, 900, (90, 48, 2)).astype(np.float32)
    kp[:, 0], kp[:, 1] = (1100, 500), (800, 500)
    np.savez(tmp_path / "s.npz", kp=kp, fps=30.0)
    frames, fps = skeleton_frames(tmp_path / "s.npz", 1.0, 2.0)
    assert fps == 30.0 and not frames[0][1] and frames[len(frames) // 2][1]
    assert frames[0][0].shape == (720, 640, 3)
    assert skeleton_frames(tmp_path / "s.npz", 10.0, 11.0)[0] == []
