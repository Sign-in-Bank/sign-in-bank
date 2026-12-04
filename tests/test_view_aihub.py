"""AI Hub 거르기 규칙, 대조 목록, 좌표 재생 판정 도구를 시험한다."""
import numpy as np
import pytest

from src.extract.aihub_flags import exclude_reason
from src.extract.view_aihub import (CENTER, SHOULDER_PX, build_candidates, build_word_map,
                                    draw_panel, judge, select_targets, spread_persons,
                                    to_screen, window)


def sample(n=40, empty=()):
    kp = np.random.default_rng(0).uniform(100, 900, (n, 48, 2)).astype(np.float32)
    kp[:, 0], kp[:, 1] = (1100, 500), (800, 500)
    for i in empty:
        kp[i] = np.nan
    return kp


def meta(view="F", fps="30", flags="", start="5", end="30"):
    return {"view": view, "label_fps": fps, "flags": flags,
            "label_start_frame": start, "label_end_frame": end}


LABEL = {"start": "0.2", "end": "1.0"}


@pytest.mark.parametrize("row, kp, label, reason", [
    (meta(), sample(), LABEL, ""),
    (meta(fps="10"), sample(), LABEL, "fps_front_left"),
    (meta(view="U", fps="10"), sample(), LABEL, ""),
    (meta(fps=""), sample(), LABEL, ""),
    (meta(flags="gap label_issue"), sample(), LABEL, "label_issue"),
    (meta(flags="end_over"), sample(), {"start": "1.0", "end": "3.0"}, "label_cut"),
    (meta(flags="end_over"), sample(), {"start": "0.0", "end": "1.4"}, ""),
    (meta(), sample(empty=range(10, 20)), LABEL, "empty_run"),
    (meta(), sample(empty=range(10, 19)), LABEL, ""),
    (meta(), sample(empty=range(31, 40)), LABEL, ""),
])
def test_exclude_reason(row, kp, label, reason):
    assert exclude_reason(row, label, kp, 30.0) == reason


def test_to_screen_matches_shoulders():
    screen = to_screen(sample())
    assert np.allclose((screen[0, 0] + screen[0, 1]) / 2, CENTER)
    assert np.isclose(np.linalg.norm(screen[0, 0] - screen[0, 1]), SHOULDER_PX)
    assert screen[0, 0, 0] > screen[0, 1, 0]  # 좌우를 뒤집지 않는다
    assert to_screen(np.full((3, 48, 2), np.nan)) is None


def test_window_and_spread_persons():
    assert window(40, 30.0, 5, 30, 0.2) == (0, 36)
    assert window(40, 30.0, 20, 39, 0.2) == (14, 39)
    rows = [{"sample_id": f"s{i}", "person_id": p} for i, p in enumerate("aabcc")]
    assert [r["sample_id"] for r in spread_persons(rows, 2)] == ["s0", "s2"]
    assert [r["sample_id"] for r in spread_persons(rows)] == ["s0", "s2", "s3", "s1", "s4"]


WORDS = [{"word": "사람", "status": "확정", "substitutes": ""},
         {"word": "잘못", "status": "확정", "substitutes": "틀리다"},
         {"word": "경찰", "status": "확장", "substitutes": ""},
         {"word": "통장", "status": "확정", "substitutes": ""}]
LISTING = [{"word_id": "W1", "name": "사람"}, {"word_id": "W2", "name": "틀리다"},
           {"word_id": "W3", "name": "경찰서"}]


def candidates(old=()):
    index = [{"sample_id": "c1", "source": "corpus", "word": "잘못", "person_id": "x"}]
    index += [{"sample_id": f"a{n}", "source": "aihub", "word": "", "person_id": f"p{n}"}
              for n in (1, 2, 3)]
    return build_candidates(WORDS, LISTING, index, {"a1": "W1", "a2": "W2", "a3": "W3"}, old)


def test_candidates_order_and_kept_verdict():
    rows = candidates()
    assert [(r["word"], r["match"]) for r in rows] == [
        ("사람", "같은 이름"), ("잘못", "대체어"), ("경찰", "이름 일부"), ("통장", "없음")]
    assert [rows[i]["word"] for i in select_targets(rows)] == ["사람", "잘못"]
    assert [rows[i]["word"] for i in select_targets(rows, partial=True)] == ["경찰", "사람", "잘못"]
    again = candidates([dict(rows[0], verdict="같음")])
    assert again[0]["verdict"] == "같음"
    assert [again[i]["word"] for i in select_targets(again)] == ["잘못"]
    assert [again[i]["word"] for i in select_targets(again, word="사람")] == ["사람"]


def test_word_map_only_same_and_no_double():
    rows = candidates()
    rows[0]["verdict"], rows[1]["verdict"] = "같음", "애매"
    assert build_word_map(rows) == [{"word_id": "W1", "word": "사람"}]
    with pytest.raises(ValueError):
        build_word_map(rows + [dict(rows[0], word="다른")])


class FakeSamples:
    def aihub(self, word_id, view):
        return [(to_screen(sample(8)), 30.0, [True] * 8)] * 4

    def corpus(self, word):
        return []


def test_judge_needs_three_examples():
    rows = candidates()
    keys = iter(["y", "n", "y", "n", "y", "q"])
    saved = []
    judge(rows, select_targets(rows), FakeSamples(), lambda r: saved.append(r[0]["verdict"]),
          player=lambda left, right, titles: next(keys))
    assert saved == ["같음"] and rows[1]["verdict"] == ""


def test_draw_panel():
    kp = to_screen(sample(8, empty=[0]))
    image = draw_panel((kp, 30.0, [False] + [True] * 7), 0.1, "AI Hub")
    assert image.shape == (720, 640, 3) and image.min() < 255
    assert draw_panel(None, 0.0, "corpus").shape == image.shape
