import numpy as np

from src.extract import check_segments as S


def rows(code, n):
    return [{"sample_id": f"corpus_{code}{i}_0", "video_path": f"x_{code}/{i}.mp4"}
            for i in range(n)]


def test_pick_checks_is_repeatable_and_includes_unusual_fps():
    all_rows = rows("FI_BP", 40) + rows("FI_MB", 40)
    odd = "corpus_FI_MB7_0"

    def fps_of(r):
        return 59.94 if r["sample_id"] == odd else 29.97

    picked = S.pick_checks(all_rows, 5, fps_of)
    assert len(picked) == 10 and len({r["sample_id"] for r in picked}) == 10
    assert sum("FI_BP" in r["video_path"] for r in picked) == 5
    assert odd in {r["sample_id"] for r in picked}
    assert picked == S.pick_checks(list(reversed(all_rows)), 5, fps_of)


def test_view_plan_matches_slice_start_and_word_time():
    first, stop, clip_first, word_start, word_end = S.view_plan(1.01, 2.0, 30.0, 31, 0.2)
    assert clip_first == 30 and first == 15 and stop == 30 + 31 + 15
    assert abs(word_start - 1.21) < 1e-9 and abs(word_end - 1.8) < 1e-9
    assert S.view_plan(0.0, 1.0, 30.0, 31, 0.2)[:4] == (0, 46, 0, 0.0)


def test_draw_overlay_skips_missing_points():
    points = np.full((48, 2), np.nan)
    image = np.zeros((50, 50, 3), np.uint8)
    S.draw_overlay(image, points)
    assert not image.any()
    points[0] = (10, 10)
    S.draw_overlay(image, points)
    assert image[10, 10].any()
