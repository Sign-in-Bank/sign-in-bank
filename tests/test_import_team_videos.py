"""팀 영상 가져오기를 가짜 좌표로 시험한다."""
import unicodedata

import numpy as np
import pytest

from src.extract.import_team_videos import check_quality, import_videos, parse_name
from src.record.storage import TeamStore


def raw(n=20, moving=16, hands=20):
    """moving: 움직이는 손목의 MediaPipe 번호 (15 왼손, 16 오른손)."""
    data = np.full((n, 75, 3), np.nan, dtype=np.float32)
    data[:, :33] = 0.5
    data[:, moving, 1] = np.linspace(0.2, 0.8, n)
    data[:hands, 33:75] = 0.5
    return data


def test_parse_name():
    assert parse_name("a/P01_통장_01.MOV") == ("P01", "통장")
    assert parse_name(unicodedata.normalize("NFD", "P02_보내다_3.mp4")) == ("P02", "보내다")
    for bad in ("통장_01.mp4", "P1_통장_01.mp4", "P01_통장.mp4"):
        with pytest.raises(ValueError):
            parse_name(bad)


@pytest.mark.parametrize("data, fps, size, reason, warnings", [
    (raw(), 30.0, (1920, 1080), "", 0),
    (raw(moving=15), 30.0, (1920, 1080), "", 1),
    (raw(hands=0), 30.0, (1920, 1080), "손이", 0),
    (raw(3, hands=3), 30.0, (1920, 1080), "너무 짧음", 0),
    (np.full((20, 75, 3), np.nan, np.float32), 30.0, (1920, 1080), "몸이", 0),
    (raw(hands=5), 24.0, (1080, 1920), "", 3),
])
def test_check_quality(data, fps, size, reason, warnings):
    got, notes = check_quality(data, fps, size)
    assert got.startswith(reason) and bool(got) == bool(reason) and len(notes) == warnings


def test_import_skips_done_and_reports_bad(tmp_path):
    folder = tmp_path / "incoming"
    folder.mkdir()
    for name in ("P01_통장_01.mp4", "P01_통장_02.mov", "P01_없는말_01.mp4", "메모.txt"):
        (folder / name).write_bytes(b"")
    store = TeamStore(tmp_path / "team")

    def reader(path, model):
        return raw(), 30.0, (1920, 1080)

    def run():
        return import_videos(folder, store, {"통장"}, reader=reader, log=lambda s: None)

    saved, skipped, failed = run()
    assert (saved, skipped, len(failed)) == (2, 0, 1)
    assert [r["rep"] for r in store.rows()] == ["1", "2"]
    assert run()[:2] == (0, 2)
    store.delete(store.rows()[0]["sample_id"])
    assert run()[:2] == (1, 1)


def test_check_video_blocks_flipped_person(tmp_path):
    folder = tmp_path / "incoming"
    folder.mkdir()
    for name in ("P01_통장_01.mp4", "P01_확인_01.mp4", "P02_통장_01.mp4", "P02_확인_01.mp4"):
        (folder / name).write_bytes(b"")
    store = TeamStore(tmp_path / "team")

    def reader(path, model):
        flipped = path.name == "P02_확인_01.mp4"
        return raw(moving=15 if flipped else 16), 30.0, (1920, 1080)

    logs = []
    saved, _, failed = import_videos(folder, store, {"통장"}, reader=reader, log=logs.append)
    assert saved == 1 and [r["person_id"] for r in store.rows()] == ["P01"]
    assert sorted(n for n, _ in failed) == ["P02_통장_01.mp4", "P02_확인_01.mp4"]
    assert any("좌우 정상" in line for line in logs)
