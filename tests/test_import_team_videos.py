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


def make_videos(tmp_path, *names):
    folder = tmp_path / "incoming"
    folder.mkdir(exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"")
    return folder, TeamStore(tmp_path / "team")


def fake_reader(checks, flips=None):
    """checks: 확인 영상 이름 -> 움직이는 손목 번호. flips에 단어 영상의 flip 값을 적는다."""
    def reader(path, model, flip=False):
        if flips is not None and path.name not in checks:
            flips[path.name] = flip
        return raw(moving=checks.get(path.name, 16)), 30.0, (1920, 1080)
    return reader


def run(folder, store, reader, logs=None):
    return import_videos(folder, store, {"통장"}, reader=reader,
                         log=(logs.append if logs is not None else lambda s: None))


def test_import_skips_done_and_reports_bad(tmp_path):
    folder, store = make_videos(tmp_path, "P01_확인_01.mp4", "P01_통장_01.mp4",
                                "P01_통장_02.mov", "P01_없는말_01.mp4", "메모.txt")
    reader = fake_reader({"P01_확인_01.mp4": 16})
    saved, skipped, failed = run(folder, store, reader)
    assert (saved, skipped, len(failed)) == (2, 0, 1)
    assert [r["rep"] for r in store.rows()] == ["1", "2"]
    assert run(folder, store, reader)[:2] == (0, 2)
    store.delete(store.rows()[0]["sample_id"])
    (folder / "P01_확인_01.mp4").unlink()   # 확인 결과는 mirror.csv에 남는다
    assert run(folder, store, reader)[:2] == (1, 1)


def test_mirrored_person_is_flipped_back(tmp_path):
    folder, store = make_videos(tmp_path, "P01_통장_01.mp4", "P01_확인_01.mp4",
                                "P02_통장_01.mp4", "P02_확인_01.mp4", "P03_통장_01.mp4")
    flips, logs = {}, []
    reader = fake_reader({"P01_확인_01.mp4": 16, "P02_확인_01.mp4": 15}, flips)
    saved, _, failed = run(folder, store, reader, logs)
    assert saved == 2 and flips == {"P01_통장_01.mp4": False, "P02_통장_01.mp4": True}
    assert [n for n, _ in failed] == ["P03_통장_01.mp4"]
    assert any("되돌려" in line for line in logs)


def test_conflicting_checks_block_person(tmp_path):
    folder, store = make_videos(tmp_path, "P01_통장_01.mp4", "P01_확인_01.mp4",
                                "P01_확인_02.mp4")
    saved, _, failed = run(folder, store,
                           fake_reader({"P01_확인_01.mp4": 16, "P01_확인_02.mp4": 15}))
    assert saved == 0 and sorted(n for n, _ in failed) == ["P01", "P01_통장_01.mp4"]
