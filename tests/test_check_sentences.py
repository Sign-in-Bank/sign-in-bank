import numpy as np
import pytest

from src.extract import check_sentences as S
from src.utils import write_csv


def save(path, kp, fps=30.0):
    np.savez(path, kp=kp, fps=fps)


def test_finds_broken_files_and_missing_segments(tmp_path, capsys):
    save(tmp_path / "S1.npz", np.zeros((5, 48, 2), np.float32))
    save(tmp_path / "S2.npz", np.zeros((5, 47, 2), np.float32))        # 관절 수가 다름
    save(tmp_path / "S3.npz", np.full((5, 48, 2), np.nan, np.float32))  # 전부 빈 값
    whole = (tmp_path / "S1.npz").read_bytes()
    (tmp_path / "S4.npz").write_bytes(whole[: len(whole) // 2])         # 쓰다 만 파일
    (tmp_path / "S5.npz").write_bytes(b"")

    good, bad, frames, fps_count = S.check_folder(tmp_path)
    assert good == {"S1"} and frames == 5 and fps_count == {30.0: 1}
    assert [name for name, _ in bad] == ["S2.npz", "S3.npz", "S4.npz", "S5.npz"]

    segments = tmp_path / "segments.csv"
    write_csv(segments, ["word", "video_path"],
              [{"word": "돈", "video_path": "top/S1.mp4"},
               {"word": "돈", "video_path": "top/S4.mp4"},
               {"word": "카드", "video_path": "top/S9.mp4"}])
    with pytest.raises(SystemExit) as stop:
        S.main(["--sentences", str(tmp_path), "--segments", str(segments)])
    assert stop.value.code == 1
    assert "좌표가 없는 구간 2개" in capsys.readouterr().out


def test_clean_folder_passes(tmp_path):
    save(tmp_path / "S1.npz", np.zeros((3, 48, 2), np.float32))
    S.main(["--sentences", str(tmp_path), "--segments", str(tmp_path / "none.csv")])


def test_empty_folder_is_error(tmp_path):
    with pytest.raises(SystemExit) as stop:
        S.main(["--sentences", str(tmp_path)])
    assert stop.value.code == 2
