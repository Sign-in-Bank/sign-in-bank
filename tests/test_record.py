"""카메라와 모델 파일 없이 녹화 상태, 저장, 팀 데이터 변환을 시험한다."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.extract import joints as J
from src.extract.check_outputs import INDEX_COLUMNS, check_outputs
from src.extract.mp_extract import create_landmarker, result_to_raw
from src.extract.team_to_common import convert_team
from src.record.record_keypoints import KEY_SPACE, LEFT_COLOR, Session, draw_screen
from src.record.storage import TeamStore
from src.utils import read_csv, write_csv


def points(n, value):
    return [SimpleNamespace(x=value, y=value, z=0.0) for _ in range(n)]


def test_result_to_raw_order_and_missing():
    result = SimpleNamespace(pose_landmarks=points(33, 0.1), left_hand_landmarks=[],
                             right_hand_landmarks=points(21, 0.3))
    raw = result_to_raw(result)
    assert raw.shape == (75, 3) and raw.dtype == np.float32
    np.testing.assert_allclose(raw[:33, 0], 0.1)
    assert np.isnan(raw[J.MP_RAW_LEFT_HAND]).all()
    np.testing.assert_allclose(raw[J.MP_RAW_RIGHT_HAND, 0], 0.3)


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_landmarker(tmp_path / "none.task")


def make_session(tmp_path, words=("카드", "어제")):
    return Session(TeamStore(tmp_path / "team"), "P01", "front_bright", list(words), reps=5)


def record(session, n_frames=10, value=0.5):
    session.handle_key(KEY_SPACE)
    for i in range(n_frames):
        session.add_frame(np.full((75, 3), value, np.float32), i / 20, (1280, 720))
    session.handle_key(KEY_SPACE)


def test_record_saves_only_coordinates(tmp_path):
    session = make_session(tmp_path)
    record(session)
    record(session)
    files = sorted(p.name for p in (tmp_path / "team").rglob("*") if p.is_file())
    assert files == ["P01_카드_front_bright_01.npz", "P01_카드_front_bright_02.npz", "index.csv"]
    with np.load(tmp_path / "team" / "raw" / files[0]) as data:
        assert data["raw"].shape == (10, 75, 3)
        assert float(data["fps"]) == pytest.approx(20)
        assert (int(data["width"]), int(data["height"])) == (1280, 720)
        assert str(data["word"]) == "카드" and str(data["person_id"]) == "P01"
    assert session.progress() == 2


def test_delete_last_and_retake(tmp_path):
    session = make_session(tmp_path)
    record(session)
    record(session)
    session.handle_key(ord("d"))
    session.handle_key(ord("d"))  # 마지막 하나만 지움
    assert session.progress() == 1
    record(session)
    assert [r["rep"] for r in session.store.rows()] == ["1", "2"]


def test_short_clip_and_frames_outside_recording(tmp_path):
    session = make_session(tmp_path)
    session.add_frame(np.zeros((75, 3)), 0.0, (1280, 720))
    assert session.frames == []
    record(session, n_frames=2)
    assert session.store.rows() == []


def test_keys_while_recording_and_quit(tmp_path):
    session = make_session(tmp_path)
    session.handle_key(KEY_SPACE)
    session.handle_key(ord("n"))
    assert session.word == "카드"
    session.handle_key(ord("q"))
    assert session.done and session.store.rows() == []


def test_word_navigation(tmp_path):
    session = make_session(tmp_path)
    for key in "bnnn":
        session.handle_key(ord(key))
    assert session.word == "어제"


def test_size_change_discards(tmp_path):
    session = make_session(tmp_path)
    session.handle_key(KEY_SPACE)
    session.add_frame(np.zeros((75, 3)), 0.0, (1280, 720))
    session.add_frame(np.zeros((75, 3)), 0.1, (640, 480))
    assert not session.recording and session.frames == []


def test_no_hand_warning(tmp_path):
    session = make_session(tmp_path)
    raw = np.full((75, 3), 0.5, np.float32)
    raw[33:] = np.nan
    session.handle_key(KEY_SPACE)
    for i in range(6):
        session.add_frame(raw, i / 20, (1280, 720))
    session.handle_key(KEY_SPACE)
    assert "손이 한 번도" in session.message


@pytest.mark.parametrize("person, condition, word", [
    ("홍길동", "front", "카드"), ("P01", "정면", "카드"), ("P01", "front", "../x"),
])
def test_bad_labels(tmp_path, person, condition, word):
    with pytest.raises(ValueError):
        Session(TeamStore(tmp_path), person, condition, [word], 5)


def test_draw_screen_keeps_original(tmp_path):
    from PIL import ImageFont

    font = ImageFont.load_default(size=20)
    frame = np.zeros((360, 640, 3), np.uint8)
    out = draw_screen(frame, make_session(tmp_path), np.full((75, 3), np.nan), font, font)
    assert out.shape == frame.shape and out.any() and not frame.any()


def test_joints_are_mirrored_and_colored(tmp_path):
    from PIL import ImageFont

    font = ImageFont.load_default(size=10)
    frame = np.zeros((360, 640, 3), np.uint8)
    raw = np.full((75, 3), np.nan, np.float32)
    raw[J.MP_RAW_LEFT_HAND.start] = (0.25, 0.75, 0)  # 원본 왼쪽 -> 거울 화면 오른쪽
    out = draw_screen(frame, make_session(tmp_path), raw, font, font)
    assert tuple(out[270, 480][::-1]) == LEFT_COLOR
    assert not out[270, 160].any()


def test_convert_team_and_check(tmp_path):
    session = make_session(tmp_path)
    record(session)
    record(session)
    keypoints = tmp_path / "keypoints"
    other = {"sample_id": "aihub_x", "source": "aihub", "person_id": "aihub_01", "word": "카드",
             "view": "front", "n_frames": "1", "path": "x.npz"}
    write_csv(keypoints / "index.csv", INDEX_COLUMNS, [other])
    assert convert_team(tmp_path / "team", keypoints, tmp_path) == 2
    session.handle_key(ord("d"))
    assert convert_team(tmp_path / "team", keypoints, tmp_path) == 1
    rows = read_csv(keypoints / "index.csv")[1]
    assert [r["source"] for r in rows] == ["aihub", "team"]
    assert len(list((keypoints / "team").glob("*.npz"))) == 1
    with np.load(tmp_path / rows[1]["path"]) as data:
        np.testing.assert_allclose(data["kp"][0, 0], (640, 360))

    write_csv(keypoints / "index.csv", INDEX_COLUMNS, rows[1:])
    errors, _ = check_outputs(keypoints / "index.csv", tmp_path)
    assert errors == []
