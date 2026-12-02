"""AI Hub 키포인트 읽기 시험. 실제 AI Hub 파일이 아니라 가짜 zip과 가짜 라벨을 쓴다."""
import json
import os
import zipfile

import pytest

from src.extract import aihub_keypoints as K

FRAME = {"people": {"pose_keypoints_2d": [100.0, 200.0, 0.9] * 25,
                    "hand_left_keypoints_2d": [10.0, 20.0, 0.8] * 21,
                    "hand_right_keypoints_2d": [30.0, 40.0, 0.8] * 21}}


def make_zip(path, person_no):
    """단어 1번, 각도 F, 프레임 5장짜리 묶음 하나가 든 가짜 zip"""
    stem = f"NIA_SL_WORD0001_REAL{person_no:02d}_F"
    with zipfile.ZipFile(path, "w") as z:
        for i in range(5):
            z.writestr(f"{person_no:02d}/{stem}/{stem}_{i:012d}_keypoints.json", json.dumps(FRAME))
    return path


def label(person_id):
    return {"word_id": "WORD0001", "person_id": person_id, "view": "F", "name": "고민",
            "usable": "Y", "duration": "0.2", "start": "0.0", "end": "0.1"}


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "OUT_DIR", str(tmp_path / "aihub"))
    monkeypatch.setattr(K, "INDEX", str(tmp_path / "index.csv"))
    monkeypatch.setattr(K, "META", str(tmp_path / "aihub" / "meta.csv"))
    return tmp_path


def run(zip_path, labels):
    K.process_zip(str(zip_path), labels, {"WORD0001": "고민"}, set())
    return K.read_csv(K.META)


def test_p02_uses_p25_label_when_p02_label_is_missing(out):
    labels = {("WORD0001", "aihub_P25", "F"): label("aihub_P25")}
    rows = run(make_zip(out / "k.zip", 2), labels)
    assert [r["sample_id"] for r in rows] == ["aihub_P02_WORD0001_F"]
    assert "label_alias" in rows[0]["flags"].split()
    assert os.path.exists(os.path.join(K.OUT_DIR, "aihub_P02_WORD0001_F.npz"))


def test_p02_own_label_wins_and_has_no_alias_flag(out):
    labels = {("WORD0001", "aihub_P02", "F"): label("aihub_P02"),
              ("WORD0001", "aihub_P25", "F"): label("aihub_P25")}
    rows = run(make_zip(out / "k.zip", 2), labels)
    assert len(rows) == 1 and "label_alias" not in rows[0]["flags"]


def test_other_people_never_use_p25_label(out):
    labels = {("WORD0001", "aihub_P25", "F"): label("aihub_P25")}
    rows = run(make_zip(out / "k.zip", 3), labels)
    assert rows == []
    assert not os.path.exists(os.path.join(K.OUT_DIR, "aihub_P03_WORD0001_F.npz"))
