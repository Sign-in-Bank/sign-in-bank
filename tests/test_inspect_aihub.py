"""구조 확인 시험. 실제 AI Hub 파일이 아니라 가짜 zip을 쓴다."""
import json
import zipfile

import pytest

from src.extract import inspect_aihub as A


def make_zip(path):
    frame = {"version": 1.3,
             "people": {"person_id": -1,
                        "pose_keypoints_2d": [987.654, 543.21, 0.9] * 25,
                        "hand_left_keypoints_2d": [0, 0, 0] * 21},
             "note": "비밀글자"}
    with zipfile.ZipFile(path, "w") as z:
        for word in (1, 2):
            for i in range(3):
                stem = f"NIA_SL_WORD{word:04d}_REAL01_F"
                z.writestr(f"01/{stem}/{stem}_{i:012d}_keypoints.json", json.dumps(frame))
        z.writestr("readme.txt", "x")
    return path


def test_report_has_structure_but_no_values(tmp_path):
    text = "\n".join(A.inspect(make_zip(tmp_path / "k.zip")))
    assert "파일 수: 7" in text
    assert "단어 번호 2개 (0001~0002)" in text
    assert "각도별 파일 수: F:6" in text and "규칙에 맞지 않는 파일: 1" in text
    assert "(단어, 사람, 각도) 묶음 2개" in text and "중앙값 3" in text
    assert "people.pose_keypoints_2d: 숫자 배열 길이 75" in text
    assert "x 최댓값 약 1000 이하" in text and "0인 비율 100%" in text
    for secret in ("987.654", "543.21", "비밀글자"):
        assert secret not in text


def test_name_rule_reads_extra_u():
    assert A.NAME_RE.search("NIA_SL_WORD0557_REAL09_U_D_000000000001_keypoints.json").groups() == (
        "0557", "09", "D")


def test_spread_covers_both_ends():
    picked = A.spread(list(range(100)), 5)
    assert picked[0] == 0 and picked[-1] == 99 and len(picked) == 5


def test_main_writes_file_and_rejects_bad_zip(tmp_path):
    out = tmp_path / "r.txt"
    A.main(["--zip", str(make_zip(tmp_path / "k.zip")), "--out", str(out)])
    assert "[JSON 구조]" in out.read_text(encoding="utf-8-sig")
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(SystemExit):
        A.main(["--zip", str(bad), "--out", str(out)])
