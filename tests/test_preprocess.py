"""가짜 좌표로 공통 처리, 좌표 변환, 분할, 검사를 시험한다."""
import numpy as np
import pytest

from src.extract import joints as J
from src.extract.check_outputs import INDEX_COLUMNS, check_outputs
from src.extract.make_split import main as split_main
from src.extract.make_split import make_split, read_split, target_counts
from src.extract.to_common import aihub_to_common, mediapipe_to_common
from src.preprocess.normalize import interpolate, normalize, preprocess, resample
from src.utils import load_config, write_csv


def fake_kp(t=10, seed=0):
    kp = np.random.default_rng(seed).uniform(200, 900, (t, 48, 2)).astype(np.float32)
    kp[:, J.LEFT_SHOULDER] = (1100, 500)
    kp[:, J.RIGHT_SHOULDER] = (800, 500)
    return kp


def test_normalize_guideline_example():
    kp = fake_kp()
    kp[:, 4] = (1100, 650)
    np.testing.assert_allclose(normalize(kp)[0, 4], (0.5, 0.5))


@pytest.mark.parametrize("ref", ["sequence", "frame"])
def test_scale_and_shift_invariant(ref):
    kp = fake_kp()
    np.testing.assert_allclose(preprocess(kp * 0.5 + 100, shoulder_ref=ref),
                               preprocess(kp, shoulder_ref=ref), atol=1e-5)


def test_interpolate_and_missing_hand():
    kp = fake_kp(5)
    kp[:, J.LEFT_HAND] = np.nan
    kp[2, 4] = np.nan
    filled = interpolate(kp)
    np.testing.assert_allclose(filled[2, 4], (filled[1, 4] + filled[3, 4]) / 2, rtol=1e-6)
    assert np.isnan(filled[:, J.LEFT_HAND]).all()
    out = preprocess(kp)
    assert out.shape == (32, 48, 2) and out.dtype == np.float32
    assert np.isfinite(out).all() and (out[:, J.LEFT_HAND] == 0).all()


@pytest.mark.parametrize("t", [1, 20, 48])
def test_length(t):
    kp = fake_kp(t)
    assert preprocess(kp).shape == (32, 48, 2)
    out = resample(kp, 32)
    np.testing.assert_allclose(out[0], kp[0])
    np.testing.assert_allclose(out[-1], kp[-1])


def test_no_shoulders_raises():
    kp = fake_kp()
    kp[:, J.LEFT_SHOULDER] = np.nan
    with pytest.raises(ValueError):
        preprocess(kp)


def test_mediapipe_to_common():
    raw = np.zeros((2, 75, 3), np.float32)
    raw[..., 0] = np.arange(75) / 100
    raw[..., 1] = 0.5
    raw[1, J.MP_RAW_LEFT_HAND] = np.nan
    out = mediapipe_to_common(raw, 1280, 720)
    assert out.shape == (2, 48, 2) and out.dtype == np.float32
    expected = [11, 12, 13, 14, 15, 16] + list(range(33, 75))
    np.testing.assert_allclose(out[0, :, 0], np.array(expected) / 100 * 1280, rtol=1e-6)
    np.testing.assert_allclose(out[0, :, 1], 360)
    assert np.isnan(out[1, J.LEFT_HAND]).all()
    with pytest.raises(ValueError):
        mediapipe_to_common(raw * 1000, 1280, 720)


def openpose_points(n, offset):
    return [v for i in range(n) for v in (offset + i, offset + i + 1, 0.9)]


@pytest.mark.parametrize("wrap", [lambda p: {"people": p}, lambda p: {"people": [p]}])
def test_aihub_to_common(wrap):
    person = {
        "pose_keypoints_2d": openpose_points(25, 100),
        "hand_left_keypoints_2d": openpose_points(21, 300),
        "hand_right_keypoints_2d": openpose_points(21, 500),
    }
    person["hand_right_keypoints_2d"][2] = 0  # 오른손 첫 점의 신뢰도 0
    out = aihub_to_common([wrap(person)])
    assert out[0, :6, 0].tolist() == [105, 102, 106, 103, 107, 104]
    assert out[0, 6, 0] == 300 and out[0, 28, 0] == 501
    assert np.isnan(out[0, 27]).all()


def test_aihub_unknown_structure_raises():
    with pytest.raises(ValueError):
        aihub_to_common([{"people": {"other_key": []}}])


def fake_rows(n_people=20, words=("카드", "어제")):
    return [{"sample_id": f"aihub_{p:02d}_{i}", "source": "aihub", "person_id": f"aihub_{p:02d}",
             "word": w, "view": "front", "n_frames": "10", "path": f"kp/{p:02d}_{i}.npz"}
            for p in range(n_people) for i, w in enumerate(words)]


def test_split_counts_reproducible_and_override():
    cfg = load_config()["split"]
    result = make_split(fake_rows(), cfg)
    values = list(result.values())
    assert (values.count("train"), values.count("val"), values.count("test")) == (13, 3, 4)
    assert make_split(list(reversed(fake_rows())), cfg) == result
    custom = {**cfg, "counts": {"aihub": {"val": 2, "test": 5}}}
    assert list(make_split(fake_rows(), custom).values()).count("test") == 5
    assert target_counts(2, cfg["ratio"]) == (0, 0)


def test_split_extend_keeps_assignment():
    cfg = load_config()["split"]
    old = make_split(fake_rows(10), cfg)
    new = make_split(fake_rows(20), cfg, fixed=old)
    assert all(new[k] == v for k, v in old.items()) and len(new) == 20


def test_split_excludes_team():
    rows = fake_rows(20) + [{"source": "team", "person_id": "team_P01", "word": "카드"}]
    assert ("team", "team_P01") not in make_split(rows, load_config()["split"])


def build_outputs(root, rows, scale=1.0):
    for r in rows:
        path = root / r["path"]
        path.parent.mkdir(exist_ok=True)
        np.savez(path, kp=(fake_kp(10) * scale).astype(np.float32), fps=30.0)
    write_csv(root / "index.csv", INDEX_COLUMNS, rows)
    write_csv(root / "words.csv", ["word"], [{"word": "카드"}, {"word": "어제"}])


def test_split_file_and_check(tmp_path):
    build_outputs(tmp_path, fake_rows())
    args = ["--index", str(tmp_path / "index.csv"), "--out", str(tmp_path / "split.csv"),
            "--summary", str(tmp_path / "summary.csv")]
    split_main(args)
    assert len(read_split(tmp_path / "split.csv")) == 20
    with pytest.raises(SystemExit):  # 덮어쓰지 않음
        split_main(args)
    errors, warnings = check_outputs(tmp_path / "index.csv", tmp_path,
                                     tmp_path / "words.csv", tmp_path / "split.csv")
    assert errors == [] and warnings == []


def test_check_finds_problems(tmp_path):
    rows = fake_rows(3)
    build_outputs(tmp_path, rows, scale=0.001)
    rows[0]["word"] = "없는단어"
    rows[1]["sample_id"] = rows[2]["sample_id"]
    rows.append({**rows[0], "sample_id": "x", "path": "kp/none.npz"})
    write_csv(tmp_path / "index.csv", INDEX_COLUMNS, rows)
    write_csv(tmp_path / "split.csv", ["source", "person_id", "split"],
              [{"source": "aihub", "person_id": "aihub_00", "split": s} for s in ("train", "test")])
    errors, _ = check_outputs(tmp_path / "index.csv", tmp_path,
                              tmp_path / "words.csv", tmp_path / "split.csv")
    text = "\n".join(errors)
    for expected in ("픽셀 변환", "없는단어", "중복", "파일이 없음", "여러 번"):
        assert expected in text


def test_check_allows_unmatched_aihub_words_only(tmp_path):
    rows = fake_rows(3)
    rows[0]["word"] = "aihub_WORD0001"  # AI Hub의 대조하지 않은 단어는 통과
    rows[1]["word"] = "aihub_WORD12"  # 번호 형식이 다르면 오류
    rows[2].update(source="corpus", person_id="corpus_01", word="aihub_WORD0002")  # 다른 출처는 오류
    build_outputs(tmp_path, rows)
    errors, _ = check_outputs(tmp_path / "index.csv", tmp_path, tmp_path / "words.csv")
    text = "\n".join(errors)
    assert "aihub_WORD0001" not in text
    assert "aihub_WORD12" in text and "aihub_WORD0002" in text
