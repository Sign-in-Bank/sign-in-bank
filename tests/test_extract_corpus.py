"""추출과 구간 자르기 시험. 가짜 zip과 가짜 좌표를 쓴다 (MediaPipe는 부르지 않음)."""
import numpy as np
import pytest

from src.extract import corpus_cut as C
from src.extract import extract_corpus as E
from src.extract.check_outputs import INDEX_COLUMNS, check_outputs
from src.utils import read_csv, write_csv
from tests.test_read_corpus import label, make_zip


def fake_kp(frames=90):
    kp = np.zeros((frames, 48, 2), dtype=np.float32)
    kp[:] = np.arange(frames, dtype=np.float32)[:, None, None] + 100
    kp[:, 0, 0] += 300  # 어깨 너비가 0이 되지 않게
    return kp


def fake_extractor(video, model):
    return fake_kp(), 30.0


def seg(sid, number, word, start, end):
    return {"sample_id": f"corpus_{sid}_{number:02d}", "person_id": "corpus_AA",
            "sentence_id": sid, "word": word, "start_sec": str(start), "end_sec": str(end)}


def test_sentence_list_puts_small_signers_first(tmp_path):
    path = make_zip(tmp_path / "a.zip", [label("S1", "BIG", [("가", 1, 2)]),
                                         label("S2", "BIG", [("가", 1, 2)]),
                                         label("S3", "SMALL", [("가", 1, 2)])])
    assert [s for s, _ in E.sentence_list(path)] == ["S3", "S1", "S2"]


def test_run_sentences_saves_resumes_and_reports_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "TEMP_DIR", tmp_path / "temp")
    path = make_zip(tmp_path / "a.zip", [label("S1", "AA", [("가", 1, 2)])])
    jobs = [(path, s, m) for s, m in E.sentence_list(path)]
    jobs.append((path, "S9", "없는/영상.mp4"))
    out = tmp_path / "sentences"
    errors = E.run_sentences(jobs, out, "model", extractor=fake_extractor, log=lambda m: None)
    assert [e["sentence_id"] for e in errors] == ["S9"]
    with np.load(out / "S1.npz") as data:
        assert data["kp"].shape == (90, 48, 2) and float(data["fps"]) == 30.0
    assert not list((tmp_path / "temp").glob("*.mp4"))   # 꺼낸 영상은 남기지 않음

    def must_not_run(video, model):
        raise AssertionError("이미 있는 문장을 다시 처리함")

    E.run_sentences(jobs[:1], out, "model", extractor=must_not_run, log=lambda m: None)
    assert not list(out.glob("*.part"))


def test_slice_segment_clips_to_video():
    kp = fake_kp(30)
    assert len(C.slice_segment(kp, 30.0, 0.5, 0.7)) == 7       # 15..21번
    assert C.slice_segment(kp, 30.0, 0.9, 5.0)[-1, 1, 0] == 129  # 영상 끝까지만
    with pytest.raises(ValueError, match="영상 밖"):
        C.slice_segment(kp, 30.0, 2.0, 3.0)


def test_cut_writes_common_format_and_follows_new_verdicts(tmp_path):
    sentences, keypoints = tmp_path / "sentences", tmp_path / "data" / "keypoints"
    index = keypoints / "index.csv"
    C.save_npz(sentences / "S1.npz", fake_kp(), 30.0)
    other = {c: "x" for c in INDEX_COLUMNS}
    other.update(sample_id="team_1", source="team")
    write_csv(index, INDEX_COLUMNS, [other])

    segments = [seg("S1", 1, "카드", 0.5, 1.0), seg("S1", 2, "돈", 1.2, 1.5),
                seg("S2", 1, "카드", 0.5, 1.0)]
    count, waiting, errors = C.cut_segments(segments, sentences, keypoints, index, tmp_path)
    assert (count, waiting, errors) == (2, 1, [])
    rows = read_csv(index)[1]
    assert [r["sample_id"] for r in rows] == ["team_1", "corpus_S1_01", "corpus_S1_02"]
    assert rows[1]["path"] == "data/keypoints/corpus/corpus_S1_01.npz"
    write_csv(tmp_path / "only.csv", INDEX_COLUMNS, rows[1:])
    words = tmp_path / "words.csv"
    write_csv(words, ["word"], [{"word": "카드"}, {"word": "돈"}])
    assert check_outputs(tmp_path / "only.csv", tmp_path, words)[0] == []

    C.cut_segments(segments[:1], sentences, keypoints, index, tmp_path)   # '돈'이 빠짐
    assert [r["sample_id"] for r in read_csv(index)[1]] == ["team_1", "corpus_S1_01"]
    assert not (keypoints / "corpus" / "corpus_S1_02.npz").exists()
