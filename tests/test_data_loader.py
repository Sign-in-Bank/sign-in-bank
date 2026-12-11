"""데이터 로더: 자르기, 제외, 팀 학습 전용, 캐시, 인코더 고정과 이어하기."""
import numpy as np
import pytest
import torch

from src.recognition import data
from src.recognition.cache import SampleCache, cache_key
from src.recognition.data import cut_row, load_arrays, select_rows
from src.recognition.encoders import SignModel
from src.recognition.prepare import pretrain_words
from src.recognition.segment import find_segments, label_window
from src.recognition.train import fit

FPS = 30.0
CONFIG = {"seq_len": 32, "margin_sec": 0.2,
          "normalize": {"shoulder_ref": "sequence", "missing_fill": 0.0}}


def make_kp(raised, fps_n=None):
    """raised: 프레임마다 손이 올라왔는지. 어깨 너비 100, 어깨선 y=300, 올림 y=250, 내림 y=600."""
    kp = np.full((len(raised), 48, 2), np.nan, np.float32)
    kp[:, 0], kp[:, 1] = (400, 300), (500, 300)
    kp[:, 5] = np.where(np.array(raised)[:, None], [450, 250], [450, 600])
    return kp


def pattern(*parts):
    """(올림 여부, 프레임 수) 쌍으로 만든 목록."""
    return [up for up, n in parts for _ in range(n)]


class FakeTables:
    def __init__(self, meta, labels=None):
        self.meta, self.labels = meta, labels or {}

    def label(self, meta):
        return self.labels.get(meta["sample_id"])


def test_label_window_adds_margin_and_clips_to_range():
    assert label_window(200, 30, 50, 80, 0.2) == (44, 86)
    assert label_window(100, 30, 2, 98, 0.2) == (0, 99)


def test_find_segments_cuts_the_raised_part_with_margin():
    kp = make_kp(pattern((False, 30), (True, 30), (False, 60)))
    (first, last), = find_segments(kp, FPS)
    assert (first, last) == (30 - 6, 59 + 6)  # 올린 30~59프레임 + 0.2초(6프레임)


def test_find_segments_ignores_blips_and_joins_short_gaps():
    blip = make_kp(pattern((False, 30), (True, 2), (False, 60)))  # 0.07초 올림: 시작 조건 미달
    assert find_segments(blip, FPS) == []
    short = make_kp(pattern((True, 15), (False, 5), (True, 15)))  # 5프레임(0.17초) 끊김은 이어 붙임
    assert len(find_segments(short, FPS)) == 1
    long = make_kp(pattern((True, 15), (False, 30), (True, 15)))  # 1초 내려가면 끝
    assert len(find_segments(long, FPS)) == 2


def test_find_segments_unit_is_seconds_not_frames():
    same_seconds = {10: pattern((True, 10), (False, 20), (True, 10)),
                    30: pattern((True, 30), (False, 60), (True, 30))}
    for fps, raised in same_seconds.items():
        assert len(find_segments(make_kp(raised), fps)) == 2


def test_find_segments_drops_too_short_and_handles_no_shoulders():
    kp = make_kp(pattern((False, 20), (True, 4), (False, 40)))
    assert find_segments(kp, FPS, start_sec=0.05) == []  # 4프레임(0.13초) < min_sec 0.2
    assert find_segments(kp, FPS, start_sec=0.05, min_sec=0.1) != []
    kp[:, :2] = np.nan
    assert find_segments(kp, FPS) == []


def test_aihub_cut_uses_meta_frames_with_margin():
    kp = make_kp([True] * 200)
    row = {"sample_id": "a1", "source": "aihub"}
    meta = {"sample_id": "a1", "view": "D", "label_fps": "30", "flags": "",
            "label_start_frame": "50", "label_end_frame": "80"}
    clip, reason = cut_row(row, kp, FPS, FakeTables({"a1": meta}), 0.2)
    assert reason == "" and len(clip) == (86 - 44 + 1)


def test_aihub_exclusion_and_unknown_flags(capsys):
    kp = make_kp([True] * 200)
    meta = {"sample_id": "a1", "view": "D", "label_fps": "30", "flags": "label_issue",
            "label_start_frame": "50", "label_end_frame": "80"}
    row = {"sample_id": "a1", "source": "aihub"}
    assert cut_row(row, kp, FPS, FakeTables({"a1": meta}), 0.2) == (None, "label_issue")
    meta["flags"] = "brand_new_flag"
    clip, reason = cut_row(row, kp, FPS, FakeTables({"a1": meta}), 0.2)
    assert reason == "" and "brand_new_flag" in capsys.readouterr().out
    assert cut_row(row, kp, FPS, FakeTables({}), 0.2) == (None, "no_meta")
    meta["flags"], meta["label_fps"], meta["view"] = "", "10", "F"  # 정면 10fps는 제외
    assert cut_row(row, kp, FPS, FakeTables({"a1": meta}), 0.2) == (None, "fps_front_left")


def test_corpus_is_kept_whole():
    kp = make_kp(pattern((False, 10), (True, 10)))
    clip, reason = cut_row({"sample_id": "c1", "source": "corpus"}, kp, FPS, None, 0.2)
    assert reason == "" and len(clip) == 20


def test_team_is_cut_excluded_and_always_train():
    kp = make_kp(pattern((False, 60), (True, 40), (False, 60)))
    clip, reason = cut_row({"sample_id": "t1", "source": "team"}, kp, FPS, None, 0.2)
    assert reason == "" and len(clip) == 40 + 12
    still = make_kp([False] * 100)
    assert cut_row({"sample_id": "t2", "source": "team"}, still, FPS, None, 0.2) == (None, "no_segment")
    name = sorted(data.TEAM_EXCLUDE)[0]
    assert cut_row({"sample_id": name, "source": "team"}, kp, FPS, None, 0.2) == (None, "team_low_hand")

    rows = [{"source": "team", "person_id": "P01", "word": "a"},
            {"source": "corpus", "person_id": "x", "word": "a"}]
    split = {("corpus", "x"): "val"}  # 팀은 분할 파일에 없어도 train
    assert [r["source"] for r in select_rows(rows, split, "train", ["a"])] == ["team"]
    assert [r["source"] for r in select_rows(rows, split, "val", ["a"])] == ["corpus"]
    assert select_rows(rows, split, "test", ["a"]) == []


def write_rows(folder, n):
    rows = []
    for i in range(n):
        path = folder / f"c{i}.npz"
        np.savez(path, kp=make_kp([True] * 12), fps=30)
        rows.append({"sample_id": f"c{i}", "source": "corpus", "person_id": "p",
                     "word": "a", "path": str(path)})
    return rows


def test_cache_reuses_samples_and_survives_reload(tmp_path, monkeypatch):
    rows = write_rows(tmp_path, 3)
    cache = SampleCache(str(tmp_path / "cache" / "c.npz"))
    X1, y1 = load_arrays(rows, ["a"], CONFIG, cache=cache)

    calls = []
    real = data.process_row
    monkeypatch.setattr(data, "process_row", lambda *a: calls.append(1) or real(*a))
    X2, _ = load_arrays(rows, ["a"], CONFIG, cache=SampleCache(str(tmp_path / "cache" / "c.npz")))
    assert calls == [] and np.array_equal(X1, X2)  # 다시 읽지 않고 같은 값

    rows[0]["sample_id"] = "new"  # 새 sample_id만 처리
    load_arrays(rows, ["a"], CONFIG, cache=SampleCache(str(tmp_path / "cache" / "c.npz")))
    assert len(calls) == 1


def test_cache_key_changes_with_config():
    base = data.loader_params(CONFIG)
    assert cache_key(CONFIG, base) == cache_key(dict(CONFIG), base)
    assert cache_key(CONFIG, base) != cache_key({**CONFIG, "seq_len": 16}, base)
    assert cache_key(CONFIG, base) != cache_key(CONFIG, {**base, "margin_sec": 0.3})


def test_pretrain_words_skip_excluded_samples():
    rows = [{"sample_id": f"s{i}", "source": "aihub", "person_id": p, "word": "w"}
            for i, p in enumerate(["p1", "p2"])]
    split = {("aihub", "p1"): "train", ("aihub", "p2"): "val"}
    assert pretrain_words(rows, split) == ["w"]
    assert pretrain_words(rows, split, excluded={"s1"}) == []


def toy(n=40, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    X = (rng.normal(size=(n, 32, 96)) + y[:, None, None]).astype(np.float32)
    return X, y.astype(np.int64)


def test_freeze_all_keeps_encoder_unchanged():
    torch.manual_seed(0)
    model = SignModel("gru", 3)
    before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    head_before = model.head.weight.clone()
    X, y = toy()
    fit(model, X, y, X, y, epochs=3, freeze_all=True)
    assert all(torch.equal(before[k], v) for k, v in model.encoder.state_dict().items())
    assert not torch.equal(head_before, model.head.weight)


def test_resume_continues_from_saved_epoch(tmp_path, capsys):
    ckpt = str(tmp_path / "resume.pt")
    X, y = toy()
    torch.manual_seed(0)
    fit(SignModel("gru", 3), X, y, X, y, epochs=2, ckpt_path=ckpt)
    assert (tmp_path / "resume.pt").exists()
    capsys.readouterr()
    torch.manual_seed(0)
    fit(SignModel("gru", 3), X, y, X, y, epochs=4, ckpt_path=ckpt, resume=True)
    out = capsys.readouterr().out
    assert "2에폭까지" in out and "epoch 3:" in out and "epoch 1:" not in out


def test_cache_path_ignores_split_settings(tmp_path):
    base = {**CONFIG, "split": {"counts": {}}}
    changed = {**CONFIG, "split": {"counts": {"aihub": {"val": 3, "test": 4}}}}
    assert data.cache_path(base, str(tmp_path)) == data.cache_path(changed, str(tmp_path))
    assert data.cache_path(base, str(tmp_path)) != data.cache_path({**base, "seq_len": 16}, str(tmp_path))
