"""스트리밍 자르기: 프레임을 하나씩 넣어도 find_segments와 같은 구간이 나와야 한다."""
import numpy as np
import pytest

from src.recognition.segment import StreamSegmenter, find_segments


def make_kp(raised, jitter=0.0, seed=0):
    """raised: 프레임마다 손이 올라왔는지. 어깨 너비 100, 어깨선 y=300, 올림 y=250, 내림 y=600."""
    rng = np.random.default_rng(seed)
    kp = np.full((len(raised), 48, 2), np.nan, np.float32)
    kp[:, 0], kp[:, 1] = (400, 300), (500, 300)
    kp[:, 5] = np.where(np.array(raised)[:, None], [450, 250], [450, 600])
    if jitter:
        kp[:, :2] += rng.normal(0, jitter, kp[:, :2].shape)
    return kp


def pattern(*parts):
    return [up for up, n in parts for _ in range(n)]


def run_stream(kp, fps, **params):
    seg = StreamSegmenter(fps, **params)
    out, closed_at = [], []
    for i, frame in enumerate(kp):
        got = seg.push(frame)
        out += got
        closed_at += [i] * len(got)
    out += seg.flush()
    return out, closed_at, seg


PATTERNS = {
    "한 단어": pattern((False, 30), (True, 30), (False, 60)),
    "두 단어": pattern((False, 20), (True, 25), (False, 45), (True, 25), (False, 40)),
    "짧게 끊김은 이어 붙임": pattern((True, 15), (False, 5), (True, 15), (False, 40)),
    "스친 손은 버림": pattern((False, 30), (True, 2), (False, 60)),
    "영상 끝에서 열린 구간": pattern((False, 20), (True, 40)),
    "처음부터 올림": pattern((True, 30), (False, 50)),
    "아무것도 안 함": pattern((False, 90)),
}


@pytest.mark.parametrize("fps", [10, 20, 30])
@pytest.mark.parametrize("name", PATTERNS)
def test_stream_matches_offline_segments(name, fps):
    kp = make_kp(PATTERNS[name], jitter=1.0)
    streamed, _, _ = run_stream(kp, fps)
    assert [(s.first, s.last) for s in streamed] == find_segments(kp, fps)
    for s in streamed:  # 돌려 준 좌표가 원래 그 구간이어야 한다
        assert np.array_equal(s.kp, kp[s.first:s.last + 1], equal_nan=True)


def test_segment_is_emitted_when_the_hand_has_been_down_end_sec():
    kp = make_kp(pattern((False, 30), (True, 30), (False, 90)))
    streamed, closed_at, _ = run_stream(kp, 30)
    assert len(streamed) == 1
    # 마지막 올림은 59번 프레임, 0.7초(21프레임) 내려가 있으면 끝: 80번 프레임에서 알려 준다
    assert closed_at == [59 + 21]


def test_in_motion_turns_on_after_start_sec_and_off_after_the_segment():
    seg = StreamSegmenter(30)
    states = [(seg.push(f), seg.in_motion)[1] for f in make_kp(pattern((False, 10), (True, 20), (False, 40)))]
    assert not states[9] and not states[10]  # 올림 1프레임은 아직 단어가 아니다
    assert states[19]  # 6프레임 이상 이어짐
    assert not states[-1]  # 구간이 닫힌 뒤


def test_idle_stream_does_not_keep_every_frame():
    seg = StreamSegmenter(30)
    for frame in make_kp(pattern((False, 3000))):
        seg.push(frame)
    assert len(seg._frames) <= seg.pad + 1  # 쉬는 동안엔 앞 여유만 남긴다


def test_no_shoulders_gives_no_segments():
    kp = make_kp(pattern((True, 60)))
    kp[:, :2] = np.nan
    streamed, _, _ = run_stream(kp, 30)
    assert streamed == []


def test_lost_hand_counts_as_hand_down():
    kp = make_kp(pattern((True, 30), (True, 40)))
    kp[30:, 5] = np.nan  # 손목이 안 잡히는 프레임이 이어진다
    streamed, _, _ = run_stream(kp, 30)
    assert [(s.first, s.last) for s in streamed] == find_segments(kp, 30)


def test_replay_cuts_and_recognizes_each_word_in_order():
    from src.experiments.replay_stream import replay
    kp = make_kp(pattern((False, 20), (True, 30), (False, 60), (True, 30), (False, 60)))
    seen = []

    def fake_predict(clip, prev):
        seen.append((len(clip), prev))
        word = "카드" if len(seen) == 1 else "정지"
        return {"status": "confirmed", "word": word, "top5": [{"word": word, "prob": 0.9}]}

    items = replay(kp, 30, fake_predict)
    assert [i["result"]["word"] for i in items] == ["카드", "정지"]
    assert seen[0][1] is None and seen[1][1] == "카드"  # 서버처럼 앞 단어를 prev_word로 넘긴다
    assert items[0]["closed_sec"] > items[0]["end_sec"] - 1e-9  # 구간이 끝난 뒤에야 확정된다
