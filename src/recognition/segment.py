"""좌표에서 수어 동작 구간을 자른다. 학습 로더와 시연이 같은 규칙을 쓴다.

- label_window: AI Hub 단어 구간(프레임)에 앞뒤 여유를 붙인다.
- StreamSegmenter: find_segments와 같은 규칙을 프레임이 하나씩 들어올 때 쓴다(웹캠용).
- find_segments: 가만히 있는 시간이 섞인 긴 좌표에서 동작 구간을 찾는다.
  손목이 기준선 위로 올라와 잠깐 이어지면 시작, 손이 내려가거나 검출이 끊긴 채
  일정 시간이 지나면 끝이다.

기준값은 모두 초 단위다(웹캠 fps가 약 18~21이라 프레임 수로 두지 않는다).
아래 DEFAULTS는 실제 데이터로 재 보기 전의 임시값이다.
"""
from collections import deque

import numpy as np

from src.extract import joints as J

# 공통 48관절에서 손목: 몸 4(왼), 5(오), 손 0번 점 6(왼), 27(오)
WRIST_JOINTS = (4, 5, J.LEFT_HAND.start, J.RIGHT_HAND.start)

DEFAULTS = {
    "raise_k": 1.0,     # 손목이 '어깨선 아래 어깨너비 x raise_k'보다 위면 올라온 것 (임시)
    "start_sec": 0.1,   # 올라온 상태가 이만큼 이어져야 시작 (임시)
    "end_sec": 0.7,     # 내려가거나 끊긴 채 이만큼 지나야 끝. 0.5~1.0초 범위 (임시)
    "margin_sec": 0.2,  # 찾은 구간 앞뒤 여유
    "min_sec": 0.2,     # 여유를 붙이기 전 구간이 이보다 짧으면 버림. 0.15~0.3초 범위 (임시)
}


def label_window(n_frames, fps, start, end, margin_sec):
    """라벨 구간 [start, end] 프레임에 앞뒤 margin_sec초를 더한 (첫, 마지막) 프레임."""
    pad = int(round(margin_sec * fps))
    return max(0, start - pad), min(n_frames - 1, end + pad)


def hand_raised(kp, raise_k):
    """프레임마다 어느 손목이든 기준선 위에 있으면 True. 어깨가 안 보이면 모두 False."""
    kp = np.asarray(kp, dtype=np.float64)
    left, right = kp[:, J.LEFT_SHOULDER], kp[:, J.RIGHT_SHOULDER]
    width = np.linalg.norm(left - right, axis=1)
    ok = np.isfinite(width) & (width > 1e-6)
    if not ok.any():
        return np.zeros(len(kp), dtype=bool)
    center_y = np.median(((left + right) / 2)[ok, 1])
    w = np.median(width[ok])
    return _below_line(kp, center_y, w, raise_k)


def _below_line(kp, center_y, w, raise_k):
    """프레임마다 어느 손목이든 '어깨선 아래 어깨너비 x raise_k' 선 위에 있으면 True."""
    wrist_y = kp[:, list(WRIST_JOINTS), 1]
    wrist_y = np.where(np.isfinite(wrist_y), wrist_y, np.inf)
    return wrist_y.min(axis=1) < center_y + raise_k * w


def _frames(sec, fps):
    return max(1, int(round(sec * fps)))


def find_segments(kp, fps, raise_k=None, start_sec=None, end_sec=None,
                  margin_sec=None, min_sec=None):
    """(첫 프레임, 마지막 프레임) 목록. 여유가 이미 붙어 있고 마지막 프레임을 포함한다."""
    p = {k: v for k, v in DEFAULTS.items()}
    p.update({k: v for k, v in dict(raise_k=raise_k, start_sec=start_sec, end_sec=end_sec,
                                    margin_sec=margin_sec, min_sec=min_sec).items()
              if v is not None})
    up = hand_raised(kp, p["raise_k"])
    n = len(up)
    end_n = _frames(p["end_sec"], fps)
    need = max(_frames(p["start_sec"], fps), _frames(p["min_sec"], fps))
    pad = int(round(p["margin_sec"] * fps))

    runs, i = [], 0
    while i < n:  # 올라온 구간들. 끝 판정 시간보다 짧게 끊긴 건 이어 붙인다
        if not up[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and up[j + 1]:
            j += 1
        if runs and i - runs[-1][1] - 1 < end_n:
            runs[-1][1] = j
        else:
            runs.append([i, j])
        i = j + 1
    out = []
    for first, last in runs:
        if last - first + 1 >= need:
            out.append((max(0, first - pad), min(n - 1, last + pad)))
    return out


class Segment:
    """찾은 동작 구간. first/last는 스트림 전체에서 센 프레임 번호(마지막 포함), kp는 그 구간 좌표."""

    def __init__(self, first, last, kp):
        self.first, self.last, self.kp = first, last, kp

    def __repr__(self):
        return f"Segment(first={self.first}, last={self.last}, frames={len(self.kp)})"


class StreamSegmenter:
    """프레임이 하나씩 들어올 때 단어 구간을 찾는다. find_segments와 같은 규칙이다.

    push(frame)은 그 프레임으로 끝이 확정된 구간 목록(보통 0개 또는 1개)을 돌려준다.
    영상이 끝나면 flush()로 아직 열려 있는 구간을 마무리한다.

    find_segments와 다른 점은 하나다. 어깨 기준선을 영상 전체의 중앙값이 아니라
    지금까지(최근 ref_sec초) 본 프레임의 중앙값으로 잡는다. 앞으로 올 프레임은 모르기 때문이다.
    margin_sec이 end_sec보다 길면 구간 뒤 여유가 아직 도착하지 않은 만큼 짧아진다(기본값은 해당 없음).
    """

    def __init__(self, fps, ref_sec=10.0, raise_k=None, start_sec=None, end_sec=None,
                 margin_sec=None, min_sec=None):
        p = dict(DEFAULTS)
        p.update({k: v for k, v in dict(raise_k=raise_k, start_sec=start_sec, end_sec=end_sec,
                                        margin_sec=margin_sec, min_sec=min_sec).items()
                  if v is not None})
        self.raise_k = p["raise_k"]
        self.end_n = _frames(p["end_sec"], fps)
        self.need = max(_frames(p["start_sec"], fps), _frames(p["min_sec"], fps))
        self.pad = int(round(p["margin_sec"] * fps))
        self._ref = deque(maxlen=max(1, int(round(ref_sec * fps))))  # (어깨선 y, 어깨너비)
        self._frames, self._base, self.n = [], 0, 0  # 보관 중인 프레임, 그 첫 번호, 지금까지 받은 수
        self._first = self._last = None  # 열려 있는 올림 구간
        self._gap = 0  # 마지막 올림 이후 내려간 프레임 수
        self._no_shoulder = 0  # 두 어깨가 안 잡힌 채 이어진 프레임 수

    @property
    def body_lost_frames(self):
        """두 어깨가 안 잡힌 채 지금까지 이어진 프레임 수. 어깨가 다시 잡히면 0"""
        return self._no_shoulder

    @property
    def in_motion(self):
        """지금 단어를 하는 중으로 볼 수 있는지(올림이 시작 조건만큼 이어졌는지)."""
        return self._first is not None and self._last - self._first + 1 >= self.need

    def _raised(self, frame):
        left, right = frame[J.LEFT_SHOULDER], frame[J.RIGHT_SHOULDER]
        width = float(np.linalg.norm(left - right))
        seen = bool(np.isfinite(width) and width > 1e-6)
        self._no_shoulder = 0 if seen else self._no_shoulder + 1
        if seen:
            self._ref.append(((left[1] + right[1]) / 2, width))
        if not self._ref:
            return False  # 어깨를 한 번도 못 봤다
        center_y, w = np.median(np.array(self._ref), axis=0)
        return bool(_below_line(frame[None], center_y, w, self.raise_k)[0])

    def push(self, frame):
        frame = np.asarray(frame, dtype=np.float64)
        up = self._raised(frame)
        idx = self.n
        self.n += 1
        self._frames.append(frame)
        out = []
        if up:
            if self._first is None:
                self._first = idx
            self._last, self._gap = idx, 0
        elif self._first is not None:
            self._gap += 1
            if self._gap >= self.end_n:
                out = self._close()
        self._trim()
        return out

    def flush(self):
        """영상이 끝났을 때 열려 있는 구간을 마무리한다."""
        out = self._close() if self._first is not None else []
        self._trim()
        return out

    def _close(self):
        first, last = self._first, self._last
        self._first = self._last = None
        self._gap = 0
        if last - first + 1 < self.need:
            return []
        start, end = max(0, first - self.pad), min(self.n - 1, last + self.pad)
        kp = np.stack(self._frames[start - self._base:end - self._base + 1]).astype(np.float32)
        return [Segment(start, end, kp)]

    def _trim(self):
        """열린 구간이 없으면 앞 여유(pad) 분량만 남기고 지난 프레임을 버린다."""
        keep_from = max(0, (self.n if self._first is None else self._first) - self.pad)
        drop = keep_from - self._base
        if drop > 0:
            del self._frames[:drop]
            self._base += drop
