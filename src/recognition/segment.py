"""좌표에서 수어 동작 구간을 자른다. 학습 로더와 시연이 같은 규칙을 쓴다.

- label_window: AI Hub 단어 구간(프레임)에 앞뒤 여유를 붙인다.
- find_segments: 가만히 있는 시간이 섞인 긴 좌표에서 동작 구간을 찾는다.
  손목이 기준선 위로 올라와 잠깐 이어지면 시작, 손이 내려가거나 검출이 끊긴 채
  일정 시간이 지나면 끝이다.

기준값은 모두 초 단위다(웹캠 fps가 약 18~21이라 프레임 수로 두지 않는다).
아래 DEFAULTS는 실제 데이터로 재 보기 전의 임시값이다.
"""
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
