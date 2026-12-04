"""AI Hub 샘플 가운데 쓰지 않을 것을 고른다. 원본 파일은 바꾸지 않고 읽을 때 거른다.

규칙 (2026-12-04 확정)
    fps_front_left  view가 F, L이고 label_fps가 20 미만 (빈 칸은 30)
    label_issue     meta의 flags에 label_issue
    label_cut       end_over이고 라벨 구간이 좌표에 절반 미만으로 남음
    empty_run       라벨 구간(여유 제외) 안에 전부 빈 프레임이 10장 이상 이어짐
"""
import numpy as np

MIN_FRONT_LEFT_FPS = 20.0
MIN_LABEL_LEFT = 0.5
MAX_EMPTY_RUN = 10


def longest_empty_run(kp):
    """kp (T, J, 2)에서 점이 하나도 없는 프레임이 이어지는 가장 긴 길이."""
    best = run = 0
    for empty in np.isnan(kp).all(axis=(1, 2)):
        run = run + 1 if empty else 0
        best = max(best, run)
    return best


def label_left(start_sec, end_sec, n_frames, fps):
    """라벨 구간 가운데 좌표가 있는 부분의 비율."""
    if end_sec <= start_sec:
        return 0.0
    last = (n_frames - 1) / fps
    return max(0.0, min(end_sec, last) - start_sec) / (end_sec - start_sec)


def exclude_reason(meta, label, kp, fps):
    """meta.csv 한 줄, word_labels.csv 한 줄, 좌표 -> 제외 이유. 써도 되면 빈 글자."""
    flags = (meta.get("flags") or "").split()
    if meta["view"] in ("F", "L") and float(meta.get("label_fps") or 30) < MIN_FRONT_LEFT_FPS:
        return "fps_front_left"
    if "label_issue" in flags:
        return "label_issue"
    if "end_over" in flags:
        left = label_left(float(label["start"]), float(label["end"]), len(kp), fps)
        if left < MIN_LABEL_LEFT:
            return "label_cut"
    start, end = int(meta["label_start_frame"]), int(meta["label_end_frame"])
    if longest_empty_run(kp[start:end + 1]) >= MAX_EMPTY_RUN:
        return "empty_run"
    return ""
