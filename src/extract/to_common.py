"""데이터마다 다른 좌표를 공통 형식 (T, 48, 2) float32 픽셀 좌표로 바꾼다.

못 찾은 점은 0이 아니라 NaN으로 둔다.
"""
import numpy as np

from src.extract import joints as J

OPENPOSE_KEYS = ("pose_keypoints_2d", "hand_left_keypoints_2d", "hand_right_keypoints_2d")


def mediapipe_to_common(raw, width, height):
    """MediaPipe 원좌표 (T, 75, 3), 값은 0~1 -> (T, 48, 2) 픽셀.

    width, height는 MediaPipe에 실제로 넣은 프레임의 크기여야 한다.
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (J.MP_RAW_POINTS, 3) or raw.shape[0] < 1:
        raise ValueError(f"raw 모양은 (T, 75, 3)이어야 함: {raw.shape}")
    if not (width > 0 and height > 0):
        raise ValueError(f"width, height는 0보다 커야 함: {width}, {height}")

    xy = raw[..., :2]
    finite = np.abs(xy[np.isfinite(xy)])
    # 화면 밖 점은 0~1을 조금 벗어날 수 있다. 중앙값이 크면 이미 픽셀 좌표로 본다.
    if finite.size and np.median(finite) > 2.0:
        raise ValueError("raw가 이미 픽셀 좌표로 보임. 0~1 원래 값을 넣어야 함")

    common = np.concatenate(
        [xy[:, list(J.MEDIAPIPE_BODY)], xy[:, J.MP_RAW_LEFT_HAND], xy[:, J.MP_RAW_RIGHT_HAND]],
        axis=1,
    )
    return (common * np.array([width, height], dtype=np.float32)).astype(np.float32)


def _openpose_points(person, key, n_points):
    """[x0, y0, c0, x1, ...] -> (n_points, 2). 신뢰도 0인 점과 없는 항목은 NaN."""
    values = person.get(key) or []
    if len(values) == 0:
        return np.full((n_points, 2), np.nan, dtype=np.float32)
    if len(values) != n_points * 3:
        raise ValueError(f"{key} 길이는 {n_points * 3}이어야 함: {len(values)}")
    arr = np.asarray(values, dtype=np.float32).reshape(n_points, 3)
    xy = arr[:, :2].copy()
    xy[arr[:, 2] <= 0] = np.nan
    return xy


def _openpose_person(frame):
    """프레임 JSON에서 한 사람의 항목을 꺼낸다. people이 dict와 list인 경우를 모두 받는다."""
    people = frame.get("people", frame)
    if isinstance(people, list):
        if len(people) > 1:
            raise ValueError(f"한 프레임에 {len(people)}명이 있음. 어느 사람인지 확인 필요")
        return people[0] if people else {}
    return people


def aihub_to_common(frames):
    """AI Hub의 OpenPose 프레임 JSON(dict) 목록(시간 순서) -> (T, 48, 2) 픽셀.

    실제 AI Hub 파일 구조는 아직 확인하지 않았다. 파일을 받으면 다시 확인할 것.
    """
    if not frames:
        raise ValueError("프레임이 없음")
    persons = [_openpose_person(f) for f in frames]
    # 키 이름이 다르면 전부 NaN이 되어 조용히 지나가므로 여기서 막는다.
    if not any(key in person for person in persons for key in OPENPOSE_KEYS):
        raise ValueError(f"좌표 항목을 찾지 못함. JSON 구조 확인 필요: {OPENPOSE_KEYS}")

    pose_key, left_key, right_key = OPENPOSE_KEYS
    result = []
    for person in persons:
        body = _openpose_points(person, pose_key, J.OPENPOSE_N_BODY)
        left = _openpose_points(person, left_key, J.N_HAND)
        right = _openpose_points(person, right_key, J.N_HAND)
        result.append(np.concatenate([body[list(J.OPENPOSE_BODY)], left, right]))
    return np.stack(result).astype(np.float32)
