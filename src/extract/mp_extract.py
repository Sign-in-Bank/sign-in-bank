"""MediaPipe Tasks API의 Holistic Landmarker로 원좌표 (75, 3)을 뽑는다.

녹화 툴과 나중의 영상 재추출 코드가 같이 쓴다. 예전 방식(mp.solutions.holistic)과 섞지 않는다.
"""
from pathlib import Path

import numpy as np

from src.extract import joints as J

DEFAULT_MODEL = "data/mediapipe/holistic_landmarker.task"


def _points(landmarks, n_points):
    """랜드마크 목록 -> (n_points, 3). 못 찾았으면 전부 NaN."""
    if not landmarks:
        return np.full((n_points, 3), np.nan, dtype=np.float32)
    if len(landmarks) != n_points:
        raise ValueError(f"랜드마크 수는 {n_points}이어야 함: {len(landmarks)}")
    return np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float32)


def result_to_raw(result):
    """Holistic 결과 -> (75, 3): 몸 33 + 왼손 21 + 오른손 21. 값은 MediaPipe가 준 0~1 그대로."""
    return np.concatenate([
        _points(result.pose_landmarks, J.MP_N_POSE),
        _points(result.left_hand_landmarks, J.N_HAND),
        _points(result.right_hand_landmarks, J.N_HAND),
    ])


def create_landmarker(model_path=DEFAULT_MODEL):
    """영상(VIDEO) 모드의 Holistic Landmarker를 만든다."""
    from mediapipe.tasks.python import BaseOptions, vision

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"MediaPipe 모델 파일이 없음: {path}")
    # 윈도우에서 한글이 든 경로를 못 여는 경우를 피하려고 파일 내용을 넘긴다.
    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.HolisticLandmarker.create_from_options(options)


def extract_frame(landmarker, frame_bgr, timestamp_ms):
    """OpenCV 프레임(뒤집지 않은 원본) 한 장 -> (75, 3). timestamp_ms는 계속 커져야 한다."""
    import mediapipe as mp

    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return result_to_raw(landmarker.detect_for_video(image, timestamp_ms))
