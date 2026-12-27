"""공통 처리: 정규화 -> 빈 값 채우기 -> 길이 맞추기.

학습과 실시간 화면이 같은 preprocess 함수를 부른다. 저장한 npz는 바꾸지 않는다.
"""
import numpy as np

from src.extract import joints as J

EPS = 1e-6


def _check_kp(kp):
    kp = np.asarray(kp, dtype=np.float64)
    if kp.ndim != 3 or kp.shape[1:] != (J.N_JOINTS, 2) or kp.shape[0] < 1:
        raise ValueError(f"좌표 모양은 (T, 48, 2)이어야 함: {kp.shape}")
    return np.where(np.isfinite(kp), kp, np.nan)


def interpolate(kp):
    """관절마다 시간 방향으로 빈 값을 채운다.

    중간은 앞뒤를 직선으로 잇고, 맨 앞과 맨 뒤는 가장 가까운 값을 쓴다.
    동작 내내 비어 있는 점은 NaN으로 남긴다.
    """
    out = np.array(kp, dtype=np.float64)
    t = np.arange(out.shape[0])
    flat = out.reshape(out.shape[0], -1)  # out과 같은 메모리를 봄
    for i in range(flat.shape[1]):
        valid = np.isfinite(flat[:, i])
        if valid.any() and not valid.all():
            flat[:, i] = np.interp(t, t[valid], flat[valid, i])
    return out


def normalize(kp, shoulder_ref="sequence"):
    """두 어깨의 가운데를 원점, 어깨 너비를 1로 맞춘다. NaN은 그대로 둔다."""
    kp = _check_kp(kp)
    left, right = kp[:, J.LEFT_SHOULDER], kp[:, J.RIGHT_SHOULDER]
    center = (left + right) / 2
    width = np.linalg.norm(left - right, axis=1)
    valid = np.isfinite(width) & (width > EPS)
    if not valid.any():
        raise ValueError("두 어깨가 함께 보이는 프레임이 없어 정규화할 수 없음")

    if shoulder_ref == "sequence":
        return (kp - np.median(center[valid], axis=0)) / np.median(width[valid])
    if shoulder_ref == "frame":
        t = np.arange(len(kp))
        ref = np.column_stack([center, width])  # (T, 3): 가운데 x, y, 너비
        for i in range(ref.shape[1]):
            ref[:, i] = np.interp(t, t[valid], ref[valid, i])
        return (kp - ref[:, None, :2]) / ref[:, 2][:, None, None]
    raise ValueError(f"shoulder_ref는 sequence 또는 frame: {shoulder_ref}")


def resample(kp, seq_len):
    """프레임 수를 seq_len으로 늘이거나 줄인다. 처음과 끝 프레임은 유지한다."""
    if seq_len < 1:
        raise ValueError(f"seq_len은 1 이상: {seq_len}")
    n = kp.shape[0]
    pos = np.linspace(0, n - 1, seq_len)
    low = np.floor(pos).astype(int)
    high = np.minimum(low + 1, n - 1)
    weight = (pos - low)[:, None, None]
    return kp[low] * (1 - weight) + kp[high] * weight


def preprocess(kp, seq_len=32, shoulder_ref="sequence", missing_fill=0.0):
    """(T, 48, 2) 픽셀 좌표 -> (seq_len, 48, 2) float32."""
    out = interpolate(normalize(kp, shoulder_ref))
    out = np.where(np.isnan(out), missing_fill, out)
    return resample(out, seq_len).astype(np.float32)


def preprocess_with_config(kp, config):
    """configs/preprocess.yaml의 값을 써서 preprocess를 부른다."""
    return preprocess(
        kp,
        seq_len=config["seq_len"],
        shoulder_ref=config["normalize"]["shoulder_ref"],
        missing_fill=config["normalize"]["missing_fill"],
    )


def nan_ratio(kp):
    """좌표 (T, 48, 2)에서 빈 점의 비율(0~1)."""
    return float((~np.isfinite(np.asarray(kp)).all(axis=-1)).mean())
