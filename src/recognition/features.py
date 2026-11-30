"""기준 모델용 특징. preprocess를 거친 (L, 48, 2)를 받는다 (단위: 어깨 너비)."""
import numpy as np

from src.extract import joints as J

WRISTS = {"left": 4, "right": 5}  # 공통 번호의 손목
HANDS = {"left": J.LEFT_HAND, "right": J.RIGHT_HAND}
TIPS = (4, 8, 12, 16, 20)  # 손 21점 안의 손가락 끝 번호


def make_features(kp):
    """이름 붙은 특징값. 이름이 특징 중요도 표의 feature 열이 된다."""
    out = {}
    for side, w in WRISTS.items():
        wrist = kp[:, w]
        step = np.linalg.norm(np.diff(wrist, axis=0), axis=1)
        out[f"{side}_path"] = step.sum()
        out[f"{side}_speed_max"] = step.max()
        out[f"{side}_speed_std"] = step.std()
        for axis, name in enumerate("xy"):
            out[f"{side}_{name}_mean"] = wrist[:, axis].mean()
            out[f"{side}_{name}_range"] = np.ptp(wrist[:, axis])
            out[f"{side}_{name}_move"] = wrist[-1, axis] - wrist[0, axis]
        hand = kp[:, HANDS[side]]
        for tip in TIPS:  # 손목에서 손가락 끝까지 거리: 작으면 굽힌 것
            dist = np.linalg.norm(hand[:, tip] - hand[:, 0], axis=1)
            out[f"{side}_tip{tip}_mean"] = dist.mean()
            out[f"{side}_tip{tip}_std"] = dist.std()
    gap = np.linalg.norm(kp[:, WRISTS["left"]] - kp[:, WRISTS["right"]], axis=1)
    out["wrist_gap_mean"], out["wrist_gap_std"] = gap.mean(), gap.std()
    return {k: float(v) for k, v in out.items()}


def feature_matrix(X):
    """(N, L, 96) -> (N, 특징 수), 특징 이름 목록."""
    rows = [make_features(x.reshape(len(x), J.N_JOINTS, 2)) for x in X]
    names = list(rows[0])
    return np.array([[r[n] for n in names] for r in rows], dtype=np.float32), names
