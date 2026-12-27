"""전처리 결과 검사.

실행: python -m src.extract.check_outputs
오류가 있으면 종료 코드 1. 경고는 사람이 확인할 항목이다.
"""
import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.extract import joints as J
from src.preprocess.normalize import nan_ratio
from src.utils import CONFIG_PATH, load_config, read_csv

INDEX_COLUMNS = ["sample_id", "source", "person_id", "word", "view", "n_frames", "path"]
SOURCES = {"corpus", "aihub", "team"}
# 우리 단어로 확인하지 않은 AI Hub 단어의 이름 (사전학습용). 단어 목록에 없어도 된다.
AIHUB_OTHER_WORD = re.compile(r"aihub_WORD\d{4}")


def check_sample(row, root, config):
    """npz 하나를 검사해 (오류 목록, 경고 목록)을 돌려준다."""
    errors, warnings = [], []
    name = row["sample_id"]
    path = Path(root) / row["path"]
    if not path.is_file():
        return [f"{name}: 파일이 없음 ({row['path']})"], warnings
    try:
        with np.load(path) as data:
            kp, fps = data["kp"], float(data["fps"])
    except Exception as e:  # 깨진 파일 하나 때문에 검사가 멈추지 않게 함
        return [f"{name}: 파일을 읽지 못함 ({type(e).__name__}: {e})"], warnings

    if kp.ndim != 3 or kp.shape[1:] != (J.N_JOINTS, 2) or kp.shape[0] < 1:
        return [f"{name}: kp 모양이 (T, 48, 2)가 아님 {kp.shape}"], warnings
    if kp.dtype != np.float32:
        errors.append(f"{name}: kp 형식이 float32가 아님 ({kp.dtype})")
    if not (np.isfinite(fps) and fps > 0):
        errors.append(f"{name}: fps가 올바르지 않음 ({fps})")
    if str(kp.shape[0]) != row["n_frames"]:
        errors.append(f"{name}: n_frames가 다름 (표 {row['n_frames']}, 파일 {kp.shape[0]})")
    if np.isinf(kp).any():
        errors.append(f"{name}: 좌표에 무한대 값이 있음")

    finite = np.abs(kp[np.isfinite(kp)])
    if finite.size == 0:
        errors.append(f"{name}: 좌표가 전부 비어 있음")
        return errors, warnings
    if np.percentile(finite, 99) <= 2.0:
        errors.append(f"{name}: 좌표가 0~1 근처에 몰려 있음 (픽셀 변환 누락 의심)")

    ratio = nan_ratio(kp)
    if ratio > config["check"]["max_nan_ratio"]:
        warnings.append(f"{name}: 빈 값 비율 {ratio:.0%}")
    shoulders = np.isfinite(kp[:, [J.LEFT_SHOULDER, J.RIGHT_SHOULDER]]).all(axis=(1, 2))
    if not shoulders.any():
        warnings.append(f"{name}: 두 어깨가 함께 보이는 프레임이 없음 (정규화 불가)")
    return errors, warnings


def check_split(split_path, rows, config):
    errors, warnings = [], []
    _, split_rows = read_csv(split_path)
    seen = defaultdict(list)
    for r in split_rows:
        seen[r["person_id"]].append(r["split"])
        if r["split"] not in ("train", "val", "test"):
            errors.append(f"split 값이 올바르지 않음: {r['person_id']} {r['split']}")
    errors += [f"한 사람이 분할에 여러 번 있음: {p} {s}" for p, s in seen.items() if len(s) > 1]
    targets = set(config["split"]["sources"])
    missing = {r["person_id"] for r in rows if r["source"] in targets} - set(seen)
    warnings += [f"분할에 없는 사람: {p}" for p in sorted(missing)]
    return errors, warnings


def check_outputs(index_path, root=".", words_path=None, split_path=None, config=None):
    config = config or load_config()
    errors, warnings = [], []
    columns, rows = read_csv(index_path)
    if columns != INDEX_COLUMNS:
        errors.append(f"index.csv 열이 다름: {columns} (필요: {INDEX_COLUMNS})")
        if not set(INDEX_COLUMNS) <= set(columns):
            return errors, warnings
    if not rows:
        errors.append("index.csv에 데이터가 없음")

    duplicates = [k for k, v in Counter(r["sample_id"] for r in rows).items() if v > 1]
    errors += [f"sample_id 중복: {k}" for k in duplicates]

    words = None
    if words_path and Path(words_path).is_file():
        _, word_rows = read_csv(words_path)
        words = {r["word"] for r in word_rows} | {config["check"]["none_label"]}
    else:
        warnings.append("단어 목록 파일이 없어 word 검사를 건너뜀")

    unknown = Counter()
    for row in rows:
        if row["source"] not in SOURCES:
            errors.append(f"{row['sample_id']}: source 값이 올바르지 않음 ({row['source']})")
        elif not row["person_id"].startswith(row["source"] + "_"):
            errors.append(f"{row['sample_id']}: person_id에 출처 접두어가 없음 ({row['person_id']})")
        other = row["source"] == "aihub" and AIHUB_OTHER_WORD.fullmatch(row["word"])
        if words is not None and not other and row["word"] not in words:
            unknown[row["word"]] += 1
        sample_errors, sample_warnings = check_sample(row, root, config)
        errors += sample_errors
        warnings += sample_warnings
    errors += [f"단어 목록에 없는 word: {k} ({v}개)" for k, v in sorted(unknown.items())]

    if split_path and Path(split_path).is_file():
        split_errors, split_warnings = check_split(split_path, rows, config)
        errors += split_errors
        warnings += split_warnings
    else:
        warnings.append("분할 파일이 없어 분할 검사를 건너뜀")
    return errors, warnings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="data/keypoints/index.csv")
    parser.add_argument("--root", default=".", help="index.csv의 path가 시작하는 폴더")
    parser.add_argument("--words", default="assets/words_candidates.csv")
    parser.add_argument("--split", default="data/splits/split_v1.csv")
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args(argv)

    errors, warnings = check_outputs(
        args.index, args.root, args.words, args.split, load_config(args.config)
    )
    for line in warnings:
        print(f"[경고] {line}")
    for line in errors:
        print(f"[오류] {line}")
    print(f"오류 {len(errors)}개, 경고 {len(warnings)}개")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
