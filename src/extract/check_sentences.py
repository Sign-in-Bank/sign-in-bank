"""저장한 문장 전체 좌표를 전부 열어 깨진 파일과 빠진 문장을 확인한다.

실행: python -m src.extract.check_sentences

cut은 우리 단어가 있는 문장만 열기 때문에, 추출이 끝나면 이 검사를 따로 한다.
깨진 파일이 있으면 종료 코드 1. 그 npz를 지우고 extract_corpus sentences를 다시 실행하면
지운 문장만 다시 뽑는다. 좌표 값이 영상과 맞는지는 이 검사로 알 수 없다.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

from src.extract import joints as J
from src.utils import read_csv


def inspect(path):
    """문장 좌표 파일 하나 -> (프레임 수, fps). 깨졌거나 형식이 다르면 예외."""
    with np.load(path) as data:
        kp, fps = data["kp"], float(data["fps"])
    if kp.ndim != 3 or kp.shape[1:] != (J.N_JOINTS, 2) or len(kp) == 0:
        raise ValueError(f"좌표 모양이 다름: {kp.shape}")
    if not fps > 0 or np.isinf(kp).any():
        raise ValueError("fps 또는 좌표 값이 올바르지 않음")
    if np.isnan(kp).all():
        raise ValueError("모든 점이 비어 있음")
    return len(kp), fps


def check_folder(folder):
    """(정상 문장 이름 집합, [(파일 이름, 이유)], 프레임 수, fps별 파일 수)."""
    good, bad, frames, fps_count = set(), [], 0, Counter()
    for path in sorted(Path(folder).glob("*.npz")):
        try:
            count, fps = inspect(path)
        except Exception as e:  # 깨진 파일은 여러 종류의 오류를 낸다
            bad.append((path.name, f"{type(e).__name__}: {e}"))
            continue
        good.add(path.stem)
        frames += count
        fps_count[round(fps, 2)] += 1
    return good, bad, frames, fps_count


def missing_segments(segment_rows, good):
    """정상 좌표가 없는 문장의 구간 줄."""
    return [r for r in segment_rows if PurePosixPath(r["video_path"]).stem not in good]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sentences", default="data/corpus/sentences")
    parser.add_argument("--segments", default="data/corpus/segments.csv")
    args = parser.parse_args(argv)
    good, bad, frames, fps_count = check_folder(args.sentences)
    if not good and not bad:
        parser.error(f"문장 좌표 파일이 없음: {args.sentences}")
    print(f"파일 {len(good) + len(bad)}개: 정상 {len(good)}개, 깨짐/형식 오류 {len(bad)}개, "
          f"프레임 {frames}개")
    print("fps별 파일 수: " + ", ".join(f"{k}: {v}" for k, v in sorted(fps_count.items())))
    for name, reason in bad:
        print(f"[깨짐] {name} {reason}")
    left = len(list(Path(args.sentences).glob("*.part")))
    if left:
        print(f"쓰다 만 .part 파일 {left}개 (추출이 끝난 뒤라면 지워도 됨)")
    if Path(args.segments).is_file():
        rows = read_csv(args.segments)[1]
        lost = missing_segments(rows, good)
        sentences = {PurePosixPath(r["video_path"]).stem for r in lost}
        print(f"구간표 {len(rows)}개 중 좌표가 없는 구간 {len(lost)}개 (문장 {len(sentences)}개)")
        for sentence in sorted(sentences):
            print(f"  {sentence}")
        if lost:
            print("  단어별: " + ", ".join(
                f"{w} {n}" for w, n in sorted(Counter(r["word"] for r in lost).items())))
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
