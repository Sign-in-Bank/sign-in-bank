"""휴대폰이나 아이패드로 찍은 팀 영상에서 좌표를 뽑아 팀 촬영 목록에 넣는다.

실행 예
  python -m src.extract.import_team_videos                    (data/team/incoming의 영상)
  python -m src.extract.import_team_videos --folder D:/videos
  python -m src.extract.team_to_common                        (그다음 공통 형식으로 변환)

파일 이름: 사람번호_단어_횟수.mp4   예: P01_통장_01.mov
영상 하나에 동작 한 번만 담는다. 좌표는 녹화 도구와 같은 data/team에 저장한다.
이미 가져온 파일 이름은 건너뛴다. 영상은 지우지 않으므로, 좌표를 확인한 뒤 직접 지운다.
전면 카메라로 찍어도 된다. 좌우가 뒤집혔는지는 단어 영상만으로 알 수 없어서, 사람마다
'오른손만 들었다 내리는' 확인 영상(예: P01_확인_01.mov)을 받는다. 확인 영상에서 뒤집힌 것으로
나오면 그 사람의 영상은 좌우를 되돌려 읽는다. 결과는 data/team/mirror.csv에 남는다.
확인 영상이 없거나 판단할 수 없는 사람의 영상은 가져오지 않는다. 확인 영상과 단어 영상은
같은 기기, 같은 카메라, 같은 설정으로 찍어야 한다.
"""
import argparse
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.extract import joints as J
from src.extract import mp_extract
from src.record.storage import TeamStore, validate_labels
from src.utils import read_csv, write_csv

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi")
NAME_PATTERN = re.compile(r"(P\d{2})_([0-9A-Za-z가-힣]+)_(\d{1,3})")
IMPORT_COLUMNS = ["file", "sample_id", "mirrored"]
MIRROR_COLUMNS = ["person_id", "mirrored"]
MIRRORED, UNKNOWN = "좌우가 뒤집힘", "어느 손을 들었는지 알 수 없음 (오른손만 크게 들었다 내리기)"
MIN_FRAMES = 5
MIN_HAND_RATIO = 0.5   # 손이 잡힌 프레임이 이보다 적으면 알려 줌. 제안값
MIN_FPS = 29.0
LEFT_WRIST, RIGHT_WRIST = 15, 16   # MediaPipe 몸 번호
LEFT_MOVE_RATIO = 1.5  # 왼손목이 오른손목보다 이 배 넘게 움직이면 알려 줌. 제안값
CHECK_WORD = "확인"     # 오른손만 들었다 내리는 확인 영상의 이름
CHECK_RATIO = 2.0      # 확인 영상에서 한쪽 손목이 이 배 넘게 움직여야 판정. 제안값


def parse_name(path):
    """파일 이름 -> (사람 번호, 단어). 아이폰이 한글을 풀어 쓴 이름(NFD)도 합쳐 읽는다."""
    stem = unicodedata.normalize("NFC", Path(path).stem)
    found = NAME_PATTERN.fullmatch(stem)
    if not found:
        raise ValueError("파일 이름은 사람번호_단어_횟수 형식 (예: P01_통장_01)")
    return found.group(1), found.group(2)


def read_video(path, model_path, flip=False):
    """영상 하나 -> (원좌표 (T, 75, 3), fps, (너비, 높이)). flip이면 좌우를 되돌려 읽는다."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("영상을 열지 못함")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not fps > 0:
            raise ValueError(f"fps를 알 수 없음: {fps}")
        raw, size = [], None
        with mp_extract.create_landmarker(model_path) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if flip:
                    frame = np.ascontiguousarray(frame[:, ::-1])
                size = (frame.shape[1], frame.shape[0])
                raw.append(mp_extract.extract_frame(landmarker, frame,
                                                    int(len(raw) * 1000 / fps)))
    finally:
        capture.release()
    if not raw:
        raise ValueError("읽은 프레임이 없음")
    return np.stack(raw), fps, size


def wrist_path(raw, joint):
    """손목이 움직인 거리 (MediaPipe 좌표, 못 찾은 프레임은 뺌)."""
    step = np.linalg.norm(np.diff(raw[:, joint, :2], axis=0), axis=1)
    return float(np.nansum(step))


def check_side(raw):
    """확인 영상(오른손만 움직임) -> "" 정상, MIRRORED 또는 UNKNOWN."""
    left, right = wrist_path(raw, LEFT_WRIST), wrist_path(raw, RIGHT_WRIST)
    if right > CHECK_RATIO * left:
        return ""
    if left > CHECK_RATIO * right:
        return MIRRORED
    return UNKNOWN


def check_quality(raw, fps, size):
    """(저장하지 않을 이유 또는 "", 저장하되 확인할 점 목록)."""
    if len(raw) < MIN_FRAMES:
        return f"너무 짧음 ({len(raw)}프레임)", []
    if not np.isfinite(raw[:, :J.MP_N_POSE, 0]).any():
        return "몸이 한 번도 안 잡힘 (사람이 화면에 있는지, 영상이 누워 있지 않은지 확인)", []
    hands = np.isfinite(raw[:, J.MP_RAW_LEFT_HAND.start:J.MP_RAW_RIGHT_HAND.stop, 0]).any(axis=1)
    if not hands.any():
        return "손이 한 번도 안 잡힘", []
    warnings = []
    if wrist_path(raw, LEFT_WRIST) > LEFT_MOVE_RATIO * wrist_path(raw, RIGHT_WRIST):
        warnings.append("왼손이 더 많이 움직임 (확인 영상과 설정이 같은지, 왼손 사용인지 확인)")
    if size[1] > size[0]:
        warnings.append("세로 영상 (가로 촬영 권장)")
    if fps < MIN_FPS:
        warnings.append(f"{fps:.0f}fps (30fps 이상 권장)")
    if hands.mean() < MIN_HAND_RATIO:
        warnings.append(f"손이 잡힌 프레임 {hands.mean():.0%}")
    return "", warnings


def check_persons(videos, known, model_path, reader, log):
    """확인 영상들 -> ({사람: 뒤집힘 여부}, 실패 목록). known은 전에 확인한 결과."""
    found, failed = defaultdict(set), []
    for path in videos:
        name = unicodedata.normalize("NFC", path.name)
        try:
            person, _ = parse_name(path)
            reason = check_side(reader(path, model_path)[0])
            if reason == UNKNOWN:
                found[person]   # 사람만 기록해 아래에서 전 결과를 지운다
                raise ValueError(reason)
        except (ValueError, OSError) as e:
            failed.append((name, str(e)))
            log(f"[실패] {name}: {e}")
            continue
        found[person].add(reason == MIRRORED)
        log(f"[확인] {name}: " + ("좌우가 뒤집혀 있어 되돌려 읽음" if reason else "좌우 정상"))
    result = dict(known)
    for person, values in found.items():
        if len(values) == 1:
            result[person] = values.pop()
            continue
        result.pop(person, None)
        if values:
            message = "확인 영상끼리 좌우가 다름 (같은 기기, 같은 설정으로 다시 촬영)"
            failed.append((person, message))
            log(f"[실패] {person}: {message}")
    return result, failed


def import_videos(folder, store, words, condition="phone_front",
                  model_path=mp_extract.DEFAULT_MODEL, reader=read_video, log=print):
    """폴더의 영상을 가져온다. (저장 수, 건너뛴 수, 실패 목록)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"영상 폴더가 없음: {folder}")
    videos = sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    if not videos:
        raise ValueError(f"영상이 없음: {folder}")
    record = store.root / "imported.csv"
    done = read_csv(record)[1] if record.is_file() else []
    alive = {r["sample_id"] for r in store.rows()}
    done = [r for r in done if r["sample_id"] in alive]  # 지운 샘플은 다시 가져올 수 있다
    have = {r["file"] for r in done}

    def is_check(path):
        return f"_{CHECK_WORD}_" in unicodedata.normalize("NFC", path.name)

    mirror_path = store.root / "mirror.csv"
    old = read_csv(mirror_path)[1] if mirror_path.is_file() else []
    mirror, failed = check_persons(
        [p for p in videos if is_check(p)],
        {r["person_id"]: r["mirrored"] == "1" for r in old}, model_path, reader, log)
    write_csv(mirror_path, MIRROR_COLUMNS,
              [{"person_id": k, "mirrored": int(v)} for k, v in sorted(mirror.items())])

    saved, skipped = 0, 0
    for path in (p for p in videos if not is_check(p)):
        name = unicodedata.normalize("NFC", path.name)
        if name in have:
            skipped += 1
            continue
        try:
            person, word = parse_name(path)
            if word not in words:
                raise ValueError(f"단어 파일에 없는 단어: {word}")
            if person not in mirror:
                raise ValueError("이 사람의 통과한 확인 영상이 없음")
            validate_labels(person, condition, [word])
            raw, fps, size = reader(path, model_path, mirror[person])
            reason, warnings = check_quality(raw, fps, size)
            if reason:
                raise ValueError(reason)
            row = store.save(raw, fps, size[0], size[1], word, person, condition)
        except (ValueError, OSError) as e:
            failed.append((name, str(e)))
            log(f"[실패] {name}: {e}")
            continue
        done.append({"file": name, "sample_id": row["sample_id"],
                     "mirrored": int(mirror[person])})
        write_csv(record, IMPORT_COLUMNS, done)
        have.add(name)
        saved += 1
        note = f"  확인: {', '.join(warnings)}" if warnings else ""
        turned = ", 좌우 되돌림" if mirror[person] else ""
        log(f"[저장] {name}: {len(raw)}프레임, {fps:.0f}fps, {size[0]}x{size[1]}{turned}{note}")
    return saved, skipped, failed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default="data/team/incoming")
    parser.add_argument("--condition", default="phone_front", help="촬영 조건 (영어 소문자, 숫자, _)")
    parser.add_argument("--words", default="assets/words_candidates.csv")
    parser.add_argument("--out", default="data/team")
    parser.add_argument("--model", default=mp_extract.DEFAULT_MODEL)
    args = parser.parse_args(argv)
    try:
        words = {r["word"] for r in read_csv(args.words)[1]}
        saved, skipped, failed = import_videos(
            args.folder, TeamStore(args.out), words, args.condition, args.model)
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))
    print(f"저장 {saved}개, 이미 있어 건너뜀 {skipped}개, 실패 {len(failed)}개")


if __name__ == "__main__":
    main()
