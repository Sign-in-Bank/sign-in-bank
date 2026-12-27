"""자른 구간을 무작위로 골라 원본 영상에 저장한 좌표를 겹쳐 보며 확인한다.

실행 예
  python -m src.extract.check_segments --zip "data/raw/corpus/..._FI_BP.zip" "E:/..._FI_MB.zip"
  python -m src.extract.check_segments --zip ... --list   (고른 구간만 보고 영상은 열지 않음)
  python -m src.extract.check_segments --zip ... --redo   (판정한 것도 다시)

파일마다 --per-file개를 고른다. 30fps 안팎이 아닌 영상의 구간이 있으면 하나 이상 넣는다.
영상 창을 클릭한 뒤 누르는 키
  y 맞음   t 시간/수어가 이상   k 좌표가 이상   b 둘 다 이상   u 애매
  z 느리게/보통   o 좌표 숨기기/보이기   스페이스 멈춤/재생 (멈춘 동안 . 다음 프레임)
  s 건너뜀   q 끝내기
결과는 data/corpus/segment_check.csv에 누를 때마다 저장한다. 잘라낸 영상은 만들지 않고,
꺼낸 영상은 끝날 때 지운다. 영상 장면은 말뭉치 원본이므로 녹화나 캡처를 남기거나 보내지 않는다.
"""
import argparse
import math
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.extract import joints as J
from src.extract.read_corpus import file_code
from src.extract.view_gloss import TEMP_DIR, ZipSet
from src.utils import load_config, read_csv, write_csv

RESULT_COLUMNS = ["sample_id", "file", "word", "gloss", "fps", "verdict"]
KEY_VERDICTS = {"y": "맞음", "t": "시간/수어 이상", "k": "좌표 이상", "b": "둘 다 이상", "u": "애매"}
EXTRA_SEC = 0.5     # 자른 구간 앞뒤로 더 보여 주는 시간(초)
WINDOW = "segment check"
# OpenCV 색은 BGR. 관절 그림과 같이 왼손 파랑, 오른손 주황, 팔 흰색
LEFT, RIGHT, BODY = (215, 155, 31), (0, 140, 240), (235, 235, 235)
CLIP, WORD = (0, 220, 255), (0, 200, 0)   # 노랑 = 저장한 구간, 초록 = 라벨의 단어 시간


def is_usual_fps(fps):
    return 29.0 <= fps <= 31.0


def clip_fps(root, row):
    with np.load(Path(root) / row["path"]) as data:
        return float(data["fps"])


def pick_checks(rows, per_file, fps_of, seed=42):
    """rows(segments.csv 중 자른 것) -> 파일마다 per_file개. fps가 다른 구간을 하나는 넣는다."""
    groups = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        groups[file_code(r["video_path"])].append(r)
    rng = random.Random(seed)
    picked = {code: rng.sample(group, min(per_file, len(group)))
              for code, group in sorted(groups.items())}
    if all(is_usual_fps(fps_of(r)) for group in picked.values() for r in group):
        for code in picked:
            unusual = [r for r in groups[code] if not is_usual_fps(fps_of(r))]
            if unusual:
                picked[code][-1] = rng.choice(unusual)
                break
    return [r for group in picked.values() for r in group]


def view_plan(start_sec, end_sec, fps, n_clip, margin, extra=EXTRA_SEC):
    """(보여 줄 첫 프레임, 끝 다음, 자른 구간 첫 프레임, 단어 시작 초, 단어 끝 초).

    자른 구간의 첫 프레임 계산은 corpus_cut.slice_segment와 같다.
    start_sec이 0이면 여유가 잘렸을 수 있어 단어 시작을 0으로 둔다.
    """
    clip_first = max(0, math.floor(start_sec * fps))
    first = max(0, clip_first - round(extra * fps))
    stop = clip_first + n_clip + round(extra * fps)
    word_start = start_sec + margin if start_sec > 0 else 0.0
    return first, stop, clip_first, word_start, end_sec - margin


def draw_overlay(image, points):
    """points (48, 2): image 크기에 맞춘 픽셀 좌표. 없는 점(NaN)은 그리지 않는다."""
    import cv2

    def at(i):
        return (int(round(float(points[i, 0]))), int(round(float(points[i, 1]))))

    seen = np.isfinite(points).all(axis=1)
    groups = [(J.COMMON_ARM_EDGES, BODY, range(6))]
    for hand, color in ((J.LEFT_HAND, LEFT), (J.RIGHT_HAND, RIGHT)):
        edges = [(hand.start + a, hand.start + b) for a, b in J.HAND_EDGES]
        groups.append((edges, color, range(J.N_JOINTS)[hand]))
    for edges, color, dots in groups:
        for a, b in edges:
            if seen[a] and seen[b]:
                cv2.line(image, at(a), at(b), color, 1, cv2.LINE_AA)
        for i in dots:
            if seen[i]:
                cv2.circle(image, at(i), 2, color, -1, cv2.LINE_AA)


def load_view(video, kp, fps, start_sec, end_sec, margin, width=1280):
    """[(원본 화면, 좌표를 겹친 화면, 저장 구간인지, 단어 시간인지)]. 처음부터 차례로 읽는다."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        first, stop, clip_first, word_start, word_end = view_plan(
            start_sec, end_sec, fps, len(kp), margin)
        frames, clip_read = [], 0
        for index in range(stop):
            if not capture.grab():
                break
            if index < first:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                break
            scale = width / frame.shape[1]
            plain = cv2.resize(frame, None, fx=scale, fy=scale)
            drawn, k = plain.copy(), index - clip_first
            in_clip = 0 <= k < len(kp)
            if in_clip:
                draw_overlay(drawn, kp[k] * scale)
                clip_read += 1
            frames.append((plain, drawn, in_clip, word_start <= index / fps <= word_end))
        if clip_read != len(kp):
            raise ValueError(f"저장한 {len(kp)}프레임 중 영상에서 {clip_read}프레임만 읽음")
        return frames
    finally:
        capture.release()


def play(frames, fps, caption):
    """판정 키를 누를 때까지 반복 재생하고 누른 키를 돌려준다."""
    import cv2

    slow = paused = False
    overlay, i = True, 0
    while True:
        plain, drawn, in_clip, in_word = frames[i]
        shown = (drawn if overlay else plain).copy()
        if in_clip:
            cv2.rectangle(shown, (0, 0), (shown.shape[1] - 1, shown.shape[0] - 1),
                          WORD if in_word else CLIP, 10)
        cv2.putText(shown, f"{caption}  frame {i + 1}/{len(frames)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(WINDOW, shown)
        wait = 100 if paused else int(1000 / fps * (4 if slow else 1))
        key = cv2.waitKey(max(1, wait))
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "q"
        char = chr(key & 0xFF).lower() if key != -1 else ""
        if char == "z":
            slow = not slow
        elif char == "o":
            overlay = not overlay
        elif char == " ":
            paused = not paused
        elif char == "." and paused:
            i = (i + 1) % len(frames)
        elif char and char in "ytkbusq":
            return char
        if not paused:
            i = (i + 1) % len(frames)
            if i == 0:
                cv2.waitKey(400)   # 반복 사이에 잠깐 멈춤


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", nargs="+", required=True)
    parser.add_argument("--segments", default="data/corpus/segments.csv")
    parser.add_argument("--index", default="data/keypoints/index.csv")
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/preprocess.yaml")
    parser.add_argument("--out", default="data/corpus/segment_check.csv")
    parser.add_argument("--per-file", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--list", action="store_true", help="고른 구간만 출력")
    parser.add_argument("--redo", action="store_true", help="판정한 구간도 다시")
    args = parser.parse_args(argv)
    try:
        margin = load_config(args.config)["margin_sec"]
        clips = {r["sample_id"]: r for r in read_csv(args.index)[1] if r["source"] == "corpus"}
        rows = [r for r in read_csv(args.segments)[1] if r["sample_id"] in clips]
        done = ({r["sample_id"]: r for r in read_csv(args.out)[1]}
                if Path(args.out).is_file() else {})
        if not rows:
            raise ValueError("자른 말뭉치 구간이 없음 (extract_corpus cut을 먼저 실행)")
        picked = pick_checks(rows, args.per_file,
                             lambda r: clip_fps(args.root, clips[r["sample_id"]]), args.seed)
        zips = ZipSet(args.zip)
    except (FileNotFoundError, ValueError, zipfile.BadZipFile) as e:
        parser.error(str(e))

    for n, r in enumerate(picked, 1):
        fps = clip_fps(args.root, clips[r["sample_id"]])
        old = done.get(r["sample_id"], {}).get("verdict", "")
        print(f"  {n:2d}. {file_code(r['video_path'])}  단어 '{r['word']}'  "
              f"글로스 '{r['gloss']}'  fps {fps:.2f}  {old}")
    if args.list:
        zips.close()
        return

    print("\n초록 테두리 = 라벨의 단어 시간, 노랑 = 저장한 앞뒤 여유, 테두리 없음 = 저장 안 한 부분")
    print("볼 것: (1) 초록일 때 그 단어의 수어를 하는가  (2) 점과 선이 팔과 손을 따라가는가")
    print("키: y 맞음, t 시간/수어 이상, k 좌표 이상, b 둘 다 이상, u 애매")
    print("    z 느리게, o 좌표 끄기, 스페이스 멈춤(. 한 프레임), s 건너뜀, q 끝")
    try:
        for n, r in enumerate(picked, 1):
            sid = r["sample_id"]
            if sid in done and not args.redo:
                continue
            with np.load(Path(args.root) / clips[sid]["path"]) as data:
                kp, fps = data["kp"], float(data["fps"])
            video = TEMP_DIR / "check.mp4"
            zips.extract(r["video_path"], video)
            frames = load_view(video, kp, fps, float(r["start_sec"]), float(r["end_sec"]), margin)
            print(f"\n[{n}/{len(picked)}] 단어 '{r['word']}'  글로스 '{r['gloss']}'")
            key = play(frames, fps, f"{n}/{len(picked)}")
            if key == "q":
                break
            if key in KEY_VERDICTS:
                done[sid] = {"sample_id": sid, "file": file_code(r["video_path"]),
                             "word": r["word"], "gloss": r["gloss"], "fps": f"{fps:.2f}",
                             "verdict": KEY_VERDICTS[key]}
                write_csv(args.out, RESULT_COLUMNS, list(done.values()))
                print(f"  저장: {KEY_VERDICTS[key]}")
    finally:
        import cv2

        cv2.destroyAllWindows()
        zips.close()
        shutil.rmtree(TEMP_DIR, ignore_errors=True)
    judged = [done[r["sample_id"]]["verdict"] for r in picked if r["sample_id"] in done]
    print(f"\n판정 {len(judged)}/{len(picked)}개: " +
          ", ".join(f"{v} {judged.count(v)}" for v in KEY_VERDICTS.values() if v in judged))


if __name__ == "__main__":
    main()
