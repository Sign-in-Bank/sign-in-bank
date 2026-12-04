"""라벨 하나를 통째로 판정하지 않고, 구간을 하나씩 보며 '같음'인 것만 고른다.

실행 예
  python -m src.extract.view_segments --word 통장 --gloss 펴다1 적금1 --zip "data/raw/corpus/..._FI_IN.zip"
  python -m src.extract.view_segments --word 통장 --gloss 펴다1 적금1        (영상 없이 좌표로)
  python -m src.extract.view_segments --word 통장 --summary                  (지금까지의 판정 수)

--zip에 영상이 있는 구간은 영상으로, 없는 구간은 문장 좌표를 점과 선으로 재생한다.
--files IN BP MB로 말뭉치 파일을 골라 볼 수 있다.
영상 창을 클릭한 뒤 누르는 키
  y 같음   d 다름   u 애매   b 직전 판정 취소   z 느리게/보통   s 건너뜀   q 끝내기
판정은 누를 때마다 data/corpus/segment_picks.csv에 저장한다. '같음'인 구간만
read_corpus segments가 구간표에 넣는다. 보지 않은 구간은 넣지 않는다.
영상 장면은 말뭉치 원본이므로 화면 녹화나 캡처를 남기거나 보내지 않는다.
"""
import argparse
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.extract.read_corpus import (PICK_COLUMNS, PICKS_PATH, file_code, numbered_segments,
                                     read_rows_if_exists)
from src.extract.view_aihub import draw_panel, to_screen
from src.extract.view_gloss import (KEY_VERDICTS, TEMP_DIR, VIEW_MARGIN, ZipSet, frame_range,
                                    load_frames, play)
from src.utils import read_csv, write_csv

KEYS = "ydubsq"
VIDEO, SKELETON = "영상", "좌표"
GUIDE = """판정은 지금 보는 구간 하나에만 적용됩니다.
  y: 사전과 손 개수, 위치, 움직임, 손 모양이 모두 같음 (속도 차이는 허용)
  d: 다름
  u: 확신이 없음
초록 테두리 = 라벨의 단어 시간. 좌표로 볼 때는 표정과 입 모양을 확인할 수 없습니다."""


def short_code(video_path):
    """영상 경로 -> IN, BP, MB."""
    return file_code(video_path).rsplit("_", 1)[-1]


def order_segments(rows, seed=42):
    """(글로스, 사람)이 번갈아 나오게 늘어놓는다. 한 사람 안에서는 섞는다."""
    groups = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        groups[(r["gloss"], r["person_id"])].append(r)
    rng = random.Random(seed)
    queues = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        queues.append(groups[key])
    out = []
    while any(queues):
        out += [q.pop() for q in queues if q]
    return out


def select_segments(gloss_rows, glosses, map_rows, picks, word, files=None, seed=42):
    """아직 판정하지 않은 구간. 이미 대응표에 있는 글로스는 받지 않는다."""
    mapped = {r["gloss"]: r["word"] for r in map_rows}
    taken = [g for g in glosses if g in mapped]
    if taken:
        raise ValueError("이미 대응표에 있는 글로스: "
                         + ", ".join(f"{g}({mapped[g]})" for g in taken))
    done = {p["sample_id"] for p in picks
            if p["word"] == word or p["verdict"] == "같음"}
    rows = [dict(r, sample_id=sample_id) for sample_id, r in numbered_segments(gloss_rows)
            if r["gloss"] in glosses and sample_id not in done
            and (not files or short_code(r["video_path"]) in files)]
    return order_segments(rows, seed)


def same_count(picks, word):
    return sum(p["word"] == word and p["verdict"] == "같음" for p in picks)


def summary(picks, word):
    """사람과 글로스마다 판정 수를 글로 만든다."""
    mine = [p for p in picks if p["word"] == word]
    if not mine:
        return f"'{word}': 판정한 구간 없음"
    lines = [f"'{word}': 같음 {same_count(picks, word)} / 본 구간 {len(mine)}"]
    groups = defaultdict(Counter)
    for p in mine:
        groups[(p["gloss"], p["person_id"])][p["verdict"]] += 1
    for (gloss, person), c in sorted(groups.items()):
        lines.append(f"  {gloss} {person}: 같음 {c['같음']}, 다름 {c['다름']}, 애매 {c['애매']}")
    return "\n".join(lines)


class Player:
    """구간 하나를 영상이나 좌표로 재생하고 누른 키를 돌려준다."""

    def __init__(self, zips, sentence_dir):
        self.zips = zips
        self.sentence_dir = Path(sentence_dir)

    def source(self, row):
        if self.zips and row["video_path"] in self.zips.where:
            return VIDEO
        if (self.sentence_dir / f"{row['sentence_id']}.npz").is_file():
            return SKELETON
        return ""

    def __call__(self, row, caption):
        start, end = float(row["start_sec"]), float(row["end_sec"])
        if self.source(row) == VIDEO:
            video = TEMP_DIR / "view.mp4"
            self.zips.extract(row["video_path"], video)
            frames, fps = load_frames(video, start, end)
        else:
            frames, fps = skeleton_frames(
                self.sentence_dir / f"{row['sentence_id']}.npz", start, end)
        if not frames:
            return "s"
        return play(frames, fps, caption, KEYS)


def skeleton_frames(path, start_sec, end_sec):
    """문장 좌표에서 구간을 꺼내 그린 [(그림, 단어 시간 안인지)]와 fps."""
    with np.load(path) as data:
        kp, fps = data["kp"], float(data["fps"])
    first, stop = frame_range(start_sec, end_sec, fps, VIEW_MARGIN)
    part = kp[first:stop]
    screen = to_screen(part) if len(part) else None
    if screen is None:
        return [], fps
    inside = [start_sec <= i / fps <= end_sec for i in range(first, first + len(part))]
    # 글자와 초록 테두리는 play가 그리므로 여기서는 테두리 없이 그린다
    plain = (screen, fps, [False] * len(part))
    return [(draw_panel(plain, (i + 0.5) / fps, ""), inside[i])
            for i in range(len(part))], fps


def judge(segments, picks, word, target, save, player):
    """같음이 target개가 될 때까지 구간을 차례로 보여 준다."""
    history, i = [], 0
    while i < len(segments) and same_count(picks, word) < target:
        row = segments[i]
        source = player.source(row)
        if not source:
            i += 1
            continue
        print(f"[같음 {same_count(picks, word)}/{target}] {row['gloss']} {row['person_id']} "
              f"{short_code(row['video_path'])} ({source})  y d u, b 취소, z 느리게, s 건너뜀, q 끝")
        key = player(row, f"{short_code(row['video_path'])}  {same_count(picks, word)}/{target}")
        if key == "q":
            return
        if key == "b":
            if not history:
                print("  취소할 판정이 없음")
                continue
            i, sample_id = history.pop()
            picks[:] = [p for p in picks
                        if not (p["sample_id"] == sample_id and p["word"] == word)]
            save(picks)
            print("  직전 판정을 지웠음")
            continue
        if key in KEY_VERDICTS:
            picks.append({"sample_id": row["sample_id"], "word": word, "gloss": row["gloss"],
                          "person_id": row["person_id"], "source": source,
                          "verdict": KEY_VERDICTS[key]})
            save(picks)
            history.append((i, row["sample_id"]))
        i += 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--word", required=True)
    parser.add_argument("--gloss", nargs="+", help="구간을 볼 글로스")
    parser.add_argument("--zip", nargs="+", default=[], help="영상이 든 zip (없으면 좌표로 재생)")
    parser.add_argument("--files", nargs="+", choices=["IN", "BP", "MB"], help="볼 말뭉치 파일")
    parser.add_argument("--target", type=int, default=100, help="같음이 이만큼이면 끝")
    parser.add_argument("--summary", action="store_true", help="판정 수만 보기")
    parser.add_argument("--glosses", default="data/corpus/glosses.csv")
    parser.add_argument("--map", default="assets/gloss_map.csv")
    parser.add_argument("--words", default="assets/words_candidates.csv")
    parser.add_argument("--picks", default=PICKS_PATH)
    parser.add_argument("--sentences", default="data/corpus/sentences")
    args = parser.parse_args(argv)
    try:
        picks = read_rows_if_exists(args.picks)
        if args.summary:
            print(summary(picks, args.word))
            return
        if not args.gloss:
            parser.error("--gloss가 필요함")
        if args.word not in {r["word"] for r in read_csv(args.words)[1]}:
            parser.error(f"단어 파일에 없는 단어: {args.word}")
        segments = select_segments(read_csv(args.glosses)[1], args.gloss, read_csv(args.map)[1],
                                   picks, args.word, args.files)
        zips = ZipSet(args.zip) if args.zip else None
    except (ValueError, FileNotFoundError, zipfile.BadZipFile) as e:
        parser.error(str(e))
    player = Player(zips, args.sentences)
    # 영상을 줬으면 영상으로 볼 수 있는 구간을 먼저 보여 준다
    segments.sort(key=lambda r: player.source(r) != VIDEO)
    if not segments:
        print("볼 구간이 없음")
        return

    def save(rows):
        try:
            write_csv(args.picks, PICK_COLUMNS, rows)
        except PermissionError:
            input("  저장 실패: CSV가 엑셀에서 열려 있으면 닫고 Enter")
            write_csv(args.picks, PICK_COLUMNS, rows)

    print(GUIDE)
    print(f"한국수어사전(https://sldict.korean.go.kr)에서 '{args.word}' 검색해 비교")
    print(f"남은 구간 {len(segments)}개, 목표 같음 {args.target}개")
    try:
        judge(segments, picks, args.word, args.target, save, player)
    finally:
        import cv2

        cv2.destroyAllWindows()
        if zips:
            zips.close()
        shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print(summary(picks, args.word))


if __name__ == "__main__":
    main()
