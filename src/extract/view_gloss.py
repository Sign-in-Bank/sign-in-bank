"""글로스 구간을 이 PC에서 재생하며 같은 수어인지 판정한다.

실행 예
  python -m src.extract.view_gloss --zip "data/raw/corpus/..._FI_BP.zip" "E:/..._FI_MB.zip"
  python -m src.extract.view_gloss --zip ... --word 카드     (한 단어만, 판정한 것도 다시)
  python -m src.extract.view_gloss --zip ... --words data/corpus/words_plan.csv --max-priority 1

예시를 3개(더 적으면 전부) 본 뒤에야 y, d, u가 저장된다.

영상 창을 클릭한 뒤 누르는 키
  y 같음   d 다름   u 애매   n 다음 예시(다른 영상)   z 느리게/보통
  s 판정 없이 다음 글로스   q 끝내기
판정은 누를 때마다 저장한다. 잘라낸 영상은 만들지 않고, 꺼낸 영상은 끝날 때 지운다.
영상 장면은 말뭉치 원본이므로 화면 녹화나 캡처를 남기거나 보내지 않는다.
"""
import argparse
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

from src.extract.read_corpus import CANDIDATE_COLUMNS, file_code
from src.utils import read_csv, write_csv

TEMP_DIR = Path("data/raw/corpus/_view")
KEY_VERDICTS = {"y": "같음", "d": "다름", "u": "애매"}
VIEW_MARGIN = 0.3   # 앞뒤로 더 보여 주는 시간(초). 구간표의 margin_sec와는 별개
MIN_SEEN = 3        # 판정하기 전에 봐야 하는 예시 수 (예시가 더 적으면 전부)
GUIDE = """판정은 방금 본 예시 하나가 아니라 그 글로스의 모든 구간에 적용됩니다.
  y: 본 예시가 모두 사전과 같은 동작
  d: 본 예시가 모두 다른 동작
  u: 같은 것과 다른 것이 섞였거나, 확신이 없음"""


def pick_samples(gloss_rows, gloss, limit=6):
    """그 글로스의 strong 구간을 사람이 번갈아 나오게 고른다. strong이 없으면 weak."""
    rows = [r for r in gloss_rows if r["gloss"] == gloss]
    rows = [r for r in rows if r["hand"] == "strong"] or rows
    by_person = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["sentence_id"], float(r["start_sec"]))):
        by_person[r["person_id"]].append(r)
    picked = []
    queues = [by_person[p] for p in sorted(by_person, key=lambda p: -len(by_person[p]))]
    while len(picked) < limit and any(queues):
        for queue in queues:
            if queue and len(picked) < limit:
                picked.append(queue.pop(0))
    return picked


def frame_range(start_sec, end_sec, fps, margin=VIEW_MARGIN):
    """보여 줄 (첫 프레임, 마지막 프레임 다음) 번호."""
    first = max(0, int((start_sec - margin) * fps))
    return first, max(first + 1, int((end_sec + margin) * fps) + 1)


class ZipSet:
    """여러 zip에서 영상 하나를 찾아 임시 파일로 꺼낸다."""

    def __init__(self, paths):
        self.zips = [zipfile.ZipFile(p) for p in paths]
        self.where = {name: z for z in self.zips for name in z.namelist()}

    def extract(self, member, target):
        if member not in self.where:
            raise FileNotFoundError(f"zip에 영상이 없음 ({file_code(member)} zip도 --zip에 넣기)")
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.where[member].open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)

    def close(self):
        for z in self.zips:
            z.close()


def load_frames(path, start_sec, end_sec, width=960):
    """구간의 프레임을 줄여서 읽는다. 탐색(seek) 오차를 피하려고 처음부터 차례로 읽는다."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        first, stop = frame_range(start_sec, end_sec, fps)
        frames = []
        for index in range(stop):
            if not capture.grab():
                break
            if index >= first:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                scale = width / frame.shape[1]
                inside = start_sec <= index / fps <= end_sec
                frames.append((cv2.resize(frame, None, fx=scale, fy=scale), inside))
        return frames, fps
    finally:
        capture.release()


def play(frames, fps, caption, keys="ydunsq"):
    """키를 누를 때까지 반복 재생하고 keys 중 누른 키를 돌려준다. 초록 테두리 = 단어 구간."""
    import cv2

    slow = False
    while True:
        for frame, inside in frames:
            shown = frame.copy()
            if inside:
                cv2.rectangle(shown, (0, 0), (shown.shape[1] - 1, shown.shape[0] - 1),
                              (0, 200, 0), 8)
            # OpenCV 글자 출력은 한글을 못 쓴다. 단어와 글로스는 터미널에 적는다.
            cv2.putText(shown, caption, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            cv2.imshow("gloss viewer", shown)
            key = cv2.waitKey(int(1000 / fps * (3 if slow else 1)))
            if key == -1:
                continue
            char = chr(key & 0xFF).lower()
            if char == "z":
                slow = not slow
            elif char in keys:
                return char
        if cv2.waitKey(500) != -1:  # 반복 사이에 잠깐 멈춤
            continue
        if cv2.getWindowProperty("gloss viewer", cv2.WND_PROP_VISIBLE) < 1:
            return "q"


def judge(candidates, gloss_rows, zips, save, targets):
    """targets(후보 줄 번호)를 차례로 보여 주고 판정을 저장한다."""
    for order, i in enumerate(targets, 1):
        row = candidates[i]
        samples = pick_samples(gloss_rows, row["gloss"])
        if not samples:
            print(f"{row['word']} / {row['gloss']}: 구간이 없어 건너뜀")
            continue
        print(f"\n[{order}/{len(targets)}] 단어 '{row['word']}'  글로스 '{row['gloss']}' "
              f"({row['match']}, {row['count']}회, {row['signers']}명)")
        same_word = [f"{r['gloss']}={r['verdict']}" for r in candidates
                     if r["word"] == row["word"] and r["verdict"] and r is not row]
        if same_word:
            print(f"  이 단어의 다른 판정: {', '.join(same_word)}")
        print(f"  한국수어사전(https://sldict.korean.go.kr)에서 '{row['word']}' 검색해 비교")
        n = 0
        need = min(MIN_SEEN, len(samples))
        seen = set()
        while True:
            sample = samples[n % len(samples)]
            video = TEMP_DIR / "view.mp4"
            zips.extract(sample["video_path"], video)
            frames, fps = load_frames(video, float(sample["start_sec"]), float(sample["end_sec"]))
            if not frames:
                raise ValueError("영상에서 구간을 읽지 못함")
            seen.add(n % len(samples))
            keys = ("y 같음, d 다름, u 애매, " if len(seen) >= need
                    else f"판정하려면 n으로 {need - len(seen)}개 더, ")
            print(f"  예시 {n % len(samples) + 1}/{len(samples)} "
                  f"({keys}n 다른 예시, z 느리게, s 건너뜀, q 끝)")
            key = play(frames, fps, f"{order}/{len(targets)}  sample {n % len(samples) + 1}")
            while key in KEY_VERDICTS and len(seen) < need:
                print(f"  아직 저장하지 않음. 예시를 {need}개 본 뒤 판정 (n: 다음 예시)")
                key = play(frames, fps, f"{order}/{len(targets)}  sample {n % len(samples) + 1}")
            if key == "n":
                n += 1
                continue
            break
        if key == "q":
            return
        if key in KEY_VERDICTS:
            row["verdict"] = KEY_VERDICTS[key]
            save(candidates)
            print(f"  저장: {row['verdict']}")


def select_targets(candidates, word=None, min_count=1):
    """볼 줄 번호. word를 주면 판정한 것도 다시 보고, 아니면 판정하지 않은 것만."""
    return [i for i, r in enumerate(candidates)
            if r["gloss"] and (r["word"] == word if word else not r["verdict"])
            and int(r["count"]) + int(r["weak_only"]) >= min_count]


def order_by_priority(targets, candidates, word_rows, max_priority=None):
    """단어 파일의 priority가 작은 단어부터, 같은 순위는 단어 파일 순서대로.

    max_priority를 주면 그 순위까지만 남긴다.
    """
    rank = {r["word"]: (int(r.get("priority") or 99), n) for n, r in enumerate(word_rows)}
    last = (99, len(word_rows))
    if max_priority is not None:
        targets = [i for i in targets
                   if rank.get(candidates[i]["word"], last)[0] <= max_priority]
    return sorted(targets, key=lambda i: rank.get(candidates[i]["word"], last))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", nargs="+", required=True)
    parser.add_argument("--candidates", default="data/corpus/gloss_candidates.csv")
    parser.add_argument("--glosses", default="data/corpus/glosses.csv")
    parser.add_argument("--words", default="assets/words_candidates.csv")
    parser.add_argument("--word", help="이 단어만 보기")
    parser.add_argument("--max-priority", type=int, help="단어 파일의 priority가 이 값 이하인 단어만")
    parser.add_argument("--min-count", type=int, default=1, help="이 횟수 이상 나온 글로스만")
    args = parser.parse_args(argv)
    try:
        candidates = read_csv(args.candidates)[1]
        gloss_rows = read_csv(args.glosses)[1]
        word_rows = read_csv(args.words)[1]
        zips = ZipSet(args.zip)
    except (FileNotFoundError, zipfile.BadZipFile) as e:
        parser.error(str(e))

    def save(rows):
        try:
            write_csv(args.candidates, CANDIDATE_COLUMNS, rows)
        except PermissionError:
            input("  저장 실패: CSV가 엑셀에서 열려 있으면 닫고 Enter")
            write_csv(args.candidates, CANDIDATE_COLUMNS, rows)

    targets = order_by_priority(
        select_targets(candidates, args.word, args.min_count), candidates, word_rows,
        args.max_priority)
    if not targets:
        print("볼 글로스가 없음")
        return
    print(GUIDE)
    try:
        judge(candidates, gloss_rows, zips, save, targets)
    finally:
        import cv2

        cv2.destroyAllWindows()
        zips.close()
        shutil.rmtree(TEMP_DIR, ignore_errors=True)
    left = len(order_by_priority(select_targets(candidates, None, args.min_count),
                                 candidates, word_rows, args.max_priority))
    print(f"\n남은 미판정 글로스: {left}개")


if __name__ == "__main__":
    main()
