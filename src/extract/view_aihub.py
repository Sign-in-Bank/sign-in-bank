"""AI Hub 단어가 우리 단어와 같은 수어인지, 좌표를 점과 선으로 재생하며 판정한다.

AI Hub는 영상을 받지 않아서 좌표로 본다. 왼쪽 화면은 AI Hub, 오른쪽 화면은 같은 단어의
말뭉치 좌표(영상으로 '같음' 판정한 것)다. 말뭉치가 없는 단어는 사전 영상하고만 비교한다.

실행 순서
  python -m src.extract.view_aihub candidates      대조할 번호 목록 (판정은 남는다)
  python -m src.extract.view_aihub view            말뭉치가 적은 단어부터 판정
  python -m src.extract.view_aihub view --word 사람  (한 단어만, 판정한 것도 다시)
  python -m src.extract.view_aihub map             '같음'만 data/aihub/aihub_word_map.csv로

영상 창을 클릭한 뒤 누르는 키 (영어 입력 상태)
  y 같음   d 다름   u 애매   n 다음 예시   z 느리게/보통   s 건너뜀   q 끝
AI Hub 예시를 3개(더 적으면 전부) 본 뒤에야 y, d, u가 저장된다.

점과 선만으로는 손 모양과 표정을 다 알 수 없다. 확신이 없으면 u를 누른다.
"""
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.extract import joints as J
from src.extract.aihub_flags import exclude_reason
from src.extract.aihub_keypoints import LABEL_PERSON_ALIAS
from src.extract.read_corpus import substitute_names
from src.utils import CONFIG_PATH, load_config, read_csv, write_csv

CANDIDATES = "data/aihub/step11_candidates.csv"
WORD_MAP = "data/aihub/aihub_word_map.csv"
COLUMNS = ["word", "status", "corpus_clips", "word_id", "aihub_name", "match",
           "aihub_clips", "people", "verdict", "note"]
TARGET_STATUS = ("확정", "확장")
SAME_NAME, SUBSTITUTE, PARTIAL, NONE = "같은 이름", "대체어", "이름 일부", "없음"
VERDICTS = {"y": "같음", "d": "다름", "u": "애매"}
VIEW = "F"           # 정면
MIN_SEEN = 3
MAX_EXAMPLES = 6
PANEL_W, PANEL_H = 640, 720
SHOULDER_PX = 150    # 화면에서의 어깨너비
CENTER = (PANEL_W // 2, 300)  # 두 어깨의 가운데를 둘 자리


# ---------- candidates ----------

def aihub_names(row):
    """word_list.csv 한 줄 -> 그 번호의 이름들 (괄호 설명은 뺀다)."""
    names = [row["name"]]
    for key in ("spelling_variants", "different_names"):
        names += re.split(r"[|;,/]", row.get(key) or "")
    return {cleaned for n in names if (cleaned := re.sub(r"\([^)]*\)", "", n).strip())}


def match_words(words, listing, partial_limit=6):
    """단어마다 (번호, 맞는 방식, word_list 줄). 맞는 것이 없으면 NONE 한 줄."""
    out = []
    for row in words:
        word = row["word"]
        subs = set(substitute_names(row.get("substitutes")))
        found = []
        for item in listing:
            names = aihub_names(item)
            if word in names:
                found.append((SAME_NAME, item))
            elif names & subs:
                found.append((SUBSTITUTE, item))
        taken = {item["word_id"] for _, item in found}
        stem = word[:-1] if word.endswith("다") and len(word) > 2 else word
        if len(stem) >= 2:
            partial = [i for i in listing if i["word_id"] not in taken and stem in i["name"]]
            found += [(PARTIAL, i) for i in partial[:partial_limit]]
        out += [(row, kind, item) for kind, item in found] or [(row, NONE, None)]
    return out


def build_candidates(words, listing, index_rows, number_of, old_rows=()):
    """number_of: AI Hub sample_id -> 단어 번호. 이미 적은 판정과 메모는 남긴다."""
    corpus, clips, people = Counter(), Counter(), defaultdict(set)
    for r in index_rows:
        if r["source"] == "corpus":
            corpus[r["word"]] += 1
        elif r["sample_id"] in number_of:
            clips[number_of[r["sample_id"]]] += 1
            people[number_of[r["sample_id"]]].add(r["person_id"])
    old = {(r["word"], r.get("word_id", "")): r for r in old_rows}
    rows = []
    for word_row, kind, item in match_words(words, listing):
        word, number = word_row["word"], item["word_id"] if item else ""
        kept = old.get((word, number), {})
        rows.append({
            "word": word, "status": word_row["status"], "corpus_clips": corpus[word],
            "word_id": number, "aihub_name": item["name"] if item else "", "match": kind,
            "aihub_clips": clips[number], "people": len(people[number]),
            "verdict": kept.get("verdict") or "", "note": kept.get("note") or "",
        })
    return rows


def select_targets(rows, word=None, partial=False):
    """볼 줄 번호. 말뭉치가 적은 단어부터. word를 주면 판정한 것도 다시 본다."""
    kinds = (SAME_NAME, SUBSTITUTE, PARTIAL) if partial or word else (SAME_NAME, SUBSTITUTE)
    picked = [i for i, r in enumerate(rows)
              if r["match"] in kinds and int(r["aihub_clips"]) > 0
              and (r["word"] == word if word else not r["verdict"])]
    order = {SAME_NAME: 0, SUBSTITUTE: 1, PARTIAL: 2}
    return sorted(picked, key=lambda i: (int(rows[i]["corpus_clips"]), rows[i]["word"],
                                         order[rows[i]["match"]]))


# ---------- map ----------

def build_word_map(rows):
    """'같음'인 줄만 (word_id, word). 한 번호가 두 단어면 오류."""
    mapping = {}
    for r in rows:
        verdict = (r.get("verdict") or "").strip()
        if verdict and verdict not in VERDICTS.values():
            raise ValueError(f"verdict는 {tuple(VERDICTS.values())} 중 하나: {r['word']} {verdict}")
        if verdict != "같음":
            continue
        number, word = r["word_id"], r["word"]
        if not number:
            raise ValueError(f"{word}: 번호가 없는 줄에 '같음'이 있음")
        if mapping.get(number, word) != word:
            raise ValueError(f"한 번호가 두 단어에 있음: {number} -> {mapping[number]}, {word}")
        mapping[number] = word
    return [{"word_id": n, "word": w}
            for n, w in sorted(mapping.items(), key=lambda kv: (kv[1], kv[0]))]


# ---------- 좌표 준비 ----------

def to_screen(kp):
    """픽셀 좌표 (T, 48, 2) -> 어깨 가운데와 어깨너비를 맞춘 화면 좌표. 어깨가 없으면 None."""
    left, right = kp[:, J.LEFT_SHOULDER], kp[:, J.RIGHT_SHOULDER]
    both = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    if not both.any():
        return None
    middle = np.median((left[both] + right[both]) / 2, axis=0)
    width = float(np.median(np.linalg.norm(left[both] - right[both], axis=1)))
    if width <= 0:
        return None
    return (kp - middle) * (SHOULDER_PX / width) + np.array(CENTER)


def window(n_frames, fps, start, end, margin):
    """라벨 구간 [start, end] 앞뒤 margin초까지의 (첫 프레임, 마지막 프레임)."""
    pad = int(round(margin * fps))
    return max(0, start - pad), min(n_frames - 1, end + pad)


def spread_persons(rows, limit=MAX_EXAMPLES):
    """사람이 번갈아 나오게 limit개까지 고른다."""
    by_person = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        by_person[r["person_id"]].append(r)
    queues, out = [by_person[p] for p in sorted(by_person)], []
    while len(out) < limit and any(queues):
        out += [q.pop(0) for q in queues if q][:limit - len(out)]
    return out


class Samples:
    """단어 번호나 단어 이름에서 재생할 예시를 꺼낸다."""

    def __init__(self, index_path, meta_path, labels_path, root, margin):
        self.root, self.margin = Path(root), margin
        self.index = read_csv(index_path)[1]
        self.by_id = {r["sample_id"]: r for r in self.index}
        self.meta = defaultdict(list)
        for r in read_csv(meta_path)[1]:
            self.meta[r["word_id"]].append(r)
        self.labels = {(r["word_id"], r["person_id"], r["view"]): r
                       for r in read_csv(labels_path)[1]}

    def _label(self, meta):
        key = (meta["word_id"], meta["person_id"], meta["view"])
        if key in self.labels:
            return self.labels[key]
        alias = LABEL_PERSON_ALIAS.get(meta["person_id"], meta["person_id"])
        return self.labels[(meta["word_id"], alias, meta["view"])]

    def _load(self, sample_id):
        with np.load(self.root / self.by_id[sample_id]["path"]) as data:
            return data["kp"], float(data["fps"])

    def aihub(self, word_id, view=VIEW):
        """(좌표, fps, 구간 안인지) 목록. 쓰지 않을 샘플은 건너뛴다."""
        rows = [m for m in self.meta.get(word_id, [])
                if m["view"] == view and m["sample_id"] in self.by_id]
        out, seen = [], set()
        for meta in sorted(rows, key=lambda r: r["sample_id"]):
            if len(out) == MAX_EXAMPLES:
                break
            if meta["person_id"] in seen:
                continue
            kp, fps = self._load(meta["sample_id"])
            if exclude_reason(meta, self._label(meta), kp, fps):
                continue
            start, end = int(meta["label_start_frame"]), int(meta["label_end_frame"])
            first, last = window(len(kp), fps, start, end, self.margin)
            screen = to_screen(kp[first:last + 1])
            if screen is None:
                continue
            seen.add(meta["person_id"])
            inside = [start <= i <= end for i in range(first, last + 1)]
            out.append((screen, fps, inside))
        return out

    def corpus(self, word):
        """말뭉치 조각은 앞뒤에 margin초가 붙어 있다."""
        rows = [r for r in self.index if r["source"] == "corpus" and r["word"] == word]
        out = []
        for row in spread_persons(rows):
            kp, fps = self._load(row["sample_id"])
            screen = to_screen(kp)
            if screen is None:
                continue
            pad = int(round(self.margin * fps))
            out.append((screen, fps, [pad <= i < len(kp) - pad for i in range(len(kp))]))
        return out


# ---------- 재생 ----------

def draw_panel(sample, t, title):
    """예시 하나의 t초 시점. sample이 None이면 데이터가 없다는 글만."""
    import cv2

    image = np.full((PANEL_H, PANEL_W, 3), 255, np.uint8)
    cv2.putText(image, title, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    if sample is None:
        cv2.putText(image, "no corpus data", (200, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (120, 120, 120), 2)
        return image
    frames, fps, inside = sample
    i = min(int(t * fps), len(frames) - 1)
    frame = frames[i]

    def point(k):
        if not np.isfinite(frame[k]).all():
            return None
        return tuple(int(v) for v in np.clip(frame[k], -2000, 2000))

    def lines(edges, color):
        for a, b in edges:
            p, q = point(a), point(b)
            if p and q:
                cv2.line(image, p, q, color, 2, cv2.LINE_AA)

    body, left, right = (68, 68, 68), (215, 155, 31), (0, 140, 240)  # BGR
    lines(J.COMMON_ARM_EDGES, body)
    for hand, color, wrist in ((J.LEFT_HAND, left, 4), (J.RIGHT_HAND, right, 5)):
        lines([(hand.start + a, hand.start + b) for a, b in J.HAND_EDGES], color)
        lines([(wrist, hand.start)], (180, 180, 180))
        for k in range(hand.start, hand.stop):
            if point(k):
                cv2.circle(image, point(k), 3, color, -1, cv2.LINE_AA)
    for k in range(6):
        if point(k):
            cv2.circle(image, point(k), 5, body, -1, cv2.LINE_AA)
    # 얼굴 좌표는 없으므로 머리 위치만 흐리게 표시한다
    cv2.circle(image, (CENTER[0], CENTER[1] - 110), 55, (215, 215, 215), 2, cv2.LINE_AA)
    if inside[i]:
        cv2.rectangle(image, (0, 0), (PANEL_W - 1, PANEL_H - 1), (0, 200, 0), 8)
    return image


def play(left, right, titles):
    """키를 누를 때까지 두 예시를 반복 재생하고 누른 키를 돌려준다."""
    import cv2

    length = max(len(s[0]) / s[1] for s in (left, right) if s is not None)
    step, slow = 1 / 30, False
    while True:
        t = 0.0
        while t < length + 0.5:  # 끝에서 잠깐 멈춘다
            panels = [draw_panel(s, t, name) for s, name in zip((left, right), titles)]
            gap = np.zeros((PANEL_H, 4, 3), np.uint8)
            cv2.imshow("aihub viewer", np.hstack([panels[0], gap, panels[1]]))
            key = cv2.waitKey(int(1000 * step * (3 if slow else 1)))
            t += step
            if key == -1:
                continue
            char = chr(key & 0xFF).lower()
            if char == "z":
                slow = not slow
            elif char in "ydunsq":
                return char
        if cv2.getWindowProperty("aihub viewer", cv2.WND_PROP_VISIBLE) < 1:
            return "q"


def judge(rows, targets, samples, save, view=VIEW, player=play):
    for order, i in enumerate(targets, 1):
        row = rows[i]
        ours = samples.aihub(row["word_id"], view)
        if not ours:
            print(f"{row['word']} / {row['word_id']}: 쓸 수 있는 예시가 없어 건너뜀")
            continue
        corpus = samples.corpus(row["word"])
        print(f"\n[{order}/{len(targets)}] 단어 '{row['word']}'  AI Hub {row['word_id']} "
              f"'{row['aihub_name']}' ({row['match']}, 말뭉치 {row['corpus_clips']}개)")
        others = [f"{r['word_id']}({r['aihub_name']})={r['verdict']}" for r in rows
                  if r["word"] == row["word"] and r["verdict"] and r is not row]
        if others:
            print(f"  이 단어의 다른 판정: {', '.join(others)}")
        taken = [r["word"] for r in rows
                 if r["word_id"] == row["word_id"] and r["verdict"] == "같음" and r is not row]
        if taken:
            print(f"  주의: 이 번호는 이미 '{taken[0]}'에서 같음. 여기서 y를 누르면 map이 멈춤")
        print(f"  한국수어사전(https://sldict.korean.go.kr)에서 '{row['word']}' 검색해 비교")
        if not corpus:
            print("  말뭉치 좌표가 없는 단어: 사전 영상하고만 비교")
        need, seen, n = min(MIN_SEEN, len(ours)), set(), 0
        while True:
            seen.add(n % len(ours))
            keys = ("y 같음, d 다름, u 애매, " if len(seen) >= need
                    else f"판정하려면 n으로 {need - len(seen)}개 더, ")
            print(f"  예시 {n % len(ours) + 1}/{len(ours)} ({keys}n 다음, z 느리게, s 건너뜀, q 끝)")
            titles = (f"AI Hub {n % len(ours) + 1}/{len(ours)}  [{order}/{len(targets)}]",
                      f"corpus {n % len(corpus) + 1}/{len(corpus)}" if corpus else "corpus")
            pair = (ours[n % len(ours)], corpus[n % len(corpus)] if corpus else None)
            key = player(*pair, titles)
            while key in VERDICTS and len(seen) < need:
                print(f"  아직 저장하지 않음. 예시를 {need}개 본 뒤 판정 (n: 다음 예시)")
                key = player(*pair, titles)
            if key == "n":
                n += 1
                continue
            break
        if key == "q":
            return
        if key in VERDICTS:
            row["verdict"] = VERDICTS[key]
            save(rows)
            print(f"  저장: {row['verdict']}")


# ---------- 명령 ----------

def read_rows_if_exists(path):
    return read_csv(path)[1] if Path(path).is_file() else []


def cmd_candidates(args):
    words = [r for r in read_csv(args.words)[1] if r["status"] in TARGET_STATUS]
    number_of = {r["sample_id"]: r["word_id"] for r in read_csv(args.meta)[1]}
    rows = build_candidates(words, read_csv(args.word_list)[1], read_csv(args.index)[1],
                            number_of, read_rows_if_exists(args.candidates))
    write_csv(args.candidates, COLUMNS, rows)
    best = {}
    for r in rows:
        order = (SAME_NAME, SUBSTITUTE, PARTIAL, NONE)
        old = best.get(r["word"])
        if old is None or order.index(r["match"]) < order.index(old):
            best[r["word"]] = r["match"]
    print(f"단어 {len(words)}개: {dict(Counter(best.values()))}")
    print(f"대조할 줄(같은 이름, 대체어) {len(select_targets(rows))}개 -> {args.candidates}")


def cmd_view(args):
    rows = read_csv(args.candidates)[1]
    targets = select_targets(rows, args.word, args.partial)
    if not targets:
        print("볼 것이 없음")
        return
    print("가장 중요한 것은 사전 영상과의 비교다. 점과 선으로 확신이 없으면 u.")
    samples = Samples(args.index, args.meta, args.labels, args.root,
                      load_config(args.config)["margin_sec"])

    def save(changed):
        try:
            write_csv(args.candidates, COLUMNS, changed)
        except PermissionError:
            input("  저장 실패: CSV가 엑셀에서 열려 있으면 닫고 Enter")
            write_csv(args.candidates, COLUMNS, changed)

    try:
        judge(rows, targets, samples, save, args.view)
    finally:
        import cv2

        cv2.destroyAllWindows()
    print(f"\n남은 미판정: {len(select_targets(rows, None, args.partial))}개")


def cmd_map(args):
    rows = read_csv(args.candidates)[1]
    mapping = build_word_map(rows)
    write_csv(args.out, ["word_id", "word"], mapping)
    verdicts = Counter(r["verdict"] or "미판정" for r in rows if r["word_id"])
    print(f"판정: {dict(verdicts)}")
    print(f"{args.out}: {len(mapping)}줄 (단어 {len({m['word'] for m in mapping})}개)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("candidates", "view", "map"))
    parser.add_argument("--candidates", default=CANDIDATES)
    parser.add_argument("--words", default="assets/words_candidates.csv")
    parser.add_argument("--word-list", default="data/aihub/word_list.csv")
    parser.add_argument("--labels", default="data/aihub/word_labels.csv")
    parser.add_argument("--index", default="data/keypoints/index.csv")
    parser.add_argument("--meta", default="data/keypoints/aihub/meta.csv")
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--word", help="view: 이 단어만 (판정한 것도 다시)")
    parser.add_argument("--partial", action="store_true", help="view: 이름 일부만 맞는 번호도")
    parser.add_argument("--view", default=VIEW, choices=tuple("DFLRU"), help="카메라 방향")
    parser.add_argument("--out", default=WORD_MAP, help="map의 결과")
    args = parser.parse_args(argv)
    try:
        {"candidates": cmd_candidates, "view": cmd_view, "map": cmd_map}[args.command](args)
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
