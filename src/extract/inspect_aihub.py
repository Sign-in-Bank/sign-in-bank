"""AI Hub 키포인트 zip의 구조만 확인한다. 좌표 값과 JSON의 글자 값은 출력하지 않는다.

실행 예
  python -m src.extract.inspect_aihub --zip "data/raw/aihub/01_real_word_keypoint.zip"
  python src/extract/inspect_aihub.py --zip ...      (파이썬만 있으면 실행됨)

zip을 풀지 않는다. 폴더와 파일 이름 규칙, 사람 번호와 각도, JSON 키와 배열 길이,
좌표가 어떤 범위인지(대략)를 모아 --out 파일에도 저장한다. 그 파일을 읽기 코드 담당에게 보낸다.
"""
import argparse
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import PurePosixPath

NAME_RE = re.compile(r"WORD(\d+)_REAL(\d+)(?:_[A-Z])?_([A-Z])(?=_|\.|$)")
MAX_PATTERNS = 15


def pattern_of(name):
    """숫자 묶음을 #으로 바꾼 이름. 같은 규칙의 파일을 하나로 모은다."""
    return re.sub(r"\d+", "#", name)


def spread(items, count):
    """처음부터 끝까지 고르게 count개."""
    if len(items) <= count:
        return list(items)
    return [items[i * (len(items) - 1) // (count - 1)] for i in range(count)] if count > 1 else items[:1]


def describe(value, path, shapes):
    """JSON의 키 경로마다 자료형과 길이를 모은다. 값 자체는 남기지 않는다."""
    if isinstance(value, dict):
        shapes[path or "(맨 위)"].add("객체")
        for key, child in value.items():
            describe(child, f"{path}.{key}" if path else key, shapes)
    elif isinstance(value, list):
        if value and all(isinstance(v, (int, float)) for v in value):
            shapes[path].add(f"숫자 배열 길이 {len(value)}")
        else:
            shapes[path].add(f"배열 길이 {len(value)}")
            for child in value[:3]:
                describe(child, path + "[]", shapes)
    else:
        shapes[path].add({str: "글자", bool: "참거짓", int: "정수", float: "실수",
                          type(None): "null"}.get(type(value), type(value).__name__))


def keypoint_arrays(value, key=""):
    """(키 이름, 숫자 배열) 중 이름에 keypoints가 든 것."""
    if isinstance(value, dict):
        for name, child in value.items():
            yield from keypoint_arrays(child, name)
    elif isinstance(value, list):
        if "keypoints" in key and value and all(isinstance(v, (int, float)) for v in value):
            yield key, value
        else:
            for child in value:
                yield from keypoint_arrays(child, key)


def range_summary(arrays):
    """2d 좌표 배열(x, y, 신뢰도 반복)의 범위를 대략만 적는다."""
    lines = []
    for key in sorted(arrays):
        if "2d" not in key.lower():
            continue
        rows = arrays[key]
        if any(len(a) % 3 for a in rows):
            lines.append(f"  {key}: 길이가 3의 배수가 아니라 범위를 보지 않음")
            continue
        parts = []
        for axis, label in ((0, "x"), (1, "y")):
            values = [v for a in rows for v in a[axis::3] if math.isfinite(v)]
            if not values:
                continue
            top = max(values)
            size = "1 이하" if top <= 1.5 else f"약 {math.ceil(top / 500) * 500} 이하"
            parts.append(f"{label} 최댓값 {size}, 음수 {'있음' if min(values) < 0 else '없음'}, "
                         f"0인 비율 {sum(v == 0 for v in values) / len(values):.0%}")
        lines.append(f"  {key}: " + " / ".join(parts))
    return lines


def inspect(zip_path, samples=40):
    """zip -> 보고서 줄 목록."""
    with zipfile.ZipFile(zip_path) as z:
        files = [i.filename for i in z.infolist() if not i.is_dir()]
        if not files:
            raise ValueError("zip에 파일이 없음")
        out = [f"zip 이름: {PurePosixPath(str(zip_path).replace(chr(92), '/')).name}",
               f"파일 수: {len(files)}"]
        out.append("확장자: " + ", ".join(
            f"{k or '(없음)'} {n}" for k, n in Counter(
                PurePosixPath(f).suffix.lower() for f in files).most_common()))
        out.append("폴더 깊이: " + ", ".join(
            f"{k}단계 {n}" for k, n in sorted(Counter(f.count("/") for f in files).items())))

        patterns, example = Counter(), {}
        for name in files:
            key = pattern_of(name)
            patterns[key] += 1
            example.setdefault(key, name)
        out.append(f"\n[이름 규칙] {len(patterns)}가지 (#은 숫자, 많은 것부터 {MAX_PATTERNS}개)")
        for key, n in patterns.most_common(MAX_PATTERNS):
            out.append(f"  {n}개  {key}\n       예: {example[key]}")

        people, views, words, per_video = Counter(), Counter(), set(), Counter()
        unmatched = 0
        for name in files:
            found = NAME_RE.search(PurePosixPath(name).name) or NAME_RE.search(name)
            if not found:
                unmatched += 1
                continue
            word, person, view = found.groups()
            words.add(word)
            people[int(person)] += 1
            views[view] += 1
            per_video[(word, person, view)] += 1
        out.append("\n[파일 이름에서 읽은 것] (WORD번호_REAL번호_각도 규칙)")
        out.append(f"  규칙에 맞지 않는 파일: {unmatched}")
        if per_video:
            counts = sorted(per_video.values())
            out.append(f"  단어 번호 {len(words)}개 ({min(words)}~{max(words)})")
            out.append("  사람 번호별 파일 수: " + ", ".join(f"{p}:{n}" for p, n in sorted(people.items())))
            out.append("  각도별 파일 수: " + ", ".join(f"{v}:{n}" for v, n in sorted(views.items())))
            out.append(f"  (단어, 사람, 각도) 묶음 {len(counts)}개, 묶음당 파일 수: "
                       f"최소 {counts[0]}, 중앙값 {counts[len(counts) // 2]}, 최대 {counts[-1]}")

        jsons = sorted(f for f in files if f.lower().endswith(".json"))
        shapes, arrays, failed = defaultdict(set), defaultdict(list), 0
        chosen = spread(jsons, samples)
        for name in chosen:
            try:
                data = json.loads(z.read(name).decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile) as e:
                failed += 1
                out.append(f"  읽기 실패: {name} {type(e).__name__}")
                continue
            describe(data, "", shapes)
            for key, values in keypoint_arrays(data):
                arrays[key].append(values)
        out.append(f"\n[JSON 구조] {len(jsons)}개 중 {len(chosen)}개를 고르게 골라 확인, 실패 {failed}")
        for path in sorted(shapes):
            kinds = sorted(shapes[path])
            more = f" 외 {len(kinds) - 6}가지" if len(kinds) > 6 else ""
            out.append(f"  {path}: {', '.join(kinds[:6])}{more}")
        out.append("\n[2d 좌표 범위] (확인한 파일 기준, 값은 적지 않음)")
        out.extend(range_summary(arrays) or ["  이름에 keypoints와 2d가 든 숫자 배열을 찾지 못함"])
        out.append("\n확인하지 않은 것: 라벨 시간과 프레임 번호의 대응, 손 21점의 순서, "
                   "좌표가 영상의 어느 해상도 기준인지")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--samples", type=int, default=40, help="열어 볼 JSON 수")
    parser.add_argument("--out", default="aihub_structure.txt")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        lines = inspect(args.zip, args.samples)
    except (FileNotFoundError, ValueError, zipfile.BadZipFile) as e:
        parser.error(str(e))
    text = "\n".join(lines) + "\n"
    with open(args.out, "w", encoding="utf-8-sig") as f:
        f.write(text)
    print(text)
    print(f"저장: {args.out}  (보내기 전에 열어서 구조 정보만 있는지 확인)")


if __name__ == "__main__":
    main()
