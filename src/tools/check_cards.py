"""Validate card data offline. --online checks MP4 headers, --strict requires all videos."""
import argparse
import csv
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
FIELDS = "type id sign status title video_url source_url source usage policy_url".split()
STATES = {"verified", "not_found", "unchecked", "unreachable", "picture", "composite"}


def valid_url(url):
    parsed = urlparse(url)
    return parsed.scheme == "https" and parsed.netloc == "sldict.korean.go.kr"


def check_video(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-31"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return b"ftyp" in response.read(32)


def validate(root=ROOT, online=False, strict=False):
    errors = []
    stats = Counter()
    folder = root / "src/server/cards"
    cards = json.loads((folder / "cards.json").read_text(encoding="utf-8-sig"))
    terms = json.loads((root / "assets/terms.json").read_text(encoding="utf-8-sig"))
    vocab = set((root / "assets/words_v2.txt").read_text(encoding="utf-8-sig").splitlines())
    if not isinstance(cards, list) or not cards or not isinstance(terms, dict) or not terms:
        return ["카드 목록 또는 용어 사전 형식 오류"], stats
    expected = {("word", w, w) for w in vocab}
    ids = set()
    steps = {c["step"]: c for c in cards if isinstance(c, dict) and isinstance(c.get("step"), str)}
    with (root / "assets/sign_sources.csv").open(encoding="utf-8-sig", newline="") as f:
        display_signs = {r.get("sign") for r in csv.DictReader(f) if r.get("type") in ("term", "card")}
    checked = set()

    def required(obj, key, label):
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            errors.append(f"{label}: {key} 누락")

    def signs(obj, kind, name):
        values = obj.get("signs")
        if not isinstance(values, list) or not values:
            errors.append(f"{name}: signs 누락")
            return
        for word in values:
            if not isinstance(word, str) or not word.strip() or word not in display_signs:
                errors.append(f"{name}: 수어 목록에 없음 {word}")
            else:
                expected.add((kind, name, word))

    for name, term in terms.items():
        if not name.strip() or not isinstance(term, dict):
            errors.append(f"잘못된 용어 {name}")
            continue
        required(term, "explanation", name)
        signs(term, "term", name)
    for index, card in enumerate(cards):
        if not isinstance(card, dict):
            errors.append(f"카드 {index} 형식 오류")
            continue
        name = str(card.get("id", index))
        kind = card.get("kind")
        for key in ("id", "scenario", "image", "text" if kind == "response" else "question"):
            required(card, key, name)
        if name in ids:
            errors.append(f"{name}: 중복 ID")
        ids.add(name)
        if kind not in ("decision", "meaning", "response"):
            errors.append(f"{name}: kind 오류")
        opts = card.get("options")
        min_options = 1 if name in {"S1-6-check", "S1-6-credit", "S1-7", "S3-7"} else 2
        if not isinstance(opts, list) or len(opts) < min_options or not all(isinstance(o, dict) for o in opts):
            errors.append(f"{name}: 선택지 부족")
        else:
            for opt in opts:
                for field in ("value", "text"):
                    required(opt, field, name)
            values = {str(o.get("value")) for o in opts}
            if len(values) != len(opts) or (kind == "decision" and values != {"yes", "no"}):
                errors.append(f"{name}: 선택지 값 오류")
        refs = card.get("terms")
        if not isinstance(refs, list) or any(not isinstance(t, str) or t not in terms for t in refs):
            errors.append(f"{name}: 용어 참조 오류")
        required(card, "step", name)
        required(card, "image_hint", name)
        if steps.get(str(card.get("step"))) is not card:
            errors.append(f"{name}: 단계 중복 또는 누락")
        signs(card, "card", name)
        if isinstance(card.get("signs"), list) and len(card["signs"]) > 3:
            errors.append(f"{name}: 핵심 수어 3개 초과")
        for label, parts in card.get("sign_components", {}).items():
            if label not in card.get("signs", []):
                errors.append(f"{name}: 조합 수어 오류")
            signs({"signs": parts}, "card", name)
        branches = dict(card.get("terms_by_previous_answer", {}))
        branches[card.get("step")] = card.get("option_terms", {})
        for step, links in branches.items():
            choices = [o.get("value") for o in (steps.get(step, {}).get("options") or []) if isinstance(o, dict)]
            for choice, names in links.items():
                if choice not in choices or not isinstance(names, list) or any(t not in terms for t in names):
                    errors.append(f"{name}: 분기 용어 참조 오류")
        image = (folder / str(card.get("image"))).resolve()
        if not image.is_relative_to((folder / "images").resolve()) or not image.is_file():
            errors.append(f"{name}: 그림 없음")
        elif image.suffix != ".svg" or not ElementTree.parse(image).getroot().tag.endswith("svg"):
            errors.append(f"{name}: SVG 형식 오류")

    sources = {}
    seen = set()
    with (root / "assets/sign_sources.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            return errors + ["영상 CSV 헤더 오류"], stats
        for n, row in enumerate(reader, 2):
            if None in row or None in row.values():
                errors.append(f"CSV {n}: 필드 개수 오류")
                continue
            key = row["type"], row["id"], row["sign"]
            if key in seen or key not in expected:
                errors.append(f"CSV {n}: 중복 또는 잘못된 참조 {key}")
            seen.add(key)
            state, url = row["status"], row["video_url"]
            picture_reference = (state == "picture" and not row["policy_url"]
                                 and row["source_url"].startswith("https://wis.seoul.go.kr/wfs/dhs/udr/signDictionary.do?"))
            if state not in STATES or not (picture_reference or valid_url(row["policy_url"])):
                errors.append(f"CSV {n}: 상태 또는 정책 오류")
            for field in ("source", "usage"):
                required(row, field, n)
            if state in ("verified", "unreachable"):
                if not valid_url(url) or not url.endswith(".mp4") or not valid_url(row["source_url"]):
                    errors.append(f"CSV {n}: 영상 또는 출처 URL 오류")
                required(row, "title", n)
            elif url:
                errors.append(f"CSV {n}: 미확인 영상 주소")
            data = tuple(row[k] for k in FIELDS[3:])
            if sources.setdefault((key[0], key[2]), data) != data:
                errors.append(f"CSV {n}: 단어별 영상 정보 불일치")
            if key[0] == "word":
                stats[state] += 1
            else:
                stats[f"{key[0]}_{state}"] += 1
            if online and state == "verified" and valid_url(url) and url not in checked:
                checked.add(url)
                try:
                    if not check_video(url):
                        errors.append(f"{key[2]}: MP4 헤더 없음")
                except OSError as exc:
                    errors.append(f"{key[2]}: {exc}")
    errors.extend(f"영상 행 누락 {key}" for key in sorted(expected - seen))
    if strict and any(k.split("_", 1)[-1] not in ("verified", "picture", "composite") for k in stats):
        errors.append("미확인 또는 누락된 영상이 있습니다")
    return errors, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    try:
        problems, counts = validate(online=args.online, strict=args.strict)
    except (OSError, ValueError, ElementTree.ParseError, csv.Error) as exc:
        sys.exit(str(exc))
    print("영상 상태", dict(counts))
    for problem in problems:
        print(problem)
    print("오류", len(problems))
    sys.exit(int(bool(problems)))
