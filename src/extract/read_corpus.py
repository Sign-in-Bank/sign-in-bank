"""국립국어원 한국어-한국수어 병렬 말뭉치 2024 읽기.

zip을 풀지 않고 JSON을 읽는다. 결과에는 말뭉치 내용이 있으므로 data/ 아래에만 둔다.

실행 예 (순서대로)
  python -m src.extract.read_corpus labels --zip "data/raw/corpus/..._FI_BP.zip"
  python -m src.extract.read_corpus candidates
  (python -m src.extract.view_gloss 로 영상을 보며 판정)
  python -m src.extract.read_corpus map
  python -m src.extract.read_corpus segments
  python -m src.extract.read_corpus pairs --zip "..._FI_BP.zip" "..._FI_MB.zip"

strong/weak: 설명서에 뜻이 없다. glosses.csv에는 둘 다 남기고 hand 열로 구분한다.
구간표는 strong만 쓴다 (weak는 대부분 같은 글로스와 시간이 겹쳐 두 번 세게 된다).
"""
import argparse
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from src.utils import CONFIG_PATH, load_config, read_csv, write_csv

GLOSS_COLUMNS = ["sentence_id", "person_id", "domain", "gloss",
                 "start_sec", "end_sec", "video_path", "hand"]
CANDIDATE_COLUMNS = ["word", "gloss", "match", "count", "signers", "files",
                     "weak_only", "verdict", "note"]
SEGMENT_COLUMNS = ["sample_id", "person_id", "sentence_id", "domain", "gloss", "word",
                   "start_sec", "end_sec", "video_path"]
NMS_COLUMNS = ["sentence_id", "has_Hs", "has_Ebu", "use", "confirmed"]
PICK_COLUMNS = ["sample_id", "word", "gloss", "person_id", "source", "verdict"]
PICKS_PATH = "data/corpus/segment_picks.csv"  # view_segments의 구간별 판정
NEAR_DUPLICATE = 0.8   # 글자 3개 묶음의 겹침(Jaccard)이 이 이상이면 거의 같은 문장. 제안값
HANDS = (("strong", "sign_gestures_strong"), ("weak", "sign_gestures_weak"))
VERDICTS = ("같음", "다름", "애매")
EXACT, MARKED, SUBSTITUTE, NONE, MANUAL = "같은 이름", "기호 붙은 이름", "대체어", "없음", "직접 추가"


# ---------- labels ----------

def video_member(json_member):
    """라벨 JSON의 zip 안 경로 -> 가운데 영상 경로 (접미사 없음. L, R은 좌우)."""
    return str(PurePosixPath(json_member).with_suffix(".mp4"))


def parse_label(data, json_member):
    """라벨 JSON 하나 -> glosses.csv의 행 목록."""
    base = {
        "sentence_id": data["id"],
        "person_id": f"corpus_{data['potogrf']['sl_speaker_id']}",
        "domain": data["krlgg_sntenc"]["realm"],
        "video_path": video_member(json_member),
    }
    rows = []
    for hand, key in HANDS:
        for g in data["sign_script"].get(key) or []:
            rows.append(dict(base, gloss=g["gloss_id"].strip(), hand=hand,
                             start_sec=g["start"], end_sec=g["end"]))
    return sorted(rows, key=lambda r: (r["start_sec"], r["hand"], r["end_sec"]))


def iter_labels(zip_path):
    """(zip 안 경로, JSON dict)를 이름 순서로 돌려준다."""
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        for name in sorted(n for n in names if n.lower().endswith(".json")):
            if video_member(name) not in names:
                raise ValueError(f"가운데 영상이 없음: {name}")
            yield name, json.loads(z.read(name).decode("utf-8-sig"))


def read_labels(zip_paths):
    rows = []
    for zip_path in zip_paths:
        for name, data in iter_labels(zip_path):
            rows += parse_label(data, name)
    if not rows:
        raise ValueError("읽은 글로스가 없음")
    return rows


def merge_by_sentence(old_rows, new_rows):
    """새로 읽은 문장의 줄만 바꾸고 나머지는 남긴다 (zip을 하나씩 처리할 수 있게)."""
    replaced = {r["sentence_id"] for r in new_rows}
    return [r for r in old_rows if r["sentence_id"] not in replaced] + new_rows


# ---------- candidates ----------

def file_code(video_path):
    """zip 안 최상위 폴더 이름 끝의 파일 코드 (예: FI_BP)."""
    top = PurePosixPath(video_path).parts[0]
    found = re.search(r"[A-Z]{2}_[A-Z]{2}$", top)
    return found.group() if found else top


def base_name(gloss):
    """번호와 기호를 뗀 이름. 예: 언제1# -> 언제, 날짜(활용):6개월 -> 날짜."""
    name = re.sub(r"\([^)]*\)", "", gloss.split(":")[0])
    return re.sub(r"[0-9#]+$", "", name.strip().lstrip("~")).strip()


def match_kind(gloss, word):
    """글로스 이름이 word와 어떻게 맞는지. 맞지 않으면 None."""
    if re.fullmatch(re.escape(word) + r"[0-9]*", gloss):
        return EXACT
    return MARKED if base_name(gloss) == word else None


def substitute_names(text):
    """후보 단어 파일의 substitutes 열 -> 이름 목록. 두 동작 묶음(A+B)은 뺀다."""
    return [s.strip() for s in (text or "").split(",") if s.strip() and "+" not in s]


def gloss_stats(gloss_rows):
    """글로스마다 strong 횟수, 사람, 파일별 횟수, strong에 없는 weak 횟수."""
    strong_spans = defaultdict(list)
    for r in gloss_rows:
        if r["hand"] == "strong":
            strong_spans[(r["sentence_id"], r["gloss"])].append(
                (float(r["start_sec"]), float(r["end_sec"])))
    stats = defaultdict(lambda: {"count": 0, "signers": set(), "files": Counter(), "weak_only": 0})
    for r in gloss_rows:
        s = stats[r["gloss"]]
        if r["hand"] == "strong":
            s["count"] += 1
            s["signers"].add(r["person_id"])
            s["files"][file_code(r["video_path"])] += 1
        else:
            start, end = float(r["start_sec"]), float(r["end_sec"])
            spans = strong_spans.get((r["sentence_id"], r["gloss"]), [])
            if not any(a < end and start < b for a, b in spans):
                s["weak_only"] += 1
    return stats


def _candidate(word, gloss, match, stats):
    row = {"word": word, "gloss": gloss, "match": match, "count": 0, "signers": 0,
           "files": "", "weak_only": 0, "verdict": "", "note": ""}
    if gloss in stats:
        s = stats[gloss]
        row.update(count=s["count"], signers=len(s["signers"]), weak_only=s["weak_only"],
                   files=" ".join(f"{k}:{v}" for k, v in sorted(s["files"].items())))
    return row


def build_candidates(gloss_rows, word_rows, old_rows=()):
    """단어마다 대조할 글로스 목록. 이미 적은 판정과 메모, 직접 추가한 줄은 남긴다."""
    stats = gloss_stats(gloss_rows)
    kept = {(r["word"], r["gloss"]): r for r in old_rows
            if r.get("verdict") or r.get("note") or r.get("match") == MANUAL}
    out = []
    for word_row in word_rows:
        word = word_row["word"]
        found = {g: kind for g in stats if (kind := match_kind(g, word))}
        for name in substitute_names(word_row.get("substitutes")):
            for g in stats:
                if g not in found and match_kind(g, name):
                    found[g] = SUBSTITUTE
        for (w, g), old in kept.items():
            if w == word and g and g not in found:
                found[g] = old.get("match") or MANUAL
        rows = [_candidate(word, g, kind, stats) for g, kind in found.items()]
        rows.sort(key=lambda r: (-r["count"], r["gloss"]))
        for row in rows or [_candidate(word, "", NONE, stats)]:
            old = kept.get((word, row["gloss"]))
            if old:
                row.update(verdict=old.get("verdict", ""), note=old.get("note", ""))
            out.append(row)
    return out


# ---------- map ----------

def build_gloss_map(candidate_rows, words):
    """판정이 '같음'인 줄만 gloss_map.csv의 행으로 만든다."""
    mapping = {}
    for r in candidate_rows:
        verdict = (r.get("verdict") or "").strip()
        if verdict and verdict not in VERDICTS:
            raise ValueError(f"verdict는 {VERDICTS} 중 하나: {r['word']} {r['gloss']} {verdict}")
        if verdict != "같음":
            continue
        word, gloss = r["word"], r["gloss"]
        if not gloss:
            raise ValueError(f"{word}: 글로스가 없는 줄에 '같음'이 있음")
        if word not in words:
            raise ValueError(f"단어 목록에 없는 word: {word}")
        if mapping.get(gloss, word) != word:
            raise ValueError(f"한 글로스가 두 단어에 있음: {gloss} -> {mapping[gloss]}, {word}")
        mapping[gloss] = word
    return [{"gloss": g, "word": w} for g, w in sorted(mapping.items(), key=lambda kv: (kv[1], kv[0]))]


def merge_gloss_map(old_rows, new_rows, judged):
    """다른 담당자가 넣은 줄은 남기고, 이번에 판정한 글로스만 새 결과로 바꾼다."""
    kept = [r for r in old_rows if r["gloss"] not in judged]
    return sorted(kept + new_rows, key=lambda r: (r["word"], r["gloss"]))


# ---------- segments ----------

def numbered_segments(gloss_rows):
    """strong 글로스 구간마다 (sample_id, 행). 번호는 문장 안 strong 글로스의 순서라,
    대응표가 바뀌어도 같은 구간은 같은 이름을 갖는다."""
    by_sentence = defaultdict(list)
    for r in gloss_rows:
        if r["hand"] == "strong":
            by_sentence[r["sentence_id"]].append(r)
    for sentence_id in sorted(by_sentence):
        ordered = sorted(by_sentence[sentence_id],
                         key=lambda r: (float(r["start_sec"]), float(r["end_sec"]), r["gloss"]))
        for number, r in enumerate(ordered, 1):
            yield f"corpus_{sentence_id}_{number:02d}", r


def build_segments(gloss_rows, map_rows, margin_sec, picks=()):
    """대응표의 글로스 구간과 구간별로 '같음'인 구간 -> segments.csv의 행.

    앞뒤에 margin_sec를 더한다. 끝 시간이 영상보다 길 수 있으므로 자를 때 영상 길이에
    맞춰야 한다. picks는 view_segments의 판정 행이다.
    """
    mapping = {r["gloss"]: r["word"] for r in map_rows}
    chosen = {}
    for p in picks:
        if p["verdict"] != "같음":
            continue
        if chosen.setdefault(p["sample_id"], p) is not p and chosen[p["sample_id"]]["word"] != p["word"]:
            raise ValueError(f"한 구간이 두 단어에 같음: {p['sample_id']}")
    out = []
    for sample_id, r in numbered_segments(gloss_rows):
        word = mapping.get(r["gloss"])
        pick = chosen.get(sample_id)
        if pick:
            if pick["gloss"] != r["gloss"]:
                raise ValueError(f"구간 판정의 글로스가 다름: {sample_id} {pick['gloss']} {r['gloss']}")
            if word and word != pick["word"]:
                raise ValueError(f"대응표와 구간 판정의 단어가 다름: {sample_id} {word} {pick['word']}")
            word = pick["word"]
        if not word:
            continue
        start, end = float(r["start_sec"]), float(r["end_sec"])
        if not 0 <= start < end:
            raise ValueError(f"구간 시간이 올바르지 않음: {r['sentence_id']} {start} {end}")
        out.append({
            "sample_id": sample_id,
            "person_id": r["person_id"], "sentence_id": r["sentence_id"],
            "domain": r["domain"], "gloss": r["gloss"], "word": word,
            "start_sec": round(max(0.0, start - margin_sec), 3),
            "end_sec": round(end + margin_sec, 3),
            "video_path": r["video_path"],
        })
    return out


# ---------- pairs ----------

def parse_pair(data):
    """라벨 JSON 하나 -> (단어-번역 짝, 부정·질문 표시). 글로스는 strong을 시작 순서로."""
    strong = sorted(data["sign_script"].get("sign_gestures_strong") or [],
                    key=lambda g: (g["start"], g["end"]))
    pair = {"sentence_id": data["id"], "glosses": [g["gloss_id"].strip() for g in strong],
            "korean": data["krlgg_sntenc"]["koreanText"],
            "domain": data["krlgg_sntenc"]["realm"], "use": ""}
    nms = data.get("nms_script") or {}
    return pair, {"Hs": bool(nms.get("Hs")), "Ebu": bool(nms.get("Ebu"))}


def shingles(text, size=3):
    """공백과 문장부호를 빼고 숫자는 모두 0으로 바꾼 글자 묶음."""
    cleaned = re.sub(r"[0-9]+", "0", re.sub(r"[\W_]+", "", text))
    return frozenset(cleaned[i:i + size] for i in range(max(1, len(cleaned) - size + 1)))


def similar_pairs(sets, threshold):
    """Jaccard가 threshold 이상인 (i, j). 드문 묶음 앞부분만 찾아보는 방식이라 빠짐이 없다."""
    frequency = Counter(s for one in sets for s in one)
    index = defaultdict(list)
    for i, one in enumerate(sets):
        ordered = sorted(one, key=lambda s: (frequency[s], s))
        prefix = ordered[:len(ordered) - math.ceil(threshold * len(ordered) - 1e-9) + 1]
        seen = set()
        for s in prefix:
            for j in index[s]:
                if j not in seen:
                    seen.add(j)
                    if len(one & sets[j]) >= threshold * len(one | sets[j]) - 1e-9:
                        yield j, i
            index[s].append(i)


def duplicate_groups(pairs, threshold=NEAR_DUPLICATE):
    """거의 같은 한국어 문장이나 글로스 순서가 같은 문장을 묶는다. 위치 번호의 묶음 목록."""
    parent = list(range(len(pairs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_gloss = {}
    for i, pair in enumerate(pairs):
        key = tuple(pair["glosses"])
        if key:
            parent[find(i)] = find(first_gloss.setdefault(key, i))
    for i, j in similar_pairs([shingles(p["korean"]) for p in pairs], threshold):
        parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(pairs)):
        groups[find(i)].append(i)
    return sorted(groups.values())


def assign_use(pairs, groups, eval_ratio, seed):
    """묶음째로 fewshot과 eval을 정한다. 같은 묶음은 항상 같은 쪽."""
    order = list(groups)
    random.Random(seed).shuffle(order)
    count = {"eval": 0, "fewshot": 0}
    target = {"eval": eval_ratio, "fewshot": 1 - eval_ratio}
    for group in sorted(order, key=len, reverse=True):
        use = min(count, key=lambda u: count[u] / target[u])
        count[use] += len(group)
        for i in group:
            pairs[i]["use"] = use
    return count


# ---------- 명령 ----------

def read_rows_if_exists(path):
    return read_csv(path)[1] if Path(path).is_file() else []


def cmd_labels(args):
    new_rows = read_labels(args.zip)
    rows = merge_by_sentence(read_rows_if_exists(args.glosses), new_rows)
    write_csv(args.glosses, GLOSS_COLUMNS, rows)
    sentences = len({r["sentence_id"] for r in new_rows})
    total = len({r["sentence_id"] for r in rows})
    print(f"이번에 읽은 문장 {sentences}개, 글로스 줄 {len(new_rows)}개")
    print(f"{args.glosses}: 문장 {total}개, 줄 {len(rows)}개")


def cmd_candidates(args):
    gloss_rows = read_csv(args.glosses)[1]
    word_rows = read_csv(args.words)[1]
    rows = build_candidates(gloss_rows, word_rows, read_rows_if_exists(args.out))
    write_csv(args.out, CANDIDATE_COLUMNS, rows)
    matched = {r["word"] for r in rows if r["gloss"]}
    kinds = Counter(r["match"] for r in rows if r["gloss"])
    print(f"단어 {len(word_rows)}개 중 후보 글로스가 있는 단어 {len(matched)}개")
    print(f"대조할 글로스 줄: {dict(kinds)}")
    print(f"-> {args.out}")


def cmd_segments(args):
    map_rows = read_csv(args.map)[1]
    if not map_rows:
        raise ValueError(f"대응표가 비어 있음: {args.map}")
    margin = load_config(args.config)["margin_sec"]
    picks = read_rows_if_exists(args.picks)
    rows = build_segments(read_csv(args.glosses)[1], map_rows, margin, picks)
    if not rows:
        raise ValueError("대응표의 글로스가 glosses.csv에 없음")
    write_csv(args.out, SEGMENT_COLUMNS, rows)
    print(f"구간 {len(rows)}개, 문장 {len({r['sentence_id'] for r in rows})}개, "
          f"단어 {len({r['word'] for r in rows})}개 (여유 {margin}초) -> {args.out}")
    wanted = {p["sample_id"] for p in picks if p["verdict"] == "같음"}
    if wanted:
        found = len(wanted & {r["sample_id"] for r in rows})
        print(f"구간별 판정에서 '같음' {len(wanted)}개 중 {found}개를 넣음")


def cmd_pairs(args):
    if not 0 < args.eval_ratio < 1:
        raise ValueError("--eval-ratio는 0과 1 사이")
    found = {}
    for zip_path in args.zip:
        for _, data in iter_labels(zip_path):
            found[data["id"]] = parse_pair(data)
    pairs = [found[i][0] for i in sorted(found)]
    if not pairs:
        raise ValueError("읽은 문장이 없음")
    groups = duplicate_groups(pairs)
    seed = load_config(args.config)["split"]["seed"]
    count = assign_use(pairs, groups, args.eval_ratio, seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    old = {r["sentence_id"]: r["confirmed"] for r in read_rows_if_exists(args.nms_out)}
    flags = []
    for pair in pairs:
        sid = pair["sentence_id"]
        nms = found[sid][1]
        if nms["Hs"] or nms["Ebu"]:
            flags.append({"sentence_id": sid, "has_Hs": int(nms["Hs"]),
                          "has_Ebu": int(nms["Ebu"]), "use": pair["use"],
                          "confirmed": old.get(sid, "")})
    write_csv(args.nms_out, NMS_COLUMNS, flags)

    shared = [g for g in groups if len(g) > 1]
    print(f"문장 {len(pairs)}개 -> {out} (fewshot {count['fewshot']}, eval {count['eval']})")
    print(f"거의 같은 문장 묶음 {len(shared)}개 (문장 {sum(map(len, shared))}개, "
          f"가장 큰 묶음 {max(map(len, groups))}개)")
    print(f"부정·질문 후보: Hs {sum(r['has_Hs'] for r in flags)}문장, "
          f"Ebu {sum(r['has_Ebu'] for r in flags)}문장 -> {args.nms_out}")


def cmd_map(args):
    candidates = read_csv(args.candidates)[1]
    words = {r["word"] for r in read_csv(args.words)[1]}
    new_rows = build_gloss_map(candidates, words)
    judged = {r["gloss"] for r in candidates if r.get("verdict")}
    rows = merge_gloss_map(read_rows_if_exists(args.out), new_rows, judged)
    write_csv(args.out, ["gloss", "word"], rows)
    verdicts = Counter(r["verdict"] or "미판정" for r in candidates if r["gloss"])
    print(f"판정: {dict(verdicts)}")
    print(f"{args.out}: {len(rows)}줄")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("labels", help="zip의 라벨 -> glosses.csv")
    p.add_argument("--zip", nargs="+", required=True)
    p.add_argument("--glosses", default="data/corpus/glosses.csv")
    p.set_defaults(func=cmd_labels)

    p = sub.add_parser("candidates", help="단어마다 대조할 글로스 목록")
    p.add_argument("--glosses", default="data/corpus/glosses.csv")
    p.add_argument("--words", default="assets/words_candidates.csv")
    p.add_argument("--out", default="data/corpus/gloss_candidates.csv")
    p.set_defaults(func=cmd_candidates)

    p = sub.add_parser("map", help="판정이 '같음'인 글로스 -> gloss_map.csv")
    p.add_argument("--candidates", default="data/corpus/gloss_candidates.csv")
    p.add_argument("--words", default="assets/words_candidates.csv")
    p.add_argument("--out", default="assets/gloss_map.csv")
    p.set_defaults(func=cmd_map)

    p = sub.add_parser("segments", help="대응표의 글로스 -> segments.csv (strong만)")
    p.add_argument("--glosses", default="data/corpus/glosses.csv")
    p.add_argument("--map", default="assets/gloss_map.csv")
    p.add_argument("--picks", default=PICKS_PATH, help="구간별 판정 (view_segments)")
    p.add_argument("--config", default=CONFIG_PATH)
    p.add_argument("--out", default="data/corpus/segments.csv")
    p.set_defaults(func=cmd_segments)

    p = sub.add_parser("pairs", help="단어-번역 짝과 부정·질문 후보 목록")
    p.add_argument("--zip", nargs="+", required=True,
                   help="처리할 zip 전부 (한 번에 넣어야 겹치는 문장을 함께 묶음)")
    p.add_argument("--eval-ratio", type=float, default=0.5, help="평가용 비율. 임시값")
    p.add_argument("--config", default=CONFIG_PATH)
    p.add_argument("--out", default="data/corpus/pairs.jsonl")
    p.add_argument("--nms-out", default="data/corpus/nms_sentences.csv")
    p.set_defaults(func=cmd_pairs)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, zipfile.BadZipFile) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
