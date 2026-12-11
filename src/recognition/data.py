"""index.csv와 분할 파일에서 학습에 쓸 좌표를 읽는다.

출처마다 읽는 방식이 다르다.
- aihub: 제외 규칙(aihub_flags)을 거치고, meta의 단어 구간 앞뒤 margin_sec를 잘라 씀
- corpus: 이미 여유를 붙여 잘라 둔 조각이라 그대로 씀
- team: 영상 전체라서 find_segments로 동작 구간을 잘라 씀. 학습 전용(항상 train)
"""
import argparse
import os
from collections import Counter
from functools import lru_cache

import numpy as np

from src.extract.aihub_flags import exclude_reason
from src.extract.aihub_keypoints import LABEL_PERSON_ALIAS
from src.extract.make_split import read_split
from src.preprocess.normalize import preprocess_with_config
from src.recognition.cache import SampleCache, cache_key
from src.recognition.segment import DEFAULTS, find_segments, label_window
from src.utils import load_config, read_csv

META_PATH = "data/keypoints/aihub/meta.csv"
LABELS_PATH = "data/aihub/word_labels.csv"
CACHE_DIR = "data/cache"  # 환경변수 SIGNBANK_CACHE_DIR로 바꿀 수 있음(시험용)

# 손 검출이 낮아 읽을 때 제외하기로 한 팀 영상 (12/5)
TEAM_EXCLUDE = frozenset({
    "team_P02_여기_phone_front_03",
    "team_P02_여기_phone_front_09",
    "team_P03_여기_phone_front_01",
})
KNOWN_FLAGS = frozenset({"label_issue", "end_over", "nan_heavy", "gap", "fps_mismatch",
                         "label_alias", "not_from_zero"})


def select_rows(rows, assignment, split, words):
    """해당 분할 사람의, 단어 목록에 있는 줄만. 분할에 없는 사람은 쓰지 않는다.

    팀 촬영은 학습 전용이라 분할 파일과 상관없이 train으로만 읽는다.
    """
    wanted = set(words)
    out = []
    for r in rows:
        if r["word"] not in wanted:
            continue
        who = "train" if r["source"] == "team" else assignment.get((r["source"], r["person_id"]))
        if who == split:
            out.append(r)
    return out


class AihubTables:
    """AI Hub meta.csv와 word_labels.csv. 처음 쓸 때 읽는다."""

    def __init__(self, meta_path=META_PATH, labels_path=LABELS_PATH):
        self.meta = {r["sample_id"]: r for r in read_csv(meta_path)[1]}
        self.labels = {(r["word_id"], r["person_id"], r["view"]): r
                       for r in read_csv(labels_path)[1]}

    def label(self, meta):
        key = (meta["word_id"], meta["person_id"], meta["view"])
        if key not in self.labels:
            alias = LABEL_PERSON_ALIAS.get(meta["person_id"], meta["person_id"])
            key = (meta["word_id"], alias, meta["view"])
        return self.labels.get(key)


@lru_cache(maxsize=1)
def default_tables():
    return AihubTables()


def cut_row(row, kp, fps, tables, margin_sec):
    """샘플 하나의 좌표를 쓸 구간으로 자른다. (좌표, 제외 이유). 쓸 수 있으면 이유는 빈 글자."""
    source = row["source"]
    if source == "aihub":
        meta = tables.meta.get(row["sample_id"])
        if meta is None:
            return None, "no_meta"
        for flag in (meta.get("flags") or "").split():
            if flag not in KNOWN_FLAGS:
                print(f"처음 보는 flag: {flag} ({row['sample_id']})")
        label = tables.label(meta)
        if label is None and "end_over" in (meta.get("flags") or "").split():
            return None, "no_label"
        reason = exclude_reason(meta, label, kp, fps)
        if reason:
            return None, reason
        first, last = label_window(len(kp), fps, int(meta["label_start_frame"]),
                                   int(meta["label_end_frame"]), margin_sec)
        if first > last:
            return None, "empty_window"
        return kp[first:last + 1], ""
    if source == "team":
        if row["sample_id"] in TEAM_EXCLUDE:
            return None, "team_low_hand"
        segments = find_segments(kp, fps, margin_sec=margin_sec)
        if not segments:
            return None, "no_segment"
        first, last = max(segments, key=lambda s: s[1] - s[0])
        return kp[first:last + 1], ""
    return kp, ""


def process_row(row, config, tables):
    """(전처리한 (seq_len, 96) 배열, 제외 이유)."""
    with np.load(row["path"]) as f:
        kp, fps = f["kp"], float(f["fps"])
    clip, reason = cut_row(row, kp, fps, tables, config["margin_sec"])
    if clip is None:
        return None, reason
    try:
        x = preprocess_with_config(clip, config)
    except ValueError:
        return None, "no_shoulders"  # 두 어깨가 한 번도 함께 안 보이는 파일
    return x.reshape(len(x), -1), ""


def loader_params(config):
    return {"segment": DEFAULTS, "team_exclude": sorted(TEAM_EXCLUDE),
            "margin_sec": config["margin_sec"]}


CACHE_CONFIG_KEYS = ("seq_len", "margin_sec", "normalize")  # 읽기에 쓰는 설정만 캐시 이름에 반영


def cache_path(config, cache_dir=None):
    cache_dir = cache_dir or os.environ.get("SIGNBANK_CACHE_DIR", CACHE_DIR)
    used = {k: config[k] for k in CACHE_CONFIG_KEYS}
    return os.path.join(cache_dir, f"loader_{cache_key(used, loader_params(config))}.npz")


def open_cache(config, cache_dir=None):
    return SampleCache(cache_path(config, cache_dir))


def fetch(row, config, tables, cache=None):
    """('ok', 배열) 또는 ('bad', 제외 이유). cache에 있으면 다시 처리하지 않는다."""
    hit = cache.get(row["sample_id"]) if cache else None
    if hit is None:
        x, reason = process_row(row, config, tables)
        hit = ("ok", x) if x is not None else ("bad", reason)
        if cache:
            cache.put_ok(row["sample_id"], x) if x is not None \
                else cache.put_bad(row["sample_id"], reason)
    return hit


def load_arrays(rows, vocab, config, cache=None, tables=None, report=True):
    """(X, y). X는 (N, seq_len, 96) float32, y는 vocab 안의 번호.

    cache를 주면 한 번 처리한 샘플은 저장해 두고 다시 쓴다.
    """
    index = {word: i for i, word in enumerate(vocab)}
    if tables is None and any(r["source"] in ("aihub", "team") for r in rows):
        tables = default_tables() if any(r["source"] == "aihub" for r in rows) else None
    xs, ys, dropped = [], [], Counter()
    for row in rows:
        kind, value = fetch(row, config, tables, cache)
        if kind == "bad":
            dropped[value] += 1
            continue
        xs.append(value)
        ys.append(index[row["word"]])
    if cache:
        cache.save()
    if report and dropped:
        print(f"뺀 샘플 {sum(dropped.values())}개: {dict(dropped)}")
    if not xs:
        raise ValueError("읽은 샘플이 없음")
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


def load_dataset(split, words, index_path="data/keypoints/index.csv",
                 split_path="data/splits/split_v1.csv", sources=None, cache_dir="default"):
    if split not in ("train", "val", "test"):
        raise ValueError(f"split은 train, val, test 중 하나: {split}")
    rows = read_csv(index_path)[1]
    if sources:  # 예: ["aihub"]. 사전학습에 말뭉치가 섞이지 않게 함
        rows = [r for r in rows if r["source"] in sources]
    rows = select_rows(rows, read_split(split_path), split, words)
    config = load_config()
    cache = open_cache(config, None if cache_dir == "default" else cache_dir) if cache_dir else None
    return load_arrays(rows, words, config, cache=cache)


def read_words(path):
    """한 줄에 단어 하나인 글자 파일."""
    with open(path, encoding="utf-8-sig") as f:
        words = [line.strip() for line in f if line.strip()]
    if len(words) != len(set(words)):
        raise ValueError("단어 목록에 같은 단어가 두 번 있음")
    return words


def warm(index_path, sources, out_csv):
    """전체(또는 일부 출처)를 한 번 읽어 캐시를 채우고 제외 목록을 저장한다."""
    from src.utils import write_csv
    config = load_config()
    cache = open_cache(config)
    rows = [r for r in read_csv(index_path)[1] if not sources or r["source"] in sources]
    tables = default_tables() if any(r["source"] == "aihub" for r in rows) else None
    for i, row in enumerate(rows, 1):
        fetch(row, config, tables, cache)
        if i % 5000 == 0:
            cache.save()
            print(f"{i}/{len(rows)}", flush=True)
    cache.save()
    bad = [{"sample_id": r["sample_id"], "source": r["source"], "reason": cache.bad[r["sample_id"]]}
           for r in rows if r["sample_id"] in cache.bad]
    write_csv(out_csv, ["sample_id", "source", "reason"], bad)
    print("제외", len(bad), dict(Counter((b["source"], b["reason"]) for b in bad)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("warm", help="캐시를 채우고 제외 목록 저장")
    w.add_argument("--index", default="data/keypoints/index.csv")
    w.add_argument("--sources", nargs="+")
    w.add_argument("--out", default="data/cache/excluded.csv")
    args = parser.parse_args(argv)
    warm(args.index, args.sources, args.out)


if __name__ == "__main__":
    main()
