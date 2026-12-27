"""샘플이 아니라 사람을 학습, 검증, 시험으로 나눈다.

실행: python -m src.extract.make_split
이미 있는 분할 파일은 덮어쓰지 않는다. 사람이 늘면 --base로 기존 배정을 유지한 채
새 파일(v2)을 만든다.
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

from src.utils import CONFIG_PATH, load_config, read_csv, write_csv

SPLITS = ("train", "val", "test")
SPLIT_COLUMNS = ["source", "person_id", "split"]
SUMMARY_COLUMNS = (
    ["word"] + [f"{s}_signers" for s in SPLITS] + [f"{s}_samples" for s in SPLITS] + ["note"]
)


def target_counts(n, ratio, override=None):
    """사람 n명일 때 (검증 인원, 시험 인원)."""
    if override:
        n_val, n_test = override["val"], override["test"]
    elif n < 3:
        return 0, 0
    else:
        n_val = max(1, int(n * ratio[1] + 0.5))
        n_test = max(1, int(n * ratio[2] + 0.5))
    if n_val + n_test >= n:
        raise ValueError(f"사람 {n}명에서 검증 {n_val}, 시험 {n_test}명을 빼면 학습할 사람이 없음")
    return n_val, n_test


def _assign(people_by_source, fixed, cfg, rng):
    """한 번의 나누기. fixed에 있는 사람은 그대로 두고 새 사람만 배정한다."""
    assignment = {}
    for source in sorted(people_by_source):
        people = sorted(people_by_source[source])
        n_val, n_test = target_counts(len(people), cfg["ratio"], cfg.get("counts", {}).get(source))
        kept = {p: fixed[(source, p)] for p in people if (source, p) in fixed}
        new = [p for p in people if p not in kept]
        rng.shuffle(new)
        kept_splits = list(kept.values())
        labels = ["val"] * max(0, n_val - kept_splits.count("val"))
        labels += ["test"] * max(0, n_test - kept_splits.count("test"))
        labels += ["train"] * max(0, len(new) - len(labels))
        for person, split in zip(new, labels):
            assignment[(source, person)] = split
        for person, split in kept.items():
            assignment[(source, person)] = split
    return assignment


def summarize(rows, assignment):
    """단어마다 분할별 서로 다른 사람 수와 샘플 수. 사람 번호는 넣지 않는다."""
    signers = defaultdict(lambda: {s: set() for s in SPLITS})
    samples = defaultdict(lambda: {s: 0 for s in SPLITS})
    for row in rows:
        key = (row["source"], row["person_id"])
        if key not in assignment:
            continue
        split = assignment[key]
        signers[row["word"]][split].add(key)
        samples[row["word"]][split] += 1

    summary = []
    for word in sorted(signers):
        record = {"word": word}
        for s in SPLITS:
            record[f"{s}_signers"] = len(signers[word][s])
            record[f"{s}_samples"] = samples[word][s]
        missing = [s for s in SPLITS if not signers[word][s]]
        record["note"] = f"사람 없음: {' '.join(missing)}" if missing else ""
        summary.append(record)
    return summary


def make_split(rows, cfg, fixed=None, none_label="none"):
    """index.csv 행 목록 -> {(source, person_id): split}.

    같은 시드로 여러 번 섞어 보고, 사람이 없는 (단어, 분할)이 가장 적은 것을 고른다.
    """
    fixed = fixed or {}
    rows = [r for r in rows if r["source"] in cfg["sources"]]
    people = defaultdict(set)
    for row in rows:
        people[row["source"]].add(row["person_id"])
    if not people:
        raise ValueError(f"분할할 데이터가 없음 (대상 출처: {cfg['sources']})")

    rng = random.Random(cfg["seed"])
    best, best_score = None, None
    for _ in range(cfg.get("trials", 1)):
        assignment = _assign(people, fixed, cfg, rng)
        words = [r for r in summarize(rows, assignment) if r["word"] != none_label]
        score = sum(r[f"{s}_signers"] == 0 for r in words for s in SPLITS)
        if best_score is None or score < best_score:
            best, best_score = assignment, score
        if score == 0:
            break
    # 이번 index에 없는 사람의 기존 배정도 새 파일에 남긴다.
    return {**fixed, **best}


def read_split(path):
    _, rows = read_csv(path)
    return {(r["source"], r["person_id"]): r["split"] for r in rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="data/keypoints/index.csv")
    parser.add_argument("--out", default="data/splits/split_v1.csv")
    parser.add_argument("--summary", default="results/split_summary.csv")
    parser.add_argument("--base", help="기존 분할 파일. 여기 있는 사람의 배정은 바꾸지 않음")
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args(argv)

    if Path(args.out).exists():
        parser.error(f"{args.out} 파일이 이미 있음. 덮어쓰지 않음 (새 이름을 --out으로 지정)")

    config = load_config(args.config)
    _, rows = read_csv(args.index)
    fixed = read_split(args.base) if args.base else None
    assignment = make_split(rows, config["split"], fixed, config["check"]["none_label"])

    write_csv(args.out, SPLIT_COLUMNS, [
        {"source": source, "person_id": person, "split": split}
        for (source, person), split in sorted(assignment.items())
    ])
    used = [r for r in rows if r["source"] in config["split"]["sources"]]
    summary = summarize(used, assignment)
    write_csv(args.summary, SUMMARY_COLUMNS, summary)

    for split in SPLITS:
        print(f"{split}: {list(assignment.values()).count(split)}명")
    lacking = [r for r in summary if r["note"]]
    print(f"어느 분할에 사람이 없는 단어: {len(lacking)}개")
    for r in lacking:
        print(f"  {r['word']}: {r['note']}")


if __name__ == "__main__":
    main()
