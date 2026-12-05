"""pairs_ALL.jsonl(A, B를 합친 짝)의 fewshot 일부를 dev로 바꾼다. eval은 건드리지 않는다.

실행: python -m src.llm.split_dev
"""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from src.extract.read_corpus import duplicate_groups


def split_dev(pairs, dev_size, seed):
    if any(p["use"] == "dev" for p in pairs):
        raise ValueError("이미 dev가 있음 (두 번 나누지 않음)")
    fewshot = [p for p in pairs if p["use"] == "fewshot"]
    groups = duplicate_groups(fewshot)  # 거의 같은 문장은 같은 묶음
    random.Random(seed).shuffle(groups)
    count = 0
    for group in groups:
        if count >= dev_size:
            break
        if count + len(group) > dev_size:
            continue
        for i in group:
            fewshot[i]["use"] = "dev"
        count += len(group)
    return Counter(p["use"] for p in pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="data/corpus/pairs_ALL.jsonl")
    parser.add_argument("--dev-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    path = Path(args.pairs)
    with open(path, encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]
    count = split_dev(pairs, args.dev_size, args.seed)
    shutil.copy(path, path.with_name(path.name + ".bak"))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(dict(count))


if __name__ == "__main__":
    main()
