"""시나리오의 단어 순서로 맥락 표(앞 단어 -> 다음 단어 확률)를 만든다.

실행: python -m src.extract.build_bigram

assets/scenarios/sequences.csv의 use가 context인 줄만 센다. tune 줄(맥락 값 조정용)과
eval 줄(최종 평가용)은 넣지 않는다.
"""
import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from src.utils import read_csv, write_csv

COLUMNS = ["scenario", "seq_id", "words", "use"]
USES = ("context", "tune", "eval")


def context_sequences(rows):
    """context 줄의 단어 목록들. 똑같은 순서가 두 가지 use에 적혀 있으면 막는다."""
    grouped = {use: [] for use in USES}
    for row in rows:
        use = row["use"].strip()
        if use not in USES:
            raise ValueError(f"use는 {', '.join(USES)} 중 하나: {row}")
        words = tuple(row["words"].split())
        if not words:
            raise ValueError(f"words가 비어 있음: {row}")
        grouped[use].append(words)
    for first, second in combinations(USES, 2):
        leaked = set(grouped[first]) & set(grouped[second])
        if leaked:
            raise ValueError(f"같은 순서가 {first}와 {second}에 모두 있음: {sorted(leaked)}")
    if not grouped["context"]:
        raise ValueError("use가 context인 줄이 없음")
    return grouped["context"]


def build_bigram(sequences, alpha=1.0, vocab=None):
    """모든 칸에 alpha를 더해, 한 번도 안 나온 쌍도 확률이 0이 되지 않게 한다."""
    if not alpha > 0:
        raise ValueError(f"alpha는 0보다 커야 함: {alpha}")
    seen = {w for sequence in sequences for w in sequence}
    vocab = sorted(seen | set(vocab or []))
    counts = Counter(pair for s in sequences for pair in zip(s, s[1:]))
    prob = {}
    for previous in vocab:
        row = {w: counts[(previous, w)] + alpha for w in vocab}
        total = sum(row.values())
        prob[previous] = {w: v / total for w, v in row.items()}
    return {"vocab": vocab, "alpha": alpha, "prob": prob}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", default="assets/scenarios/sequences.csv")
    parser.add_argument("--out", default="models/context/bigram_v1.json")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--words", help="확정 단어 목록 CSV(word 열). 주면 그 단어를 모두 표에 넣음")
    args = parser.parse_args(argv)

    try:
        columns, rows = read_csv(args.sequences)
        if columns != COLUMNS:
            raise ValueError(f"열 이름은 {COLUMNS}이어야 함: {columns}")
        vocab = [r["word"] for r in read_csv(args.words)[1]] if args.words else None
        table = build_bigram(context_sequences(rows), args.alpha, vocab)
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"단어 {len(table['vocab'])}개 -> {out}")


if __name__ == "__main__":
    main()
