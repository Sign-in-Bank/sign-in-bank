"""담당별로 만든 단어-번역 짝을 하나로 합친다. 원본 zip은 필요 없다.

합친 전체에서 거의 같은 문장을 다시 묶고 fewshot과 eval을 새로 정한다
(파일을 그냥 이어 붙이면 비슷한 문장이 양쪽에 나뉘어 들어갈 수 있다).
결과는 모든 zip을 read_corpus pairs에 한 번에 넣은 것과 같다.
nms의 confirmed 값은 유지하고, 이미 있는 파일은 덮어쓰지 않는다.
결과에는 말뭉치 문장이 있으므로 data/ 아래에만 둔다.

실행
  python -m src.extract.merge_pairs \
    --pairs data/corpus/pairs.jsonl data/incoming/pairs_A.jsonl \
    --nms data/corpus/nms_sentences.csv data/incoming/nms_sentences_A.csv
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from src.extract.read_corpus import NMS_COLUMNS, assign_use, duplicate_groups
from src.utils import CONFIG_PATH, load_config, read_csv, write_csv

PAIR_KEYS = {"sentence_id", "glosses", "korean", "domain", "use"}


def read_pairs(path):
    """짝 파일 하나 -> 행 목록. 오류에는 문장 내용을 넣지 않는다."""
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"{path} {number}번째 줄: JSON이 아님") from None
            if not isinstance(row, dict) or set(row) != PAIR_KEYS:
                raise ValueError(f"{path} {number}번째 줄: 항목이 다름 (필요: {sorted(PAIR_KEYS)})")
            rows.append(row)
    if not rows:
        raise ValueError(f"읽은 문장이 없음: {path}")
    return rows


def read_nms(path):
    columns, rows = read_csv(path)
    if columns != NMS_COLUMNS:
        raise ValueError(f"{path}: 열이 다름 {columns} (필요: {NMS_COLUMNS})")
    return rows


def check_unique(rows, what):
    repeated = sorted(k for k, v in Counter(r["sentence_id"] for r in rows).items() if v > 1)
    if repeated:
        raise ValueError(f"{what}에 겹치는 sentence_id {len(repeated)}개: {repeated[:5]}")


def merge_pairs(parts, nms_parts, eval_ratio, seed):
    """짝 목록들과 nms 목록들 -> (합친 짝, 합친 nms, 요약)."""
    source = {r["sentence_id"]: n for n, part in enumerate(parts) for r in part}
    pairs = [dict(r) for part in parts for r in part]
    check_unique(pairs, "짝 파일")
    pairs.sort(key=lambda r: r["sentence_id"])  # read_corpus pairs와 같은 순서
    before = {r["sentence_id"]: r["use"] for r in pairs}
    groups = duplicate_groups(pairs)
    count = assign_use(pairs, groups, eval_ratio, seed)
    use = {r["sentence_id"]: r["use"] for r in pairs}

    nms = [dict(r) for part in nms_parts for r in part]
    check_unique(nms, "nms 파일")
    unknown = sorted(r["sentence_id"] for r in nms if r["sentence_id"] not in use)
    if unknown:
        raise ValueError(f"짝 파일에 없는 nms 문장 {len(unknown)}개: {unknown[:5]}")
    for row in nms:
        row["use"] = use[row["sentence_id"]]
    nms.sort(key=lambda r: r["sentence_id"])

    shared = [g for g in groups if len(g) > 1]
    summary = {
        "count": count,
        "groups": len(shared),
        "grouped": sum(map(len, shared)),
        "largest": max(map(len, groups)),
        "across": sum(len({source[pairs[i]["sentence_id"]] for i in g}) > 1 for g in shared),
        "changed": sum(before[s] != use[s] for s in use),
    }
    return pairs, nms, summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", nargs="+", required=True, help="합칠 pairs.jsonl 전부")
    parser.add_argument("--nms", nargs="+", required=True, help="합칠 nms_sentences.csv 전부")
    parser.add_argument("--eval-ratio", type=float, default=0.5, help="평가용 비율. 임시값")
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--out", default="data/corpus/pairs_ALL.jsonl")
    parser.add_argument("--nms-out", default="data/corpus/nms_sentences_ALL.csv")
    args = parser.parse_args(argv)

    try:
        if not 0 < args.eval_ratio < 1:
            raise ValueError("--eval-ratio는 0과 1 사이")
        existing = [p for p in (args.out, args.nms_out) if Path(p).exists()]
        if existing:
            raise ValueError(f"이미 있는 파일은 덮어쓰지 않음: {existing}")
        pairs, nms, summary = merge_pairs(
            [read_pairs(p) for p in args.pairs], [read_nms(p) for p in args.nms],
            args.eval_ratio, load_config(args.config)["split"]["seed"])
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    write_csv(args.nms_out, NMS_COLUMNS, nms)

    count = summary["count"]
    print(f"문장 {len(pairs)}개 -> {out} (fewshot {count['fewshot']}, eval {count['eval']})")
    print(f"거의 같은 문장 묶음 {summary['groups']}개 (문장 {summary['grouped']}개, "
          f"가장 큰 묶음 {summary['largest']}개, 두 파일 이상에 걸친 묶음 {summary['across']}개)")
    print(f"입력 파일과 use가 달라진 문장 {summary['changed']}개")
    print(f"부정·질문 후보: Hs {sum(int(r['has_Hs']) for r in nms)}문장, "
          f"Ebu {sum(int(r['has_Ebu']) for r in nms)}문장, "
          f"confirmed 적힌 문장 {sum(bool(r['confirmed']) for r in nms)}개 -> {args.nms_out}")


if __name__ == "__main__":
    main()
