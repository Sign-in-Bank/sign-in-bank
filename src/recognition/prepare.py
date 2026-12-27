"""좌표 목록 합치기와 사전학습 단어 목록 만들기.

합치기: python -m src.recognition.prepare merge --inputs <목록1> <목록2> --out data/keypoints/index.csv
단어: python -m src.recognition.prepare pretrain-words --out data/words_pretrain.txt
"""
import argparse
from pathlib import Path

from src.extract.make_split import read_split
from src.utils import read_csv, write_csv


def merge_rows(tables):
    """tables: [(열 이름, 행)] -> 합친 (열, 행). sample_id가 겹치면 멈춘다."""
    columns, rows, seen = None, [], set()
    for names, part in tables:
        if columns is None:
            columns = names
        elif names != columns:
            raise ValueError(f"열 이름이 다름: {names} / {columns}")
        for row in part:
            if row["sample_id"] in seen:
                raise ValueError(f"sample_id가 겹침: {row['sample_id']}")
            seen.add(row["sample_id"])
            rows.append(row)
    return columns, rows


def pretrain_words(rows, assignment, excluded=frozenset()):
    """AI Hub에서 학습과 검증 사람의 샘플이 모두 있는 단어. excluded는 읽을 때 제외되는 sample_id."""
    found = {"train": set(), "val": set()}
    for row in rows:
        if row.get("sample_id") in excluded:
            continue
        split = assignment.get((row["source"], row["person_id"]))
        if row["source"] == "aihub" and split in found:
            found[split].add(row["word"])
    return sorted(found["train"] & found["val"])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    merge = sub.add_parser("merge")
    merge.add_argument("--inputs", nargs="+", required=True)
    merge.add_argument("--out", required=True)
    words = sub.add_parser("pretrain-words")
    words.add_argument("--index", default="data/keypoints/index.csv")
    words.add_argument("--split-file", default="data/splits/split_v1.csv")
    words.add_argument("--excluded", help="제외 목록 CSV(sample_id 열). "
                       "python -m src.recognition.data warm 이 만듦. 없으면 제외 없이 고름")
    words.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if Path(args.out).exists():
        parser.error(f"{args.out} 파일이 이미 있음. 덮어쓰지 않음")
    if args.command == "merge":
        columns, rows = merge_rows([read_csv(p) for p in args.inputs])
        lost = [r["path"] for r in rows if not Path(r["path"]).is_file()]
        if lost:
            parser.error(f"좌표 파일이 없음 {len(lost)}개. 예: {lost[:3]}")
        write_csv(args.out, columns, rows)
        print(f"{len(rows)}줄 -> {args.out}")
    else:
        excluded = ({r["sample_id"] for r in read_csv(args.excluded)[1]}
                    if args.excluded else frozenset())
        result = pretrain_words(read_csv(args.index)[1], read_split(args.split_file), excluded)
        Path(args.out).write_text("\n".join(result) + "\n", encoding="utf-8")
        print(f"사전학습 단어 {len(result)}개 -> {args.out}")


if __name__ == "__main__":
    main()
