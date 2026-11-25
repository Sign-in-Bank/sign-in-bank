"""단어마다 데이터별 샘플 수와 서로 다른 사람 수를 센다.

실행 예
  python -m src.extract.coverage_report --input data/keypoints/index.csv --out results/coverage_A_FI_IN.csv
  좌표를 뽑기 전에 라벨로 만든 구간표도 셀 수 있다 (source 열이 없으면 --source로 지정):
  python -m src.extract.coverage_report --input data/corpus/segments.csv --source corpus

입력 CSV에는 person_id, word 열이 있어야 한다. 결과에는 사람 번호와 원문을 넣지 않는다.
사람 수는 파일(담당자)끼리 더하면 같은 사람이 겹칠 수 있다. 전체 수는 목록을 합친 뒤 다시 센다.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from src.utils import read_csv, write_csv

SOURCES = ("corpus", "aihub", "team")
COLUMNS = ["word", "kind", "corpus_samples", "corpus_signers",
           "aihub_samples", "aihub_signers", "team_samples"]


def coverage(rows, word_rows, none_label="none"):
    """(보고서 행 목록, 단어 목록에 없는 단어별 샘플 수)."""
    samples = Counter((r["word"], r["source"]) for r in rows)
    signers = defaultdict(set)
    for r in rows:
        signers[(r["word"], r["source"])].add(r["person_id"])

    report = []
    for word_row in word_rows:
        word = word_row["word"]
        record = {"word": word, "kind": word_row.get("kind", "")}
        for source in SOURCES:
            record[f"{source}_samples"] = samples[(word, source)]
            if source != "team":
                record[f"{source}_signers"] = len(signers[(word, source)])
        report.append(record)

    known = {r["word"] for r in word_rows} | {none_label}
    unknown = Counter(r["word"] for r in rows if r["word"] not in known)
    return report, unknown


def load_rows(paths, source=None):
    rows = []
    for path in paths:
        columns, file_rows = read_csv(path)
        missing = {"person_id", "word"} - set(columns)
        if missing:
            raise ValueError(f"{path}: 필요한 열이 없음 {sorted(missing)}")
        for r in file_rows:
            r["source"] = r.get("source") or source
            if r["source"] not in SOURCES:
                raise ValueError(f"{path}: source를 알 수 없음. --source로 지정 ({SOURCES})")
        rows += file_rows
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", default=["data/keypoints/index.csv"])
    parser.add_argument("--source", choices=SOURCES, help="입력에 source 열이 없을 때")
    parser.add_argument("--words", default="assets/words_candidates.csv")
    parser.add_argument("--out", default="results/coverage_report.csv")
    args = parser.parse_args(argv)
    try:
        rows = load_rows(args.input, args.source)
        report, unknown = coverage(rows, read_csv(args.words)[1])
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))

    write_csv(Path(args.out), COLUMNS, report)
    found = sum(any(r[f"{s}_samples"] for s in SOURCES) for r in report)
    print(f"후보 단어 {len(report)}개 중 데이터가 있는 단어 {found}개 -> {args.out}")
    if unknown:
        print(f"단어 목록에 없는 word {len(unknown)}종: {dict(unknown.most_common(10))}")


if __name__ == "__main__":
    main()
