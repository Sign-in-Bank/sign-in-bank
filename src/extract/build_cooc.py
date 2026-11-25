"""상담 데이터의 고객 질문에서 우리 단어가 같이 나온 횟수를 센다.

실행: python -m src.extract.build_cooc --zip "<상담 데이터 zip 경로>"

- 은행 라벨(TL_bk_*: 학습, VL_bk_*: 검증)의 qa_data[].input.question만 읽는다.
- zip은 풀지 않고 메모리에서 읽으며, 결과에는 문장을 넣지 않는다(횟수만).
- 단어와 같은 뜻 표현은 assets/cooc_rules.csv에서 바꾼다.
"""
import argparse
import io
import json
import re
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path, PurePosixPath

from src.utils import read_csv

DEFAULT_RULES = "assets/cooc_rules.csv"
EXCLUDE = "-"  # word가 이 값인 줄의 표현은 세기 전에 문장에서 지움
VERB_TAGS = ("VV", "VA")


def load_rules(path=DEFAULT_RULES):
    """(단어 목록, {표현: 우리 단어}). 제외 줄의 표현은 load_excluded로 읽는다."""
    _, rows = read_csv(path)
    words, mapping = [], {}
    for row in rows:
        word = row["word"].strip()
        if word == EXCLUDE:
            continue
        expressions = row["expressions"].split()
        if not word or not expressions:
            raise ValueError(f"word와 expressions를 모두 적어야 함: {row}")
        if word in words:
            raise ValueError(f"단어가 두 번 있음: {word}")
        words.append(word)
        for expression in expressions:
            if mapping.setdefault(expression, word) != word:
                raise ValueError(f"한 표현이 두 단어에 있음: {expression}")
    return words, mapping


def load_excluded(path=DEFAULT_RULES):
    """세지 않을 표현 목록. 예: 자동이체 (보내다의 '이체'로 잡히지 않게)."""
    _, rows = read_csv(path)
    return [e for r in rows if r["word"].strip() == EXCLUDE for e in r["expressions"].split()]


def remove_excluded(text, excluded):
    """표현의 글자 사이에 띄어쓰기가 있어도 지운다."""
    for expression in excluded:
        text = re.sub(r"\s*".join(map(re.escape, expression)), " ", text)
    return text


def kiwi_tokenizer(mapping):
    """문장 -> 기본형 목록을 돌려주는 함수를 만든다. 동사와 형용사는 '~다'로 바꾼다."""
    from kiwipiepy import Kiwi

    kiwi = Kiwi()
    for expression in mapping:
        if not expression.endswith("다"):
            kiwi.add_user_word(expression, "NNP")  # '재발급' 같은 말이 쪼개지지 않게 함

    def tokenize(text):
        return [
            t.form + "다" if t.tag.split("-")[0] in VERB_TAGS else t.form
            for t in kiwi.tokenize(text)
        ]

    return tokenize


def count_cooc(questions, words, mapping, tokenize):
    """(동시출현 횟수, 단어별 질문 수, 전체 질문 수).

    순서는 보지 않는다. 한 질문에서 같은 단어가 여러 번 나와도 한 번으로 센다.
    """
    pairs, singles, total = Counter(), Counter(), 0
    for question in questions:
        total += 1
        found = {mapping[token] for token in tokenize(question) if token in mapping}
        singles.update(found)
        pairs.update(combinations(sorted(found), 2))
    count = {}
    for (a, b), n in sorted(pairs.items()):
        count.setdefault(a, {})[b] = n
        count.setdefault(b, {})[a] = n
    return {"vocab": list(words), "count": count}, singles, total


def read_questions(zip_path, split="TL"):
    """zip 안의 은행 라벨 zip에서 고객 질문을 하나씩 돌려준다."""
    prefix = f"{split}_bk_"
    with zipfile.ZipFile(zip_path) as outer:
        names = sorted(
            n for n in outer.namelist()
            if PurePosixPath(n).name.startswith(prefix) and n.endswith(".zip")
        )
        if not names:
            raise ValueError(f"{prefix}*.zip 파일을 찾지 못함: {zip_path}")
        for name in names:
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                for member in sorted(inner.namelist()):
                    if not member.endswith(".json"):
                        continue
                    data = json.loads(inner.read(member).decode("utf-8-sig"))
                    items = data["qa_data"]
                    for item in items if isinstance(items, list) else [items]:
                        yield item["input"]["question"]


def top_neighbors(table, word, k=5):
    neighbors = table["count"].get(word, {})
    return sorted(neighbors.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", required=True, help="금융분야 고객상담 데이터 zip")
    parser.add_argument("--split", choices=["TL", "VL"], default="TL",
                        help="TL(학습)로 표를 만들고 VL(검증)은 점검용")
    parser.add_argument("--rules", default=DEFAULT_RULES)
    parser.add_argument("--out", help="기본값: data/context/cooc_v1.json (VL은 cooc_v1_VL.json)")
    args = parser.parse_args(argv)
    suffix = "" if args.split == "TL" else "_VL"
    out = Path(args.out or f"data/context/cooc_v1{suffix}.json")

    words, mapping = load_rules(args.rules)
    excluded = load_excluded(args.rules)
    questions = (remove_excluded(q, excluded) for q in read_questions(args.zip, args.split))
    table, singles, total = count_cooc(questions, words, mapping, kiwi_tokenizer(mapping))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"질문 {total}개 -> {out}")
    for word in words:
        neighbors = ", ".join(f"{w} {n}" for w, n in top_neighbors(table, word))
        print(f"{word} ({singles[word]}개 질문): {neighbors or '같이 나온 단어 없음'}")


if __name__ == "__main__":
    main()
