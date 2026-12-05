"""후보 모델에 같은 dev 입력 10개를 넣어 비교한다.

실행: python -m src.llm.run_ollama --model <모델 이름>
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

from src.llm.generate import call_ollama, parse_answer
from src.llm.prompt import build_messages, load_pairs


def run(model, inputs, call=call_ollama):
    call(build_messages(["카드"]), model=model, timeout=600)  # 예열: 모델 불러오는 시간 제외
    rows = []
    for number, (words, reference) in enumerate(inputs, 1):
        text, first_ms, total_ms = call(build_messages(words), model=model, timeout=600)
        try:
            sentence, valid = parse_answer(text)["sentence"], 1
        except ValueError:
            sentence, valid = text, 0
        rows.append({"number": number, "words": " / ".join(words), "reference": reference,
                     "sentence": sentence, "json_valid": valid,
                     "first_token_ms": round(first_ms or total_ms), "total_ms": round(total_ms),
                     "meaning_ok": ""})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args(argv)
    rows = run(args.model, load_pairs("dev", args.n))
    name = args.model.split("/")[-1].replace(":", "_")
    out = Path(f"data/exp3/candidates_{name}.csv")  # 말뭉치 문장이 있어 data/에만 저장
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("model:", args.model)
    print("json_valid_rate:", sum(r["json_valid"] for r in rows) / len(rows))
    print("first_token_ms (중앙값):", statistics.median(r["first_token_ms"] for r in rows))
    print("total_ms (중앙값):", statistics.median(r["total_ms"] for r in rows))
    print("문장 확인 파일:", out)


if __name__ == "__main__":
    main()
