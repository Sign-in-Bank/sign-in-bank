"""채점표(assets/scenarios/llm_tune_v1.csv)로 Ollama 모델을 비교한다. 지시문과 예시는 서비스 것을 쓴다.

    python -m src.llm.compare run midm-2.0-mini:Q4_K_M qwen3:4b   # 문장 생성, 시간 기록
    python -m src.llm.compare todo                                # 채점할 문장을 모델 이름 없이 섞어 보여 줌
    python -m src.llm.compare mark 3 4 9                          # 직전 todo에서 0점인 번호 (나머지는 1점)
    python -m src.llm.compare report                              # 모델별 점수, 가드레일 결과, 시간

결과는 results/llm_compare/에 저장한다. 채점 기준은 docs/llm_model_compare.md.
"""
import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path

from src.llm.generate import SCHEMA, URL, parse_answer
from src.llm.guardrail import check
from src.llm.prompt import build_messages
from src.llm.service import examples
from src.utils import read_csv

ROOT = Path(__file__).resolve().parents[2]
TUNE = ROOT / "assets/scenarios/llm_tune_v1.csv"
OUT = ROOT / "results/llm_compare"


def load(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def key(case_id, sentence):
    return f"{case_id}\t{sentence}"


def generate(model, words, shots, timeout=120):
    """문장 하나. 실패하면 빈 글자. 생각 과정을 출력하는 모델(qwen3, gemma4)은 끈다."""
    body = {"model": model, "messages": build_messages(words, shots), "stream": False,
            "format": SCHEMA, "options": {"temperature": 0, "seed": 42, "num_predict": 200}}
    if model.startswith(("qwen3", "gemma4")):
        body["think"] = False
    request = urllib.request.Request(URL, json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return parse_answer(json.loads(response.read())["message"]["content"])["sentence"]
    except (OSError, ValueError, KeyError):
        return ""


def run(models, rows):
    shots = examples()
    for model in models:
        if not generate(model, ["카드"], shots, timeout=600):  # 모델 불러오기
            print(model, "응답이 없어 건너뜀 (ollama list로 이름 확인)")
            continue
        sentences, ms = {}, []
        for row in rows:
            start = time.perf_counter()
            sentences[row["case_id"]] = generate(model, row["words"].split(), shots)
            ms.append(round((time.perf_counter() - start) * 1000))
        name = re.sub(r"[^\w.-]", "_", model)
        save(OUT / "runs" / f"{name}.json", {"model": model, "sentences": sentences, "ms": ms})
        print(model, "생성 끝, 중앙 ms", sorted(ms)[len(ms) // 2])


def unscored(rows, runs, scores):
    """아직 점수가 없는 [case_id, 단어, 기대 문장, 문장]. 같은 줄 안에서는 모델 순서를 섞는다."""
    items = []
    for row in rows:
        new = []
        for data in runs:
            sentence = data["sentences"][row["case_id"]]
            if key(row["case_id"], sentence) not in scores and sentence not in new:
                new.append(sentence)
        random.shuffle(new)
        items += [[row["case_id"], row["words"], row["expected"], s] for s in new]
    return items


def mark(items, zeros, scores):
    """zeros에 적은 번호와 빈 문장은 0점, 나머지는 1점."""
    if set(zeros) - set(range(len(items))):
        raise ValueError("없는 번호")
    for i, (case_id, _, _, sentence) in enumerate(items):
        scores[key(case_id, sentence)] = 0 if i in zeros or not sentence else 1
    return scores


def summarize(rows, data, scores):
    """점수가 다 매겨진 모델의 {total, scenario, sent_right, sent_wrong, ms}. 덜 매겼으면 None."""
    got = [(row, data["sentences"][row["case_id"]]) for row in rows]
    if any(key(row["case_id"], s) not in scores for row, s in got):
        return None
    result = [(scores[key(row["case_id"], s)],
               bool(s) and check(row["words"].split(), s)["passed"], row["case_id"]) for row, s in got]
    return {"total": sum(v for v, _, _ in result),
            "scenario": sum(v for v, _, case in result if case.startswith("S")),
            "sent_right": sum(1 for v, passed, _ in result if v and passed),
            "sent_wrong": sum(1 for v, passed, _ in result if not v and passed),
            "ms": sorted(data["ms"])[len(data["ms"]) // 2]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "todo", "mark", "report"])
    parser.add_argument("args", nargs="*")
    args = parser.parse_args(argv)
    _, rows = read_csv(TUNE)
    if args.command == "run":
        return run(args.args, rows)
    runs = [load(p, None) for p in sorted((OUT / "runs").glob("*.json"))]
    scores = load(OUT / "scores.json", {})
    if args.command == "todo":
        items = unscored(rows, runs, scores)
        save(OUT / "todo.json", items)
        for i, (case_id, words, expected, sentence) in enumerate(items):
            print(f"{i} [{case_id}] {words} | 기대: {expected} | {sentence}")
    elif args.command == "mark":
        items = load(OUT / "todo.json", [])
        save(OUT / "scores.json", mark(items, [int(a) for a in args.args], scores))
        print("저장", len(items))
    else:
        table = [(summarize(rows, data, scores), data["model"]) for data in runs]
        print("총점 시나리오 직원:맞음 직원:틀림 중앙ms 모델 (전체", len(rows), "줄)")
        for s, model in sorted((t for t in table if t[0]), key=lambda t: -t[0]["total"]):
            print(s["total"], s["scenario"], s["sent_right"], s["sent_wrong"], s["ms"], model)


if __name__ == "__main__":
    main()
