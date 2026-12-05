"""LLM 실험: 문장 만들기 -> 이름을 가린 판정표 -> 두 사람 판정 집계.

1) generate: 같은 입력으로 문장을 만들고 가드레일 판정도 함께 저장
2) sheet: 모델 이름을 가리고 순서를 섞은 판정표를 평가자마다 만듦
3) score: 두 판정표를 합쳐 지표를 계산
원문이 들어가는 파일은 data/exp3/에만 두고, results/에는 집계값만 저장한다.
"""
import argparse
import datetime
import random
import subprocess
from functools import partial
from pathlib import Path

from src.llm.generate import call_ollama, parse_answer
from src.llm.prompt import build_messages, load_pairs
from src.utils import read_csv, write_csv

LABELS = ["meaning_ok", "hallucination", "polarity_flip"]
KEY_COLUMNS = ["row_id", "input_id", "model", "shots", "seed", "condition", "use",
               "true_words", "sent_words", "reference", "sentence", "source",
               "json_valid", "guard_passed", "guard_reason", "gen_ms"]
SHEET_COLUMNS = ["item_id", "true_words", "reference", "sentence"] + LABELS + ["memo"]
RESULT_COLUMNS = ["date", "exp", "condition", "model", "train_data", "eval_split",
                  "metric", "value", "n", "seed", "commit", "note"]


# ---------- generate ----------

def perturb(words, condition, pool, confusions, rng):
    """(바꾼 단어 목록, 실제 조건 이름). 만들 수 없으면 (None, None).

    confusions: {단어: [헷갈리는 단어]}. 인식 실험의 혼동 결과가 있을 때 쓴다.
    없으면 다른 입력에 나온 단어로 바꾸고, 인위적 오류라고 이름에 남긴다.
    """
    if condition == "normal":
        return list(words), "normal"
    if len(words) < 2:
        return None, None
    out = list(words)
    if condition == "missing":
        del out[rng.randrange(len(out))]
        return out, "missing"
    if condition != "swapped":
        raise ValueError(f"조건은 normal, missing, swapped 중 하나: {condition}")
    if confusions:
        places = [i for i, w in enumerate(out) if confusions.get(w)]
        if not places:
            return None, None
        i = rng.choice(places)
        out[i] = rng.choice(confusions[out[i]])
        return out, "swapped"
    i = rng.randrange(len(out))
    others = sorted(set(pool) - set(out))
    if not others:
        return None, None
    out[i] = rng.choice(others)
    return out, "swapped_artificial"


def make_inputs(pairs, conditions, confusions=None, seed=42):
    """모든 모델이 똑같이 받을 입력 목록. 무작위는 여기서만 쓴다."""
    rng = random.Random(seed)
    pool = sorted({w for words, _ in pairs for w in words})
    inputs = []
    for number, (words, reference) in enumerate(pairs, 1):
        for condition in conditions:
            sent, name = perturb(words, condition, pool, confusions, rng)
            if sent is not None:
                inputs.append({"input_id": number, "condition": name, "true_words": words,
                               "sent_words": sent, "reference": reference})
    return inputs


def run_inputs(inputs, model, call, guard, examples=()):
    """입력마다 문장 하나. 검사 켬/끔은 이 같은 문장으로 비교한다."""
    rows = []
    for item in inputs:
        words, first, total = item["sent_words"], None, 0.0
        try:
            text, first, total = call(build_messages(words, examples), model=model,
                                      timeout=600)
            sentence, source, valid = parse_answer(text)["sentence"], "llm", 1
        except (ValueError, TimeoutError):  # JSON 오류, 빈 문장, 시간 초과
            sentence, source, valid = "", "failed", 0
        verdict = guard(words, sentence) if source == "llm" else             {"passed": False, "reason": "생성 실패"}
        rows.append({**item, "true_words": " / ".join(item["true_words"]),
                     "sent_words": " / ".join(words), "model": model,
                     "sentence": sentence, "source": source, "json_valid": valid,
                     "guard_passed": int(verdict["passed"]),
                     "guard_reason": verdict["reason"], "gen_ms": round(total)})
    return rows


# ---------- sheet ----------

def make_sheet(rows, seed):
    """판정표. 모델, 조건, 가드레일 결과는 넣지 않고 순서를 섞는다.

    원래 단어, 참고 번역, 문장이 모두 같으면 한 번만 판정한다.
    돌려주는 값: (판정표 줄, {row_id: item_id})
    """
    unique = {}
    for row in rows:
        if not row["sentence"]:  # 생성 실패는 판정할 문장이 없음
            continue
        key = (row["true_words"], row["reference"], row["sentence"])
        unique.setdefault(key, []).append(row)
    keys = sorted(unique)
    random.Random(seed).shuffle(keys)
    sheet, mapping = [], {}
    for item_id, key in enumerate(keys, 1):
        sheet.append({"item_id": item_id, "true_words": key[0],
                      "reference": key[1], "sentence": key[2],
                      **{c: "" for c in LABELS}, "memo": ""})
        for row in unique[key]:
            mapping[str(row["row_id"])] = item_id
    return sheet, mapping


# ---------- score ----------

def read_judgments(rows, name):
    """{item_id: (meaning_ok, hallucination, polarity_flip)}. 빈칸이 있으면 멈춘다."""
    out = {}
    for row in rows:
        values = [str(row[c]).strip() for c in LABELS]
        if any(v not in ("0", "1") for v in values):
            raise ValueError(f"{name}의 {row['item_id']}번: 세 칸 모두 0 또는 1이어야 함")
        out[int(row["item_id"])] = tuple(int(v) for v in values)
    return out


def combine(first, second, resolved=None):
    """(최종 판정, 논의 전 일치율). 두 사람이 다르고 논의 결과가 없으면 뺀다."""
    if set(first) != set(second):
        raise ValueError("두 판정표의 item_id가 다름")
    agreement = {name: sum(first[i][k] == second[i][k] for i in first) / len(first)
                 for k, name in enumerate(LABELS)}
    agreement["all"] = sum(first[i] == second[i] for i in first) / len(first)
    final = {i: first[i] for i in first if first[i] == second[i]}
    final.update(resolved or {})
    return final, agreement


def rate(flags):
    flags = list(flags)
    return (sum(flags) / len(flags) if flags else None), len(flags)


def is_wrong(label):
    meaning_ok, hallucination, flip = label
    return meaning_ok == 0 or hallucination == 1 or flip == 1


def metrics(rows, labels):
    """rows: 한 모델·조건의 줄(item_id, source, guard_passed 포함).

    지표마다 (값, 표본 수). 판정이 없는 줄은 판정이 필요한 지표에서 뺀다.
    """
    judged = [(r, labels[r["item_id"]]) for r in rows if r["item_id"] in labels]
    llm = [(r, v) for r, v in judged if r["source"] == "llm"]
    passed = [(r, v) for r, v in judged if int(r["guard_passed"])]
    return {
        # 모델이 만든 문장 (생성 실패는 따로 셈)
        "meaning_acc": rate(v[0] == 1 for _, v in llm),
        "hallucination_rate": rate(v[1] == 1 for _, v in llm),
        "polarity_flip_rate": rate(v[2] == 1 for _, v in llm),
        "fail_rate": rate(r["source"] == "failed" for r in rows),
        # 가드레일: 끔은 모든 문장, 켬은 통과한 문장
        "hallucination_rate_guard_off": rate(v[1] == 1 for _, v in judged),
        "hallucination_rate_guard_on": rate(v[1] == 1 for _, v in passed),
        "wrong_blocked_rate": rate(not int(r["guard_passed"])
                                   for r, v in judged if is_wrong(v)),
        "correct_blocked_rate": rate(not int(r["guard_passed"])
                                     for r, v in judged if not is_wrong(v)),
        "words_only_rate": rate(not int(r["guard_passed"]) for r in rows),
        # 전체 입력 중에서 틀린 문장이 상담원에게 간 비율
        "wrong_delivered_rate": rate(bool(int(r["guard_passed"])) and is_wrong(v)
                                     for r, v in judged),
    }


def current_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def result_rows(key_rows, labels, agreement, total_items):
    base = {c: "" for c in RESULT_COLUMNS}
    base.update(date=datetime.date.today().isoformat(), exp="exp3",
                commit=current_commit())
    out = []
    for name, value in agreement.items():
        out.append({**base, "metric": f"judge_agreement_{name}",
                    "value": round(value, 4), "n": total_items})
    groups = {}
    for row in key_rows:
        group = (row["model"], row["shots"], row["seed"], row["condition"], row["use"])
        groups.setdefault(group, []).append(row)
    for (model, shots, seed, condition, use), rows in sorted(groups.items()):
        unresolved = sum(r["source"] == "llm" and r["item_id"] not in labels for r in rows)
        note = f"판정 미정 {unresolved}줄 제외" if unresolved else ""
        for name, (value, n) in metrics(rows, labels).items():
            out.append({**base, "condition": f"{condition}_shots{shots}", "model": model,
                        "eval_split": use, "seed": seed, "metric": name,
                        "value": "" if value is None else round(value, 4), "n": n,
                        "note": note})
    return out


# ---------- 명령 ----------

def cmd_generate(args):
    from src.llm.guardrail import check

    pairs = load_pairs(args.use, args.n, path=args.pairs, seed=args.input_seed)
    confusions = None
    if args.confusions:  # 열: word, confused_with
        confusions = {}
        for row in read_csv(args.confusions)[1]:
            confusions.setdefault(row["word"], []).append(row["confused_with"])
    inputs = make_inputs(pairs, args.conditions, confusions, args.input_seed)
    rows = []
    for model in args.models:
        call_ollama(build_messages(["카드"]), model=model, timeout=600)  # 예열
        for shots in args.shots:
            examples = load_pairs("fewshot", shots, path=args.pairs) if shots else []
            for seed in args.model_seeds:
                call = partial(call_ollama, seed=seed)
                for row in run_inputs(inputs, model, call, check, examples):
                    rows.append({**row, "shots": shots, "seed": seed, "use": args.use})
                print(model, f"예시 {shots}개, seed {seed} 완료")
    for number, row in enumerate(rows, 1):
        row["row_id"] = number
    write_csv(args.out, KEY_COLUMNS, rows)
    print(f"{len(rows)}줄 -> {args.out}")


def cmd_sheet(args):
    rows = read_csv(args.generations)[1]
    sheet, mapping = make_sheet(rows, args.seed)
    folder = Path(args.generations).parent
    stem = Path(args.generations).stem
    names = [folder / f"{stem}_judge_{who}.csv" for who in ("A", "B")]
    for path in names:
        write_csv(path, SHEET_COLUMNS, sheet)
    write_csv(folder / f"{stem}_key.csv", KEY_COLUMNS + ["item_id"],
              [{**r, "item_id": mapping.get(str(r["row_id"]), 0)} for r in rows])  # 0: 생성 실패
    print(f"판정할 문장 {len(sheet)}개 -> {names[0].name}, {names[1].name}")
    print(f"{stem}_key.csv와 원본 생성 파일은 평가자에게 보내지 않는다")


def cmd_score(args):
    key = read_csv(args.key)[1]
    for row in key:
        row["item_id"] = int(row["item_id"])
    first = read_judgments(read_csv(args.judge_a)[1], "A")
    second = read_judgments(read_csv(args.judge_b)[1], "B")
    resolved = read_judgments(read_csv(args.resolved)[1], "논의 결과") \
        if args.resolved else None
    labels, agreement = combine(first, second, resolved)
    new = result_rows(key, labels, agreement, len(first))
    old = read_csv(args.out)[1] if Path(args.out).is_file() else []
    write_csv(args.out, RESULT_COLUMNS, old + new)
    print(f"일치율 {agreement['all']:.3f}, 판정 미정 {len(first) - len(labels)}개")
    print(f"{len(new)}줄 -> {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--use", choices=["dev", "eval"], required=True)
    p.add_argument("--n", type=int, required=True, help="입력 문장 수")
    p.add_argument("--shots", nargs="+", type=int, default=[0])
    p.add_argument("--conditions", nargs="+", default=["normal"],
                   choices=["normal", "missing", "swapped"])
    p.add_argument("--confusions", help="인식 혼동 CSV. 열: word, confused_with")
    p.add_argument("--input-seed", type=int, default=42, help="입력 문장을 고르는 seed")
    p.add_argument("--model-seeds", nargs="+", type=int, default=[42],
                   help="모델에 넘기는 seed. 반복 확인은 42 43 44")
    p.add_argument("--pairs", default="data/corpus/pairs_ALL.jsonl")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("sheet")
    p.add_argument("--generations", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_sheet)

    p = sub.add_parser("score")
    p.add_argument("--key", required=True)
    p.add_argument("--judge-a", required=True)
    p.add_argument("--judge-b", required=True)
    p.add_argument("--resolved", help="의견이 달랐던 줄만 논의해 적은 CSV")
    p.add_argument("--out", default="results/exp3_llm.csv")
    p.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    if getattr(args, "out", None) and args.command == "generate" and Path(args.out).exists():
        parser.error(f"{args.out} 파일이 이미 있음. 덮어쓰지 않음")
    if args.command == "sheet":
        stem, folder = Path(args.generations).stem, Path(args.generations).parent
        if (folder / f"{stem}_judge_A.csv").exists():
            parser.error("판정표가 이미 있음. 판정한 내용을 덮어쓰지 않음")
    try:
        args.func(args)
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
