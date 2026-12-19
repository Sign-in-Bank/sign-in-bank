"""v2(약 500단어)용 단어 목록 만들기 도구.

하위 명령
  consult-freq  상담 질문의 단어 빈도와 업무 묶음별 빈도를 센다 (문장은 저장하지 않음)
  candidates    AI Hub 단어(이름 기준)별 사람 수와 쓸 수 있는 샘플 수 표를 만든다
  pick          새 단어 후보(상담 몫 + 일상 몫)를 뽑아 초안 표를 만든다
  lookalike     새 단어 영상을 기존 모델에 넣어 어느 단어로 읽히는지 본다 (약한 참고 신호)
  group-scores  저장된 검증 출력(val_outputs.npz)을 전체, 금융 61, 새 439 그룹으로 나눠 채점한다
  index         v2 단어 목록으로 AI Hub 좌표 목록의 단어 이름을 바꾼 새 목록을 만든다

원본 좌표 목록(index.csv)과 분할 파일(split_v1.csv)은 바꾸지 않는다.
"""
import argparse
import collections
import csv
import io
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from src.utils import read_csv, write_csv

# 형태소 분석에서 단어로 셀 품사: 명사, 대명사, 수사, 동사, 형용사, 부사, 관형사, 감탄사, 어근
KEEP_TAGS = {"NNG", "NNP", "NP", "NR", "VV", "VA", "MAG", "MM", "IC", "XR"}
VERB_TAGS = ("VV", "VA")
TOTAL_ROW = "__total__"  # consult-freq 결과 첫 줄: 묶음별 전체 질문 수

# 상담 몫에서 제외하는 말. 이유를 결과 표에 남긴다.
NUMBERS = frozenset("일 이 삼 사 오 육 칠 팔 구 십 백 천 만 영 이천 천만".split())  # 숫자는 키패드로 받음
FRAGMENTS = frozenset(
    "입 간 비 달다 위 호수 손 새 달 날 서다 쓰다 주다 오다 가다 이것 이상 방금 아까 잠기다 마지막".split())
PROPER = frozenset("삼성 베트남 싱가폴 이천 백화점".split())
LOAN_TERMS = ("대출 전세 미납 압류 완납 일시불 월세 계약금 부동산 면제 "
              "거절 회생 폐업 등록금 집주인 이의 확인서 퇴사").split()
LOAN_KEEP = 10  # 대출 전용어는 앞의 10개까지만 허용


def usable_words(candidates, min_samples=80, min_val=3, min_test=3):
    """쓸 수 있는 AI Hub 단어 이름 집합."""
    return {w for w, r in candidates.items()
            if int(r["samples"]) >= min_samples
            and int(r["val_persons"]) >= min_val and int(r["test_persons"]) >= min_test}


def exclusion_reason(word):
    """상담 몫에서 제외할 이유. 없으면 빈 글자."""
    if word in NUMBERS:
        return "숫자(키패드 사용)"
    if word in FRAGMENTS:
        return "조각, 지시어, 너무 일반적(일상 몫에서 다시 봄)"
    if word in PROPER:
        return "고유명사"
    if word in LOAN_TERMS[LOAN_KEEP:]:
        return f"대출 전용어 상한({LOAN_KEEP}개)"
    return ""


def macro_share(row, shard_names, totals):
    """업무 묶음마다 (그 단어가 나온 질문 수 / 묶음의 질문 수)를 구해 평균."""
    return sum(int(row[s]) / totals[s] for s in shard_names) / len(shard_names)


def pick_consult(consult_rows, usable, known, min_questions, share, shard_names, totals):
    """상담 몫: (뽑힌 줄 목록, 제외 {단어: 이유}). known은 이미 학습 단어인 것(제외)."""
    rows = []
    for r in consult_rows:
        w = r["lemma"]
        if w == TOTAL_ROW or w in known or w not in usable or int(r["questions"]) < min_questions:
            continue
        rows.append({"word": w, "questions": int(r["questions"]),
                     "macro": macro_share(r, shard_names, totals)})
    rows.sort(key=lambda x: (-x["macro"], -x["questions"], x["word"]))  # 동점은 질문 수, 글자순
    kept, excluded = [], collections.OrderedDict()
    for x in rows:
        why = exclusion_reason(x["word"])
        if why:
            excluded[x["word"]] = why
        else:
            kept.append(x)
    return kept[:share], excluded


def parse_learner_list(text):
    """한국어 학습용 어휘 목록 -> {단어: (순위, 등급)}. 같은 글자(동형어)는 순위가 높은 것."""
    out = {}
    for line in text.splitlines()[2:]:
        p = line.split("\t")
        if len(p) < 5 or not p[0].strip().isdigit():
            continue
        word = re.sub(r"\d+$", "", p[1].strip())
        rank, grade = int(p[0]), p[4].strip()
        if word not in out or rank < out[word][0]:
            out[word] = (rank, grade)
    return out


def pick_daily(learner, usable, known, taken, count):
    """일상 몫: 등급(A, B, C), 순위순. taken은 상담 몫으로 이미 뽑은 단어."""
    eligible = sorted((grade, rank, w) for w, (rank, grade) in learner.items()
                      if w in usable and w not in known and w not in taken
                      and w not in NUMBERS and w not in PROPER)
    return eligible[:count], eligible[count:]


def rename_index_rows(rows, meta_gloss, new_words, known_words):
    """AI Hub 줄의 word를 단어 이름으로 바꾼다. 이미 학습 단어 이름인 줄은 그대로.

    같은 이름의 word_id는 이름이 같아서 한 단어로 합쳐진다. 바꾼 줄 수를 함께 돌려준다.
    """
    known, new = set(known_words), set(new_words)
    out, changed = [], 0
    for r in rows:
        r = dict(r)
        if r["source"] == "aihub" and r["word"] not in known:
            gloss = meta_gloss.get(r["sample_id"])
            if gloss in new:
                r["word"] = gloss
                changed += 1
        out.append(r)
    return out, changed


def group_scores(probs, y, groups):
    """그룹별 점수. groups는 {이름: 단어 번호 집합}.

    top1, top3: 정답이 그 그룹에 속한 샘플만. macro_f1, mean_class_acc: 그 그룹 단어 가운데
    검증에 정답이 있는 단어의 평균(단어별 F1은 검증 전체 예측으로 계산해 metrics.evaluate와 같음).
    """
    from src.recognition.metrics import per_class, topk_acc

    per = per_class(probs, y)
    out = {}
    for name, members in groups.items():
        mask = np.isin(y, sorted(members))
        classes = [c for c in per if c in members]
        out[name] = {
            "n": int(mask.sum()), "words": len(classes),
            "top1_acc": topk_acc(probs[mask], y[mask], 1),
            "top3_acc": topk_acc(probs[mask], y[mask], 3),
            "mean_class_acc": float(np.mean([per[c][0] for c in classes])),
            "macro_f1": float(np.mean([per[c][1] for c in classes]))}
    return out


def v2_groups(n_words, n_old=61):
    return {"all": set(range(n_words)), "finance61": set(range(n_old)),
            "new": set(range(n_old, n_words))}


# ---------------------------------------------------------------- 하위 명령

def cmd_group_scores(args):
    from src.recognition.calibrate import softmax

    rows = []
    for folder in args.model_dir:
        data = np.load(Path(folder) / "val_outputs.npz")
        probs = softmax(data["logits"])  # 온도 1: 순위(top-k, 정답 단어)는 온도와 무관
        for name, sc in group_scores(probs, data["y"], v2_groups(probs.shape[1])).items():
            rows.append({"model": Path(folder).name, "group": name, **{
                k: (v if k in ("n", "words") else round(v, 4)) for k, v in sc.items()}})
    columns = ["model", "group", "n", "words", "top1_acc", "top3_acc", "mean_class_acc", "macro_f1"]
    for r in rows:
        print(" ".join(str(r[c]) for c in columns))
    if args.out:
        write_csv(args.out, columns, rows)
        print("->", args.out)

def cmd_consult_freq(args):
    from kiwipiepy import Kiwi

    kiwi = Kiwi()

    def lemmas(text):
        found = set()
        for t in kiwi.tokenize(text):
            tag = t.tag.split("-")[0]
            if tag in KEEP_TAGS:
                found.add(t.form + "다" if tag in VERB_TAGS else t.form)
        return found

    counts, shards, totals = collections.Counter(), collections.defaultdict(collections.Counter), {}
    topics = collections.defaultdict(set)
    prefix = f"{args.split}_bk_"
    with zipfile.ZipFile(args.zip) as outer:
        names = sorted(n for n in outer.namelist()
                       if PurePosixPath(n).name.startswith(prefix) and n.endswith(".zip"))
        if not names:
            raise SystemExit(f"{prefix}*.zip을 찾지 못함: {args.zip}")
        for name in names:
            shard = PurePosixPath(name).name[:-4]
            totals[shard] = 0
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                for member in sorted(inner.namelist()):
                    if not member.endswith(".json"):
                        continue
                    data = json.loads(inner.read(member).decode("utf-8-sig"))
                    topic = data["consulting"]["consulting_topic"]
                    items = data["qa_data"]
                    for item in items if isinstance(items, list) else [items]:
                        totals[shard] += 1
                        for w in sorted(lemmas(item["input"]["question"])):  # 같은 횟수끼리 순서 고정
                            counts[w] += 1
                            topics[w].add(topic)
                            shards[w][shard] += 1
            print(shard, "질문", totals[shard], flush=True)
    names = sorted(totals)
    columns = ["lemma", "questions", "topics", "shards"] + names
    rows = [{"lemma": TOTAL_ROW, "questions": sum(totals.values()), "topics": "", "shards": len(names),
             **{s: totals[s] for s in names}}]
    for w, n in counts.most_common():
        rows.append({"lemma": w, "questions": n, "topics": len(topics[w]), "shards": len(shards[w]),
                     **{s: shards[w].get(s, 0) for s in names}})
    write_csv(args.out, columns, rows)
    print(f"질문 {sum(totals.values())}개, 단어 종류 {len(counts)}개 -> {args.out}")


def cmd_candidates(args):
    from src.extract.make_split import read_split

    assignment = read_split(args.split_file)
    train_words = set(Path(args.words).read_text(encoding="utf-8-sig").split()) if args.words else set()
    stats = collections.defaultdict(lambda: {"ids": set(), "n": 0, "bad": 0,
                                             "p": collections.defaultdict(set)})
    for r in read_csv(args.meta)[1]:
        x = stats[r["word"]]
        x["ids"].add(r["word_id"])
        flags = (r["flags"] or "").split()
        bad = "label_issue" in flags or (r["view"] in ("F", "L") and float(r["label_fps"] or 30) < 20)
        if bad:
            x["bad"] += 1
            continue
        x["n"] += 1
        x["p"][assignment.get(("aihub", r["person_id"]), "?")].add(r["person_id"])
    rows = [{"word": w, "word_ids": len(x["ids"]), "samples": x["n"], "excluded": x["bad"],
             "train_persons": len(x["p"]["train"]), "val_persons": len(x["p"]["val"]),
             "test_persons": len(x["p"]["test"]), "in_61": "Y" if w in train_words else ""}
            for w, x in stats.items()]
    rows.sort(key=lambda r: (-r["samples"], r["word"]))
    write_csv(args.out, list(rows[0]), rows)
    print(f"AI Hub 단어 이름 {len(rows)}개 -> {args.out}")


def shard_totals(total_row, shard_names, given):
    """묶음별 전체 질문 수. 빈도 파일의 총계 줄이 있으면 그것을, 없으면 --shard-totals를 쓴다."""
    if total_row is not None:
        return {s: int(total_row[s]) for s in shard_names}
    if not given:
        raise SystemExit("빈도 파일에 총계 줄이 없음: --shard-totals 를 묶음 순서대로 주세요")
    numbers = [int(x) for x in given.split(",")]
    if len(numbers) != len(shard_names):
        raise SystemExit(f"--shard-totals는 {len(shard_names)}개여야 함")
    return dict(zip(shard_names, numbers))


def cmd_pick(args):
    candidates = {r["word"]: r for r in read_csv(args.candidates)[1]}
    known = set(Path(args.words).read_text(encoding="utf-8-sig").split())
    usable = usable_words(candidates)
    consult = read_csv(args.consult)[1]
    total_row = next((r for r in consult if r["lemma"] == TOTAL_ROW), None)
    shard_names = [k for k in consult[0] if k not in ("lemma", "questions", "topics", "shards")]
    totals = shard_totals(total_row, shard_names, args.shard_totals)
    daily_count = args.total - args.consult_share
    consult_pick, excluded = pick_consult(consult, usable, known, args.min_questions,
                                          args.consult_share, shard_names, totals)
    learner = parse_learner_list(Path(args.learner).read_text(encoding="cp949"))
    daily, rest = pick_daily(learner, usable, known, {x["word"] for x in consult_pick}, daily_count)
    rows = [{"word": x["word"], "몫": "상담", "근거": f"질문{x['questions']}",
             "비율평균": round(x["macro"], 4)} for x in consult_pick]
    rows += [{"word": w, "몫": "일상", "근거": f"{g}등급 순위{r}", "비율평균": ""}
             for g, r, w in daily]
    write_csv(args.out, ["word", "몫", "근거", "비율평균"], rows)
    write_csv(str(Path(args.out).with_suffix("")) + "_excluded.csv", ["word", "reason"],
              [{"word": w, "reason": why} for w, why in excluded.items()])
    print(f"상담 몫 {len(consult_pick)}개, 일상 몫 {len(daily)}개 (일상 후보 남은 것 {len(rest)}개), "
          f"상담 몫에서 제외 {len(excluded)}개 -> {args.out}")


def cmd_lookalike(args):
    import numpy as np

    from src.extract.make_split import read_split
    from src.recognition.calibrate import softmax
    from src.recognition.data import load_arrays
    from src.recognition.predict import load_model
    from src.recognition.train import predict_logits

    picks = [r["word"] for r in read_csv(args.words)[1]]
    wanted = set(picks)
    meta = {r["sample_id"]: r["word"] for r in read_csv(args.meta)[1]}
    assignment = read_split(args.split_file)
    rows = []
    for r in read_csv(args.index)[1]:
        if r["source"] != "aihub" or assignment.get((r["source"], r["person_id"])) != "val":
            continue
        gloss = meta.get(r["sample_id"])
        if gloss in wanted:
            rows.append({**r, "word": gloss})
    model, vocab, config, calibration = load_model(args.model_dir)
    x, y = load_arrays(rows, picks, config, cache=None)  # 공용 캐시 파일은 건드리지 않음
    probs = softmax(predict_logits(model, x, "cpu"), calibration["temperature"])
    top, peak = probs.argmax(1), probs.max(1)
    by = collections.defaultdict(list)
    for i, w in enumerate(y):
        by[picks[w]].append(i)
    out = []
    for w, ix in by.items():
        modal, n = collections.Counter(vocab[top[i]] for i in ix).most_common(1)[0]
        out.append({"word": w, "samples": len(ix),
                    "mean_max_prob": round(float(np.mean(peak[ix])), 3),
                    "modal_word": modal, "modal_share": round(n / len(ix), 2),
                    "mean_prob_of_modal": round(float(np.mean([probs[i, vocab.index(modal)] for i in ix])), 3)})
    write_csv(args.out, list(out[0]), out)
    print(f"{len(out)}개 단어, 샘플 {len(x)}개 -> {args.out}")


def cmd_index(args):
    words = Path(args.words).read_text(encoding="utf-8-sig").split()
    if len(words) != len(set(words)):
        raise SystemExit("단어 목록에 같은 단어가 두 번 있음")
    known = set(Path(args.known_words).read_text(encoding="utf-8-sig").split())
    new = [w for w in words if w not in known]
    meta = {r["sample_id"]: r["word"] for r in read_csv(args.meta)[1]}
    columns, rows = read_csv(args.index)
    out, changed = rename_index_rows(rows, meta, new, known)
    present = {r["word"] for r in out}
    missing = [w for w in words if w not in present]
    if missing:
        raise SystemExit(f"좌표가 없는 단어 {len(missing)}개: {missing[:10]}")
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} 파일이 이미 있음. 덮어쓰지 않음")
    write_csv(args.out, columns, out)
    print(f"새 단어 {len(new)}개, 이름을 바꾼 줄 {changed}개 -> {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("consult-freq")
    p.add_argument("--zip", required=True, help="금융분야 고객상담 데이터 zip")
    p.add_argument("--split", choices=["TL", "VL"], default="TL")
    p.add_argument("--out", default="results/consult_word_freq.csv")
    p.set_defaults(func=cmd_consult_freq)

    p = sub.add_parser("candidates")
    p.add_argument("--meta", default="data/keypoints/aihub/meta.csv")
    p.add_argument("--split-file", default="data/splits/split_v1.csv")
    p.add_argument("--words", default="assets/train_words.txt", help="v1 학습 단어(표시용)")
    p.add_argument("--out", default="results/aihub_word_candidates.csv")
    p.set_defaults(func=cmd_candidates)

    p = sub.add_parser("pick")
    p.add_argument("--candidates", default="results/aihub_word_candidates.csv")
    p.add_argument("--consult", default="results/consult_word_freq.csv")
    p.add_argument("--learner", default="data/external/kr_learner_vocab/raw.txt",
                   help="국립국어원 한국어 학습용 어휘 목록(cp949)")
    p.add_argument("--words", default="assets/train_words.txt", help="이미 학습하는 단어(v1)")
    p.add_argument("--total", type=int, default=439, help="새 단어 수")
    p.add_argument("--consult-share", type=int, default=150, help="그중 상담 몫")
    p.add_argument("--min-questions", type=int, default=5)
    p.add_argument("--shard-totals", help="묶음별 전체 질문 수(쉼표). 빈도 파일에 총계 줄이 없을 때만")
    p.add_argument("--out", default="results/words_v2_pick_draft.csv")
    p.set_defaults(func=cmd_pick)

    p = sub.add_parser("lookalike")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--words", default="results/words_v2_pick_draft.csv")
    p.add_argument("--meta", default="data/keypoints/aihub/meta.csv")
    p.add_argument("--index", default="data/keypoints/index.csv")
    p.add_argument("--split-file", default="data/splits/split_v1.csv")
    p.add_argument("--out", default="results/words_v2_confusion.csv")
    p.set_defaults(func=cmd_lookalike)

    p = sub.add_parser("group-scores")
    p.add_argument("--model-dir", nargs="+", required=True)
    p.add_argument("--out")
    p.set_defaults(func=cmd_group_scores)

    p = sub.add_parser("index")
    p.add_argument("--words", required=True, help="v2 단어 목록(예: assets/words_v2.txt)")
    p.add_argument("--known-words", default="assets/train_words.txt")
    p.add_argument("--meta", default="data/keypoints/aihub/meta.csv")
    p.add_argument("--index", default="data/keypoints/index.csv")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_index)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
