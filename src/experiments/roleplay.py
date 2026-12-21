"""서비스 검증(역할극): 진행 순서를 섞어 정하고, 기록표를 조건별로 집계한다.

조건: words_only(단어만 전달), words_sentence(단어와 문장 함께 전달)
기록표(results/exp2_roleplay.csv) 한 줄 = 세션 하나.

하위 명령 (저장소 맨 위 폴더에서)
  order     참가자마다 시나리오 순서와 조건 순서를 섞어 진행표를 만든다
  template  빈 기록표를 만든다
  summary   조건별 집계와 확인 전후 변화
"""
import argparse
import random
from pathlib import Path

import numpy as np

from src.utils import read_csv, write_csv

CONDITIONS = ("words_only", "words_sentence")
COLUMNS = ["session_id", "participant", "condition", "scenario", "judge_a", "judge_b", "success",
           "time_sec", "n_reask", "n_confirm_card", "n_words", "n_wrong_before", "n_fixed",
           "n_wrong_after", "review_sec", "note"]
ORDER_COLUMNS = ["participant", "turn", "scenario", "condition"]
ROLEPLAY_CSV = "results/exp2_roleplay.csv"


def make_order(participants, scenarios, seed=42):
    """참가자마다 모든 시나리오를 두 조건으로 한 번씩 진행하는 순서.

    조건 순서는 참가자마다 번갈아(앞 조건이 늘 유리해지지 않게) 정하고, 시나리오 순서는 섞는다.
    같은 시나리오의 두 조건이 연속으로 오게 해서 시나리오 차이가 조건 비교에 섞이지 않게 한다.
    """
    rng = random.Random(seed)
    rows, turn_of = [], {}
    for k, person in enumerate(participants):
        order = list(scenarios)
        rng.shuffle(order)
        first = CONDITIONS[k % 2]
        second = CONDITIONS[1 - k % 2]
        for scenario in order:
            for cond in (first, second):
                turn_of[person] = turn_of.get(person, 0) + 1
                rows.append({"participant": person, "turn": turn_of[person],
                             "scenario": scenario, "condition": cond})
    return rows


def _num(rows, key):
    return [float(r[key]) for r in rows if r.get(key, "") != ""]


def summarize(rows):
    """조건별 집계. 시간·횟수는 평균과 중앙값, 비율은 세션을 합쳐 계산한다."""
    out = []
    for cond in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        if not sub:
            continue
        words = sum(_num(sub, "n_words"))
        before = sum(_num(sub, "n_wrong_before"))
        fixed = sum(_num(sub, "n_fixed"))
        after = sum(_num(sub, "n_wrong_after"))
        judged = [r for r in sub if r["judge_a"] != "" and r["judge_b"] != ""]
        times = _num(sub, "time_sec")
        out.append({
            "condition": cond, "sessions": len(sub),
            "participants": len({r["participant"] for r in sub}),
            "success_rate": round(float(np.mean(_num(sub, "success"))), 3) if _num(sub, "success") else "",
            "judge_agreement": round(float(np.mean([r["judge_a"] == r["judge_b"] for r in judged])), 3) if judged else "",
            "word_acc_before": round(1 - before / words, 3) if words else "",
            "fixed_rate": round(fixed / before, 3) if before else "",
            "wrong_before": int(before), "wrong_after": int(after),
            "time_mean": round(float(np.mean(times)), 1) if times else "",
            "time_median": round(float(np.median(times)), 1) if times else "",
            "reask_mean": round(float(np.mean(_num(sub, "n_reask"))), 2) if _num(sub, "n_reask") else "",
            "confirm_card_mean": round(float(np.mean(_num(sub, "n_confirm_card"))), 2) if _num(sub, "n_confirm_card") else "",
        })
    return out


SUMMARY_COLUMNS = ["condition", "sessions", "participants", "success_rate", "judge_agreement",
                   "word_acc_before", "fixed_rate", "wrong_before", "wrong_after", "time_mean",
                   "time_median", "reask_mean", "confirm_card_mean"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("order")
    o.add_argument("--participants", required=True, help="쉼표로 구분. 이름 대신 번호. 예: R01,R02,R03,R04")
    o.add_argument("--scenarios", required=True, help="쉼표로 구분. 예: S1,S2,S3")
    o.add_argument("--seed", type=int, default=42)
    o.add_argument("--out", default="results/exp2_order.csv")
    t = sub.add_parser("template")
    t.add_argument("--out", default=ROLEPLAY_CSV)
    s = sub.add_parser("summary")
    s.add_argument("--csv", default=ROLEPLAY_CSV)
    s.add_argument("--out", default="results/exp2_roleplay_summary.csv")
    args = ap.parse_args(argv)

    if args.cmd == "order":
        people = [p.strip() for p in args.participants.split(",") if p.strip()]
        scen = [p.strip() for p in args.scenarios.split(",") if p.strip()]
        rows = make_order(people, scen, args.seed)
        write_csv(args.out, ORDER_COLUMNS, rows)
        print(f"저장: {args.out} ({len(rows)}세션)")
    elif args.cmd == "template":
        if Path(args.out).exists():
            raise SystemExit(f"이미 있음(덮어쓰지 않음): {args.out}")
        write_csv(args.out, COLUMNS, [])
        print(f"저장: {args.out}")
    else:
        rows = summarize(read_csv(args.csv)[1])
        write_csv(args.out, SUMMARY_COLUMNS, rows)
        for r in rows:
            print(r)
        print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
