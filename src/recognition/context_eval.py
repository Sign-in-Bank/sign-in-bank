"""단어 순서에 샘플을 붙여 맥락 반영 세기(lambda), 섞는 비율(mix), 근거 단어 범위를 비교한다.

근거 단어 범위(context): previous는 앞 단어 하나, all은 같은 순서의 다른 단어 모두.
all은 다른 단어를 정답으로 넣으므로 실제(인식이 틀릴 수 있음)보다 좋게 나온다.
후보 첫 칸은 항상 모델 1등이라 비교는 후보 3개 안 정답률(top3_acc)로 한다.
--bigram 파일이 없으면 상담 데이터 표만 쓴다.

--use tune: 검증 분할 점수(val_outputs.npz)로 값을 고른다.
--use eval: 시험 분할 점수(test_outputs.npz, evaluate --split test가 만듦)로 고른 값만 평가한다.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from src.recognition.calibrate import softmax
from src.recognition.context import rerank
from src.utils import read_csv, write_csv

LAMBDAS = (0, 0.1, 0.25, 0.5, 0.75, 1)
MIXES = (0, 0.25, 0.5, 0.75, 1)
CONTEXTS = ("previous", "all")
# 어느 분할의 점수를 읽을지는 용도에서 정해짐. 직접 고르지 못하게 해 섞이는 것을 막음
OUTPUTS = {"tune": "val_outputs.npz", "eval": "test_outputs.npz"}


def attach_samples(sequences, vocab, y, seed):
    """(앞 단어, 다른 단어들, 샘플 번호) 목록. 단어가 하나뿐인 순서는 맥락이 없어 뺀다."""
    rng = random.Random(seed)
    pools = {w: np.flatnonzero(y == i).tolist() for i, w in enumerate(vocab)}
    used = [s for s in sequences if len(s) > 1]
    missing = sorted({w for s in used for w in s if not pools.get(w)})
    if missing:
        raise ValueError(f"붙일 샘플이 없는 단어: {missing}")
    return [(s[k - 1] if k else None, s[:k] + s[k + 1:], rng.choice(pools[word]))
            for s in used for k, word in enumerate(s)]


def score(pairs, probs, y, vocab, lam, mix, bigram, cooc, context="all"):
    hit1 = hit3 = entered = dropped = 0
    for previous, others, i in pairs:
        order = np.argsort(-probs[i])[:5]
        top5 = [{"word": vocab[j], "prob": float(probs[i, j])} for j in order]
        after = [c["word"] for c in rerank(top5, previous, lam, bigram, cooc, mix,
                                           others=others if context == "all" else None)]
        before = [t["word"] for t in top5[:3]]
        truth = vocab[y[i]]
        hit1 += after[0] == truth
        hit3 += truth in after
        entered += truth in after and truth not in before
        dropped += truth in before and truth not in after
    return {"lambda": lam, "mix": mix, "context": context,
            "top1_acc": hit1 / len(pairs),
            "top3_acc": hit3 / len(pairs), "entered": entered, "dropped": dropped,
            "n": len(pairs)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--sequences", default="assets/scenarios/sequences.csv")
    parser.add_argument("--use", choices=["tune", "eval"], default="tune")
    parser.add_argument("--bigram", default="models/context/bigram_v1.json")
    parser.add_argument("--cooc", default="data/context/cooc_v1.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    folder = Path(args.model_dir)

    def read_json(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    vocab = read_json(folder / "vocab.json")
    calibration = read_json(folder / "calibration.json")
    if args.use == "eval" and (calibration.get("lambda") is None
                               or calibration.get("mix") is None):
        parser.error("calibration.json에 lambda와 mix가 없음. tune으로 고른 값을 먼저 적어야 함")
    outputs = folder / OUTPUTS[args.use]
    if not outputs.is_file():
        parser.error(f"{outputs} 파일이 없음. eval은 evaluate --split test를 먼저 실행해야 함")
    with np.load(outputs) as f:
        probs, y = softmax(f["logits"], calibration["temperature"]), f["y"]
    bigram = read_json(args.bigram) if Path(args.bigram).is_file() else None
    cooc = read_json(args.cooc)
    sequences = [r["words"].split() for r in read_csv(args.sequences)[1]
                 if r["use"] == args.use]
    pairs = attach_samples(sequences, vocab, y, args.seed)
    if args.use == "eval":  # 평가용에서는 맥락 없음과, tune에서 고른 값만 비교
        grid = [(0, 0, "previous"), (calibration["lambda"], calibration["mix"],
                                     calibration.get("context") or "all")]
    else:
        mixes = MIXES if bigram else (1,)
        grid = [(lam, mix, context) for lam in LAMBDAS for mix in mixes
                for context in CONTEXTS]
    rows = [score(pairs, probs, y, vocab, lam, mix, bigram, cooc, context)
            for lam, mix, context in grid]
    write_csv(f"results/exp1_context_{folder.name}_{args.use}.csv", list(rows[0]), rows)
    if args.use == "tune":
        print("후보 3개 안 정답이 가장 많고 lambda가 작은 줄:",
              max(rows, key=lambda r: (r["top3_acc"], -r["lambda"])))
    else:
        for row in rows:
            print(row)


if __name__ == "__main__":
    main()
