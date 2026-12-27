"""검증(val) 점수에서 헷갈리는 단어 쌍을 뽑아 LLM 담당에게 줄 CSV(word, confused_with)를 만든다.

시험(test)이 아니라 검증 출력(val_outputs.npz)을 쓴다. 시험 결과를 전달물에 섞지 않기 위해서다.
단어마다 모델이 잘못 고른 단어 중 비율이 min-rate 이상인 것을 많이 틀린 순으로 적는다.

실행: python -m src.recognition.confusion --model-dir models/transformer_pre_s42
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.recognition.calibrate import softmax
from src.utils import write_csv


def confused_pairs(pred, y, vocab, min_rate=0.05, min_count=3):
    rows = []
    for c, word in enumerate(vocab):
        n = int((y == c).sum())
        if not n:
            continue
        wrong = Counter(int(p) for p, t in zip(pred, y) if t == c and p != c)
        for other, k in wrong.most_common():
            if k >= min_count and k / n >= min_rate:
                rows.append({"word": word, "confused_with": vocab[other]})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--min-rate", type=float, default=0.05)
    parser.add_argument("--min-count", type=int, default=3)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    folder = Path(args.model_dir)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    cal = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    with np.load(folder / "val_outputs.npz") as f:
        probs, y = softmax(f["logits"], cal["temperature"]), f["y"]
    rows = confused_pairs(probs.argmax(axis=1), y, vocab, args.min_rate, args.min_count)
    out = args.out or f"results/confused_words_{folder.name}.csv"
    write_csv(out, ["word", "confused_with"], rows)
    print(f"{len(rows)}쌍 -> {out}")


if __name__ == "__main__":
    main()
