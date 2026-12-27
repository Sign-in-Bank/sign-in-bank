"""단어 목록에 없는 수어를 넣었을 때 잘못 임시 확정하는 비율을 기준값별로 잰다."""
import argparse
from pathlib import Path

import numpy as np

from src.recognition.calibrate import softmax
from src.recognition.data import load_arrays
from src.recognition.predict import load_model
from src.recognition.train import predict_logits
from src.utils import read_csv, write_csv


def false_confirm_table(probs):
    conf = probs.max(axis=1)
    return [{"threshold": float(t), "false_confirm_rate": float((conf >= t).mean()),
             "n": len(conf)} for t in np.round(np.arange(0.30, 1.0, 0.01), 2)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--index", required=True,
                        help="목록 밖 수어만 담은 CSV. index.csv와 같은 열")
    args = parser.parse_args(argv)
    folder = Path(args.model_dir)
    model, vocab, config, calibration = load_model(str(folder))
    rows = read_csv(args.index)[1]
    inside = sorted({r["word"] for r in rows} & set(vocab))
    if inside:
        raise SystemExit(f"단어 목록 안의 단어가 섞여 있음: {inside}")
    # 목록 밖이라 정답 번호가 없다. 읽기 함수를 쓰려고 0번을 넣고 정답은 보지 않는다.
    X, _ = load_arrays([{**r, "word": vocab[0]} for r in rows], vocab, config)
    probs = softmax(predict_logits(model, X, "cpu"), calibration["temperature"])
    table = false_confirm_table(probs)
    write_csv(f"results/exp1_reject_{folder.name}.csv", list(table[0]), table)
    t = calibration["threshold"]
    if t is not None:
        print(f"기준값 {t}에서 잘못 확정 {(probs.max(axis=1) >= t).mean():.3f} (n={len(probs)})")
    print("목록 밖 샘플", len(probs), "개 평가")


if __name__ == "__main__":
    main()
