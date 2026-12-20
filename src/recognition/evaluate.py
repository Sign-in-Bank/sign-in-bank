"""고정한 모델을 한 분할에서 평가한다. test는 조건을 모두 고정한 뒤에만 실행한다."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.extract.make_split import read_split
from src.recognition.calibrate import ece, softmax
from src.recognition.data import load_arrays, select_rows
from src.recognition.metrics import evaluate
from src.recognition.predict import load_model
from src.recognition.results_io import append_results
from src.recognition.train import predict_logits
from src.utils import read_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--index", default="data/keypoints/index.csv")
    parser.add_argument("--split-file", default="data/splits/split_v1.csv")
    parser.add_argument("--out", default="results/exp1_final.csv")
    args = parser.parse_args(argv)

    folder = Path(args.model_dir)
    model, vocab, config, calibration = load_model(str(folder))
    seed = json.loads((folder / "config.json").read_text(encoding="utf-8"))["seed"]
    rows = read_csv(args.index)[1]
    if args.sources:
        rows = [r for r in rows if r["source"] in args.sources]
    rows = select_rows(rows, read_split(args.split_file), args.split, vocab)
    people = sorted({(r["source"], r["person_id"]) for r in rows})
    sources = sorted({r["source"] for r in rows})
    # 대표 점수는 all(출처를 합친 값). 출처별 점수는 낮을 때 AI Hub(OpenPose)와 말뭉치(MediaPipe) 중
    # 어느 쪽 문제인지 보려는 것(12/11 결정). 사람은 번호만 남김
    groups = [("all", rows)] + [
        (f"source_{src}", [r for r in rows if r["source"] == src]) for src in sources] + [
        (f"{p[0]}_person{i + 1}", [r for r in rows if (r["source"], r["person_id"]) == p])
        for i, p in enumerate(people)]
    for label, group in groups:
        X, y = load_arrays(group, vocab, config)
        logits = predict_logits(model, X, "cpu")
        if label == "all" and args.split == "test":
            # 맥락 최종 평가(context_eval --use eval)가 읽음. val_outputs.npz는 건드리지 않음
            np.savez(folder / "test_outputs.npz", logits=logits, y=y)
        probs = softmax(logits, calibration["temperature"])
        scores = evaluate(probs, y)
        scores["ece"] = ece(probs, y)
        threshold = calibration["threshold"]
        if threshold is not None:
            ok = probs.max(axis=1) >= threshold
            scores["confirm_rate"] = ok.mean()
            if ok.any():
                scores["confirm_error_rate"] = (probs.argmax(axis=1)[ok] != y[ok]).mean()
        append_results(args.out, scores, exp="exp1", condition=label, model=folder.name,
                       eval_split=args.split, n=len(y), seed=seed)
        print(label, len(y), {k: round(float(v), 3) for k, v in scores.items()})


if __name__ == "__main__":
    main()
