"""기준 모델: 특징 + 랜덤포레스트 또는 XGBoost."""
import argparse
import datetime
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.recognition.data import load_dataset, read_words
from src.recognition.features import feature_matrix
from src.recognition.metrics import evaluate
from src.recognition.results_io import append_results
from src.utils import load_config, write_csv


def build(kind, seed):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                      random_state=seed, n_jobs=-1)
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                         random_state=seed, n_jobs=-1)


def full_probs(model, F, n_classes):
    probs = np.zeros((len(F), n_classes))
    probs[:, model.classes_] = model.predict_proba(F)
    return probs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", required=True)
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--model", choices=["rf", "xgb"], default="rf")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--index", default="data/keypoints/index.csv")
    parser.add_argument("--split-file", default="data/splits/split_v1.csv")
    parser.add_argument("--out", default="results/exp1_baseline.csv", help="점수를 쌓을 파일")
    args = parser.parse_args(argv)

    vocab = read_words(args.words)
    where = (args.index, args.split_file, args.sources)
    X_train, y_train = load_dataset("train", vocab, *where)
    X_val, y_val = load_dataset("val", vocab, *where)
    missing = [vocab[i] for i in range(len(vocab)) if i not in set(y_train)]
    if missing:
        raise SystemExit(f"학습 샘플이 없는 단어: {missing}")
    F_train, names = feature_matrix(X_train)
    F_val, _ = feature_matrix(X_val)
    model = build(args.model, args.seed).fit(F_train, y_train)
    probs = full_probs(model, F_val, len(vocab))
    scores = evaluate(probs, y_val)

    name = f"baseline_{args.model}_{datetime.date.today():%Y%m%d}_s{args.seed}"
    out = Path("models") / name
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "features": names, "preprocess": load_config()},
        ensure_ascii=False, indent=1), encoding="utf-8")
    # report.py가 읽는 형식. 확률의 로그를 점수 칸에 저장
    np.savez(out / "val_outputs.npz", logits=np.log(probs + 1e-9), y=y_val)
    importance = sorted(zip(names, model.feature_importances_), key=lambda x: -x[1])
    write_csv(f"results/feature_importance_{name}.csv", ["feature", "importance"],
              [{"feature": n, "importance": round(float(v), 5)} for n, v in importance])
    append_results(args.out, scores, exp="exp1", condition="baseline",
                   model=name, train_data="train", eval_split="val", n=len(y_val),
                   seed=args.seed)
    print(name, {k: round(v, 3) for k, v in scores.items()})


if __name__ == "__main__":
    main()
