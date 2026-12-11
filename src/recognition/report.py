"""검증 결과로 단어별 정확도 표, 혼동 행렬, 보정 전후 그림을 만든다."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.recognition.calibrate import softmax  # noqa: E402
from src.recognition.metrics import per_class  # noqa: E402
from src.utils import write_csv  # noqa: E402

plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]  # 윈도우, 리눅스(Colab), 그 밖
plt.rcParams["axes.unicode_minus"] = False


def confusion(probs, y, n):
    table = np.zeros((n, n), dtype=int)
    np.add.at(table, (y, probs.argmax(axis=1)), 1)
    return table


def reliability(probs, y, bins=10):
    """구간별 (평균 확신도, 실제 정답률, 샘플 수)."""
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return [(float(conf[which == b].mean()), float(correct[which == b].mean()),
             int((which == b).sum())) for b in np.unique(which)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args(argv)
    folder = Path(args.model_dir)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    with np.load(folder / "val_outputs.npz") as f:
        logits, y = f["logits"], f["y"]
    path = folder / "calibration.json"
    T = json.loads(path.read_text(encoding="utf-8"))["temperature"] if path.is_file() else None
    probs = softmax(logits, T or 1.0)

    counts = np.bincount(y, minlength=len(vocab))
    write_csv(f"results/per_word_{folder.name}.csv", ["word", "n", "recall", "f1"], [
        {"word": vocab[c], "n": int(counts[c]), "recall": round(r, 4), "f1": round(f1, 4)}
        for c, (r, f1) in per_class(probs, y).items()])

    figures = Path("results/figures")
    figures.mkdir(parents=True, exist_ok=True)
    table = confusion(probs, y, len(vocab))
    size = max(6, len(vocab) * 0.35)
    plt.figure(figsize=(size, size))
    plt.imshow(table / np.maximum(table.sum(axis=1, keepdims=True), 1), cmap="Blues",
               vmin=0, vmax=1)
    plt.xticks(range(len(vocab)), vocab, rotation=90)
    plt.yticks(range(len(vocab)), vocab)
    plt.xlabel("모델의 답")
    plt.ylabel("정답")
    plt.colorbar(shrink=0.7)
    plt.tight_layout()
    plt.savefig(figures / f"confusion_{folder.name}.png", dpi=150)
    plt.close()

    if T:
        plt.figure(figsize=(5, 5))
        plt.plot([0, 1], [0, 1], "--", color="gray", label="완벽한 보정")
        for label, p in (("보정 전", softmax(logits)), ("보정 후", probs)):
            points = reliability(p, y)
            plt.plot([a for a, _, _ in points], [b for _, b, _ in points],
                     marker="o", label=label)
        plt.xlabel("확신도")
        plt.ylabel("실제 정답률")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures / f"reliability_{folder.name}.png", dpi=150)
        plt.close()
    print("단어별 표와 그림 저장: results/")


if __name__ == "__main__":
    main()
