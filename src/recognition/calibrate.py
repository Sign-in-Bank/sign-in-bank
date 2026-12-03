"""검증 결과로 보정 온도와 확정 기준값을 정한다."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.utils import write_csv


def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def nll(probs, y):
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(logits, y):
    grid = np.exp(np.linspace(np.log(0.05), np.log(10), 400))
    return float(min(grid, key=lambda t: nll(softmax(logits, t), y)))


def ece(probs, y, bins=10):
    """보정 오차: 확신도 구간마다 |정답률 - 평균 확신도|를 샘플 수로 가중 평균."""
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in np.unique(which):
        m = which == b
        total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def threshold_table(probs, y):
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    in_top3 = (np.argsort(-probs, axis=1)[:, :3] == y[:, None]).any(axis=1)
    rows = []
    for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
        ok = conf >= t
        rows.append({
            "threshold": float(t),
            "confirm_rate": float(ok.mean()),
            "confirm_error_rate": float((~correct[ok]).mean()) if ok.any() else "",
            "candidate_rate": float((~ok).mean()),
            "top3_acc_on_candidates": float(in_top3[~ok].mean()) if (~ok).any() else "",
        })
    return rows


def choose_threshold(rows, max_error=0.05):
    """허용 오류율 안에서 확정 비율이 가장 큰 값. 같으면 더 높은 기준값. 없으면 None."""
    ok = [r for r in rows if r["confirm_rate"] > 0 and r["confirm_error_rate"] <= max_error]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["confirm_rate"], r["threshold"]))["threshold"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--max-error", type=float, default=0.05)
    args = parser.parse_args(argv)
    folder = Path(args.model_dir)
    with np.load(folder / "val_outputs.npz") as f:
        logits, y = f["logits"], f["y"]
    T = fit_temperature(logits, y)
    before, after = softmax(logits), softmax(logits, T)
    rows = threshold_table(after, y)
    threshold = choose_threshold(rows, args.max_error)
    write_csv(f"results/threshold_{folder.name}.csv", list(rows[0]), rows)
    (folder / "calibration.json").write_text(json.dumps(
        {"temperature": round(T, 3), "threshold": threshold, "reject_threshold": None,
         "lambda": None, "mix": None, "keep_top1": False}, indent=1), encoding="utf-8")
    print(f"T {T:.3f}  NLL {nll(before, y):.3f} -> {nll(after, y):.3f}  "
          f"ECE {ece(before, y):.3f} -> {ece(after, y):.3f}  threshold {threshold}")


if __name__ == "__main__":
    main()
