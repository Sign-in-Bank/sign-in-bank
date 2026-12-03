"""평가 지표. probs는 (N, 단어 수), y는 정답 번호."""
import numpy as np


def topk_acc(probs, y, k):
    top = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    return float((top == y[:, None]).any(axis=1).mean())


def per_class(probs, y):
    """정답이 있는 단어마다 (재현율, F1)."""
    pred = probs.argmax(axis=1)
    out = {}
    for c in np.unique(y):
        tp = int(((pred == c) & (y == c)).sum())
        n_true, n_pred = int((y == c).sum()), int((pred == c).sum())
        out[int(c)] = (tp / n_true, 2 * tp / (n_true + n_pred))
    return out


def evaluate(probs, y):
    values = np.array(list(per_class(probs, y).values()))
    return {"top1_acc": topk_acc(probs, y, 1), "top3_acc": topk_acc(probs, y, 3),
            "mean_class_acc": float(values[:, 0].mean()),
            "macro_f1": float(values[:, 1].mean())}
