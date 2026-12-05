"""함께 인식한 다른 단어(또는 앞 단어)로 후보를 고른다."""
import math


def cooc_prob(table, previous, word, alpha=1.0):
    """동시출현 횟수를 확률로. 표의 모든 단어에 alpha를 더한다."""
    vocab, counts = table["vocab"], table["count"].get(previous, {})
    return (counts.get(word, 0) + alpha) / (sum(counts.values()) + alpha * len(vocab))


def context_prob(previous, word, bigram=None, cooc=None, mix=0.0, others=None):
    """mix는 상담 데이터의 비율. 0이면 시나리오 표, 1이면 상담 데이터. 근거가 없으면 1.

    시나리오 표는 순서를 보므로 앞 단어(previous)만 쓴다. 상담 데이터는 순서를 보지 않으므로
    others(함께 인식한 다른 단어들)를 주면 그 단어들과의 확률을 기하평균한다.
    """
    b = c = None
    if bigram and previous in bigram["prob"]:
        row = bigram["prob"][previous]
        b = row.get(word, min(row.values()))
    if cooc:
        refs = [w for w in _references(previous, others) if w != word and w in cooc["vocab"]]
        if refs:
            c = math.prod(cooc_prob(cooc, w, word) for w in refs) ** (1 / len(refs))
    if b is None and c is None:
        return 1.0
    b = c if b is None else b
    c = b if c is None else c
    return (1 - mix) * b + mix * c


def _references(previous, others):
    """상담 데이터에서 근거로 볼 단어. others가 없으면 앞 단어 하나."""
    return [w for w in ([previous] if others is None else others) if w]


def rerank(top5, previous, lam, bigram=None, cooc=None, mix=0.0, k=3, others=None):
    """후보 k개. 첫 칸은 항상 모델 1등(지금 단어)이고, 나머지는 점수 순.

    점수 = 모델 확률 x 맥락 확률^lam. 맥락을 안 쓰면 score와 prob가 같다.
    """
    use = bool(lam) and bool((bigram and previous) or (cooc and _references(previous, others)))
    scored = []
    for item in top5:
        factor = context_prob(previous, item["word"], bigram, cooc, mix, others) ** lam if use else 1.0
        scored.append({**item, "score": item["prob"] * factor})
    if use:  # 다섯 개의 점수 합을 모델 확률 합과 같게 맞춤 (순서는 그대로)
        scale = sum(s["prob"] for s in scored) / (sum(s["score"] for s in scored) or 1.0)
        for s in scored:
            s["score"] *= scale
    if not scored:
        return []
    best = max(scored, key=lambda s: s["prob"])
    rest = sorted((s for s in scored if s is not best), key=lambda s: -s["score"])
    return [best] + rest[:k - 1]
