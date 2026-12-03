"""앞 단어로 후보 순서를 바로잡는다."""


def cooc_prob(table, previous, word, alpha=1.0):
    """동시출현 횟수를 확률로. 표의 모든 단어에 alpha를 더한다."""
    vocab, counts = table["vocab"], table["count"].get(previous, {})
    return (counts.get(word, 0) + alpha) / (sum(counts.values()) + alpha * len(vocab))


def context_prob(previous, word, bigram=None, cooc=None, mix=0.0):
    """mix는 상담 데이터의 비율. 0이면 시나리오 표, 1이면 상담 데이터. 근거가 없으면 1."""
    b = c = None
    if bigram and previous in bigram["prob"]:
        row = bigram["prob"][previous]
        b = row.get(word, min(row.values()))
    if cooc:
        c = cooc_prob(cooc, previous, word)
    if b is None and c is None:
        return 1.0
    b = c if b is None else b
    c = b if c is None else c
    return (1 - mix) * b + mix * c


def rerank(top5, previous, lam, bigram=None, cooc=None, mix=0.0, k=3, keep_top1=False):
    """점수 = 모델 확률 x 맥락 확률^lam. 맥락을 안 쓰면 score와 prob가 같다.

    keep_top1이면 모델 확률 1등이 k개에서 밀려났을 때 마지막 자리에 넣는다.
    """
    use = previous is not None and bool(lam) and bool(bigram or cooc)
    scored = []
    for item in top5:
        factor = context_prob(previous, item["word"], bigram, cooc, mix) ** lam if use else 1.0
        scored.append({**item, "score": item["prob"] * factor})
    if use:  # 다섯 개의 점수 합을 모델 확률 합과 같게 맞춤 (순서는 그대로)
        scale = sum(s["prob"] for s in scored) / (sum(s["score"] for s in scored) or 1.0)
        for s in scored:
            s["score"] *= scale
    ordered = sorted(scored, key=lambda s: -s["score"])
    result = ordered[:k]
    if keep_top1:
        best = max(scored, key=lambda s: s["prob"])
        if best not in result:
            result[-1] = best
    return result
