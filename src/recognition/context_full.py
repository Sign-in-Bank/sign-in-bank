"""맥락 값을 순서의 모든 자리에서, 후보 화면이 뜨는 샘플 전부로 비교하고 사람 단위로 불확실성을 구한다.

context_eval은 순서 자리마다 샘플 하나를 무작위로 뽑는다. 여기서는 뽑지 않고 보정 확신도가
reject_threshold 이상 threshold 미만(후보 화면이 뜨는 경우)인 그 단어의 샘플을 전부 쓴다.
점수는 자리마다 평균을 낸 뒤 자리끼리 평균(자리 하나의 비중이 같음)한다.
bootstrap은 val(또는 test)의 사람을 다시 뽑아(중복 허용) 같은 계산을 반복한다.
"""
import json
from pathlib import Path

import numpy as np

from src.extract.make_split import read_split
from src.recognition.calibrate import softmax
from src.recognition.context import rerank
from src.recognition.data import open_cache, select_rows
from src.utils import read_csv

CONFIGS = [(lam, ctx) for lam in (0, 0.1, 0.25, 0.5, 0.75, 1) for ctx in ("previous", "all")
           if not (lam == 0 and ctx == "all")]


def load_split_outputs(folder, split, index="data/keypoints/index.csv",
                       split_file="data/splits/split_v1.csv"):
    """(확률, 정답, 샘플별 사람, 샘플별 출처, vocab). 순서는 evaluate.py의 all 줄과 같다."""
    folder = Path(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    cal = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    name = {"val": "val_outputs.npz", "test": "test_outputs.npz"}[split]
    with np.load(folder / name) as f:
        probs, y = softmax(f["logits"], cal["temperature"]), f["y"]
    rows = select_rows(read_csv(index)[1], read_split(split_file), split, vocab)
    if len(rows) != len(y):
        # 읽는 단계에서 빠진 샘플(flags 규칙 등)은 캐시에 'bad'로 남아 있다. 학습·평가와 같게 거른다.
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))["preprocess"]
        cache = open_cache(config)
        rows = [r for r in rows if (cache.get(r["sample_id"]) or ("ok",))[0] == "ok"]
    if len(rows) != len(y):
        raise ValueError(f"행 수 불일치: index {len(rows)} 대 출력 {len(y)}")
    people = np.array([f"{r['source']}:{r['person_id']}" for r in rows])
    sources = np.array([r["source"] for r in rows])
    if any(vocab[a] != r["word"] for a, r in zip(y[:200], rows[:200])):
        raise ValueError("정답 순서가 index와 다름")
    return probs, y, people, sources, vocab, cal


def candidate_mask(probs, cal):
    conf = probs.max(axis=1)
    return (conf >= cal["reject_threshold"]) & (conf < cal["threshold"])


def build_instances(sequences, vocab, y, mask):
    """[(자리 번호, 앞 단어, 다른 단어들, 샘플 번호)], 자리 개수, 자리별 순서 번호."""
    pools = {w: np.flatnonzero((y == i) & mask).tolist() for i, w in enumerate(vocab)}
    out, pos, seq_of = [], 0, []
    for s_no, s in enumerate(sequences):
        if len(s) < 2:
            continue
        for k, word in enumerate(s):
            for i in pools.get(word, []):
                out.append((pos, s[k - 1] if k else None, s[:k] + s[k + 1:], i))
            seq_of.append(s_no)
            pos += 1
    return out, pos, seq_of


def hits(instances, probs, y, vocab, cooc, configs=CONFIGS):
    """configs x 샘플 의 top3/top1 적중 행렬."""
    h3 = np.zeros((len(configs), len(instances)))
    h1 = np.zeros_like(h3)
    for n, (_, previous, others, i) in enumerate(instances):
        order = np.argsort(-probs[i])[:5]
        top5 = [{"word": vocab[j], "prob": float(probs[i, j])} for j in order]
        truth = vocab[y[i]]
        for c, (lam, ctx) in enumerate(configs):
            cand = [x["word"] for x in rerank(top5, previous, lam, None, cooc, 1,
                                              others=others if ctx == "all" else None)]
            h3[c, n] = truth in cand
            h1[c, n] = cand[0] == truth
    return h1, h3


def position_mean(h, inst_pos, n_pos, weight):
    """자리마다 가중 평균을 낸 뒤 샘플이 있는 자리끼리 평균. weight는 샘플별 가중치."""
    den = np.bincount(inst_pos, weights=weight, minlength=n_pos)
    ok = den > 0
    if not ok.any():
        return np.full(h.shape[0], np.nan)
    num = np.stack([np.bincount(inst_pos, weights=row * weight, minlength=n_pos) for row in h])
    return (num[:, ok] / den[ok]).mean(axis=1)


def bootstrap(h, instances, n_pos, people, n_boot=2000, seed=0):
    """사람 단위 bootstrap. (점수 행렬 n_boot x configs, 원래 점수)."""
    inst_pos = np.array([p for p, *_ in instances])
    inst_person = np.array([people[i] for *_, i in instances])
    uniq = sorted(set(people))
    base = position_mean(h, inst_pos, n_pos, np.ones(len(instances)))
    rng = np.random.default_rng(seed)
    out, cache = [], {}
    for _ in range(n_boot):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        count = {uniq[k]: int((pick == k).sum()) for k in range(len(uniq))}
        key = tuple(count[u] for u in uniq)
        if key not in cache:
            w = np.array([count[p] for p in inst_person], dtype=float)
            cache[key] = position_mean(h, inst_pos, n_pos, w)
        out.append(cache[key])
    out = np.array(out)
    return out[~np.isnan(out).any(axis=1)], base


def sequence_bootstrap(h, instances, n_pos, seq_of, n_boot=2000, seed=0):
    """순서 단위 bootstrap: 순서를 다시 뽑는다. 사람은 고정이라 사람 차이는 반영하지 못함."""
    inst_pos = np.array([p for p, *_ in instances])
    per_pos = np.full((h.shape[0], n_pos), np.nan)
    for p in range(n_pos):
        cols = inst_pos == p
        if cols.any():
            per_pos[:, p] = h[:, cols].mean(axis=1)
    seq_of = np.array(seq_of)
    n_seq = seq_of.max() + 1
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        count = np.bincount(rng.integers(0, n_seq, n_seq), minlength=n_seq)[seq_of]
        use = (count > 0) & ~np.isnan(per_pos[0])
        w = count[use]
        out.append((per_pos[:, use] * w).sum(axis=1) / w.sum())
    return np.array(out)
