"""시연용 모델: v2 두 모델을 복사해 팀 웹캠 녹화와 수어사전 영상으로 이어서 학습한다.

원래 v2 모델 폴더는 읽기만 한다. 결과는 models/<name>_transformer, models/<name>_gru,
models/<name>_ensemble.json에 저장하며 predict_ensemble(recipe=...)로 바로 쓸 수 있다.

학습 자료
  말뭉치, AI Hub  split_v1의 train 중 단어당 최대 120개
  팀 녹화         data/from_P*, data/team (웹캠과 휴대폰)
  사전 영상       data/external/sldict (--extract-dict로 영상에서 좌표를 뽑는다)

시험
  --holdout P02   그 사람의 녹화를 모두 빼고 학습한 뒤 그 사람으로 채점 (처음 보는 사람)
  --no-team       팀 녹화를 하나도 넣지 않고 학습한 뒤 팀 녹화 전체로 채점
  --full          출력 500단어를 그대로 두고 학습한다 (나머지 단어는 OTHER_PER_WORD개씩 섞는다).
                  시험에서 500, 61, 녹화 단어 중 고른 점수와 원래 test 점수를 학습 전후로 함께 낸다.
  둘 다 없으면 전부 넣어 시연용 모델을 저장한다. 이 모델은 같은 녹화로 채점할 수 없다.

예: python -m src.recognition.finetune_demo --name demo
"""
import argparse
import copy
import json
import random
from collections import defaultdict
from glob import glob
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.extract.make_split import read_split
from src.extract.to_common import mediapipe_to_common
from src.preprocess.normalize import preprocess_with_config
from src.recognition.augment import augment
from src.recognition.data import cut_row, default_tables, read_words, select_rows
from src.recognition.predict import load_ensemble
from src.recognition.segment import find_segments
from src.utils import load_config, read_csv

BASE_RECIPE = "models/v2_ensemble.json"
# 직전 단어로 후보를 다시 고르는 설정. 원래 모델 값을 그대로 이어받는다
CONTEXT_KEYS = ("lambda", "mix", "context", "context_table")
DICT_DIR = "data/external/sldict"
INDEX = "data/keypoints/index_v2.csv"
SPLIT = "data/splits/split_v1.csv"
WORDS = "assets/train_words.txt"
PER_WORD = 120      # 말뭉치, AI Hub에서 단어당 쓰는 최대 개수
TEAM_COPIES = 12    # 팀 녹화 하나당 흉내 낸 사본 수
DICT_COPIES = 30    # 사전 영상은 단어당 하나뿐이라 더 많이 만든다
BATCH = 128
OTHER_PER_WORD = 20  # --full에서 학습 단어 61개 밖의 단어당 개수


def cut(kp, fps):
    segments = find_segments(kp, fps)
    if not segments:
        return kp
    first, last = max(segments, key=lambda s: s[1] - s[0])
    return kp[first:last + 1]


def read_raw(path):
    with np.load(path) as f:
        kp = mediapipe_to_common(f["raw"], int(f["width"]), int(f["height"]))
        return cut(kp, float(f["fps"]))


def team_clips():
    """(사람, 단어, 좌표) 목록. 평가용 녹화(data/from_P*)와 기존 팀 영상(data/team)."""
    out = []
    for root in sorted(glob("data/from_P*")) + ["data/team"]:
        for r in read_csv(f"{root}/index.csv")[1]:
            out.append((r["person_id"], r["word"], read_raw(f"{root}/{r['path']}")))
    return out


def dict_clips():
    return [("DICT", Path(p).stem, read_raw(p)) for p in sorted(glob(f"{DICT_DIR}/*.npz"))]


def extract_dict(video_dir):
    """사전 영상(단어__번호.mp4) -> data/external/sldict/단어.npz"""
    from src.extract.import_team_videos import read_video
    from src.extract.mp_extract import DEFAULT_MODEL

    Path(DICT_DIR).mkdir(parents=True, exist_ok=True)
    for path in sorted(glob(f"{video_dir}/*.mp4")):
        word = Path(path).stem.split("__")[0]
        raw, fps, size = read_video(path, DEFAULT_MODEL)
        np.savez(f"{DICT_DIR}/{word}.npz", raw=raw, fps=fps, width=size[0], height=size[1])
        print(word, len(raw))


def reference_clips(words, seed=0, limits=None, split="train"):
    rows = read_csv(INDEX)[1]
    rows = [r for r in select_rows(rows, read_split(SPLIT), split, words)
            if r["source"] != "team"]
    by_word = defaultdict(list)
    for r in rows:
        by_word[r["word"]].append(r)
    rng = random.Random(seed)
    tables, margin = default_tables(), load_config()["margin_sec"]
    out = []
    for w in words:
        limit = PER_WORD if limits is None else limits[w]
        for r in rng.sample(by_word[w], min(limit, len(by_word[w]))):
            with np.load(r["path"]) as f:
                clip, _ = cut_row(r, f["kp"], float(f["fps"]), tables, margin)
            if clip is not None:
                out.append((r["source"], w, clip))
    return out


def jitter(kp, rng):
    """웹캠 상황 흉내: 속도, 앞뒤 잘림, 크기/회전/위치, 손 검출 끊김, 잡음."""
    n = len(kp)
    k = kp.astype(np.float64).copy()
    a = int(rng.integers(0, int(n * 0.12) + 1))
    b = n - int(rng.integers(0, int(n * 0.12) + 1))
    if b - a >= 5:
        k = k[a:b]
    m = max(5, int(len(k) * rng.uniform(0.6, 1.2)))
    t = np.linspace(0, 1, m) ** rng.uniform(0.8, 1.25) * (len(k) - 1)
    k = k[np.round(t).astype(int)]
    center = np.nanmean((k[:, 0] + k[:, 1]) / 2, axis=0)
    width = np.nanmedian(np.linalg.norm(k[:, 0] - k[:, 1], axis=1))
    th = rng.uniform(-0.14, 0.14)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    k = (k - center) @ rot.T * rng.uniform(0.85, 1.15, 2) + center
    for off in (6, 27):  # 손 하나를 통째로 옮기고 크기를 바꾸고 일부 프레임을 비운다
        hand = k[:, off:off + 21]
        root = hand[:, :1]
        k[:, off:off + 21] = (root + (hand - root) * rng.uniform(0.85, 1.15)
                              + rng.normal(0, 0.08 * width, 2))
        if rng.random() < 0.5:
            s = int(rng.integers(0, len(k)))
            k[s:s + int(rng.integers(1, max(2, len(k) // 3))), off:off + 21] = np.nan
        k[rng.random(len(k)) < 0.08, off:off + 21] = np.nan
    return k + rng.normal(0, 0.012 * width, k.shape)


def to_arrays(clips, words, config, copies, rng):
    index = {w: i for i, w in enumerate(words)}
    xs, ys = [], []
    for _, word, kp in clips:
        if word not in index:
            continue
        for i in range(copies + 1):
            try:
                x = preprocess_with_config(jitter(kp, rng) if i else kp, config)
            except ValueError:  # 어깨가 한 번도 안 보임
                continue
            xs.append(x.reshape(len(x), -1))
            ys.append(index[word])
    return xs, ys


def finetune(base, keep, X, y, epochs):
    """base 모델을 복사해 keep 번호의 단어만 남긴 머리를 달고 이어서 학습한다."""
    model = copy.deepcopy(base)
    head = nn.Linear(base.head.in_features, len(keep))
    head.weight.data = base.head.weight.data[keep].clone()
    head.bias.data = base.head.bias.data[keep].clone()
    model.head = head
    optimizer = torch.optim.AdamW(
        [{"params": model.encoder.parameters(), "lr": 3e-4},
         {"params": model.head.parameters(), "lr": 1.5e-3}], weight_decay=0.05)
    steps = len(y) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [3e-4, 1.5e-3], total_steps=epochs * steps)
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y))
        total = 0.0
        for i in range(steps):
            b = order[i * BATCH:(i + 1) * BATCH]
            loss = nn.functional.cross_entropy(model(augment(X[b])), y[b], label_smoothing=0.05)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        print(f"  epoch {epoch + 1}: loss {total / steps:.3f}", flush=True)
    return model.eval()


def predict_probs(models, xs):
    X = torch.from_numpy(np.stack(xs).astype(np.float32))
    with torch.no_grad():
        return sum(torch.cat([torch.softmax(m(b), 1) for b in X.split(512)])
                   for m in models).numpy() / len(models)


def hits(probs, y, allow):
    """allow 번호 중에서만 고를 때 1등, 3등 안에 정답이 든 개수."""
    masked = np.full_like(probs, -1.0)
    masked[:, allow] = probs[:, allow]
    top = np.argsort(-masked, 1)[:, :3]
    return int((top[:, 0] == y).sum()), int((top == y[:, None]).any(1).sum())


def context_settings(spec):
    """원래 recipe의 맥락 설정. 없으면 끈다."""
    return {"lambda": 0, "mix": 0, **{k: spec[k] for k in CONTEXT_KEYS if k in spec}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="demo")
    parser.add_argument("--holdout", help="이 사람 녹화를 빼고 학습한 뒤 채점")
    parser.add_argument("--no-team", action="store_true", help="팀 녹화 없이 학습한 뒤 채점")
    parser.add_argument("--extract-dict", metavar="VIDEO_DIR", help="사전 영상에서 좌표만 뽑고 끝")
    parser.add_argument("--full", action="store_true", help="출력 500단어를 그대로 두고 학습")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.extract_dict:
        extract_dict(args.extract_dict)
        return

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    spec, members, vocab = load_ensemble(BASE_RECIPE)
    money = read_words(WORDS)
    words, limits = money, None
    if args.full:
        words = vocab
        limits = {w: PER_WORD if w in set(money) else OTHER_PER_WORD for w in words}
    keep = [vocab.index(w) for w in words]
    config = members[0][2]

    team = team_clips()
    if args.holdout:
        train_team = [c for c in team if c[0] != args.holdout]
        # 채점은 웹캠 녹화만. 앞쪽이 data/from_P*, 뒤쪽 휴대폰 영상은 v2 학습에 이미 들어갔다
        n = sum(len(read_csv(f"{r}/index.csv")[1]) for r in glob("data/from_P*"))
        test = [c for c in team[:n] if c[0] == args.holdout]
    else:
        train_team, test = ([], team) if args.no_team else (team, [])

    xs, ys = [], []
    for clips, copies in ((reference_clips(words, args.seed, limits), 0), (train_team, TEAM_COPIES),
                          (dict_clips(), DICT_COPIES)):
        a, b = to_arrays(clips, words, config, copies, rng)
        xs += a
        ys += b
    X, y = np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)
    print(f"학습 {len(y)}개 (팀 녹화 {len(train_team)}개), 시험 {len(test)}개", flush=True)

    models = [finetune(m[0], keep, X, y, args.epochs) for m in members]

    if test and args.full:
        before = [m[0].eval() for m in members]
        Xt, yt = to_arrays(test, words, config, 0, rng)
        yt = np.array(yt)
        seen = sorted({words.index(w) for _, w, _ in team if w in words})
        ref = reference_clips(words, args.seed, {w: 10 ** 9 for w in words}, "test")
        Xr, yr = to_arrays(ref, words, config, 0, rng)
        yr = np.array(yr)
        everything = list(range(len(words)))
        for label, group in (("학습 전", before), ("학습 후", models)):
            probs = predict_probs(group, Xt)
            for name, allow in (("500단어", everything),
                                ("61단어", [words.index(w) for w in money]),
                                (f"녹화 {len(seen)}단어", seen)):
                a, b = hits(probs, yt, allow)
                print(f"RESULT {label} {args.holdout} {name}: top1 {a} top3 {b} / {len(yt)}")
            probs = predict_probs(group, Xr)
            money_rows = np.isin(yr, [words.index(w) for w in money])
            for name, m in (("원래 test 전체", np.ones(len(yr), bool)),
                            ("원래 test 61단어", money_rows), ("원래 test 나머지", ~money_rows)):
                a, b = hits(probs[m], yr[m], everything)
                print(f"RESULT {label} {args.holdout} {name}: top1 {a} top3 {b} / {int(m.sum())}")
        return

    if test:
        Xt, yt = to_arrays(test, words, config, 0, rng)
        with torch.no_grad():
            probs = sum(torch.softmax(m(torch.from_numpy(np.stack(Xt))), 1)
                        for m in models).numpy() / len(models)
        top = np.argsort(-probs, 1)[:, :3]
        yt = np.array(yt)
        print(f"시험 {args.holdout or '팀 녹화 전체'}: top1 {(top[:, 0] == yt).mean():.3f} "
              f"top3 {(top == yt[:, None]).any(1).mean():.3f}")
        if args.no_team:  # 앞쪽이 웹캠 녹화(data/from_P*), 뒤쪽 휴대폰 영상은 v2 학습에 이미 들어갔다
            n = sum(len(read_csv(f"{r}/index.csv")[1]) for r in glob("data/from_P*"))
            print(f"웹캠 녹화만 {n}개: top1 {(top[:n, 0] == yt[:n]).mean():.3f} "
                  f"top3 {(top[:n] == yt[:n, None]).any(1).mean():.3f}")
        return

    if args.full and args.name == "demo":
        args.name = "demo500"
    names = []
    for base, model in zip(members, models):
        encoder = "transformer" if "transformer" in type(model.encoder).__name__.lower() else "gru"
        folder = Path("models") / f"{args.name}_{encoder}"
        folder.mkdir(parents=True, exist_ok=True)
        names.append(folder.name)
        torch.save(model.state_dict(), folder / "model.pt")
        files = {"vocab.json": words, "config.json": {"encoder": encoder, "preprocess": base[2]},
                 "calibration.json": {"temperature": 1.0, "threshold": 0.7,
                                      "reject_threshold": 0.3, **context_settings(spec)}}
        for file, value in files.items():
            (folder / file).write_text(json.dumps(value, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    recipe = {"name": "시연용 (v2를 팀 녹화와 수어사전 영상으로 이어서 학습)", "members": names,
              "temperature": 1.0, "threshold": 0.7, "reject_threshold": 0.3,
              **context_settings(spec),
              "note": "학습에 쓴 팀 녹화로는 점수를 낼 수 없다. 새로 찍은 영상으로 확인할 것."}
    path = Path("models") / f"{args.name}_ensemble.json"
    path.write_text(json.dumps(recipe, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", path)


if __name__ == "__main__":
    main()
