"""인코더 학습. 시험 데이터는 읽지 않는다."""
import argparse
import copy
import datetime
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.recognition.augment import augment
from src.recognition.data import load_dataset, read_words
from src.recognition.encoders import ENCODERS, SignModel
from src.recognition.metrics import evaluate
from src.recognition.results_io import append_results
from src.utils import load_config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_logits(model, X, device, batch=256):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(X[i:i + batch]).to(device)).cpu()
                          for i in range(0, len(X), batch)]).numpy()


def softmax(logits):
    return torch.softmax(torch.from_numpy(logits), dim=1).numpy()


def fit(model, X, y, X_val, y_val, balance="none", use_augment=False, epochs=60,
        lr=1e-3, batch=64, patience=10, freeze=0, device="cpu",
        freeze_all=False, ckpt_path=None, resume=False):
    """검증 macro-F1이 가장 좋았던 모델과 그 점수.

    freeze: 처음에 인코더를 고정할 에폭 수. freeze_all이면 끝까지 고정(헤드만 학습).
    ckpt_path: 에폭마다 이어서 할 수 있는 상태를 저장. resume이면 거기서 이어 간다.
    이어할 때 난수 상태는 이어지지 않아 에폭 안의 섞는 순서는 처음부터 한 것과 다르다.
    """
    model.to(device)
    counts = np.bincount(y, minlength=model.head.out_features)
    weight, sampler = None, None
    if balance == "weight":
        w = np.where(counts > 0, 1 / np.sqrt(np.maximum(counts, 1)), 0)
        w = w / w[counts > 0].mean()
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    elif balance == "sampler":
        sampler = WeightedRandomSampler((1 / np.sqrt(counts[y])).tolist(), len(y))
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                        batch_size=batch, shuffle=sampler is None, sampler=sampler,
                        drop_last=len(y) > batch)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best, best_state, best_scores, wait = -1.0, None, None, 0
    start = 0
    if resume and ckpt_path and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        best, best_state, best_scores = ck["best"], ck["best_state"], ck["best_scores"]
        wait, start = ck["wait"], ck["epoch"]
        print(f"{start}에폭까지 한 상태에서 이어서 시작")
    for epoch in range(start, epochs):
        frozen = freeze_all or epoch < freeze
        model.train()
        model.encoder.requires_grad_(not frozen)
        if frozen:
            model.encoder.eval()
        if freeze and not freeze_all and epoch == freeze:  # 전체를 풀 때는 작은 학습률
            for group in optimizer.param_groups:
                group["lr"] = lr / 10
        total, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if use_augment:
                xb = augment(xb)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total, seen = total + loss.item() * len(yb), seen + len(yb)
        scores = evaluate(softmax(predict_logits(model, X_val, device)), y_val)
        print(f"epoch {epoch + 1}: loss {total / seen:.3f}  "
              f"val macro_f1 {scores['macro_f1']:.3f}")
        if scores["macro_f1"] > best:
            best, best_scores, wait = scores["macro_f1"], scores, 0
            best_state = copy.deepcopy(model.state_dict())
        elif not frozen or freeze_all:
            wait += 1
        if ckpt_path:
            tmp = f"{ckpt_path}.tmp"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "best": best, "best_state": best_state, "best_scores": best_scores,
                        "wait": wait, "epoch": epoch + 1}, tmp)
            Path(tmp).replace(ckpt_path)
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    return model, best_scores


def load_encoder(model, path):
    """사전학습 모델에서 헤드를 빼고 인코더만 가져온다."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.encoder.load_state_dict(
        {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=list(ENCODERS), required=True)
    parser.add_argument("--words", required=True)
    parser.add_argument("--sources", nargs="+", help="쓸 출처. 예: aihub 또는 corpus")
    parser.add_argument("--pretrained")
    parser.add_argument("--balance", choices=["none", "weight", "sampler"], default="none")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="사전학습 인코더를 끝까지 고정하고 헤드만 학습")
    parser.add_argument("--resume", action="store_true", help="중간 저장에서 이어서 학습")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", help="pretrain_으로 시작하면 checkpoints/에 저장")
    parser.add_argument("--exp-file", default="results/exp1_models.csv")
    parser.add_argument("--index", default="data/keypoints/index.csv")
    parser.add_argument("--split-file", default="data/splits/split_v1.csv")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    vocab = read_words(args.words)
    where = (args.index, args.split_file, args.sources)
    X, y = load_dataset("train", vocab, *where)
    X_val, y_val = load_dataset("val", vocab, *where)
    missing = [vocab[i] for i in range(len(vocab)) if i not in set(y)]
    if missing:
        raise SystemExit(f"학습 샘플이 없는 단어 {len(missing)}개: {missing[:10]}")
    print(f"단어 {len(vocab)}개, 학습 {len(y)}개, 검증 {len(y_val)}개")

    if args.freeze_encoder and not args.pretrained:
        raise SystemExit("--freeze-encoder는 --pretrained와 함께 써야 함")
    condition = (f"{'pre' if args.pretrained else 'scratch'}_{args.balance}"
                 f"{'_aug' if args.augment else ''}{'_frozen' if args.freeze_encoder else ''}")
    base = args.name or f"{args.encoder}_{datetime.date.today():%Y%m%d}_{condition}"
    pretraining = base.startswith("pretrain")
    name = f"{base}_s{args.seed}"
    out = Path("checkpoints" if pretraining else "models") / name
    out.mkdir(parents=True, exist_ok=True)

    model = SignModel(args.encoder, len(vocab))
    if args.pretrained:
        load_encoder(model, args.pretrained)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, scores = fit(model, X, y, X_val, y_val, balance=args.balance,
                        use_augment=args.augment, epochs=args.epochs,
                        freeze=5 if args.pretrained else 0, device=device,
                        freeze_all=args.freeze_encoder,
                        ckpt_path=str(out / "resume.pt"), resume=args.resume)
    (out / "resume.pt").unlink(missing_ok=True)  # 끝까지 했으니 중간 저장은 지움
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    config = {**vars(args), "preprocess": load_config()}
    (out / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    if not pretraining:  # 사전학습 점수는 단어 실험 결과표에 섞지 않는다
        np.savez(out / "val_outputs.npz",
                 logits=predict_logits(model, X_val, device), y=y_val)
        append_results(args.exp_file, scores, exp="exp1", condition=condition,
                       model=name, train_data="train", eval_split="val", n=len(y_val),
                       seed=args.seed)
    print(out, {k: round(v, 3) for k, v in scores.items()})


if __name__ == "__main__":
    main()
