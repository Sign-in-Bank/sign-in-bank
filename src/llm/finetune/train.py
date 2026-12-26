"""Midm 2.0 Mini에 로라(작은 부분만 추가 학습)를 붙여 '수어 단어 -> 은행 고객 문장'을 학습한다.

GPU가 필요하다. 저장소 맨 위 폴더에서 실행한다.
    python -m src.llm.finetune.train --out data/llm_lora/merged
    python -m src.llm.finetune.train --check     # 학습 없이 학습 입력 모양만 확인 (GPU 불필요)
"""
import argparse
import json
from pathlib import Path

from src.llm import prompt

MODEL = "K-intelligence/Midm-2.0-mini-instruct"
TRAIN = "assets/llm_train_d5a.jsonl"
SYSTEM = "수어 단어를 은행 고객이 직원에게 하는 말 한 문장으로 옮긴다. JSON으로만 답한다: sentence"  # 쓸 때도 같은 지시문
# 모델 기본 틀의 고정 안내문(약 500토큰)을 뺀 틀. 합친 모델과 GGUF에도 이 틀이 저장된다.
TEMPLATE = ("{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n"
            "{{ m.content | trim }}<|eot_id|>{% endfor %}"
            "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")


def encode(tok, row):
    """(입력 토큰, 정답 토큰). 정답 자리만 맞히도록 학습한다(입력 자리는 -100)."""
    prompt.SYSTEM = SYSTEM
    msgs = prompt.build_messages(row["words"], [])
    head = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    answer = {"role": "assistant", "content": json.dumps({"sentence": row["sentence"]}, ensure_ascii=False)}
    full = tok.apply_chat_template(msgs + [answer], tokenize=False)
    assert full.startswith(head), "대화 틀이 예상과 다름"
    h = tok(head, add_special_tokens=False)["input_ids"]
    t = tok(full[len(head):], add_special_tokens=False)["input_ids"]
    return h + t, [-100] * len(h) + t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--out", default="data/llm_lora/merged", help="합친 모델을 저장할 폴더")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check", action="store_true", help="학습하지 않고 입력만 만들어 본다")
    args = ap.parse_args()

    from transformers import AutoTokenizer, set_seed
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.chat_template = TEMPLATE
    rows = [json.loads(line) for line in Path(args.train).read_text(encoding="utf-8").splitlines() if line]
    data = [encode(tok, row) for row in rows]
    print("학습 예문", len(data), "줄, 최대 길이", max(len(ids) for ids, _ in data), "토큰")
    if args.check:
        print(tok.decode(data[0][0]))
        return

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def collate(batch):  # 왼쪽을 채워 정답이 오른쪽 끝에 모이게 한다
        n = max(len(ids) for ids, _ in batch)
        return {"input_ids": torch.tensor([[pad] * (n - len(a)) + a for a, _ in batch]),
                "attention_mask": torch.tensor([[0] * (n - len(a)) + [1] * len(a) for a, _ in batch]),
                "labels": torch.tensor([[-100] * (n - len(b)) + b for _, b in batch])}

    class AnswerTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            inputs = dict(inputs)
            labels = inputs.pop("labels")
            keep = int((labels != -100).sum(1).max()) + 1  # 정답 위치의 점수만 계산해 GPU 메모리를 아낀다
            out = model(**inputs, logits_to_keep=keep)
            logits = out.logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1 - keep:].reshape(-1),
                                   ignore_index=-100)
            return (loss, out) if return_outputs else loss

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, trust_remote_code=True,
                                                 attn_implementation="sdpa")
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.config.use_cache = False
    model.enable_input_require_grads()
    AnswerTrainer(model=model, train_dataset=data, data_collator=collate, args=TrainingArguments(
        str(Path(args.out).parent / "ckpt"), num_train_epochs=args.epochs, per_device_train_batch_size=16,
        learning_rate=2e-4, warmup_steps=50, lr_scheduler_type="cosine", fp16=True, logging_steps=50,
        save_strategy="no", report_to="none", seed=args.seed)).train()
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(args.out)
    tok.save_pretrained(args.out)


if __name__ == "__main__":
    main()
