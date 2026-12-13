import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments, set_seed)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SHORT_SYSTEM = ('You are a support ticket triage assistant. Reply ONLY with JSON like '
                '{"category": "billing", "urgency": "high"}. '
                'Category: billing, technical, account, shipping or other. Urgency: low, medium or high.')


def load(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]


def encode(tok, r):
    msgs = [{"role": "system", "content": SHORT_SYSTEM},
            {"role": "user", "content": "Ticket: " + " ".join(r["text"].split())}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    answer = json.dumps({"category": r["category"], "urgency": r["urgency"]}) + "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    return {"input_ids": (p_ids + a_ids)[:384],
            "labels": ([-100] * len(p_ids) + a_ids)[:384]}


class DS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collate(pad):
    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        return {
            "input_ids": torch.tensor([b["input_ids"] + [pad] * (m - len(b["input_ids"])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor([b["labels"] + [-100] * (m - len(b["labels"])) for b in batch]),
        }
    return collate


def main():
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train = [encode(tok, r) for r in load("data/train.jsonl")]
    val = [encode(tok, r) for r in load("data/val.jsonl")]
    print("train", len(train), "val", len(val))

    args = TrainingArguments(
        output_dir="out", per_device_train_batch_size=8, per_device_eval_batch_size=8,
        gradient_accumulation_steps=2, num_train_epochs=3, learning_rate=2e-4,
        lr_scheduler_type="cosine", warmup_steps=5, logging_steps=5,
        eval_strategy="epoch", save_strategy="no", fp16=True,
        report_to="none", remove_unused_columns=False, seed=42,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = Trainer(model=model, args=args, train_dataset=DS(train),
                      eval_dataset=DS(val), data_collator=make_collate(tok.pad_token_id))
    trainer.train()
    model.save_pretrained("adapter")

    import matplotlib.pyplot as plt
    logs = trainer.state.log_history
    tr = [(l["step"], l["loss"]) for l in logs if "loss" in l]
    ev = [(l["step"], l["eval_loss"]) for l in logs if "eval_loss" in l]
    plt.figure(figsize=(7, 4))
    plt.plot(*zip(*tr), label="train loss")
    plt.plot(*zip(*ev), marker="o", label="validation loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(alpha=0.3)
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/loss_curve.png", dpi=150, bbox_inches="tight")
    print("validation loss per epoch:", [round(v, 4) for _, v in ev])


if __name__ == "__main__":
    main()