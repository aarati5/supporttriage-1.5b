import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from evalcore import evaluate
from train_qlora import MODEL, SHORT_SYSTEM
from triage_prompt import SYSTEM

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["finetuned", "base"], required=True)
ap.add_argument("--name", required=True, help="result file name, saved in results/")
ap.add_argument("--adapter", default="adapter")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
if a.mode == "finetuned":
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
system = SHORT_SYSTEM if a.mode == "finetuned" else SYSTEM


def generate(ticket):
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": "Ticket: " + " ".join(ticket.split())}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


test = json.loads(Path("data/test.json").read_text(encoding="utf-8"))
t0 = time.time()
raws = [generate(t["text"]) for t in test]
Path("results").mkdir(exist_ok=True)
evaluate(a.name, test, raws, {"model": MODEL, "mode": a.mode, "seconds": round(time.time() - t0, 1)})