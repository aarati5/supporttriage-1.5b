import json
import re

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "Aaratitd/supporttriage-1.5b-lora"
SYSTEM = ('You are a support ticket triage assistant. Reply ONLY with JSON like '
          '{"category": "billing", "urgency": "high"}. '
          'Category: billing, technical, account, shipping or other. Urgency: low, medium or high.')

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload()
model.eval()


def triage(ticket):
    ticket = " ".join((ticket or "").split())[:1000]
    if not ticket:
        return "Paste a ticket first.", ""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Ticket: " + ticket}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
    raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    m = re.search(r"\{.*?\}", raw, re.S)
    try:
        d = json.loads(m.group())
        label = f"Category: {d.get('category')}  |  Urgency: {d.get('urgency')}"
    except Exception:
        label = "Could not parse the model output."
    return label, raw


gr.Interface(
    fn=triage,
    inputs=gr.Textbox(lines=4, label="Support ticket (English, Hindi or Hinglish)"),
    outputs=[gr.Textbox(label="Result"), gr.Textbox(label="Raw model output")],
    title="SupportTriage-1.5B",
    description=("Qwen2.5-1.5B fine-tuned with QLoRA to predict ticket category and urgency. "
                 "Urgency is the weak part: it often says 'medium' for 'high' tickets that have no word like 'urgent' or 'today'. "
                 "This demo runs the model without 4-bit quantization on CPU, so answers can differ slightly from the reported evaluation. "
                 "The first answer after the Space wakes up is slow."),
    examples=[["Payment kat gaya par order nahi bana, please check karo"],
              ["How do I download the invoice for my last order?"],
              ["App crash ho rahi hai jab bhi checkout kholta hu"]],
).launch()