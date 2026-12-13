import json
import re

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from train_qlora import MODEL, SHORT_SYSTEM

ADAPTER = "Aaratitd/supporttriage-1.5b-lora"

tok = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()


def triage(ticket):
    ticket = " ".join((ticket or "").split())[:1000]
    if not ticket:
        return "Paste a ticket first.", ""
    msgs = [{"role": "system", "content": SHORT_SYSTEM},
            {"role": "user", "content": "Ticket: " + ticket}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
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
).launch(share=True)