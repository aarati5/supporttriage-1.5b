---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
  - lora
  - qlora
  - peft
  - text-classification
  - customer-support
---

# SupportTriage-1.5B (LoRA adapter)

A QLoRA adapter for Qwen2.5-1.5B-Instruct that triages customer-support tickets. For a ticket it returns JSON with a category (billing, technical, account, shipping, other) and an urgency (low, medium, high). Tickets can be in English, Hindi or Hinglish.

Code, data and full evaluation: https://github.com/aarati5/supporttriage-1.5b

## How to use

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(base)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, device_map="auto")
    model = PeftModel.from_pretrained(model, "Aaratitd/supporttriage-1.5b-lora")

    system = ('You are a support ticket triage assistant. Reply ONLY with JSON like '
              '{"category": "billing", "urgency": "high"}. '
              'Category: billing, technical, account, shipping or other. Urgency: low, medium or high.')
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": "Ticket: Payment kat gaya par order nahi bana"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
    print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

## Training
- 473 training and 84 validation tickets, synthetic (generated with Gemini) and filtered by a second blind LLM pass.
- LoRA rank 16, alpha 32, all attention and MLP projections, 4-bit NF4 base, 3 epochs, learning rate 2e-4, seed 42, free Colab T4.

## Evaluation
60 tickets written by hand, one greedy run each:

| Model | Category | Urgency | Both right |
|---|---|---|---|
| Qwen2.5-1.5B base (full rules prompt) | 81.7% | 66.7% | 51.7% |
| This adapter (short prompt) | 96.7% | 73.3% | 73.3% |
| Gemini (full rules prompt) | 98.3% | 83.3% | 81.7% |

## Limitations
- Urgency is weaker than category: the model often predicts "medium" for tickets that are "high" and have no explicit time-pressure word such as "urgent" or "today".
- The training data has no prompt-injection or spam examples, so such tickets can get a wrong urgency.
- Small hand-written test set (60 tickets), synthetic training data, labels reflect Gemini's labeling style. Not tested on real support traffic. Do not use it for real support decisions without your own evaluation.