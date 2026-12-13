# SupportTriage-1.5B

A small open model (Qwen2.5-1.5B-Instruct) fine-tuned with QLoRA to triage customer-support tickets: it returns the category and the urgency as JSON. I compare it with the same base model and with Gemini, both prompted with the full labeling rules, using the evaluation approach from my [PromptCI](https://github.com/aarati5/promptci) project.

Status: v1 trained and evaluated.

- Model (LoRA adapter): https://huggingface.co/Aaratitd/supporttriage-1.5b-lora

## Results
Test set: 60 tickets that I wrote by hand (5 categories; urgency high 19 / medium 18 / low 23). Each model ran once on this set with greedy decoding.

| Model | Prompt | Valid JSON | Category | Urgency | Both right | "high" recall |
|---|---|---|---|---|---|---|
| Gemini | full rules | 100% | 98.3% | 83.3% | 81.7% | 14/19 |
| Qwen2.5-1.5B base | full rules | 100% | 81.7% | 66.7% | 51.7% | 17/19 |
| Qwen2.5-1.5B + QLoRA | short instruction | 100% | 96.7% | 73.3% | 73.3% | 6/19 |

- Fine-tuning moved the 1.5B model from 81.7% to 96.7% on category, close to Gemini. On urgency it improved from 66.7% to 73.3% but stays 10 points behind Gemini.
- The fine-tuned model only gets a short instruction, while the other two get the full rules prompt, which is several times longer. The model has learned the rules instead of reading them on every request.
- The base model's "high" recall looks good only because it over-predicts "high". In an earlier base run it labeled 11 of 18 medium tickets as high.
- Run-to-run variation: the first base run scored 81.7% / 63.3% / 48.3% (category / urgency / both). My first training run scored 98.3% / 73.3% / 71.7% with 98.3% valid JSON, but its adapter was lost when the Colab session reset. The published adapter comes from a second run with the same configuration and seed 42. One ticket is worth 1.7 points, so category differences between runs are single tickets. Urgency was 73.3% and "high" recall 6/19 in both training runs.

![Loss curve](results/loss_curve.png)

## Training
- Base model Qwen2.5-1.5B-Instruct, loaded in 4-bit (NF4).
- LoRA rank 16, alpha 32, dropout 0.05 on all attention and MLP projection layers: 18.5M trainable parameters (1.18%).
- 473 training and 84 validation tickets, 3 epochs, effective batch size 16, learning rate 2e-4 with a cosine schedule, seed 42.
- Free Colab T4 GPU, about 4 minutes.
- Validation loss per epoch: 0.0257, 0.0205, 0.0178. The answer is a short JSON with a fixed format, so a low loss does not mean high accuracy. The test set is the real check.
- I did not tune any setting on the test set.

## What the fine-tuned model gets wrong
Of 16 urgency mistakes, 13 are "high" predicted as "medium", 1 is "medium" predicted as "low", and 2 are the prompt-injection and spam tickets predicted as "high" (my rule says "other" is always low).

- **Likely shortcut.** In the training data 75% of "high" tickets contain an explicit time-pressure word (urgent, today, aaj, immediately), but only 37% of the "high" tickets in my test set do. The keyword list is crude, so this is an association, not proof of the cause.
- **Label vs rule mismatch.** Reading the 13 misses against my written rule, several are clearly "high" (money or access blocked), a few are arguable, and a few are labeled "high" in my test set although nothing is blocked and nobody says it is urgent. I did not change any test label after seeing results.
- **Data gap.** The training data has no prompt-injection or spam examples.
- **Label noise.** The low/medium boundary is fuzzy even for an LLM (see Data), so urgency has a natural ceiling.

## Data
- 900 synthetic tickets generated with Gemini across category x urgency x writing style (plain, Hinglish, short with typos, rambling, angry): 630 in a first round and 270 in a second round aimed at weak classes.
- Labels were then checked by a second, blind LLM pass that used the same written rules. Only tickets where both passes agreed were kept: 557 of 900 (train 473, validation 84).
- Agreement was 89-98% for "high" tickets in billing, account and shipping, 53% for technical "high", and roughly 30-70% for "medium" tickets.
- Filtering keeps typical tickets, so the real test is a separate set that I wrote by hand.

## Test set and labeling rules
After writing the test set and before running any model, I re-read it against my own rules and fixed 8 urgency labels that contradicted each other (for example two near-identical "change my name" requests labeled differently).

Urgency rules:
1. high: money or access is blocked right now, or the customer says it is urgent or needs it today.
2. medium: something is broken or late and the customer is waiting, but there is no immediate loss and the customer does not say it is urgent.
3. low: a question, an information request, a small change, or the customer clearly says there is no rush.

Category "other" (general questions, feedback, spam) is always low. Test ticket #24 ("How do I enable dark mode?") is labeled technical/low; Gemini and the base model said other or account. The label is arguable and I did not change it after seeing results.

## Limitations
- 60 test tickets, one test set, one seed per run. This test set has now been used, so any change to the data or the model needs a new one.
- Training data is synthetic and filtered by an LLM, and its labels reflect Gemini's labeling style. Real support traffic is messier.
- Gemini and the fine-tuned model were not compared on speed or cost.

## Next version
Add "high" tickets without time-pressure words and prompt-injection/spam tickets to the training data, then evaluate on a fresh hand-written set of about 40 tickets.

## Repository
- `gen_data.py`, `gen_data2.py`, `verify_data.py`, `clean_data.py`: build the training data.
- `triage_prompt.py`, `evalcore.py`, `baseline_gemini.py`, `report.py`: evaluation.
- `data/`: training, validation and hand-written test sets. `results/`: result files and the loss curve. `adapter/`: LoRA adapter config (the weights will be on Hugging Face).

```
python gen_data.py && python gen_data2.py && python verify_data.py && python clean_data.py
python baseline_gemini.py
python report.py
```
Training and the Qwen evaluation ran on a free Colab T4 GPU:
python train_qlora.py
python eval_finetuned.py --mode finetuned --name finetuned_check
python eval_finetuned.py --mode base --name base_check

## Try it
The adapter is on Hugging Face: https://huggingface.co/Aaratitd/supporttriage-1.5b-lora

To chat with it in a free Colab GPU notebook (Runtime → Change runtime type → T4 GPU), run these cells:

    !git clone https://github.com/aarati5/supporttriage-1.5b.git
    %cd supporttriage-1.5b
    !pip -q install -U transformers peft bitsandbytes accelerate
    !python demo_gradio.py

It prints a temporary public link that opens a small web page where you paste a ticket.

There is no hosted live demo, because free Gradio hosting on Hugging Face now needs a paid plan.