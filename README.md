# SupportTriage-1.5B

A small open model (Qwen2.5-1.5B) fine-tuned with QLoRA for support-ticket triage: category and urgency as JSON. Compared against a prompt-only baseline using the evaluation approach from my PromptCI project.

Status: in progress.

## Urgency labeling rules
1. high: money or access is blocked right now, or the customer says it is urgent or needs it today.
2. medium: something is broken or late and the customer is waiting, but there is no immediate loss and the customer does not say it is urgent.
3. low: a question, an information request, a small change, or the customer clearly says there is no rush.
Category "other" (general questions, feedback, spam) is always low.


## Data
- Synthetic tickets generated with Gemini across category x urgency x writing style (plain, Hinglish, short with typos, rambling, angry), 900 in total.
- Labels were then checked by a second, blind LLM pass that used the same written rules. Only tickets where both passes agreed were kept: 557 of 900 (train 473, validation 84).
- Agreement was highest for urgency "high" (about 90%) and lowest for "medium" (about 40-60%), so the low/medium boundary is fuzzy even for an LLM.
- Filtering keeps prototypical tickets, so the real test is a separate set of tickets I write by hand.


## Results so far
Hand-written test set: 60 tickets, 5 categories, urgency high 19 / medium 18 / low 23. Labels were fixed before any model saw the set.

| Model | Valid JSON | Category | Urgency | Both right |
|---|---|---|---|---|
| Gemini, prompt-only with the labeling rules | 100% | 98.3% | 83.3% | 81.7% |
| Qwen2.5-1.5B base, prompt-only | to do | to do | to do | to do |
| Qwen2.5-1.5B + QLoRA (this repo) | to do | to do | to do | to do |

Notes:
- Category is almost solved by prompting a large model. Urgency is the hard part: Gemini missed 5 of 19 "high" tickets (called them medium).
- Test #24 ("How do I enable dark mode?") is labeled technical/low by me; Gemini said other. The label is arguable and I did not change it after seeing results.
- The training labels came from Gemini plus a second Gemini pass, so a fine-tuned model learns Gemini's labeling style. The test set is mine.