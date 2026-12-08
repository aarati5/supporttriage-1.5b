# SupportTriage-1.5B

A small open model (Qwen2.5-1.5B) fine-tuned with QLoRA for support-ticket triage: category and urgency as JSON. Compared against a prompt-only baseline using the evaluation approach from my PromptCI project.

Status: in progress.

## Urgency labeling rules
1. high: money or access is blocked right now, or the user says it is urgent.
2. medium: something is broken or late, the user is waiting, no immediate loss.
3. low: questions, information requests, small changes.