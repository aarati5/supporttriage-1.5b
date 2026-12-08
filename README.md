# SupportTriage-1.5B

A small open model (Qwen2.5-1.5B) fine-tuned with QLoRA for support-ticket triage: category and urgency as JSON. Compared against a prompt-only baseline using the evaluation approach from my PromptCI project.

Status: in progress.

## Urgency labeling rules
1. high: money or access is blocked right now, or the customer says it is urgent or needs it today.
2. medium: something is broken or late and the customer is waiting, but there is no immediate loss and the customer does not say it is urgent.
3. low: a question, an information request, a small change, or the customer clearly says there is no rush.
Category "other" (general questions, feedback, spam) is always low.