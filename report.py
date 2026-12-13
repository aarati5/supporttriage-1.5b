import json
import re
from pathlib import Path


def load(name):
    d = json.loads(Path("results", name).read_text(encoding="utf-8"))
    rows = d["rows"]
    rec = {u: (sum(r["urg_ok"] for r in rows if r["exp_urg"] == u),
               sum(r["exp_urg"] == u for r in rows)) for u in ("low", "medium", "high")}
    return d["summary"], rec


files = [("Gemini, prompt-only (full rules)", "baseline_gemini_prompt_only.json"),
         ("Qwen2.5-1.5B base, prompt-only (full rules)", "baseline_qwen_base_prompt_only.json"),
         ("Qwen2.5-1.5B + QLoRA, run 2 (short prompt)", "finetuned_qwen_qlora_run2.json")]

print("| Model | Valid JSON | Category | Urgency | Both right | high recall |")
print("|---|---|---|---|---|---|")
for label, f in files:
    s, rec = load(f)
    h = rec["high"]
    print(f"| {label} | {s['json_valid']:.1%} | {s['category_acc']:.1%} | "
          f"{s['urgency_acc']:.1%} | {s['both_acc']:.1%} | {h[0]}/{h[1]} |")

P = re.compile(r"urgent|immediate|today|asap|aaj|jaldi|right now|at once|tonight|"
               r"this afternoon|this evening|by tomorrow", re.I)
train = [json.loads(l) for l in Path("data/train.jsonl").read_text(encoding="utf-8").splitlines()]
test = json.loads(Path("data/test.json").read_text(encoding="utf-8"))


def share(rows, u):
    sub = [r for r in rows if r["urgency"] == u]
    k = sum(bool(P.search(r["text"])) for r in sub)
    return f"{k}/{len(sub)} ({k / len(sub):.0%})"


print("\nShare of tickets that contain an explicit time-pressure word:")
for name, rows in (("train", train), ("test", test)):
    for u in ("high", "medium", "low"):
        print(f"  {name:5s} {u:6s}: {share(rows, u)}")