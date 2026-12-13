import json
from pathlib import Path

rows = json.loads(Path("results/finetuned_qwen_qlora_run2.json").read_text(encoding="utf-8"))["rows"]
ok = [r for r in rows if r["both_ok"]][:5]
bad = [r for r in rows if not r["both_ok"]][:5]


def cell(s):
    return " ".join(s.split()).replace("|", "/")[:110]


lines = ["| Ticket (test set) | Expected | Model said | Right? |", "|---|---|---|---|"]
for r in ok + bad:
    lines.append(f"| {cell(r['text'])} | {r['exp_cat']} / {r['exp_urg']} | "
                 f"{r['got_cat']} / {r['got_urg']} | {'yes' if r['both_ok'] else 'no'} |")
Path("results/examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))