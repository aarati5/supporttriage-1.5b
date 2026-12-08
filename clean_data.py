import json, random
from collections import Counter, defaultdict
from pathlib import Path

rows = [json.loads(l) for l in Path("data/verified.jsonl").read_text(encoding="utf-8").splitlines()]
agree_n = sum(r["agree"] for r in rows)
print(f"Verifier agrees with the generator label on {agree_n} of {len(rows)}")

by = defaultdict(lambda: [0, 0])
for r in rows:
    k = f"{r['category']}/{r['urgency']}"
    by[k][1] += 1
    by[k][0] += r["agree"]
for k in sorted(by):
    print(f"  {k}: {by[k][0]}/{by[k][1]}")

disagree = [r for r in rows if not r["agree"]]
with open("data/disagreements.jsonl", "w", encoding="utf-8") as f:
    for r in disagree:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

seen, clean = set(), []
for r in rows:
    if not r["agree"]:
        continue
    key = " ".join(r["text"].lower().split())
    if key in seen or len(key) < 8:
        continue
    seen.add(key)
    clean.append({k: r[k] for k in ("category", "urgency", "style", "text")})

random.Random(42).shuffle(clean)
cut = int(len(clean) * 0.85)
splits = {"train": clean[:cut], "val": clean[cut:]}
for name, part in splits.items():
    with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in part:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"\nkept {len(clean)} (train {len(splits['train'])}, val {len(splits['val'])})")
print("category:", dict(Counter(r["category"] for r in clean)))
print("urgency :", dict(Counter(r["urgency"] for r in clean)))
print("style   :", dict(Counter(r["style"] for r in clean)))

print("\n--- 8 disagreements (generator label vs verifier label) ---")
random.Random(3).shuffle(disagree)
for r in disagree[:8]:
    print(f"gen={r['category']}/{r['urgency']}  ver={r['pred_category']}/{r['pred_urgency']}")
    print("   ", " ".join(r["text"].split())[:200])