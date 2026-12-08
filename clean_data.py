import json, random
from collections import Counter
from pathlib import Path

rows = [json.loads(l) for l in Path("data/raw.jsonl").read_text(encoding="utf-8").splitlines()]
seen, clean = set(), []
for r in rows:
    key = " ".join(r["text"].lower().split())
    if key in seen or len(key) < 8:
        continue
    seen.add(key)
    clean.append(r)

random.Random(42).shuffle(clean)
cut = int(len(clean) * 0.85)
splits = {"train": clean[:cut], "val": clean[cut:]}
for name, part in splits.items():
    with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in part:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"raw {len(rows)} -> clean {len(clean)} (train {len(splits['train'])}, val {len(splits['val'])})")
print("category:", dict(Counter(r["category"] for r in clean)))
print("urgency :", dict(Counter(r["urgency"] for r in clean)))
print("style   :", dict(Counter(r["style"] for r in clean)))