import json, re
from collections import Counter
from pathlib import Path

VALID_C = {"billing", "technical", "account", "shipping", "other"}
VALID_U = {"low", "medium", "high"}

test = json.loads(Path("data/test.json").read_text(encoding="utf-8"))
ids = [t["id"] for t in test]
assert len(ids) == len(set(ids)), "duplicate ids"
for t in test:
    assert t["category"] in VALID_C, f"bad category in id {t['id']}"
    assert t["urgency"] in VALID_U, f"bad urgency in id {t['id']}"
    assert t["text"].strip() not in ("", "..."), f"empty text in id {t['id']}"
    if t["category"] == "other":
        assert t["urgency"] == "low", f"other must be low (id {t['id']})"

def words(s):
    return set(re.findall(r"\w+", s.lower()))

train = []
for f in ("train.jsonl", "val.jsonl"):
    train += [json.loads(l)["text"] for l in Path("data", f).read_text(encoding="utf-8").splitlines()]
train_w = [words(x) for x in train]

print(f"{len(test)} test tickets")
print("category:", dict(Counter(t["category"] for t in test)))
print("urgency :", dict(Counter(t["urgency"] for t in test)))

close = []
for t in test:
    w = words(t["text"])
    for tw in train_w:
        if w and tw and len(w & tw) / len(w | tw) > 0.6:
            close.append(t["id"])
            break
print("Too similar to a training ticket:", close or "none")
print("Test set OK" if not close else "Rewrite the tickets listed above in your own words")