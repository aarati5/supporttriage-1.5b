import json
from pathlib import Path

CHANGES = {5: "medium", 7: "low", 10: "low", 23: "medium",
           32: "low", 34: "low", 44: "low", 47: "medium"}

p = Path("data/test.json")
test = json.loads(p.read_text(encoding="utf-8"))
for t in test:
    if t["id"] in CHANGES:
        print(f"#{t['id']}: {t['urgency']} -> {CHANGES[t['id']]}  | {t['text'][:70]}")
        t["urgency"] = CHANGES[t["id"]]
p.write_text(json.dumps(test, indent=2, ensure_ascii=False), encoding="utf-8")
print("Saved", len(test), "tickets")