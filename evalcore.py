import json, re
from collections import Counter
from pathlib import Path

CATS = ["billing", "technical", "account", "shipping", "other"]
URGS = ["low", "medium", "high"]


def parse(text):
    m = re.search(r"\{.*?\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    return {"category": str(d.get("category", "")).strip().lower(),
            "urgency": str(d.get("urgency", "")).strip().lower()}


def evaluate(name, test, raws, extra=None):
    rows = []
    for t, raw in zip(test, raws):
        p = parse(raw) or {"category": None, "urgency": None}
        valid = p["category"] in CATS and p["urgency"] in URGS
        rows.append({"id": t["id"], "text": t["text"],
                     "exp_cat": t["category"], "exp_urg": t["urgency"],
                     "got_cat": p["category"], "got_urg": p["urgency"],
                     "valid": valid, "cat_ok": p["category"] == t["category"],
                     "urg_ok": p["urgency"] == t["urgency"], "raw": raw})
    n = len(rows)
    for r in rows:
        r["both_ok"] = r["cat_ok"] and r["urg_ok"]
    summary = {"model": name, "n": n,
               "json_valid": sum(r["valid"] for r in rows) / n,
               "category_acc": sum(r["cat_ok"] for r in rows) / n,
               "urgency_acc": sum(r["urg_ok"] for r in rows) / n,
               "both_acc": sum(r["both_ok"] for r in rows) / n}
    if extra:
        summary.update(extra)

    print(f"\n=== {name} (n={n}) ===")
    print(f"valid JSON : {summary['json_valid']:.1%}")
    print(f"category   : {summary['category_acc']:.1%}")
    print(f"urgency    : {summary['urgency_acc']:.1%}")
    print(f"both right : {summary['both_acc']:.1%}")
    print("urgency recall by class:")
    for u in URGS:
        sub = [r for r in rows if r["exp_urg"] == u]
        print(f"  {u:7s}: {sum(r['urg_ok'] for r in sub)}/{len(sub)}")
    conf = Counter((r["exp_urg"], r["got_urg"]) for r in rows if not r["urg_ok"])
    print("urgency mistakes (expected -> got):", dict(conf))
    print("category mistakes:")
    for r in rows:
        if not r["cat_ok"]:
            print(f"  #{r['id']} expected={r['exp_cat']} got={r['got_cat']} | {r['text'][:70]}")

    out = Path("results") / f"{name}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"Saved: {out}")
    return summary