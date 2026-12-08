import json, re, sys
from pathlib import Path
from src.llm import call_llm

BATCH = 10
RAW = Path("data/raw.jsonl")
OUT = Path("data/verified.jsonl")

PROMPT = """You label customer support tickets using fixed rules.

Category (pick one):
- billing: payments, charges, refunds, invoices, coupons, amount or pricing issues
- technical: the app or website itself is not working (crash, freeze, error, slow, button or page not working)
- account: login or sign-in problems, password, OTP, locked account, profile data, email or phone change, security
- shipping: delivery, tracking, delays, lost, damaged or wrong parcel, delivery address
- other: general questions, company info, jobs, feedback, vague messages, spam

Urgency (pick one):
- high: money or access is blocked right now, or the customer says it is urgent or needs it today
- medium: something is broken or late and the customer is waiting, but there is no immediate loss and the customer does not say it is urgent
- low: a question, an information request, a small change, or the customer clearly says there is no rush

Label each ticket below. Reply ONLY with a JSON array like [{"i": 0, "category": "billing", "urgency": "low"}] with one object per ticket.

Tickets:
{tickets}
"""


def parse(text):
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return None


def main():
    rows = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        if r["category"] == "other":
            r["urgency"] = "low"  # general questions and feedback are never urgent
    done = set()
    if OUT.exists():
        done = {json.loads(l)["text"] for l in OUT.read_text(encoding="utf-8").splitlines()}
    todo = [r for r in rows if r["text"] not in done]
    print(f"{len(rows)} tickets, {len(todo)} left")
    total_batches = (len(todo) + BATCH - 1) // BATCH
    for b in range(0, len(todo), BATCH):
        batch = todo[b:b + BATCH]
        listing = "\n".join(f"{i}: {' '.join(r['text'].split())}" for i, r in enumerate(batch))
        o = call_llm(PROMPT.replace("{tickets}", listing))
        if not o["text"]:
            sys.exit("API call failed (quota?). Progress is saved. Run again later to continue.")
        preds = parse(o["text"])
        if not isinstance(preds, list):
            print(f"  skip batch {b // BATCH + 1}: could not parse the reply")
            continue
        by_i = {p.get("i"): p for p in preds if isinstance(p, dict)}
        with OUT.open("a", encoding="utf-8") as f:
            for i, r in enumerate(batch):
                p = by_i.get(i)
                if not p:
                    continue
                pc = str(p.get("category", "")).lower()
                pu = str(p.get("urgency", "")).lower()
                r2 = dict(r, pred_category=pc, pred_urgency=pu,
                          agree=(pc == r["category"] and pu == r["urgency"]))
                f.write(json.dumps(r2, ensure_ascii=False) + "\n")
        print(f"batch {b // BATCH + 1}/{total_batches} done")


if __name__ == "__main__":
    main()