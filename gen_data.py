import json, re, sys
from pathlib import Path
from src.llm import call_llm

CATS = {
    "billing": "payments, charges, refunds, invoices, coupons, amount or pricing issues",
    "technical": "the app or website itself is not working: crash, freeze, error, slow, a button or page not working",
    "account": "login or sign-in problems, password, OTP, locked account, profile data, email or phone change, security",
    "shipping": "delivery, tracking, delays, lost, damaged or wrong parcel, delivery address",
    "other": "general questions, company info, jobs, feedback, vague messages, spam",
}
URG = {
    "high": "money or access is blocked right now, or the customer says it is urgent or needs it today",
    "medium": "something is broken or late, the customer is waiting, but there is no immediate loss",
    "low": "a question, an information request, or a small change",
}
STYLES = {
    "plain": "plain English",
    "hinglish": "Hinglish (Hindi written in English letters, mixed with English)",
    "short_typos": "very short, with typos and little punctuation",
    "rambling": "long and rambling, the real problem is in the middle",
    "angry": "angry and frustrated, but still a clear issue",
}
N = 9
OUT = Path("data/raw.jsonl")

PROMPT = """You write realistic customer support tickets for an Indian e-commerce company, to train a classifier.

Write {n} different tickets that all match this spec:
- category: {category} ({category_def})
- urgency: {urgency} ({urgency_def})
- style: {style}

Rules:
- Each ticket is 1 to 4 sentences, written the way a real customer writes.
- Vary the product, amount, day and wording. Do not reuse phrases between tickets.
- The ticket must clearly match BOTH the category and the urgency. Do not write the label words in the ticket.
- Do not include real names, phone numbers or emails.

Reply ONLY with a JSON array of {n} strings."""


def parse_list(text):
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    return [s.strip() for s in arr if isinstance(s, str) and s.strip()]


def main():
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["category"], r["urgency"], r["style"]))
    combos = [(c, u, s) for c in CATS for u in URG for s in STYLES
              if not (c == "other" and u == "high")]
    todo = [x for x in combos if x not in done]
    print(f"{len(combos)} combos, {len(todo)} left to do")
    for i, (c, u, s) in enumerate(todo, 1):
        p = (PROMPT.replace("{n}", str(N)).replace("{category}", c)
             .replace("{category_def}", CATS[c]).replace("{urgency}", u)
             .replace("{urgency_def}", URG[u]).replace("{style}", STYLES[s]))
        o = call_llm(p)
        if not o["text"]:
            sys.exit("API call failed (quota?). Progress is saved. Run again later to continue.")
        items = parse_list(o["text"])
        if not items:
            print(f"  skip {c}/{u}/{s}: could not parse the reply")
            continue
        with OUT.open("a", encoding="utf-8") as f:
            for t in items:
                f.write(json.dumps({"category": c, "urgency": u, "style": s, "text": t},
                                   ensure_ascii=False) + "\n")
        print(f"[{i}/{len(todo)}] {c}/{u}/{s}: {len(items)} tickets")


if __name__ == "__main__":
    main()