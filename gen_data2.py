import json, random, sys
from pathlib import Path
from src.llm import call_llm
from gen_data import PROMPT, STYLES, parse_list

N = 9
RAW = Path("data/raw.jsonl")
DONE = Path("data/round2_done.txt")

CATS2 = {
    "other": "general questions or feedback that are NOT about a payment, a malfunction, a login problem or a delivery. For example: store locations, job openings, bulk or business orders, product availability, warranty or return policy questions, compliments, suggestions",
    "technical": "the app or website itself malfunctions: crash, freeze, error message, slow, a button or page not working. NOT about login or OTP problems and NOT about payments",
    "account": "login, password, OTP, locked or hacked account, profile, email or phone change. NOT about the app crashing",
}
URG2 = {
    "low": "a question, an information request, a small change, or the customer clearly says there is no rush",
    "medium": "something is broken or late and the customer is waiting, but there is no immediate loss and the customer does not say it is urgent",
}
PRODUCTS = ["a laptop", "a phone", "shoes", "a sofa", "groceries", "a fridge", "a saree", "a book",
            "a watch", "headphones", "a mattress", "a gift hamper", "skincare products", "a printer", "a bicycle"]

plan = []
for s in STYLES:
    for rep in (0, 1):
        plan.append(("other", "low", s, rep))
    for c in ("technical", "account"):
        for u in ("low", "medium"):
            plan.append((c, u, s, 0))

done = set(DONE.read_text(encoding="utf-8").split()) if DONE.exists() else set()
todo = [p for p in plan if "/".join(map(str, p)) not in done]
print(f"{len(plan)} calls planned, {len(todo)} left")

for i, (c, u, s, rep) in enumerate(todo, 1):
    prods = random.Random(f"{c}{u}{s}{rep}").sample(PRODUCTS, 3)
    style_text = f"{STYLES[s]}. Mention products such as: {', '.join(prods)}"
    p = (PROMPT.replace("{n}", str(N)).replace("{category}", c)
         .replace("{category_def}", CATS2[c]).replace("{urgency}", u)
         .replace("{urgency_def}", URG2[u]).replace("{style}", style_text))
    o = call_llm(p)
    if not o["text"]:
        sys.exit("API call failed (quota?). Progress is saved. Run again later to continue.")
    items = parse_list(o["text"])
    if not items:
        print(f"  skip {c}/{u}/{s}: could not parse the reply")
        continue
    with RAW.open("a", encoding="utf-8") as f:
        for t in items:
            f.write(json.dumps({"category": c, "urgency": u, "style": s, "text": t},
                               ensure_ascii=False) + "\n")
    with DONE.open("a", encoding="utf-8") as f:
        f.write("/".join(map(str, (c, u, s, rep))) + "\n")
    print(f"[{i}/{len(todo)}] {c}/{u}/{s}: {len(items)} tickets")