import json
import sys
from pathlib import Path
from src.llm import call_llm, MODEL
from triage_prompt import SYSTEM
from evalcore import evaluate

test = json.loads(Path("data/test.json").read_text(encoding="utf-8"))
raws, lat, tin = [], [], 0
for i, t in enumerate(test, 1):
    o = call_llm(SYSTEM + "\n\nTicket: " + t["text"])
    if not o["text"]:
        sys.exit("API call failed (quota?). Nothing saved. Run again later.")
    raws.append(o["text"])
    lat.append(o["latency"])
    tin += o["in_tokens"]
    print(f"[{i}/{len(test)}] done")

evaluate("baseline_gemini_prompt_only", test, raws,
         {"llm": MODEL, "avg_latency_s": round(sum(lat) / len(lat), 3), "input_tokens": tin})