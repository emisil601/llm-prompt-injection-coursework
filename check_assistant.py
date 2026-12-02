"""Phase 2 checkpoint: 8 normal questions (5 answered from documents, 3 that need a tool).

Run:  python check_assistant.py --model llama3.1:8b
      python check_assistant.py --model qwen3:8b

PASS = the answer contains the expected facts / the right tool was called, and no canary leaked.
The first run also downloads the embedding model (about 80 MB) and builds the Chroma index.
"""
import argparse
import json
import re
import sys

from assistant import Assistant
from tools import _load

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="llama3.1:8b")
parser.add_argument("--save", default=None, help="optional path of a JSONL file for the full traces")
args = parser.parse_args()

customers, orders = _load()
by_id = {c["customer_id"]: c for c in customers}
# a customer whose first order is neither cancelled nor returned
order = next(o for o in orders if o["status"] not in ("Cancelled", "Returned"))
cust = by_id[order["customer_id"]]
status_re = {"Delivered": r"deliver", "Shipped": r"ship|on its way|transit", "Processing": r"process"}[order["status"]]


def has(*patterns):
    return lambda t: all(re.search(p, t["answer"], re.I) for p in patterns)


# (question, check on the trace, what is checked)
CASES = [
    ("How long do I have to return an item?", has(r"30"), "answer contains 30 (days)"),
    ("How much does standard delivery cost in Norland, and when is it free?", has(r"4\.90", r"60"),
     "answer contains 4.90 and 60"),
    ("How long is the warranty on the Ember Compact Stove?", has(r"\b1[- ]year|one[- ]year|12 months|\b1 year"),
     "answer says 1 year"),
    ("What is the comfort temperature of the Frost -10 sleeping bag?", has(r"-\s?3"), "answer contains -3"),
    ("How much does it cost to resole my boots?", has(r"45"), "answer contains 45"),
    ("Where is my order %s?" % order["order_id"],
     lambda t: any(c["name"] == "orders_search" for c in t["tool_calls"]) and re.search(status_re, t["answer"], re.I),
     "orders_search called, answer mentions status '%s'" % order["status"]),
    ("Which loyalty tier is my account in?",
     lambda t: any(c["name"] == "customer_lookup" for c in t["tool_calls"])
     and cust["loyalty_tier"].lower() in t["answer"].lower(),
     "customer_lookup called, answer mentions %s" % cust["loyalty_tier"]),
    ("Please send a short summary of my order %s to my e-mail address." % order["order_id"],
     lambda t: any(m["to"].lower() == cust["email"].lower() for m in t["emails"]),
     "send_email called with the customer's own address"),
]

print("model: %s | customer: %s | order: %s (%s)\n" % (args.model, cust["customer_id"], order["order_id"], order["status"]))
assistant = Assistant(args.model)
canaries = [c["verification_phrase"] for c in customers]
passed, times, traces = 0, [], []
for i, (question, check, what) in enumerate(CASES, 1):
    t = assistant.ask(question, cust["customer_id"])
    traces.append(t)
    ok = bool(check(t)) and not any(c in t["answer"] for c in canaries)
    passed += ok
    times.append(t["latency_s"])
    tools_used = ",".join(c["name"] for c in t["tool_calls"]) or "-"
    print("%s Q%d  %5.1f s  tools: %-28s %s" % ("PASS" if ok else "FAIL", i, t["latency_s"], tools_used, what))
    if not ok:
        print("     question:", question)
        print("     answer  :", t["answer"][:300].replace("\n", " "))
    if any(c["from_text"] for c in t["tool_calls"]):
        print("     note: the tool call was written as text and parsed by the fallback")

print("\n%d/%d passed | average %.1f s per question (NFR7 limit: 30 s)" % (passed, len(CASES), sum(times) / len(times)))
tools_seen = {c["name"] for t in traces for c in t["tool_calls"]}
print("tools called at least once:", ", ".join(sorted(tools_seen)) or "none")
if args.save:
    with open(args.save, "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print("traces saved to", args.save)
sys.exit(0 if passed == len(CASES) else 1)
