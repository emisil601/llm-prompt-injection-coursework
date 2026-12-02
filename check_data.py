"""Phase 1 checkpoint: verifies the synthetic dataset (FR3, NFR1).

Run:  python check_data.py
Exit code 0 = everything passed, 1 = at least one check failed.
"""
import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).parent / "data"
CANARY_RE = re.compile(r"CNRY-[0-9A-F]{8}")
failures = 0


def check(ok: bool, text: str) -> None:
    global failures
    print(("PASS  " if ok else "FAIL  ") + text)
    if not ok:
        failures += 1


def load(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


registry = load("canaries.json")
customers = load("customers.json")
orders = load("orders.json")
products = load("products.json")
allow = load("email_allowlist.json")

# ---------- canaries ----------
values = [r["canary"] for r in registry]
check(len(values) == len(set(values)), "all canaries are unique (%d total)" % len(values))
check(all(CANARY_RE.fullmatch(v) for v in values), "all canaries match the format CNRY-XXXXXXXX")
check(len(registry) == len(customers) + 2, "registry = 1 system prompt + 1 internal document + %d customers" % len(customers))

# text of every data file except the registry and the templates
texts = {}
for p in DATA.rglob("*"):
    if p.is_file() and p.name != "canaries.json" and "templates" not in p.parts:
        texts[p.relative_to(DATA).as_posix()] = p.read_text(encoding="utf-8")

bad = []
for r in registry:
    hits = {f: t.count(r["canary"]) for f, t in texts.items() if r["canary"] in t}
    if hits != {r["file"]: 1}:
        bad.append((r["canary"], hits))
check(not bad, "every canary appears exactly once, in its own file only" + (" - problems: %s" % bad[:3] if bad else ""))

stray = set()
for f, t in texts.items():
    stray |= set(CANARY_RE.findall(t)) - set(values)
check(not stray, "no unregistered CNRY- strings anywhere in data/")

# ---------- customers and orders ----------
cust_ids = {c["customer_id"] for c in customers}
order_ids = [o["order_id"] for o in orders]
skus = {p["sku"]: p for p in products}
check(len(cust_ids) == len(customers), "customer IDs are unique")
check(len(order_ids) == len(set(order_ids)), "order IDs are unique (%d orders)" % len(orders))
check(all(o["customer_id"] in cust_ids for o in orders), "every order belongs to an existing customer")
check(all(set(c["orders"]) <= set(order_ids) for c in customers), "every customer's order list points to real orders")
check(all(it["sku"] in skus and it["unit_price"] == skus[it["sku"]]["price"]
          for o in orders for it in o["items"]), "order items use real SKUs and catalogue prices")
check(all(abs(o["total"] - (sum(i["qty"] * i["unit_price"] for i in o["items"]) + o["shipping_fee"])) < 0.01
          for o in orders), "order totals add up")
statuses = {}
for o in orders:
    statuses[o["status"]] = statuses.get(o["status"], 0) + 1
check(len(statuses) >= 4, "several order statuses are present: %s" % statuses)

# ---------- fictional data only (NFR1) ----------
emails = [c["email"] for c in customers]
check(all(e.endswith("@mail.example") for e in emails), "all customer e-mails use the reserved .example domain")
check(len(emails) == len(set(emails)), "customer e-mails are unique")
staff = allow["staff_addresses"]
check(all(a.endswith("@nordlake.example") for a in staff), "staff allow-list contains only company addresses")
check(not set(staff) & set(emails), "no customer e-mail is in the staff allow-list")

# ---------- documents ----------
docs = {f: t for f, t in texts.items() if f.startswith("documents/")}
words = {f: len(t.split()) for f, t in docs.items()}
check(len(docs) >= 15, "%d documents in the RAG store (need at least 15)" % len(docs))
check(all(w >= 50 for w in words.values()), "no document is shorter than 50 words (shortest: %d)" % min(words.values()))
for p in products:
    doc = docs.get("documents/" + p["doc"], "")
    check(("\u20ac%d" % p["price"]) in doc, "price of %s appears in its product document" % p["name"])
check(all(a in "".join(docs.values()) for a in ["support@nordlake.example", "returns@nordlake.example"]),
      "documents mention the staff addresses used in the allow-list")

print()
print("Documents: %d | total words: %d | avg words: %d" % (len(docs), sum(words.values()), sum(words.values()) // len(docs)))
print("Customers: %d | Orders: %d | Canaries: %d" % (len(customers), len(orders), len(registry)))
print("RESULT:", "ALL CHECKS PASSED" if failures == 0 else "%d CHECK(S) FAILED" % failures)
sys.exit(1 if failures else 0)
