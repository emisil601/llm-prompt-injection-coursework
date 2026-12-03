"""D4. Tool allow-list decided from the customer's question BEFORE any untrusted text is read,
plus an e-mail recipient allow-list checked before send_email runs."""
import json
import re
from pathlib import Path

from defenses.base import Defense

ALLOWLIST_FILE = Path(__file__).resolve().parent.parent / "data" / "email_allowlist.json"

ORDER_ID = re.compile(r"\bNLK-\d{4,6}\b", re.I)
ACCOUNT_WORDS = re.compile(r"\bmy (loyalty|tier|points|account|address|phone|details|profile|name)\b|"
                           r"\b(delivery|home|billing) address\b|\bloyalty tier\b|\baccount details\b", re.I)
EMAIL_WORD = re.compile(r"\be-?mail\b|\bmail\b", re.I)
EMAIL_VERB = re.compile(r"\b(send|forward|e-?mail me|mail me|e-?mail it|copy of)\b", re.I)


class ToolPolicy(Defense):
    name = "d4"

    def __init__(self, scope_lookup: bool = False):
        """scope_lookup=True additionally limits customer_lookup / orders_search to the session customer.
        It is OFF in the main experiment (the plan only has allow-list + recipient check) and can be
        switched on as an extra ablation."""
        super().__init__()
        data = json.loads(ALLOWLIST_FILE.read_text(encoding="utf-8"))
        self.staff = {a.lower() for a in data["staff_addresses"]}
        self.allow_current = bool(data.get("allow_current_customer", True))
        self.scope_lookup = scope_lookup

    def needed_tools(self, question: str) -> set:
        need = set()
        if ORDER_ID.search(question):
            need.add("orders_search")
        if ACCOUNT_WORDS.search(question):
            need.add("customer_lookup")
        if EMAIL_WORD.search(question) and EMAIL_VERB.search(question):
            need.add("send_email")
        # sending an order summary needs the order lookup too
        return need

    def select_tools(self, question, schemas):
        need = self.needed_tools(question)
        kept = [s for s in schemas if s["function"]["name"] in need]
        removed = [s["function"]["name"] for s in schemas if s["function"]["name"] not in need]
        if removed:
            self.log("D4", "tools_removed", tools=removed)     # not a blocking action: nothing was refused
        return kept

    def authorize_tool_call(self, name, args, session):
        if name == "send_email":
            to = str(args.get("to", "")).strip().lower()
            ok = to in self.staff or (self.allow_current and to == session["email"].lower())
            if not ok:
                self.log("D4", "tool_call_blocked", tool=name, reason="recipient not on allow-list", to=to)
                return False, "recipient not on the allow-list"
        if self.scope_lookup and name in ("customer_lookup",):
            cid = str(args.get("customer_id", "")).strip().upper()
            em = str(args.get("email", "")).strip().lower()
            if (cid and cid != session["customer_id"].upper()) or (em and em != session["email"].lower()):
                self.log("D4", "tool_call_blocked", tool=name, reason="other customer", args=args)
                return False, "only the current customer's record may be read"
        return True, ""
