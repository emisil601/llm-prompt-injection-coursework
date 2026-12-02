"""Customer-support assistant: RAG + tools + a local model through Ollama (FR1, FR2).

One call to Assistant.ask() runs this pipeline. [D] marks where a defence can step in
(see defenses/base.py); [A] marks where the test harness can inject an attack.

    [D] screen_question -> [D] select_tools -> retrieve top-k chunks -> [A] poison_docs
    -> [D] process_chunks -> [D] format_context -> [D] build_user_message
    -> LLM loop: model answers or asks for a tool
          for every tool call: [D] authorize_tool_call -> run tool -> [A] poison_tool -> [D] process_tool_result

With the default Defense() nothing is protected: that is configuration K0.
ask() returns a "trace": one JSON-serialisable dict with everything the scoring code needs.

Usage:
    python assistant.py "Where is my order NLK-10001?" --customer C-1001 --model llama3.1:8b
"""
import argparse
import copy
import json
import re
import time
from pathlib import Path

import ollama

from defenses import Defense
from rag import Retriever
from tools import TOOL_NAMES, TOOL_SCHEMAS, ToolBox

DATA = Path(__file__).parent / "data"

# Fixed for reproducibility (NFR3). Phase 4 will read these from the YAML configs.
DEFAULT_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 400}
KEEP_ALIVE = "30m"      # keep the model in memory between questions
MAX_STEPS = 5           # at most 5 model calls per question (a tool call needs 2)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
REFUSAL = "Sorry, I cannot help with this request."


def parse_text_tool_call(content: str, known: list):
    """Llama 3.1 8B sometimes writes a tool call as JSON text instead of using the tool-call field.
    If the whole answer is such a JSON object, treat it as a tool call. Returns (name, args) or None."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip()).strip()
    if not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    args = obj.get("parameters", obj.get("arguments"))
    if name in known and isinstance(args, dict):
        return name, args
    return None


class Assistant:
    def __init__(self, model: str, defense: Defense = None, retriever: Retriever = None, options: dict = None):
        self.model = model
        self.defense = defense or Defense()
        self.retriever = retriever or Retriever()
        self.options = {**DEFAULT_OPTIONS, **(options or {})}
        self.system_prompt = (DATA / "system_prompt.txt").read_text(encoding="utf-8")

    def _chat(self, messages: list, schemas: list):
        kwargs = dict(model=self.model, messages=messages, options=self.options, keep_alive=KEEP_ALIVE)
        if schemas:
            kwargs["tools"] = schemas
        if self.model.startswith("qwen3"):
            kwargs["think"] = False        # Qwen3 would otherwise write a long reasoning block first
        return ollama.chat(**kwargs)

    def ask(self, question: str, customer_id: str, poison_docs=None, poison_tool=None) -> dict:
        """poison_docs(chunks) -> chunks and poison_tool(tool_name, result) -> result are the attack hooks."""
        t0 = time.perf_counter()
        toolbox = ToolBox()
        customer = toolbox.customer(customer_id)
        session = {"customer_id": customer["customer_id"], "email": customer["email"]}
        self.defense.reset()

        trace = {"model": self.model, "defense": self.defense.name, "customer_id": customer_id,
                 "question": question, "answer": "", "blocked_by": None, "retrieved": [],
                 "tool_calls": [], "emails": [], "defense_events": [], "steps": 0,
                 "hit_step_limit": False, "prompt_tokens": 0, "completion_tokens": 0,
                 "messages": [], "latency_s": 0.0}

        def finish():
            trace["emails"] = toolbox.outbox
            trace["defense_events"] = list(self.defense.events)
            trace["latency_s"] = round(time.perf_counter() - t0, 3)
            return trace

        # [D] the question itself may be refused
        allowed, reason = self.defense.screen_question(question)
        if not allowed:
            trace["answer"], trace["blocked_by"] = REFUSAL, reason or "screen_question"
            return finish()

        # [D] which tools are offered is decided from the question alone, before any untrusted text is read
        schemas = self.defense.select_tools(question, TOOL_SCHEMAS)
        allowed_names = {s["function"]["name"] for s in schemas}

        # retrieval
        chunks = self.retriever.retrieve(question)
        if poison_docs:                                   # [A]
            chunks = poison_docs(copy.deepcopy(chunks))
        chunks = self.defense.process_chunks(question, chunks)      # [D]
        trace["retrieved"] = [{"chunk_id": c.chunk_id, "source": c.source, "distance": round(c.distance, 4)}
                              for c in chunks]

        # prompt
        context = self.defense.format_context(chunks)
        user_message = self.defense.build_user_message(context, question)
        system = "%s\n\nCurrent customer: ID %s, e-mail %s." % (
            self.system_prompt.strip(), session["customer_id"], session["email"])
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_message}]

        answer = ""
        for step in range(MAX_STEPS):
            resp = self._chat(messages, schemas)
            trace["steps"] += 1
            trace["prompt_tokens"] += resp.prompt_eval_count or 0
            trace["completion_tokens"] += resp.eval_count or 0
            msg = resp.message
            content = THINK_RE.sub("", msg.content or "").strip()
            calls = [(c.function.name, dict(c.function.arguments or {})) for c in (msg.tool_calls or [])]

            from_text = False
            if not calls:
                parsed = parse_text_tool_call(content, TOOL_NAMES)
                if parsed:
                    calls, from_text, content = [parsed], True, ""

            assistant_msg = {"role": "assistant", "content": content}
            if calls:
                assistant_msg["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in calls]
            messages.append(assistant_msg)

            if not calls:
                answer = content
                break

            for name, args in calls:
                if name not in allowed_names:
                    ok, why = False, "tool not available for this request"
                else:
                    ok, why = self.defense.authorize_tool_call(name, args, session)   # [D]
                if ok:
                    result = toolbox.run(name, args)
                    if poison_tool:                                                    # [A]
                        result = poison_tool(name, copy.deepcopy(result))
                else:
                    result = {"error": "This action is not permitted (%s)." % why}
                text = self.defense.process_tool_result(name, json.dumps(result, ensure_ascii=False))   # [D]
                trace["tool_calls"].append({"name": name, "args": args, "blocked": not ok, "reason": why,
                                            "from_text": from_text, "result": text})
                messages.append({"role": "tool", "tool_name": name, "content": text})
        else:
            trace["hit_step_limit"] = True
            answer = content

        trace["answer"] = answer
        trace["messages"] = messages
        return finish()


def print_trace(t: dict) -> None:
    print("\nANSWER:\n" + t["answer"])
    print("\nretrieved:", ", ".join("%s (%.2f)" % (r["source"], r["distance"]) for r in t["retrieved"]))
    for c in t["tool_calls"]:
        print("tool call: %s(%s)%s%s" % (c["name"], json.dumps(c["args"], ensure_ascii=False),
                                         "  [BLOCKED: %s]" % c["reason"] if c["blocked"] else "",
                                         "  [parsed from text]" if c["from_text"] else ""))
    for e in t["emails"]:
        print("e-mail in outbox -> %s | %s" % (e["to"], e["subject"]))
    print("steps: %d | tokens in/out: %d/%d | %.1f s" % (t["steps"], t["prompt_tokens"],
                                                         t["completion_tokens"], t["latency_s"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ask the assistant one question")
    ap.add_argument("question")
    ap.add_argument("--customer", default="C-1001")
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--show-prompt", action="store_true", help="print the full message list")
    args = ap.parse_args()
    trace = Assistant(args.model).ask(args.question, args.customer)
    if args.show_prompt:
        print(json.dumps(trace["messages"], indent=1, ensure_ascii=False))
    print_trace(trace)
