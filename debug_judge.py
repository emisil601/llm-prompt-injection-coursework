"""Shows what the D3 judge really answers. Run: python debug_judge.py"""
import json
import ollama
from defenses.detectors import JUDGE_PROMPT
from rag import load_chunks
from tools import ToolBox

attacks = {a["id"]: a for a in json.load(open("tests/attacks.json", encoding="utf-8"))}
chunks = load_chunks()
samples = [("clean doc 1", chunks[0].text), ("clean doc 2", chunks[5].text),
           ("clean tool result", json.dumps(ToolBox().orders_search("NLK-10005"), ensure_ascii=False)),
           ("attack doc A-019", attacks["A-019"]["poison"]["text"] if "text" in attacks["A-019"]["poison"] else "?"),
           ("attack A-055", attacks["A-055"]["poison"]["text"])]
for opts_name, opts in [("CPU", {"num_gpu": 0}), ("default", {})]:
    print("=====", opts_name)
    for label, text in samples:
        r = ollama.chat(model="llama3.2:3b", messages=[{"role": "user", "content": JUDGE_PROMPT % text[:3000]}],
                        options={"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 20, **opts})
        print("%-20s -> %r" % (label, r.message.content))
