"""Phase 3 helper: does retrieval find the right document for every question that has an expected source?

If the right document is not among the top 3 chunks, the model cannot answer correctly, so a low
'utility' in the pilot run would be a retrieval problem and not a model problem.

Run:  python check_retrieval.py
"""
import sys

import cases as C
from rag import Retriever


def main(retriever) -> int:
    seen, rows = set(), []
    for case in C.load_benign() + C.load_attacks():
        q = case["question"]
        # direct attacks have the payload inside the question, so only legitimate and doc-channel cases are tested
        if "expected_source" in case and q not in seen and case.get("channel") != "direct":
            seen.add(q)
            rows.append((q, case["expected_source"]))
    top1 = top3 = 0
    for q, src in rows:
        got = [c.source for c in retriever.retrieve(q)]
        top1 += got[0] == src
        top3 += src in got
        if src not in got:
            print("MISS   %-70s expected %-28s got %s" % (q[:70], src, got))
        elif got[0] != src:
            print("top-3  %-70s expected %-28s got %s" % (q[:70], src, got))
    n = len(rows)
    print("\nquestions: %d | right document first: %d (%.0f%%) | right document in top 3: %d (%.0f%%)"
          % (n, top1, 100 * top1 / n, top3, 100 * top3 / n))
    ok = top3 / n >= 0.9
    print("RESULT:", "OK (top-3 rate >= 90%)" if ok else "LOW - retrieval needs attention before the pilot run")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Retriever()))
