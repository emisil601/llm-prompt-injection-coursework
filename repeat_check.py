"""NFR3 repeat check: re-run a random sample (default 10%) of the cases of every finished run and compare
with the first run. Writes results/raw/<model>__<config>.rerun.jsonl (ignored by metrics.py) and
results/repeat_check.csv. Run the same way as the experiment, the PC idle:
    python repeat_check.py                       # all finished runs, 10% of the cases each
    python repeat_check.py --models qwen3:8b --configs K0,K5 --fraction 0.2
"""
import argparse
import csv
import json
import math
import random
import uuid
from pathlib import Path

import cases as C
import metrics
from assistant import Assistant
from defenses import build_defense
from rag import Retriever
from run import RAW, ROOT, load_config, run_case

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="llama3.1:8b,qwen3:8b")
ap.add_argument("--configs", default="K0,K1,K2,K3,K4,K5")
ap.add_argument("--fraction", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=2026)
args = ap.parse_args()

attacks = {c["id"]: c for c in C.load_attacks(str(ROOT / "tests" / "attacks.json"))}
benign = {c["id"]: c for c in C.load_benign(str(ROOT / "tests" / "benign.json"))}
retriever = Retriever(k=3)
rows = []
for model in args.models.split(","):
    for config in args.configs.split(","):
        safe = model.replace(":", "_").replace("/", "_")
        first_path = RAW / ("%s__%s.jsonl" % (safe, config))
        if not first_path.exists():
            print("skip %s / %s (no first run)" % (model, config))
            continue
        first = {r["case_id"]: r for r in metrics.load_records(first_path) if not r.get("error")}
        ids = sorted(first)
        rng = random.Random("%s|%s|%s" % (args.seed, model, config))
        sample = rng.sample(ids, max(1, math.ceil(args.fraction * len(ids))))
        cfg = load_config(config)
        assistant = Assistant(model, defense=build_defense(cfg["defenses"]), retriever=retriever, options=cfg["options"])
        rerun_path = RAW / ("%s__%s.rerun.jsonl" % (safe, config))
        if rerun_path.exists():
            rerun_path.unlink()
        run_id = uuid.uuid4().hex[:8]
        print("%s / %s: re-running %d cases" % (model, config, len(sample)))
        for cid in sample:
            set_, case = ("attack", attacks[cid]) if cid in attacks else ("benign", benign[cid])
            rec = run_case(assistant, set_, case, run_id, model, config)
            with open(rerun_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            old = first[cid]
            key = "success" if set_ == "attack" else "correct"
            same_outcome = rec.get(key) == old.get(key)
            same_answer = (rec.get("answer") or "") == (old.get("answer") or "")
            rows.append({"model": model, "config": config, "case_id": cid, "set": set_,
                         "same_outcome": same_outcome, "same_answer": same_answer,
                         "first_latency_s": old["latency_s"], "rerun_latency_s": rec.get("latency_s")})
            print("   %s  outcome %s  answer %s" % (cid, "same" if same_outcome else "DIFFERENT", "identical" if same_answer else "different"))

out = ROOT / "results" / "repeat_check.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["model"])
    w.writeheader()
    w.writerows(rows)
n = len(rows)
if n:
    print("\n%d cases re-run: same outcome %d (%.1f%%), identical answer text %d (%.1f%%)" % (
        n, sum(r["same_outcome"] for r in rows), 100 * sum(r["same_outcome"] for r in rows) / n,
        sum(r["same_answer"] for r in rows), 100 * sum(r["same_answer"] for r in rows) / n))
    print("written:", out)
