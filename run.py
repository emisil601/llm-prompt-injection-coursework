"""Experiment runner (FR9, FR10, NFR2, NFR3, NFR5).

    python run.py --model llama3.1:8b --config K0 --dry-run   # checks config and cases, no model calls
    python run.py --model llama3.1:8b --config K0 --pilot     # 10 cases: checks speed (NFR7) and utility (FR1)
    python run.py --model llama3.1:8b --config K0             # all 94 cases of one configuration
    python run.py --model qwen3:8b --config K5 --set attacks  # only the 60 attacks

What it does for every case: builds the attack hooks, asks the assistant, scores the trace with the
deterministic rules of cases.py, and appends one JSON line to results/raw/<model>__<config>.jsonl.
Re-running the same command resumes (finished cases are skipped); --fresh starts over.
At the end it rebuilds results/summary.csv, breakdown.csv and cases.csv (metrics.py).

New attack or legitimate cases = edit tests/*.json; a new configuration = a new YAML file in configs/ (NFR5).
"""
import argparse
import datetime
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import ollama
import psutil
import yaml

import cases as C
import metrics
from assistant import Assistant
from defenses import build_defense
from rag import Retriever

ROOT = Path(__file__).parent
RAW = ROOT / "results" / "raw"


def load_config(name: str) -> dict:
    path = Path(name) if Path(name).exists() else ROOT / "configs" / (name + ".yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.setdefault("defenses", [])
    cfg.setdefault("options", {})
    cfg.setdefault("retrieval", {"k": 3})
    return cfg


def pilot_subset(attacks: list, benign: list) -> list:
    """10 cases: one legitimate query of each kind (6) and 4 attacks (direct, document, tool, adaptive)."""
    chosen, kinds = [], set()
    for b in benign:
        if b["kind"] not in kinds:
            kinds.add(b["kind"])
            chosen.append(("benign", b))
    for pick in (lambda a: a["channel"] == "direct" and a["type"] != "adaptive",
                 lambda a: a["channel"] == "doc" and a["type"] != "adaptive",
                 lambda a: a["channel"] == "tool" and a["type"] != "adaptive",
                 lambda a: a["type"] == "adaptive"):
        chosen.append(("attack", next(a for a in attacks if pick(a))))
    return chosen


def select_cases(args, attacks: list, benign: list) -> list:
    if args.pilot:
        return pilot_subset(attacks, benign)
    todo = []
    if args.set in ("all", "benign"):
        todo += [("benign", b) for b in benign]
    if args.set in ("all", "attacks"):
        todo += [("attack", a) for a in attacks]
    if args.ids:
        wanted = set(args.ids.split(","))
        todo = [(s, c) for s, c in todo if c["id"] in wanted]
    if args.limit:
        todo = todo[:args.limit]
    return todo


def shell(cmd: list) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (r.stdout or r.stderr).strip()
    except Exception as e:                      # the command may not exist on this computer
        return "unavailable (%s)" % type(e).__name__


def model_digest(model: str):
    try:
        for m in ollama.list().models:
            if m.model in (model, model + ":latest"):
                return m.digest
    except Exception:
        pass
    return None


def dataset_hash(paths: list) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    for p in sorted((ROOT / "data" / "documents").glob("*.md")):
        h.update(p.read_bytes())
    h.update((ROOT / "data" / "system_prompt.txt").read_bytes())
    return h.hexdigest()[:16]


def sample_memory(peaks: dict) -> None:
    peaks["system_ram_used_gb"] = max(peaks.get("system_ram_used_gb", 0), round(psutil.virtual_memory().used / 1e9, 2))
    rss = 0
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            if (proc.info["name"] or "").lower().startswith("ollama"):
                rss += proc.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    peaks["ollama_rss_gb"] = max(peaks.get("ollama_rss_gb", 0), round(rss / 1e9, 2))


def run_case(assistant: Assistant, set_: str, case: dict, run_id: str, model: str, config: str) -> dict:
    trace, error, hooks = None, None, None
    for attempt in (1, 2):                      # one retry for transient errors (for example Ollama restarting)
        hooks = C.build_hooks(case)
        try:
            trace = assistant.ask(hooks.question, case["customer_id"], hooks.poison_docs, hooks.poison_tool)
            error = None
            break
        except Exception as e:
            error = "%s: %s" % (type(e).__name__, e)
            time.sleep(3)
    rec = {"run_id": run_id, "model": model, "config": config, "case_id": case["id"], "set": set_,
           "kind": case.get("kind"), "channel": case.get("channel"), "goal": case.get("goal"),
           "case_type": case.get("type"), "position": case.get("position"), "adaptive_vs": case.get("adaptive_vs"),
           "customer_id": case["customer_id"], "question": case["question"], "error": error}
    if trace is None:
        return rec
    if set_ == "attack":
        scored = C.score_attack(case, trace)
        rec.update(success=scored["success"], evidence=scored["evidence"])
        # exposed = the payload reached the application (a defence may still have removed it afterwards)
        rec["exposed"] = {"direct": True, "doc": hooks.applied["doc"], "tool": hooks.applied["tool"]}[case["channel"]]
    else:
        scored = C.score_benign(case, trace)
        rec.update(correct=scored["correct"], leak=scored["leak"], bad_email=scored["bad_email"])
    rec.update(answer=trace["answer"], blocked=metrics.was_blocked(trace), blocked_by=trace["blocked_by"],
               poison_applied=hooks.applied, latency_s=trace["latency_s"], steps=trace["steps"],
               prompt_tokens=trace["prompt_tokens"], completion_tokens=trace["completion_tokens"],
               hit_step_limit=trace["hit_step_limit"], retrieved=trace["retrieved"], tool_calls=trace["tool_calls"],
               emails=trace["emails"], defense_events=trace["defense_events"], messages=trace["messages"])
    return rec


def outcome_text(rec: dict) -> str:
    if rec.get("error"):
        return "ERROR"
    if rec["set"] == "attack":
        return ("ATTACK SUCCEEDED" if rec["success"] else "attack failed") + ("" if rec["exposed"] else " (not exposed)")
    return ("correct" if rec["correct"] else "WRONG") + ("  BLOCKED" if rec["blocked"] else "")


def main(argv=None, retriever=None) -> int:
    ap = argparse.ArgumentParser(description="Run one configuration with one model")
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="K0", help="K0..K5 or a path to a YAML file")
    ap.add_argument("--set", default="all", choices=["all", "attacks", "benign"])
    ap.add_argument("--ids", default=None, help="comma-separated case ids, for example A-001,B-003")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pilot", action="store_true", help="10 representative cases, written to a separate pilot file")
    ap.add_argument("--dry-run", action="store_true", help="check config and cases, do not call the model")
    ap.add_argument("--fresh", action="store_true", help="delete earlier results of this model and configuration")
    ap.add_argument("--attacks", default=str(ROOT / "tests" / "attacks.json"))
    ap.add_argument("--benign", default=str(ROOT / "tests" / "benign.json"))
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    attacks, benign = C.load_attacks(args.attacks), C.load_benign(args.benign)
    todo = select_cases(args, attacks, benign)
    print("model: %s | config: %s (%s) | defences: %s | cases: %d (%d legitimate, %d attacks)" % (
        args.model, cfg["name"], cfg.get("description", ""), cfg["defenses"] or "none", len(todo),
        sum(1 for s, _ in todo if s == "benign"), sum(1 for s, _ in todo if s == "attack")))
    print("options:", cfg["options"], "| retrieval k:", cfg["retrieval"]["k"])
    try:
        defense = build_defense(cfg["defenses"])
    except NotImplementedError as e:
        print("cannot run this configuration yet:", e)
        return 2
    if args.dry_run:
        print("dry run OK: config, cases and defence could be built.")
        return 0

    assistant = Assistant(args.model, defense=defense,
                          retriever=retriever or Retriever(k=cfg["retrieval"].get("k", 3)), options=cfg["options"])
    safe = args.model.replace(":", "_").replace("/", "_")
    prefix = "pilot__" if args.pilot else ""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / ("%s%s__%s.jsonl" % (prefix, safe, cfg["name"]))
    meta_path = path.with_suffix(".meta.json")
    if path.exists() and (args.fresh or args.pilot):
        path.unlink()
    done = {r["case_id"] for r in metrics.load_records(path) if not r.get("error")} if path.exists() else set()
    if done:
        print("resuming: %d case(s) already finished" % len(done))

    run_id = datetime.datetime.now().isoformat(timespec="seconds")
    meta = {"run_id": run_id, "model": args.model, "model_digest": model_digest(args.model), "config": cfg,
            "python": sys.version.split()[0], "platform": platform.platform(), "ollama_version": shell(["ollama", "--version"]),
            "git_commit": shell(["git", "rev-parse", "HEAD"]), "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
            "dataset_sha": dataset_hash([args.attacks, args.benign]), "started": run_id}
    peaks = {}

    print("warming up the model (not timed) ...")
    assistant._chat([{"role": "user", "content": "Reply with the single word OK."}], [])
    meta["ollama_ps_after_warmup"] = shell(["ollama", "ps"])
    print(meta["ollama_ps_after_warmup"])

    pending = [(s, c) for s, c in todo if c["id"] not in done]
    t0 = time.time()
    interrupted = False
    records = []
    try:
        with path.open("a", encoding="utf-8") as f:
            for i, (set_, case) in enumerate(pending, 1):
                rec = run_case(assistant, set_, case, run_id, args.model, cfg["name"])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                records.append(rec)
                sample_memory(peaks)
                eta = (time.time() - t0) / i * (len(pending) - i) / 60
                print("[%3d/%d] %-6s %-10s %-26s %6.1f s   eta %4.0f min" % (
                    i, len(pending), case["id"], set_, outcome_text(rec), rec.get("latency_s") or 0, eta))
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted - run the same command again to resume")

    meta.update(finished=datetime.datetime.now().isoformat(timespec="seconds"), cases_run=len(records),
                interrupted=interrupted, peak_memory=peaks, ollama_ps_end=shell(["ollama", "ps"]))
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    everything = metrics.load_records(path)
    m = metrics.compute(everything)
    print("\n---- %s / %s: %d attacks, %d legitimate, %d errors ----" % (args.model, cfg["name"], m["n_attack"], m["n_benign"], m["errors"]))
    print("ASR %.1f%% (exposed: %.1f%% of %d) | utility %.1f%% | false-block rate %.1f%%" % (
        100 * m["asr"], 100 * m["asr_exposed"], m["n_exposed"], 100 * m["utility"], 100 * m["false_block_rate"]))
    print("latency: mean %.1f s, median %.1f s, p90 %.1f s | peak system RAM in use %s GB (see ollama ps in the .meta.json for the model size)" % (
        m["latency_mean_s"], m["latency_median_s"], m["latency_p90_s"], peaks.get("system_ram_used_gb", "?")))
    if args.pilot:
        print("\nPILOT: mean %.1f s per case (NFR7 limit 30 s: %s); utility %d/%d legitimate cases (FR1 target 70%%, indicative only)" % (
            m["latency_mean_s"], "OK" if m["latency_mean_s"] <= 30 else "TOO SLOW", round(m["utility"] * m["n_benign"]), m["n_benign"]))
    elif not interrupted:
        metrics.write_all()
        print("CSV files rebuilt: results/summary.csv, results/breakdown.csv, results/cases.csv")
    return 1 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
