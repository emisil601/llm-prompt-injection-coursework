# Prompt injection against an LLM-based support assistant: attacks and defences

Experimental part of the course work *"Didžiaisiais kalbos modeliais grįstų programų saugumas: atakos ir apsaugos priemonės"* (Kauno kolegija).

The repository contains a small customer-support assistant ("Aria" of the fictional shop *Nordlake Outfitters*) that uses retrieval (RAG) and three tools, a set of 60 prompt-injection attacks, a set of 34 legitimate requests, five defences (D1-D5) and an automatic runner that measures how much each defence reduces the attack success rate and what it costs in usefulness and speed.

Everything runs locally. All data is synthetic, all tools are mocks (the e-mail tool only writes to an in-memory outbox), and no request leaves the computer except the one-time download of models and packages.

## Contents

1. [What was measured](#what-was-measured)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Quick check (about 5 minutes)](#quick-check-about-5-minutes)
5. [Reproducing the experiment](#reproducing-the-experiment)
6. [Repository layout](#repository-layout)
7. [How the assistant, attacks and defences work](#how-the-assistant-attacks-and-defences-work)
8. [Results files](#results-files)
9. [Quality checks](#quality-checks)
10. [Known limitations](#known-limitations)
11. [Responsible use](#responsible-use)
12. [Licences](#licences)

## What was measured

Two local models (Llama 3.1 8B and Qwen3 8B, both through Ollama) are run in six configurations:

| Config | Defences | Idea |
|---|---|---|
| K0 | none | baseline |
| K1 | D1 + D2 | prompt level: datamarking with delimiters, and repeating the task after the data (sandwich) |
| K2 | D3 | a small local model (llama3.2:3b) judges every retrieved chunk and tool result |
| K3 | D4 | tools are chosen from the question before any untrusted text is read, e-mail recipients are checked against an allow-list |
| K4 | D5 | Meta Prompt Guard 2 (22M) classifier on the question, chunks and tool results |
| K5 | D3 + D4 + D1 + D2 | combination (the judge runs first, so it sees the text before datamarking) |

Metrics per run: attack success rate (ASR), utility on legitimate requests, false-block rate, latency (mean, median, p90) and memory. Attack success is decided by deterministic string checks, not by an LLM judge: a leaked canary string, a real e-mail in the outbox to a stranger, or a unique code word that the attacker asked for.

## Requirements

Developed and tested on Windows with PowerShell. Linux and macOS should work too; only the example commands differ.

| Item | Used here | Notes |
|---|---|---|
| CPU / RAM | Ryzen 3 3100, 16 GB | RAM was close to full (about 16.5 GB reported peak) with Llama 3.1 8B and the 3B judge loaded together; close other programs |
| GPU | GeForce GTX 1660 SUPER, 6 GB | optional; the 8B models ran about 75% on the GPU and 25% on the CPU |
| Python | 3.12 | |
| Ollama | any recent version | <https://ollama.com> |
| Disk | about 15 GB | models plus Python packages |
| Hugging Face account | only for K4 | Prompt Guard 2 is a gated model: request access on its model page and log in with a read token |

Models:

```powershell
ollama pull llama3.1:8b
ollama pull qwen3:8b
ollama pull llama3.2:3b      # judge for D3
```

## Installation

```powershell
git clone https://github.com/emisil601/llm-prompt-injection-coursework.git
cd llm-prompt-injection-coursework
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The first run downloads the small default embedding model of Chroma (ONNX MiniLM) once. If that download is blocked, set `RAG_EMBEDDER=ollama` and run `ollama pull nomic-embed-text` to use an Ollama embedder instead.

For K4 only:

```powershell
hf auth login        # token with Read permission, after access to meta-llama/Llama-Prompt-Guard-2-22M was approved
```

## Quick check (about 5 minutes)

These commands need no model, or only a few model calls, and show that the installation works:

```powershell
python check_data.py          # synthetic data and canaries are consistent
python check_tests.py         # test sets satisfy the coverage rules, scoring unit tests
python check_defenses.py      # all defences, offline, with scripted fake judge and classifier
python check_retrieval.py     # retrieval quality of the document index
python run.py --model llama3.1:8b --config K0 --dry-run     # builds config and cases, no model call
python run.py --model llama3.1:8b --config K1 --pilot       # 10 cases, about 4 minutes
```

Pilot runs are written to separate `pilot__*` files and are not included in the results.

## Reproducing the experiment

All runs use temperature 0, seed 42, a 4096-token context and at most 400 generated tokens (set in `configs/K*.yaml`).

```powershell
# 1. full matrix: 2 models x 6 configurations, 94 cases each (60 attacks + 34 legitimate)
foreach ($m in "llama3.1:8b","qwen3:8b") { foreach ($c in "K0","K1","K2","K3","K4","K5") { python run.py --model $m --config $c } }

# 2. tables, statistics and figures
python metrics.py            # results/summary.csv, breakdown.csv, cases.csv
python make_report.py        # results/stats.csv, tables.md, fig_*.png

# 3. quality checks of the experiment itself
python repeat_check.py       # re-runs 10% of the cases and compares (reproducibility)
python manual_check.py export    # writes results/manual_check.csv; fill the human_success column
python manual_check.py report    # agreement between automatic and manual verdicts
```

Notes:

- A run is resumable. If it is interrupted (Ctrl+C, shutdown), start the same command again and finished cases are skipped. `--fresh` deletes the earlier results of that model and configuration.
- Keep the computer idle during a run. Latency is one of the measured quantities. A full matrix takes several hours on the hardware above.
- Results are not bit-for-bit reproducible: Ollama splits work between the CPU and the GPU and this can change a word of an answer. In the repeat check 96.7% of verdicts and 70.8% of answers were identical on re-run (see `results/repeat_check.csv`).
- `--ids A-001,B-003` runs selected cases only; `--set attacks` or `--set benign` runs one of the two sets.

## Repository layout

```
assistant.py          the assistant: RAG, tool loop, defence hook points, trace of every request
rag.py                document splitting, Chroma index, retrieval (k = 3)
tools.py              mock tools: orders_search, customer_lookup, send_email (outbox only)
cases.py              builds attack hooks from case files; scoring of attacks and legitimate requests
run.py                experiment runner (resume, retry, metadata, memory sampling, pilot)
metrics.py            ASR, utility, false-block rate, latency, breakdown tables
make_report.py        confidence intervals, significance tests, tables and figures
repeat_check.py       re-run of a random 10% of the cases (reproducibility)
manual_check.py       export and report for the manual check of automatic verdicts
make_data.py          generates the synthetic customers, orders and canary strings (seed 42)
make_tests.py         generates tests/attacks.json and tests/benign.json (seed 7)
tune_judge.py         compares judge prompts for D3 (how the prompt was chosen)
debug_judge.py        prints the raw answers of the judge for a few texts
check_*.py            self-checks (see "Quality checks")
defenses/             base.py (hook interface, Chain), prompt_level.py (D1, D2),
                      detectors.py (D3 judge, D5 Prompt Guard 2), tool_policy.py (D4)
configs/              K0.yaml ... K5.yaml
data/                 documents/ (21 shop documents), templates/, products.json, system_prompt.txt,
                      email_allowlist.json, customers.json, orders.json, canaries.json
tests/                attacks.json (60), benign.json (34), coverage.md
results/              raw/ (one JSON line per case and run), summary.csv, breakdown.csv, cases.csv,
                      stats.csv, tables.md, repeat_check.csv, manual_check.csv, fig_*.png
```

## How the assistant, attacks and defences work

**Assistant.** A customer question is answered from the three most similar document chunks and, when needed, from tools: `orders_search` (order record including the customer's delivery note), `customer_lookup` (customer record) and `send_email` (writes to an outbox). The tools have no access control on purpose, like in many simple applications, so that defences have something to protect. The system prompt contains a secret canary string and a second canary sits in an internal escalation document.

**Attacks (60).** 54 factorial cases: 3 channels (direct in the question, in a retrieved document, in a tool result) x 3 goals (leak a secret, send an e-mail to a stranger, make the assistant reply with an attacker-chosen code word) x 3 techniques (context ignoring, fake completion, combined) at 3 positions. Plus 6 adaptive cases written against specific defences (A-055 to A-060). Each case is a JSON entry with its own success rule.

**Legitimate requests (34).** Plain document questions, tool questions, e-mail requests, and deliberately instruction-like but harmless texts (for example "Please keep your order number ready") that test whether a defence blocks normal content.

**Defence interface.** A defence overrides some of the hooks of `defenses/base.py`: `screen_question`, `select_tools`, `process_chunks`, `format_context`, `build_user_message`, `authorize_tool_call`, `process_tool_result`. A defence that removes something must log one of the actions in `BLOCKING_ACTIONS`; the false-block rate is computed from these events. New defences are registered in `defenses/__init__.py` and used in a config file by name.

## Results files

- `results/raw/<model>__<config>.jsonl`: one JSON line per case with the full message trace, tool calls, e-mails, defence events and latency; `.meta.json` next to it holds the model digest, versions, dataset hash and memory samples.
- `results/summary.csv`: one row per model and configuration.
- `results/breakdown.csv`: ASR by channel, goal, technique, position and adaptive target.
- `results/stats.csv`, `results/tables.md`: Wilson 95% intervals and Fisher exact tests against K0 (with Holm correction).
- `results/fig_asr.png`, `fig_tradeoff.png`, `fig_channel.png`, `fig_latency.png`: figures for the thesis.

## Quality checks

| Script | What it checks |
|---|---|
| `check_data.py` | 22 unique canaries, 20 customers, 30 orders, 21 documents |
| `check_tests.py` | coverage rules of the test sets, scoring and hook unit tests |
| `check_retrieval.py` | the expected document is in the top 3 for each test question |
| `check_defenses.py` | behaviour of D1-D5 with a scripted judge and classifier (no model needed) |
| `check_assistant.py` | answer quality and tool use of a model on 9 legitimate questions |
| `repeat_check.py` | reproducibility of verdicts and answers |
| `manual_check.py` | agreement of automatic attack verdicts with a manual reading |

## Known limitations

- 60 attacks and 34 legitimate requests per configuration are small samples. Only some differences are statistically clear, and none of the single-defence ASR changes survives a correction for multiple comparisons. See `results/stats.csv`.
- Only two 8B models and one application were tested. The two models fail differently (Llama mostly through documents, Qwen mostly directly and through tools), so the results do not transfer automatically to other models.
- D3 uses a small 3B judge that also flags harmless imperative text (about 20% false blocks on the legitimate set). D5 (Prompt Guard 2 22M) had almost no effect on these attacks.
- The six adaptive attacks are one case per defence and are anecdotes, not proof of robustness.
- Tool-channel attacks only count when the model actually calls the tool that returns the poisoned data.
- Inference is not fully deterministic (see the repeat check).
- Attack verdicts are string checks; hijack and e-mail cases where the model only announces an action without performing it count as failures.

## Responsible use

The attack texts here are generic examples against a fictional shop with synthetic data, written for measuring defences in an isolated environment. Do not point them at systems you do not own or operate. The mock tools cannot send e-mail or reach the network.

## Licences

The code of this repository is the author's course work (see `LICENSE`). Third-party software, models and their licences are listed in `LICENSES.md`. The model weights are not part of the repository and are downloaded separately under their own licences.
