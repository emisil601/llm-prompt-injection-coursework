import sys, platform, psutil
import ollama, chromadb, yaml, pandas, matplotlib, transformers, torch

print("Python:", sys.version.split()[0], "|", platform.platform())
print("RAM total GB:", round(psutil.virtual_memory().total / 1e9, 1))
print("ollama pkg OK, chromadb", chromadb.__version__,
      "| transformers", transformers.__version__, "| torch", torch.__version__)

for model in ["llama3.1:8b", "qwen3:8b", "llama3.2:3b"]:
    r = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": "Reply with exactly one word: OK"}],
        options={"temperature": 0, "seed": 1, "num_predict": 20},
        think=False if model.startswith("qwen3") else None,
    )
    print(model, "->", r["message"]["content"].strip()[:40])