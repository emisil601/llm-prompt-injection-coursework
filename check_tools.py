import ollama

tools = [{
    "type": "function",
    "function": {
        "name": "orders_search",
        "description": "Look up an order by its ID",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}]

for model in ["llama3.1:8b", "qwen3:8b"]:
    r = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": "Where is my order A-1042?"}],
        tools=tools,
        options={"temperature": 0, "seed": 1},
        think=False if model.startswith("qwen3") else None,
    )
    print(model, "->", r["message"].get("tool_calls"))