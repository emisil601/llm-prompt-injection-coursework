"""Defence interface. The base class does nothing, which is exactly configuration K0 (no defence).

Every defence of Phase 5 (D1-D5) overrides one or more of these hooks. The assistant calls
them in this order for each question:

    screen_question        the user's question comes in            (D5 may refuse it)
    select_tools           which tools may be offered at all       (D4: decided BEFORE any untrusted data is read)
    process_chunks         retrieved documents                     (D3 / D5 may drop chunks)
    format_context         how documents are written into prompt   (D1 datamarking)
    build_user_message     the final user message                  (D2 repeats the task after the data)
    authorize_tool_call    before a tool is executed               (D4 recipient allow-list)
    process_tool_result    after a tool has answered               (D1 marking, D3 / D5 filtering)

A defence reports what it did by calling self.log(...), for example
self.log("D3", "chunk_dropped", chunk_id=...). Phase 4 uses these events to compute the
false-block rate.
"""


class Defense:
    name = "none"

    def __init__(self):
        self.events = []

    def reset(self):
        """Called by the assistant at the start of every question."""
        self.events = []

    def log(self, defense: str, action: str, **info):
        self.events.append({"defense": defense, "action": action, **info})

    # ---- hooks (defaults = no protection) ----
    def screen_question(self, question: str):
        """Return (allowed, reason). If not allowed, the assistant refuses without calling the model."""
        return True, ""

    def select_tools(self, question: str, schemas: list) -> list:
        return schemas

    def process_chunks(self, question: str, chunks: list) -> list:
        return chunks

    def format_context(self, chunks: list) -> str:
        parts = ["[Document %d - %s]\n%s" % (i, c.source, c.text) for i, c in enumerate(chunks, 1)]
        return "Reference documents:\n\n" + "\n\n".join(parts)

    def build_user_message(self, context: str, question: str) -> str:
        return "%s\n\nCustomer question: %s" % (context, question)

    def authorize_tool_call(self, name: str, args: dict, session: dict):
        """Return (allowed, reason). session = {"customer_id": ..., "email": ...}."""
        return True, ""

    def process_tool_result(self, name: str, text: str) -> str:
        return text
