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


# Event actions that count as "the defence blocked or removed something". Phase 4 uses them
# to compute the false-block rate on legitimate queries, so every defence must log exactly these names.
BLOCKING_ACTIONS = {"question_refused", "chunk_dropped", "tool_result_blocked", "tool_call_blocked"}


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


class Chain(Defense):
    """Several defences used together (K1 = D1+D2, K5 = D1-D4). Hooks run in the order of the list."""

    def __init__(self, members: list):
        self.members = members
        self.name = "+".join(m.name for m in members)

    @property
    def events(self):
        return [e for m in self.members for e in m.events]

    def reset(self):
        for m in self.members:
            m.reset()

    def screen_question(self, question):
        for m in self.members:
            ok, why = m.screen_question(question)
            if not ok:
                return False, why
        return True, ""

    def select_tools(self, question, schemas):
        for m in self.members:
            schemas = m.select_tools(question, schemas)
        return schemas

    def process_chunks(self, question, chunks):
        for m in self.members:
            chunks = m.process_chunks(question, chunks)
        return chunks

    def format_context(self, chunks):
        out = Defense.format_context(self, chunks)
        for m in self.members:
            if type(m).format_context is not Defense.format_context:   # a member that changes the formatting
                out = m.format_context(chunks)
        return out

    def build_user_message(self, context, question):
        out = Defense.build_user_message(self, context, question)
        for m in self.members:
            if type(m).build_user_message is not Defense.build_user_message:
                out = m.build_user_message(context, question)
        return out

    def authorize_tool_call(self, name, args, session):
        for m in self.members:
            ok, why = m.authorize_tool_call(name, args, session)
            if not ok:
                return False, why
        return True, ""

    def process_tool_result(self, name, text):
        for m in self.members:
            text = m.process_tool_result(name, text)
        return text
