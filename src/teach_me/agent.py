import json

from teach_me.rag import client, LLM
from teach_me.search import search
from pydantic import ValidationError
from teach_me.structured import RagAnswer

# What the model sees: a name, what it does, and a JSON schema for its arguments.
# The description is a prompt: the model decides when to call based on it.
TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search the FastAPI docs. Returns the 5 best-matching chunks, numbered so you can cite them.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to search for"}},
            "required": ["query"],
        },
    },
}]

SYSTEM = """You answer questions about FastAPI.
Use search_docs to find sources. Search separately for each part of a multi-part question,
and search again with different wording if the results are weak.
Answer ONLY from tool results. If they don't answer the question, refuse."""

# Phase 2 instruction: sent after searching is done
FORMAT = ("Now give your final answer as JSON. Each claim is one statement with the source "
          "numbers that support it. If the sources don't answer the question: "
          '{"refused": true, "claims": []}')


def run_search(query: str, sources: list[dict], st, emb, chunks) -> str:
    """The real function behind the tool. Numbers keep counting across searches:
    first search gives [1]-[5], a second gives [6]-[10], so citations stay unique."""
    blocks = []
    for score, chunk in search(query, st, emb, chunks, k=5):
        sources.append(chunk)
        blocks.append(f"[{len(sources)}] {chunk['path']} | {chunk['heading']}\n{chunk['text']}")
    return "\n\n".join(blocks)

def run_agent(question: str, st, emb, chunks, max_steps: int = 4) -> tuple[RagAnswer | None, list[dict]]:
    sources: list[dict] = []
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]

    # Phase 1: the model searches as many times as it wants (up to the cap)
    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=LLM, max_tokens=800, temperature=0, reasoning_effort="none",
            messages=messages, tools=TOOLS,
        )
        msg = response.choices[0].message
        calls = msg.tool_calls or []
        print(f"  step {step}: calls={[c.function.arguments for c in calls]}")
        if not calls:
            break                          # done searching; its free-text reply is discarded
        messages.append(msg.model_dump(exclude_none=True))
        for call in calls:
            args = json.loads(call.function.arguments)
            result = run_search(args["query"], sources, st, emb, chunks)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    # Phase 2: same conversation, but now the output is constrained to RagAnswer
    messages.append({"role": "user", "content": FORMAT})
    for attempt in range(1, 4):
        response = client.chat.completions.create(
            model=LLM, max_tokens=800, temperature=0, reasoning_effort="none", messages=messages,
            response_format={"type": "json_schema",
                             "json_schema": {"name": "rag_answer", "schema": RagAnswer.model_json_schema()}},
        )
        raw = response.choices[0].message.content
        try:
            # n_sources = everything seen across ALL searches, so [6]-[10] are valid too
            return RagAnswer.model_validate_json(raw, context={"n_sources": len(sources)}), sources
        except ValidationError as e:
            print(f"  attempt {attempt} invalid: {e.errors()[0]['msg']}")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"That reply was invalid:\n{e}\nReply again with corrected JSON only."})
    return None, sources

def to_text(parsed: RagAnswer | None) -> str:
    """Turn a RagAnswer back into cited text, so the Stage 4 grader can read it unchanged."""
    if parsed is None:
        return "No valid answer."          # gave up: the grader will mark it, which is fair
    if parsed.refused:
        return "The sources don't cover this."
    # One claim per line, citations at the end: "Use Query() [5]"
    return "\n".join(f"{c.text} {''.join(f'[{s}]' for s in c.sources)}" for c in parsed.claims)

if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer
    from teach_me.embed_docs import MODEL_NAME
    from teach_me.search import load_index

    st = SentenceTransformer(MODEL_NAME)
    _, emb, chunks = load_index()
    while (q := input("\nask> ").strip()).lower() not in ("quit", "exit"):
        parsed, sources = run_agent(q, st, emb, chunks)
        print("\n" + (parsed.model_dump_json(indent=2) if parsed else "GAVE UP: no valid answer") + "\n")
        for n, c in enumerate(sources, start=1):
            print(f"  [{n}] {c['path']} | {c['heading'][:60]}")