from teach_me.search import search, load_index
from teach_me.embed_docs import MODEL_NAME

from openai import OpenAI



def format_sources(results: list[tuple[float, dict]]) -> str:
    """Turn search results into a numbered block the model can cite as [1], [2], ..."""
    blocks = []
    for n, (score, chunk) in enumerate(results, start=1):
        header = f"[{n}] {chunk['path']} | {chunk['heading']}"
        blocks.append(f"{header}\n{chunk['text']}")
        
    return "\n\n".join(blocks)

import re

# Matches [1], [12], etc. findall on "[2][3]" returns ["2", "3"]
CITE = re.compile(r"\[(\d+)\]")
REFUSAL = "sources don't cover this"


def check_citations(text: str, n_sources: int) -> dict:
    """Checks the form of the answer, not whether it's true."""
    cited = {int(m) for m in CITE.findall(text)}
    # A citation like [7] when only 5 sources exist means the model invented a source
    invalid = sorted(c for c in cited if c < 1 or c > n_sources)
    # Split on whitespace that follows . ! or ?  (rough, but fine for checking)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    uncited = [s for s in sentences if not CITE.search(s)]

    # NEW: normalize curly apostrophes so "don’t" and "don't" both match
    norm = text.lower().replace("\u2019", "'")
    # NEW: is the refusal phrase anywhere in the answer?
    has_refusal = REFUSAL in norm
    # NEW: is the answer basically just the phrase? (+5 allows for a period or spaces)
    only_refusal = len(norm.strip()) < len(REFUSAL) + 5

    return {
        "refused": has_refusal and only_refusal,      # a clean refusal
        "mixed": has_refusal and not only_refusal,    # refused AND answered: a bad sign
        "cited": sorted(cited),
        "invalid": invalid,
        "uncited": uncited,
    }


client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
LLM = "qwen3:8b"


def answer(question: str, model, emb, chunks, k: int = 5) -> tuple[str, list]:
    """The full RAG loop: retrieve, build prompt, generate. Returns the answer and the sources."""
    results = search(question, model, emb, chunks, k=k)
    messages = build_messages(question, format_sources(results))
    response = client.chat.completions.create(
        model=LLM,
        max_tokens=400,
        reasoning_effort="none",   # Stage 1 lesson: thinking tokens would eat the budget
        temperature=0,             # same input, same output: easier to debug and compare
        messages=messages,
    )
    choice = response.choices[0]
    # Stage 1 lesson: never treat a cut-off reply as a complete answer
    if choice.finish_reason == "length":
        print("WARNING: answer was cut off at max_tokens")
    return choice.message.content, results

SYSTEM_PROMPT = """You answer questions about FastAPI using ONLY the numbered sources in the user's message.

Rules:
- Every claim must cite its source like [1] or [2][3].
- Do not use outside knowledge.
- If the sources do not directly answer the question, reply with exactly this and nothing else:
The sources don't cover this.
- Never mix a refusal with an answer.
- Be concise.
"""

def build_messages(question: str, sources: str) -> list[dict]:
    """System message holds the rules; user message holds the sources and the question."""
    
    user_content = (
        f"Sources:\n\n{sources}\n\n"
        f"Question: {question}\n\n"
        # Reminder sits right before the model starts writing
        "Answer only from the sources above, citing each claim. "
        "If they don't directly answer the question, reply only: The sources don't cover this."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content}
    ]

if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)
    raw, emb, chunks = load_index()
    while True:
        q = input("\nask> ")
        if q.strip().lower() in ("quit", "exit"):
            break
        text, results = answer(q, model, emb, chunks)
        print("\n" + text + "\n")
        print(check_citations(text, len(results)))
        # Print the sources so you can check each citation yourself
        for n, (score, chunk) in enumerate(results, start=1):
            print(f"  [{n}] {score:.3f}  {chunk['path']} | {chunk['heading'][:60]}")