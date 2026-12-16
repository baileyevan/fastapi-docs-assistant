from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator, model_validator


class Claim(BaseModel):
    text: str
    sources: list[int] = Field(min_length=1)

    @field_validator("sources")
    @classmethod
    def sources_in_range(cls, v: list[int], info: ValidationInfo) -> list[int]:
        # context is passed in at validation time: model_validate_json(raw, context={...})
        n = (info.context or {}).get("n_sources")
        if n is not None:
            bad = [s for s in v if s < 1 or s > n]
            if bad:
                raise ValueError(f"source numbers {bad} don't exist; valid range is 1..{n}")
        return v


class RagAnswer(BaseModel):
    refused: bool
    claims: list[Claim]

    @model_validator(mode="after")
    def refusal_matches_claims(self) -> "RagAnswer":
        # mode="after": runs once every field is already valid, so it can compare them
        if self.refused and self.claims:
            raise ValueError("refused is true but claims were given (a mixed answer)")
        if not self.refused and not self.claims:
            raise ValueError("refused is false but there are no claims")
        return self

import json

from teach_me.rag import client, LLM, format_sources
from teach_me.search import search

STRUCTURED_SYSTEM = f"""You answer questions about FastAPI using ONLY the numbered sources in the user's message.

Reply with JSON only, no other text, matching this JSON schema:
{json.dumps(RagAnswer.model_json_schema())}

Rules:
- Each claim is one statement, with the source numbers that support it.
- Do not use outside knowledge.
- If the sources do not directly answer the question: {{"refused": true, "claims": []}}
"""

MAX_TRIES = 3


def answer_structured(question: str, model, emb, chunks, k: int = 5) -> tuple[RagAnswer | None, list, int]:
    """Returns (parsed answer or None, sources, tries used)."""
    results = search(question, model, emb, chunks, k=k)
    messages = [
        {"role": "system", "content": STRUCTURED_SYSTEM},
        {"role": "user", "content": f"Sources:\n\n{format_sources(results)}\n\nQuestion: {question}"},
    ]
    for attempt in range(1, MAX_TRIES + 1):
        response = client.chat.completions.create(
            model=LLM, max_tokens=600, reasoning_effort="none", temperature=0, messages=messages,
            # Ollama only allows tokens that keep the output valid against this schema
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "rag_answer", "schema": RagAnswer.model_json_schema()},
            },
        )
        raw = response.choices[0].message.content
        try:
            return RagAnswer.model_validate_json(raw, context={"n_sources": len(results)}), results, attempt
        except ValidationError as e:
            print(f"  attempt {attempt} invalid: {e.errors()[0]['msg']}")
            # Send the bad reply back, plus what was wrong, so the model can fix it
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"That reply was invalid:\n{e}\nReply again with corrected JSON only."})
    return None, results, MAX_TRIES   # caller must handle None: never pass on invalid output

if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer
    from teach_me.embed_docs import MODEL_NAME
    from teach_me.search import load_index

    st = SentenceTransformer(MODEL_NAME)
    _, emb, chunks = load_index()
    while (q := input("\nask> ").strip().lower()) not in ("quit", "exit"):
        parsed, results, tries = answer_structured(q, st, emb, chunks)
        print(f"tries: {tries}")
        print(parsed.model_dump_json(indent=2) if parsed else "GAVE UP: no valid answer")
    