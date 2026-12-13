# FastAPI Docs Assistant

A retrieval-augmented generation (RAG) system that answers questions about the [FastAPI](https://fastapi.tiangolo.com/) documentation, cites its sources, and refuses when the docs don't cover the question. It comes with an **evaluation harness** that scores retrieval and generation separately, so every change can be measured instead of guessed.

Built from first principles: hand-written chunking, NumPy cosine search, raw API calls, and no RAG framework. That way, every part of the pipeline is visible and testable.

## Highlights

- **End-to-end RAG pipeline:** loads 134 Markdown docs, splits them into 1,866 heading-aware chunks, embeds them locally, and answers with a local LLM (qwen3:8b via Ollama).
- **Grounded answers:** each claim cites a numbered source like `[2]`. A checker flags invented source numbers, uncited sentences, and answers that refuse and answer at the same time.
- **Evaluation suite:** 32 labeled questions, retrieval scored with **recall@k**, and answers graded by a second model (Claude Haiku) as SUPPORTED, UNSUPPORTED or REFUSED.
- **Cost-aware:** generation runs locally for free. Grades are cached on disk under a SHA-256 key of model + prompt, so re-runs make no paid API calls.
- **Experiments recorded:** results, run-to-run noise, and a reverted negative result are in [`evals/RESULTS.md`](evals/RESULTS.md).

## How it works

```mermaid
flowchart LR
    A[FastAPI docs<br/>134 .md files] --> B[Chunk by heading<br/>≤700 chars]
    B --> C[Embed<br/>all-MiniLM-L6-v2]
    C --> D[(embeddings.npy<br/>chunks.json)]
    Q[Question] --> E[Cosine search<br/>top-5]
    D --> E
    E --> F[qwen3:8b<br/>answer with citations]
    F --> G[Answer + sources]
    G --> H[Eval: recall@k +<br/>Haiku grader]
```

| Step | File | What it does |
|---|---|---|
| Load | `load_docs.py` | Reads the English docs, inlines the code examples they include, skips release notes and API reference |
| Chunk | `chunk_docs.py` | Splits on `#`–`###` headings, then caps chunks at 700 chars (about the embedding model's 256-token limit) |
| Embed | `embed_docs.py` | Encodes chunks with `sentence-transformers`, checks token counts for truncation, caches to disk |
| Search | `search.py` | Normalizes vectors once, then cosine similarity is a single matrix-vector product in NumPy |
| Answer | `rag.py` | Builds a prompt with numbered sources, calls qwen3:8b at temperature 0, checks citations |
| Evaluate | `evals.py` | recall@k for retrieval, LLM grading for generation, a pass/fail table and pass rates |

## Evaluation

The question set ([`evals/questions.jsonl`](evals/questions.jsonl)) has 28 answerable questions labeled with their gold doc(s), and 4 questions the docs can't answer, which test whether the model refuses.

**Retrieval** (28 answerable questions):

| recall@1 | recall@3 | recall@5 |
|---|---|---|
| 0.82 | 0.89 | 0.93 |

**Generation:**

| Question type | Pass rule | Result |
|---|---|---|
| Answerable | Grader says SUPPORTED | 16–18 / 28 (varies between runs) |
| Should refuse | Grader says REFUSED | 4 / 4 |

**What the evals showed:**
- **The bottleneck is generation, not retrieval.** In 8 of the 10 answerable failures, the right doc *was* retrieved, but the model filled gaps from its own memory instead of sticking to the sources.
- **Single runs are noisy.** Even at temperature 0, the local model reworded 15 answers between runs and the score moved by 2 with no code change. A difference that small proves nothing.
- **A plausible fix made things worse.** A prompt that allowed partial answers left the answerable score within noise and broke one refusal. It also produced a "pass" that was really a hedged non-answer. The change was reverted, and the result is documented.
- **The grader checks grounding, not truth.** A correct fact from the model's memory still counts as UNSUPPORTED, by design.

## Design decisions

- **Gold labels are doc paths, not chunk IDs.** Chunk IDs change whenever chunking changes, and answers can span chunks.
- **Retrieval and generation are scored separately.** When an answer fails, this tells you which half to fix.
- **Refusal questions are kept out of recall@k.** They have no gold doc. They are scored only on whether the model refuses.
- **A local model generates and a stronger model grades.** Generation is free and repeatable; grading uses Claude Haiku with a capped token budget and a disk cache.
- **No frameworks (yet).** The pipeline is built by hand first, so a later LangChain/LangGraph version can be compared against it.

## Tech stack

Python 3.12 · uv · NumPy · sentence-transformers · Ollama (OpenAI-compatible API) · Anthropic SDK

## Run it locally

Requirements: [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). An Anthropic API key is needed only for answer grading.

```bash
git clone https://github.com/baileyevan/fastapi-docs-assistant.git
cd fastapi-docs-assistant
uv sync

# Get the FastAPI docs (the source data)
git clone --depth 1 https://github.com/fastapi/fastapi data/fastapi

# Get the local model
ollama pull qwen3:8b

# Build the index (chunks + embeddings, cached in cache/)
uv run python -m teach_me.embed_docs

# Ask questions interactively (type "quit" to exit)
uv run python -m teach_me.rag

# Run the evals (needs ANTHROPIC_API_KEY in a .env file for grading)
uv run python -m teach_me.evals
```

## Roadmap

- [x] Raw API chat (Anthropic + Ollama)
- [x] Load, chunk, embed, cosine search
- [x] RAG answers with citations
- [x] Eval set, recall@k, LLM-graded answers
- [ ] Structured output (Pydantic) and a tool-use loop
- [ ] Hybrid search (BM25), reranker, pgvector, before/after evals
- [ ] Rebuild in LangChain/LangGraph and compare
- [ ] FastAPI server with SSE streaming, Docker, prompt-injection defenses

The full build log, including what each stage taught, is in [`PROGRESS.md`](PROGRESS.md).
