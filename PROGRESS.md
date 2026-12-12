# FastAPI Docs Assistant — Learning Log

Read this first at the start of every session.

## Goal
Build a RAG system + agent over the FastAPI docs, writing the code myself, so I can explain every line, debug it, and talk through it in interviews. Target role: AI/LLM application engineer.

## How we work
- Claude explains the concept, then gives code in small commented pieces. **I type it, never paste.**
- After each piece: a predict-or-modify challenge.
- One stage per session. At the end of a stage, I add an entry under "Log" below.
- Cost rules: Ollama (local) by default, Claude Haiku only for comparisons and final runs, cap `max_tokens`, cache responses to disk, spend limit set in the Anthropic Console.
- No frameworks until stage 7.

## Machine
RTX 4070 Super 12 GB, 32 GB RAM, Windows 11. Tools: uv, Docker, git, gh, Ollama. Python via `py` (3.14 installed; project uses 3.12 via uv).

## Stack
Python 3.12 + uv · Anthropic SDK · Ollama (OpenAI-compatible API) · sentence-transformers · numpy → Postgres + pgvector · BM25 + cross-encoder reranker · Pydantic · FastAPI + SSE + Docker · LangChain + LangGraph · pytest + own eval suite

## Stages
| # | Build | Closes |
|---|---|---|
| 0 | Setup: git, uv project, Ollama model, `.env` key, spend limit, FastAPI docs downloaded | Environments, secrets |
| 1 | Raw API chat (Anthropic SDK + Ollama) | Messages/roles, statelessness, tokens, `stop_reason`, `usage`, pricing |
| 2 | Load, chunk, embed; search with hand-written numpy cosine | Embeddings, cosine, chunk tradeoffs |
| 3 | RAG answers with citations | Full RAG loop |
| 4 | Eval set (~30 Qs), retrieval recall@k + LLM-graded answers | Retrieval vs generation failure; proving a change helped |
| 5 | Structured output (Pydantic, retries) + tool-use loop | Tool loop, reliable JSON |
| 6 | BM25 hybrid, reranker, pgvector, metadata filters, before/after eval | Retrieval quality |
| 7 | Rebuild 3 and 5 in LangChain/LangGraph, compare | Frameworks |
| 8 | FastAPI server, SSE streaming, Dockerfile, injection defenses, GitHub README | Deployment, security |

## Starting gaps (assessment, 2026-12-12)
Strong: high-level RAG idea, the API not keeping history, prompt injection basics.
Gaps, most important first:
1. Evals / debugging retrieval vs generation — none
2. Structured output — none
3. Tool-use loop mechanics (who runs the tool) — vague
4. Retrieval quality (hybrid, reranking, filters) — none
5. Deployment (API server, streaming, secrets) — none
6. Details: request/response fields, tokens, cosine, why chunk

## Log
### Stage 0 — 2026-12-12
**Built:** <what you have now>
**Learned:**
- What a virtual environment is and why `uv run` instead of `py`:
    a virtual environment is a container where we have our desired programs/packages and specific versions for them, and can be given to other people and they will be using the same exact setup as us.
- Why the key lives in .env and how it reaches the code:
    because its dangerous to have the key as a string literal in the code, someone could take it and run up your credits or something. it reaches the code through load_dotenv() and os.getenv().
- Why the `openai` package can talk to Ollama:
    because the way openai packages up the http request to send to the model is the same way that the model accepts its requests so it makes it easy to talk to the model this way.
