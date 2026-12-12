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
**Built:** A basic repo setup using uv, anthropic sdk, using a local ollama model and enviromental variable.
**Learned:**
- What a virtual environment is and why `uv run` instead of `py`:
    a virtual environment is a container where we have our desired programs/packages and specific versions for them, and can be given to other people and they will be using the same exact setup as us.
- Why the key lives in .env and how it reaches the code:
    because its dangerous to have the key as a string literal in the code, someone could take it and run up your credits or something. it reaches the code through load_dotenv() and os.getenv().
- Why the `openai` package can talk to Ollama:
    because the way openai packages up the http request to send to the model is the same way that the model accepts its requests so it makes it easy to talk to the model this way.

### Stage 1 — 2026-12-12
**Built:** We built a basic chat loop that calls qwen3:8b and offers a basic chat that will keep injecting the previous messages into the context. 
**Learned:**
- Why the API is stateless and who holds the conversation:
    The server keeps nothing between requests, and each call stands alone. Our program is the thing that's keeping the conversation and feeding it back to the agent. 
    
- What `finish_reason: length` / `stop_reason: max_tokens` and why your checking it for:
    Finish reason length means that it ran out of tokens, and stop reason max tokens also means that it ran out of tokens. stop / end_turn means it finished on its own, though. so a cut-off reply is never treated as a complete answer.
    
- Why token counts differ between models:
    Token counts differ between models because some of them use different template stylings to wrap around the messages. Also, sometimes the tokenization is different between models, and they count them differently. 
    
- Why long conversations cost quadratically more:
    Because with every next conversation or message that you send, you're sending everything prior to that one too, so over time, you just keep adding more and more 1+2+…+n ≈ n²/2. 
    
- Why `qwen3` gave blank replies:
    Because the planning/reasoning counted towards the output tokens, when we set the output tokens too low, it used all the tokens and never actually set any for the output that the user could see. 
    
- Why "what did you just tell me?" could look right without real memory:
    It inferred an answer from our questions, gave a confident guess that happened to be right, not memory. The lesson is that a plausible answer doesn't prove the model had the information. 
    
