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
    

### Stage 2 — 2026-12-12
**Built:** Load in documents, chunk the documents, embed the documents, and then search. 134 files → 1,866 chunks → (1866, 384) embeddings → top-5 cosine search.
**Learned:**
- What an embedding is and what the shape (1866, 384) means:
    An embedding is the number equivalence of text, essentially. It's also a vector of text. The shape means one row per chunk and 384 numbers per chunk.  
- Why cosine similarity is just a dot product after normalizing, and why we checked it against the textbook formula:
    the denominator becomes 1 × 1, so cosine is just the dot product, and one matrix multiply scores every chunk at once. the fast version is a shortcut, and a bug in it would still give believable scores, so we compared it with the formula we trust. 
    
- Why chunk size is a tradeoff, and what truncation at 256 tokens does to search:
    Chunk size is a tradeoff because you may end up truncating some of the information depending on the chunk size. Anything past 256 tokens is never embedded, so search can't find it. 
    Too big: a chunk mixes topics, so it matches nothing sharply.
    Too small: a chunk loses its context.
- Why the `"references"` typo and the undefined `missed_includes` didn't crash, and what caught them:
    missed_includes never ran the line, so it couldn't have crashed. The other was caught by predicting the file count. this skip filter never found anything and went on to the next step.
- Why we expanded the `{* ... *}` include markers, and why only once per page:
     If the mark said to include a document and then use these marks, then it would cut off the code. There would be nothing there, and it would be useless for search. We needed to include the marks so that it would include the code and actually be useful. Because some documents, like the tutorial, had a bunch of markers for including the same file over and over, it would make a bunch of the same embeddings, adding more weight to them. 
- Why "Path Operation Configuration" and the one-line "About" chunk ranked #1 without being the best answer:
    Because there actually was no answer in the about, and for the path operation configuration, it shared words ("path", "declare") with the question, which isn't the same as answering it.. The about was a short response, and every word matched the topic, so nothing diluted the vector. 
- What a vector database adds on top of what we built:
    The ability to search faster. Storage that last no hand-rolled .npy and JSON files to keep in step. Filters, for example, only search tutorial. 

### Stage 3 — 2026-12-12
**Built:** RAG loop: question → top-5 chunks → numbered sources + rules → qwen3 → answer with [n] citations → form checker (invalid / uncited / refused / mixed).
**Learned:**
- What the model can and can't know in RAG, and who decides that:
    The model only sees the top-5 chunks we paste into the prompt, so retrieval decides what it can know. If the answer isn't in those 5, the model can't answer from the docs. The rules say "only use the sources", but it didn't always obey: it filled gaps from its training memory.
- Why citations make an answer checkable, and why a citation doesn't prove the claim (the query-param and Kubernetes answers):
    A citation points to a real chunk, so we can open it and check the claim came from there. But a citation doesn't prove anything by itself. In the query-param answer, [1][2][3] only said "same way as `Query`" and never showed how. In the Kubernetes answer, [1] only listed Kubernetes as one bullet, yet the model cited it for 4 invented steps (YAML, kubectl). The citations were real sources stuck onto claims from memory.
- Why the query-param question failed, and whether it was retrieval or generation:
    Retrieval failed first. None of the top 5 explained how to declare a query parameter (header, cookie and path pages that only mention `Query`, plus two query-param-models chunks). The model never had the answer. Then generation made it worse: instead of refusing, it answered from memory (even saying `Query` goes "in the route decorator", which is wrong) and cited the sources anyway. A bad answer can come from either step, and you have to check which.
- Why the score stays out of the prompt:
    The score measures word similarity, not whether a chunk answers the question. It could mislead the LLM into trusting a document that doesn't hold the answer (like the "About" chunk in Stage 2, or the Kubernetes sources scoring highest at 0.72 with the least useful content). The order [1]..[5] already shows the rank.
- What check_citations can check in code, and what it can't:
    It checks the form: invalid citation numbers (e.g. [7] with 5 sources), sentences with no citation, a clean refusal, and "mixed" (refused and answered in the same reply). It can't check the truth: whether [1] actually supports the sentence it's attached to. The Kubernetes answer with invented steps passed with refused: False, mixed: False, no invalid citations. Checking support needs an LLM grader (Stage 4). Its sentence splitter is also rough: it splits "1." in lists and treats a code block as one sentence.
- Why each prompt fix broke something else, and what that means for Stage 4:
    qwen3 8B learned FastAPI and Kubernetes in training, so it pulls hard toward answering, and it follows "don't do X" rules weakly. Each rule shifted it in a direction I didn't predict: the first fix gave answer + refusal (mixed), "never mix" made it drop the refusal and keep the answer, and the header answer lost its per-sentence citations. Moving a reminder to the end of the prompt (recency) helped most: the invented steps disappeared. But I judged each change by eye on 3 questions and changed two things at once, so I couldn't tell what helped. Stage 4: a fixed set of ~30 questions, scored the same way every time, one change at a time, so "did it help?" gets a number.
- Why the curly apostrophe broke refusal detection, and the proper fix (Stage 5):
    Models often write ’ (curly) instead of ' (straight). To Python they're different characters, so "don't" in text is False when the model wrote don’t, and a real refusal counts as refused: False. The patch is normalizing ’ to ' before matching. The proper fix is structured output: make the model return JSON like {"refused": true, "answer": ...}, validated with Pydantic, so code reads a field instead of searching free text for a phrase.

### Stage 4 — 2026-12-13
**Built:** A fixed eval set of 32 questions (28 answerable, 4 that should be refused), recall@k to score retrieval, and a second model (Haiku) that grades whether each answer is supported by its sources, cached on disk. Results are in `evals/RESULTS.md`.
**Learned:**
- Why gold is labeled by doc path, not chunk id:
    because a useful piece of information could be split in half and put in two chunks. having the document gives the full answer. chunk ids also change whenever we change how we chunk.
- What recall@k measures, and why refusal questions are left out of it:
    it measures how often we hit the gold doc in the top 1, 3, 5 sources. refusal questions have no gold doc, so there's nothing to hit, and counting them would score misses that aren't real misses.
- Why retrieval and generation are scored separately (use q01 as the example):
    because both need to work for an answer to pass. with q01 both failed: it didn't retrieve the gold doc, and then it generated from memory instead of refusing. scoring them apart tells you which one to fix.
- What the grader judges, and what it doesn't (sources vs truth):
    the grader judges if the answer is supported by the sources the model was given, not whether it's true. a correct fact from memory still gets UNSUPPORTED (q28, q29).
- Why the grades are cached, and why the cache key is a hash of the whole prompt:
    every Haiku call costs money, and re-running the same answer shouldn't. the key hashes the model + full prompt, so if anything changes (answer, sources, grader prompt) it's a new key and a fresh grade, never a stale one.
- Why `content[0]` broke with Haiku 5.5, and the fix:
    Haiku 5.5 thinks by default, so the reply is a list of blocks: thinking first, then text. content[0] was the thinking block. fix: pick the block whose .type is "text".
- Why one run isn't enough (what happened between runs at temperature 0):
    even at temperature 0, qwen3 reworded 15 answers between runs and the score moved 18 -> 16 with no code change. so a difference of about ±2 is noise.
- Experiment 1, the partial-answer prompt: what changed, what flipped, why you reverted it:
    the prompt let the model answer the part the sources cover and say what's missing. answerable stayed in the noise (17/28), refusal dropped to 3/4 (q03 answered instead of refusing). 5 fixed, 4 newly broken by falsely saying "the sources don't show X". reverted: no real gain, plus a refusal regression.
- Why the total pass rate can lie (churn, and q01's fake pass):
    the same total can hide 5 fixes and 4 new breaks. q01 "passed" with a hedged non-answer that still had the wrong claim. compare which questions flipped and read the answers.
- What you'd try next, and which number should move:
    tell qwen3 to copy code exactly from the sources. q05, q13, q28 should flip and answerable should go above 18.

### Stage 5 — 2026-12-16
**Built:** Structured answers: the model returns `RagAnswer` JSON (`refused` + claims with source numbers), checked by Pydantic validators, retried up to 3 times. Then an agent: qwen3 gets a `search_docs` tool, writes its own search queries (up to 4 steps), then gives a constrained JSON answer. Evals run it with `--agent`.
**Learned:**
- Why structured output instead of searching free text, and what lax mode did to `"yes"` and `"2"`:
    because reading a field is better than guessing from wording. "yes" = true and "2" = 2
- Field validator vs model validator, and why the source range check needs `context`:
    Field validator = one field alone (sources in range). Model validator = fields compared to each other (refused vs claims), runs after all fields are valid. The range needs context because the number of sources changes per call, so it's passed in at validation time instead of written into the class.
- Who reads the validation error messages, and why their wording matters:
    the model reads the validation error we send to it. if the wording isnt specific enough the model will have no idea what it did wrong, whereas if we are very specific as to why the error occured, the fix is simple.
- What retries can fix, what they can't (the `n_sources: 1` run), and how pressure from a validator can push a model to lie:
    retries can fix a wrong source, number or refused: true with claims but it can't fix a rule that is impossible to meet. a model might feel pressured to change the cite if it feels it has a actual claim coming from a cite that is not in the claims. for instance changing cite[3] to cite[1].
- What constrained decoding (`response_format`) guarantees, and what it can't express:
    Ollama blocks any token that would break the schema, so the output is always valid JSON with the right keys and types. It can't check the source range (needs context), can't check refused vs claims (fields compared to each other), and can't stop a max_tokens cutoff. Rule: constrain what the schema can say, validate the rest, retry on failure.
- Why the schema text in the prompt was redundant once decoding was constrained:
    Once Ollama forces the shape, the model can't produce anything else, so describing the schema in the prompt adds nothing. We tested it: same answers with and without it. It only cost extra tokens.
- Who runs the tool, and why the assistant's tool-call message has to go back into `messages`:
    The model only asks for a call (`tool_calls`). Our code runs the search and sends the result back as a `role: "tool"` message with the matching `tool_call_id`. The API is stateless, so the model's own tool-call message has to go back into `messages` too, or the tool result answers a question it never sees itself asking. A step cap (4) stops it searching forever.
- Why the `final_answer` tool failed with qwen3 8B and two phases worked:
    Making the answer a tool was too hard for an 8B model: it copied the schema itself into the arguments, and once typed the call as plain text. Splitting it worked: phase 1 uses tools only to search, phase 2 forces the answer with constrained decoding. Test a pattern on your model before building on it.
- What the agent eval showed (19/28 and 3/4, q14 retrieval fixed, generation is the bottleneck, q01's gold label):
    19/28 answerable (baseline 16-18) and 3/4 refusals (baseline 4/4, q03 regressed), so it's within noise, not proven better. Writing its own queries fixed q14's retrieval. 9 of 10 failures had the gold doc in their sources, so generation is now the problem, not retrieval. q01 passed using a doc that answers it but isn't labeled gold, so the gold label is too narrow.
