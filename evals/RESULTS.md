# Eval results

Generator: qwen3 via Ollama, temperature 0. Grader: claude-haiku-5-5. 28 answerable + 4 refusal questions.

## Baseline (Stage 3 prompt)
- Retrieval: recall@1 0.82, @3 0.89, @5 0.93. Misses at k=5: q01, q14.
- Generation: answerable 16–18/28 across runs, refusal 4/4.
- Run-to-run noise: ±2 (qwen3 reworded 15 answers between runs even at temperature 0).
- Failures were mostly generation (8 of 10 with gold retrieved): qwen3 fills gaps from memory despite "Do not use outside knowledge."

## Experiment 1: allow partial answers — REVERTED
Change: prompt allowed "answer the covered part, then say what the sources don't show" instead of all-or-nothing refusal.
- Answerable 17/28 (two identical runs): within noise.
- Refusal 3/4: q03 gave a partial answer instead of refusing.
- Fixed: q01, q07, q12, q15, q17. Newly failing: q10, q16, q25, q27. These are wrong claims that "the sources don't show X" when they do.
- q01's pass is fake: still the reversed Path/Cookie claim, plus a hedge; the grader marked it SUPPORTED.

Lessons:
1. Diff which questions flipped, not only the total.
2. A support-only grader rewards hedged non-answers.
3. A small model is bad at judging what the sources are missing.

## Experiment 2: tool-use agent with structured answers (Stage 5)
Change: instead of searching with the raw question, qwen3 gets a `search_docs` tool and writes its own queries (up to 4 steps). After searching, a second phase forces the answer into `RagAnswer` JSON (`refused` + claims, each with source numbers) using Ollama's `response_format`, validated by Pydantic, with up to 3 retries. Run with `uv run python -m teach_me.evals --agent`.

- Answerable 19/28 in two runs, identical row for row (same queries, same verdicts). Unlike Stage 4, where qwen3 reworded 15 answers between runs, nothing changed here. Two matching runs in one sitting do not prove the ±2 noise is gone.
- Refusal 3/4: q03 (Kubernetes) gave a filler claim instead of refusing.
- Retrieval: q14 now reaches its gold doc (`advanced/lifespan.md`) through the model's own query ("run code when app starts and shuts down"). q01 passed using `query-params-str-validations.md`, which answers it but isn't labeled gold.
- Generation is now the bottleneck: 9 of 10 failures had the gold doc in their sources. q14 and q29 refused with the answer in front of them. Most UNSUPPORTED fails add one step beyond the source (q26 adds `ge=1`, q20 names `pydantic_settings`).
- Multi-search barely happens: only q26 searched twice. q28 (header and cookie) got one search despite the prompt asking for one per part.

Verdict: 19 vs 16–18 is within noise, and refusal dropped by one, so the agent is not proven better overall. What it did show: model-written queries fix retrieval misses.

Design note: a `final_answer` tool with the `RagAnswer` schema as its arguments failed with qwen3 8B. It copied the schema itself into the arguments, and for the off-topic question it typed `final_answer {...}` as plain text. Two phases (tools to gather, constrained decoding to answer) worked.

Lessons:
1. A pass with gold not seen can mean the gold labels are too narrow: q01 needs `tutorial/query-params-str-validations.md` added as gold.
2. Structured output fixes parsing, not truth. `refused` is reliable to read, but the model still decides when to refuse.
3. Tool-calling ability depends on model size. Test the pattern on your model before building on it.
