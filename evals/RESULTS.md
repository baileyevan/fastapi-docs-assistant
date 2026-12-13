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
