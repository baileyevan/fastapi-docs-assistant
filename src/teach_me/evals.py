import json
from pathlib import Path

from sentence_transformers import SentenceTransformer


from teach_me.embed_docs import MODEL_NAME
from teach_me.search import load_index, search

import hashlib
import re

from anthropic import Anthropic
from dotenv import load_dotenv

from teach_me.rag import answer, format_sources

import sys
from teach_me.agent import run_agent, to_text

USE_AGENT = "--agent" in sys.argv   # uv run python -m teach_me.evals --agent


EVAL_FILE = Path("evals/questions.jsonl")

def load_questions(path: Path = EVAL_FILE) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
    

def hit(results: list[tuple[float, dict]], gold: list[str]) -> bool:
    retrieved = {chunk["path"] for _score, chunk in results}
    return bool(retrieved & set(gold))

def recall_at_k(questions, model, emb, chunks, ks=(1, 3, 5)) -> tuple[dict[int, float], list[dict]]:  
    answerable = [q for q in questions if q["gold"]]

    max_k = max(ks)
    hits = {k: 0 for k in ks}
    misses = []                                       

    for q in answerable:
        results = search(q["question"], model, emb, chunks, k=max_k)
        for k in ks:
            if hit(results[:k], q["gold"]):
                hits[k] += 1
        if not hit(results, q["gold"]):              
            misses.append({                         
                "id": q["id"],
                "question": q["question"],
                "gold": q["gold"],
                "got": [chunk["path"] for _score, chunk in results],
            })

    recall = {k: hits[k] / len(answerable) for k in ks}
    return recall, misses     

GRADER_PROMPT = """You are grading an answer written by another AI. It was told to use ONLY the numbered sources below.

Your job: decide whether every claim in the answer is stated in the sources. Do NOT use your own knowledge of FastAPI.
A claim that is true but not in the sources is UNSUPPORTED.

Question:
{question}

Sources:
{sources}

Answer:
{answer}

Reply in exactly this format, nothing else:
REASON: <one or two sentences naming the first unsupported claim, or why it is supported>
VERDICT: <SUPPORTED, UNSUPPORTED, or REFUSED>"""      

load_dotenv()
claude = Anthropic()          # named "claude", not "client": rag.py already has a client for Ollama
GRADER_MODEL = "claude-haiku-5-5"
GRADE_CACHE = Path("cache/grades")   # cache/ is already in .gitignore
VERDICT = re.compile(r"VERDICT:\s*(SUPPORTED|UNSUPPORTED|REFUSED)")


def grade(question: str, answer_text: str, results) -> dict:
    """Ask Haiku whether the answer sticks to its sources. Cached on disk by exact prompt."""
    prompt = GRADER_PROMPT.format(
        question=question,
        sources=format_sources(results),   # same numbering the answering model saw
        answer=answer_text,
    )

    # The key is a hash of everything that could change the grade.
    key = hashlib.sha256((GRADER_MODEL + prompt).encode("utf-8")).hexdigest()
    path = GRADE_CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))   # cache hit: no API call, no cost

    response = claude.messages.create(
        model=GRADER_MODEL,
        max_tokens=1024,                     # room for thinking + REASON + VERDICT
        output_config={"effort": "low"},     # a short judging task; keep thinking brief
        messages=[{"role": "user", "content": prompt}],
    )
    # The reply is a list of blocks (thinking, then text). Take the text one by its type, not its position.
    text = next((b.text for b in response.content if b.type == "text"), "")
    match = VERDICT.search(text)
    result = {
        "verdict": match.group(1) if match else "PARSE_ERROR",
        "raw": text,
        "stop_reason": response.stop_reason,   # Stage 1: "max_tokens" means it was cut off
    }

    if match:   # only cache good results, so a parse error gets retried next run
        GRADE_CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result), encoding="utf-8")
    return result    

def passed(q: dict, verdict: str) -> bool:
    """Our pass rule, in one place so it can't drift."""
    if not q["gold"]:                  # no doc answers this: the right move is to refuse
        return verdict == "REFUSED"
    return verdict == "SUPPORTED"      # answerable: refusing is safe but still a fail             

if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    _raw, emb, chunks = load_index()
    questions = load_questions()

    recall, misses = recall_at_k(questions, model, emb, chunks)   # two return values now

    for k, r in recall.items():
        print(f"recall@{k}: {r:.2f}")

    print(f"\nmissed at k={max(recall)}: {len(misses)}")
    for m in misses:
        print(f"\n{m['id']}: {m['question']}")
        print(f"  gold: {m['gold']}")
        for path in m["got"]:
            print(f"  got:  {path}")

    print("\n id    kind        verdict      result")   # outside the misses loop: print once
    rows = []
    for q in questions:
        if USE_AGENT:
            parsed, sources = run_agent(q["question"], model, emb, chunks)
            text = to_text(parsed)
            results = [(0.0, c) for c in sources]
        else:
            text, results = answer(q["question"], model, emb, chunks)
        g = grade(q["question"], text, results)
        verdict = g["verdict"]
        kind = "answerable" if q["gold"] else "refusal"
        ok = passed(q, verdict)
        rows.append({"id": q["id"], "kind": kind, "ok": ok, "raw": g["raw"]})
        got_gold = hit(results, q["gold"]) if q["gold"] else None   # new
        print(f" {q['id']}   {kind:<10}  {verdict:<11}  {'PASS' if ok else 'fail'}  gold_seen={got_gold}")   # replaces the old print

    # Pass rate per kind: answerable and refusal never share a denominator.
    for kind in ("answerable", "refusal"):
        group = [r for r in rows if r["kind"] == kind]
        rate = sum(r["ok"] for r in group) / len(group)     # True counts as 1
        print(f"\n{kind}: {sum(r['ok'] for r in group)}/{len(group)} = {rate:.2f}")
    print("\n--- why they failed ---")
    for r in rows:
        if not r["ok"]:
            print(f"{r['id']}: {r['raw'].splitlines()[0]}")   # first line of raw is "REASON: ..."
