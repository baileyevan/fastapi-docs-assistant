import re

from teach_me.load_docs import load_docs

MAX_CHARS = 700 # ~256 tokens of English; the embedding model's input limit

HEADING_RE = re.compile(r"^(#{1,3}) (.+?)(?: \{ #[^}]+ \})?\s*$")

def split_sections(text: str) -> list[tuple[str, str]]:
    """SPlit a page into (heading_path, body) at # / ## / ### headings."""
    
    sections = []
    path = []
    lines = []
    in_code = False
    
    def flush():
        body = "\n".join(lines).strip()
        if body:
            sections.append((" > ".join(path), body))
        lines.clear()
        
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            
        match = None if in_code else HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            
            path[:] = path[: level - 1] + [match.group(2)]
        else:
            lines.append(line)
    flush()
    return sections


def split_long(body: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Pack paragraphs (split on blank lines) into pieces up to max_chars"""
    pieces, current = [], ""
    
    for para in body.split("\n\n"):
        if current and len(current) + len(para) > max_chars:
            pieces.append(current.strip())
            current = ""
        current += para + "\n\n"
    if current.strip():
        pieces.append(current)
    return [p.strip() for p in pieces]

def chunk_docs(docs: list[dict]) -> list[dict]:
    chunks = []
    for doc in docs:
        for heading, body in split_sections(doc["text"]):
            for piece in split_long(body):
                chunks.append({
                    "id": len(chunks),
                    "path": doc["path"],
                    "heading": heading,
                    "text": f"{heading}\n\n{piece}",
                })
    return chunks

if __name__ == "__main__":
    chunks = chunk_docs(load_docs())
    lengths = [len(c["text"]) for c in chunks]
    print(f"{len(chunks)} chunks, avg {sum(lengths) // len(lengths)} chars, max {max(lengths)}")
    print(f"over limit: {sum(n > MAX_CHARS for n in lengths)}")
    sample = chunks[100]
    print(f"\n--- sample: {sample['path']} ---\n{sample['text'][:400]}")