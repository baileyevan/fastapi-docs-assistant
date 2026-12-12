from pathlib import Path

import re

# Matches {* ../../docs_src/x/tutorial001.py hl[3,5] *}
# group(1) = the path; [^}]* skips options like hl[...]
# The required space after {* avoids matching Python's {**kwargs} in code blocks
INCLUDE_RE = re.compile(r"\{\* (\S+)[^}]*\*\}")
missed_includes = []  # paths we couldn't resolve; filled in by expand_includes


def expand_includes(text: str) -> str:
    """Replace include markers with code. Each file is inlined once per page."""
    seen = set()  # created fresh for each page, so it's per-page, not global

    def replace(match: re.Match) -> str:
        rel_path = match.group(1)
        code_path = DOCS_DIR.parent / rel_path
        if not code_path.exists():
            missed_includes.append(rel_path)
            return match.group(0)
        if rel_path in seen:
            # Short note instead of the same code again
            return f"(see {code_path.name} above)"
        seen.add(rel_path)
        code = code_path.read_text(encoding="utf-8")
        return f"```python\n{code}\n```"

    return INCLUDE_RE.sub(replace, text)

DOCS_DIR = Path("data/fastapi/docs/en/docs")

SKIP_FILES = {"release-notes.md"}
SKIP_DIRS = {"reference"}

def load_docs() -> list[dict]:
    docs = []
    for path in sorted(DOCS_DIR.rglob("*.md")):
        rel = path.relative_to(DOCS_DIR)
        
        if rel.name in SKIP_FILES:
            continue
        if rel.parts[0] in SKIP_DIRS:
            continue
        
        text = path.read_text(encoding="utf-8")
        docs.append({"path": rel.as_posix(), "text": expand_includes(text)})
    return docs

if __name__ == "__main__":
    docs = load_docs()
    total_chars = sum(len(d["text"]) for d in docs)
    print(f"loaded {len(docs)} files, {total_chars} characters")
    biggest = max(docs, key=lambda d: len(d["text"]))
    print(f"biggest: {biggest['path']} ({len(biggest['text']):,} chars)")
    print(f"unresolved includes: {len(missed_includes)}")
    
    